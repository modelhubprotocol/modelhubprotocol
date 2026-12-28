// mhp-coreml: the FluidAudio runtime of the mhp reference hub.
//
//   mhp-coreml version                        FluidAudio's version
//   mhp-coreml repos                          every FluidAudio repository, with its revision,
//                                             the managers that load it, their functions, and
//                                             the variants named by a path under it, with
//                                             the managers that load each, and the functions
//                                             a manager has only with a part (part_functions)
//   mhp-coreml check <model> [<part>...]      loads the model (a repository, or a variant's
//                                             path under it, and the parts that set a variant
//                                             apart: variants.swift) with each manager that
//                                             loads it; one line {"loaded": [...], "errors": {...}}
//   mhp-coreml serve <model> <manager> <config> [<part>...]
//                                             loads it with that manager and its config
//                                             (JSON), writes {"ready": true}, then reads
//                                             {"function": ..., "arguments": {...}} lines and answers
//                                             with {"piece": ...} lines and one {"result": ...}
//                                             or {"error": "..."} line; a {"stop": true}
//                                             line stops the call being answered
//                                             (serveCalls)
//   mhp-coreml kits | kit-check | kit-serve   argmax-oss-swift's kits (argmax.swift)
//
// FluidAudio downloads its own models: the hub points it at a source it
// serves (MHP_REGISTRY_URL) and gives it the model's folder as its home
// (CFFIXED_USER_HOME), so every file it fetches passes the hub's rules and
// lands there. To serve, it runs offline (MHP_OFFLINE=1).
//
// The functions are FluidAudio's own. The helper turns JSON into their
// arguments and their results into JSON, by the Swift names in snake case.
// Audio travels as base64 float32 little-endian samples, never as a path.
// A function that reads audio only from a file takes the file's bytes, which
// the helper writes to a file of its own for the call (withAudioFile); no
// path from the app is ever read, and the variants that write a file are not
// exposed.

import AVFoundation
import CoreML
import FluidAudio
import Foundation

/// The version of FluidAudio this helper is built with: Package.swift's pin.
let fluidAudioVersion = "0.18.8"

/// The helper's answers go to the hub on the stdout it was started with. Its
/// libraries' own writes to stdout (Core ML's runtime prints exceptions there)
/// go to stderr instead, so every line the hub reads is the helper's.
let answers: FileHandle = {
    let fd = dup(STDOUT_FILENO)
    dup2(STDERR_FILENO, STDOUT_FILENO)
    return FileHandle(fileDescriptor: fd, closeOnDealloc: true)
}()

typealias JSON = [String: Any]
typealias Fn = (JSON) async throws -> Any

struct HelperError: Error, CustomStringConvertible {
    let description: String
    init(_ d: String) { description = d }
}

let outLock = NSLock()

func emit(_ object: Any) {
    var data =
        (try? JSONSerialization.data(withJSONObject: object, options: [.fragmentsAllowed]))
        ?? Data(#"{"error":"unencodable output"}"#.utf8)
    data.append(0x0A)
    outLock.lock()
    answers.write(data)
    outLock.unlock()
}

func piece(_ name: String, _ value: Any) { emit(["piece": [name: out(value)]]) }

// ---- results ----

func snake(_ s: String) -> String {
    var o = ""
    for (i, c) in s.enumerated() {
        if c.isUppercase {
            if i > 0, let prev = o.last, prev != "_" { o.append("_") }
            o.append(contentsOf: c.lowercased())
        } else {
            o.append(c)
        }
    }
    return o
}

/// Any FluidAudio value as JSON, by reflection: structs and classes as
/// objects with their stored properties in snake case, enums as their case
/// name (with associated values, {case: values}), [Float] as base64 float32
/// little-endian, Data as base64.
func out(_ v: Any) -> Any {
    switch v {
    case is NSNull: return NSNull()
    case let x as String: return x
    case let x as Bool: return x
    case let x as Int: return x
    case let x as Int32: return Int(x)
    case let x as Int64: return x
    case let x as UInt64: return x
    case let x as Float: return x.isFinite ? Double(x) : NSNull()
    case let x as Double: return x.isFinite ? x : NSNull()
    // Only a [Float] itself: Swift casts any empty array to [Float].
    case let x as [Float] where type(of: v) == [Float].self: return x.withUnsafeBufferPointer { Data(buffer: $0) }.base64EncodedString()
    case let x as Data: return x.base64EncodedString()
    case let x as Date: return ISO8601DateFormatter().string(from: x)
    case let x as URL: return x.lastPathComponent
    case let x as MLMultiArray:
        return ["shape": x.shape.map(\.intValue), "data_type": tensorTypeName(x.dataType), "data": out(tensorValues(x))]
    case let x as AVAudioPCMBuffer:
        let n = Int(x.frameLength)
        var channels: [Any] = []
        if let d = x.floatChannelData {
            for c in 0..<Int(x.format.channelCount) { channels.append(out(Array(UnsafeBufferPointer(start: d[c], count: n)))) }
        }
        return ["sample_rate": x.format.sampleRate, "channels": channels]
    case let x as Range<Double>: return ["lower": x.lowerBound, "upper": x.upperBound]
    case let x as ClosedRange<Double>: return ["lower": x.lowerBound, "upper": x.upperBound]
    case let x as Duration: return Double(x.components.seconds) + Double(x.components.attoseconds) / 1e18
    default: break
    }
    let m = Mirror(reflecting: v)
    switch m.displayStyle {
    case .optional:
        return m.children.first.map { out($0.value) } ?? NSNull()
    case .collection, .set:
        return m.children.map { out($0.value) }
    case .dictionary:
        var o: JSON = [:]
        for c in m.children {
            let pair = Array(Mirror(reflecting: c.value).children)
            if pair.count == 2 { o[String(describing: pair[0].value)] = out(pair[1].value) }
        }
        return o
    case .enum:
        let name = snake(String(describing: v).split(separator: "(").first.map(String.init) ?? "\(v)")
        guard let payload = m.children.first else { return name }
        return [name: out(payload.value)]
    case .tuple:
        var o: JSON = [:]
        var list: [Any] = []
        for (i, c) in m.children.enumerated() {
            if let l = c.label, !l.hasPrefix(".") { o[snake(l)] = out(c.value) } else { list.append(out(c.value)); _ = i }
        }
        return list.isEmpty ? o : list
    case .struct, .class:
        var o: JSON = [:]
        var mirror: Mirror? = m
        while let mm = mirror {
            for c in mm.children {
                guard var l = c.label else { continue }
                if l.hasPrefix("_") { l.removeFirst() }
                if l.hasPrefix("$") { continue }
                o[snake(l)] = out(c.value)
            }
            mirror = mm.superclassMirror
        }
        return o
    default:
        return String(describing: v)
    }
}

/// A tensor's data type by name, as a call names it.
func tensorTypeName(_ t: MLMultiArrayDataType) -> String {
    switch t {
    case .float16: return "float16"
    case .double: return "float64"
    case .int32: return "int32"
    default: return "float32"
    }
}

/// A tensor's values as float32, in row-major order.
func tensorValues(_ x: MLMultiArray) -> [Float] {
    let n = x.count
    var floats = [Float](repeating: 0, count: n)
    var contiguous = true
    var expect = 1
    for (dim, stride) in zip(x.shape.reversed(), x.strides.reversed()) {
        if stride.intValue != expect { contiguous = false }
        expect *= dim.intValue
    }
    guard contiguous else {
        for i in 0..<n { floats[i] = x[i].floatValue }
        return floats
    }
    let p = x.dataPointer
    switch x.dataType {
    case .float16:
        let s = p.assumingMemoryBound(to: Float16.self)
        for i in 0..<n { floats[i] = Float(s[i]) }
    case .double:
        let s = p.assumingMemoryBound(to: Double.self)
        for i in 0..<n { floats[i] = Float(s[i]) }
    case .int32:
        let s = p.assumingMemoryBound(to: Int32.self)
        for i in 0..<n { floats[i] = Float(s[i]) }
    default:
        floats.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: p.assumingMemoryBound(to: Float.self), count: n) }
    }
    return floats
}

/// Runs body with the bytes of argument k (base64, an audio file as the app
/// has it) in a file of the helper's own: a new folder only this user can
/// open, in the helper's temporary folder, deleted after the call.
func withAudioFile<T>(_ a: JSON, _ k: String, _ body: (URL) async throws -> T) async throws -> T {
    let bytes = try a.data(k)
    let fm = FileManager.default
    let dir = fm.temporaryDirectory.appendingPathComponent("mhp-coreml-" + UUID().uuidString, isDirectory: true)
    try fm.createDirectory(at: dir, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    let file = dir.appendingPathComponent("audio")
    let result: Result<T, Error>
    if fm.createFile(atPath: file.path, contents: bytes, attributes: [.posixPermissions: 0o600]) {
        do { result = .success(try await body(file)) } catch { result = .failure(error) }
    } else {
        result = .failure(HelperError("could not write \(k) to a temporary file"))
    }
    return try keepingResult(result, removing: { try fm.removeItem(at: dir) }, reporting: report).get()
}

/// The call's result, whatever removing its temporary folder answers: a
/// folder that cannot be removed is reported (on stderr, the helper's log),
/// and the result is kept.
func keepingResult<T>(_ result: Result<T, Error>, removing remove: () throws -> Void, reporting: (String) -> Void) -> Result<T, Error> {
    do {
        try remove()
    } catch {
        reporting("could not remove a temporary folder: \(error)")
    }
    return result
}

/// report writes a line to the helper's log, stderr.
func report(_ line: String) { FileHandle.standardError.write(Data((line + "\n").utf8)) }

// ---- managers ----

/// One FluidAudio manager: the repositories it loads, and how. `load` gets
/// the repository and the load config, and gives the manager's functions.
struct Binding {
    let manager: String
    let repos: [Repo]
    let functions: [String]
    let load: (Repo, JSON) async throws -> [String: Fn]
}

/// A manager's progress callback, as pieces.
let progress: ProgressHandler = { p in piece("progress", p) }

/// Instance state kept between calls, such as a streaming session, by id.
actor Handles {
    private var items: [String: Any] = [:]
    private var next = 0
    func add(_ v: Any) -> String {
        next += 1
        let id = "h\(next)"
        items[id] = v
        return id
    }
    func get<T>(_ id: String, as t: T.Type) throws -> T {
        guard let v = items[id] as? T else { throw HelperError("no \(T.self) with id \(id)") }
        return v
    }
    func set(_ id: String, _ v: Any) { items[id] = v }
    func remove(_ id: String) { items[id] = nil }
}

let handles = Handles()

func handle<T>(_ a: JSON, _ k: String, as t: T.Type) async throws -> T {
    try await handles.get(try a.string(k), as: t)
}

let bindings: [Binding] =
    vadBindings + enhancementBindings + decisionBindings + asrBindings + parakeetBindings + diarizerBindings + ttsBindings

func bindings(for repo: Repo) -> [Binding] { bindings.filter { $0.repos.contains(repo) } }


// ---- serving ----

/// The call being answered, and whether a stop line asked it to stop. A stop
/// line stops the call the hub sent before it: the one running, or the one
/// read and not yet started. A stop with no call is answered by nothing.
final class Stopping: @unchecked Sendable {
    private let lock = NSLock()
    private var calls = 0
    private var flag = false
    private var task: Task<Void, Never>?

    var requested: Bool { lock.withLock { flag } }
    /// The reader read a call.
    func read() { lock.withLock { calls += 1 } }
    /// A stop line: the kits' callbacks answer that the call is to stop, and
    /// the call's task is cancelled.
    func stop() {
        lock.withLock {
            guard calls > 0 else { return }
            flag = true
            task?.cancel()
        }
    }
    func started(_ t: Task<Void, Never>) {
        lock.withLock {
            task = t
            if flag { t.cancel() }
        }
    }
    func finished() {
        lock.withLock {
            calls -= 1
            flag = false
            task = nil
        }
    }
}

let stopping = Stopping()

/// Serves the line protocol: writes {"ready": true}, then answers each call
/// line. Lines are read on a thread of their own, so a stop line reaches a
/// call while it runs; the call then ends as its library allows, with its
/// result so far or an error, and its last line is written as for any call.
func serveCalls(_ functions: [String: Fn]) -> Never {
    let (lines, feed) = AsyncStream.makeStream(of: String.self)
    emit(["ready": true])
    Thread {
        while let line = readLine() {
            if let req = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? JSON, req.count == 1,
                req["stop"] as? Bool == true
            {
                stopping.stop()
                continue
            }
            stopping.read()
            feed.yield(line)
        }
        feed.finish()
    }.start()
    let done = DispatchSemaphore(value: 0)
    Task {
        for await line in lines {
            let call = Task {
                do {
                    guard let req = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? JSON,
                        let name = req["function"] as? String
                    else { throw HelperError("bad request") }
                    guard let f = functions[name] else {
                        throw HelperError("unknown function \(name); the functions are \(functions.keys.sorted().joined(separator: ", "))")
                    }
                    emit(["result": out(try await f(req["arguments"] as? JSON ?? [:]))])
                } catch {
                    emit(["error": "\(explained(error))"])
                }
            }
            stopping.started(call)
            await call.value
            stopping.finished()
        }
        done.signal()
    }
    done.wait()
    exit(0)
}

// ---- main ----

if let base = ProcessInfo.processInfo.environment["MHP_REGISTRY_URL"] { ModelRegistry.baseURL = base }
if ProcessInfo.processInfo.environment["MHP_OFFLINE"] == "1" { ModelHub.offlineMode = true }
_ = kitEndpoint

let args = CommandLine.arguments
switch (args.count, args.count > 1 ? args[1] : "") {
case (2, "version"):
    answers.write(Data((fluidAudioVersion + "\n").utf8))
case (2, "repos"):
    var o: JSON = [:]
    for r in Repo.allCases {
        let bs = bindings(for: r)
        var variants: [String: [String]] = [:]
        var byParts: [String: (parts: [String], managers: [String])] = [:]
        for b in bs {
            for v in variantsByManager[b.manager]?.list(r) ?? [] { variants[v.path, default: []].append(b.manager) }
            for v in variantsByManager[b.manager]?.byParts(r) ?? [] {
                let key = v.parts.sorted().joined(separator: "\n")
                byParts[key, default: (v.parts.sorted(), [])].managers.append(b.manager)
            }
        }
        o[r.rawValue] = [
            "revision": r.revision, "managers": bs.map(\.manager),
            "functions": Dictionary(uniqueKeysWithValues: bs.map { ($0.manager, $0.functions) }),
            "variants": variants,
            "part_variants": byParts.keys.sorted().map { ["parts": byParts[$0]!.parts, "managers": byParts[$0]!.managers] },
            "part_functions": Dictionary(uniqueKeysWithValues: bs.compactMap { b in partFunctions[b.manager].map { (b.manager, $0) } }),
        ]
    }
    emit(o)
case (3..., "check"):
    do {
        let (r, path) = try resolve(args[2])
        let parts = Array(args[3...])
        var loaded: [String] = []
        var errors: [String: String] = [:]
        let loading = bindings(for: r).compactMap { b in variantConfig(b, r, path, parts).map { (b, $0) } }
        for (b, config) in loading {
            do {
                _ = try await b.load(r, config)
                loaded.append(b.manager)
            } catch {
                errors[b.manager] = "\(error)"
            }
        }
        if bindings(for: r).isEmpty {
            errors["*"] = "no manager of FluidAudio loads \(r.rawValue)"
        } else if loading.isEmpty, !parts.isEmpty {
            errors["*"] = "FluidAudio has no variant of \(args[2]) with the parts \(parts.joined(separator: ", "))"
        } else if loading.isEmpty, let path {
            errors["*"] = "FluidAudio has no variant \(path) of \(r.rawValue)"
        }
        emit(["loaded": loaded, "errors": errors])
    } catch {
        emit(["loaded": [], "errors": ["*": "\(error)"]])
    }
case (5..., "serve"):
    let functions: [String: Fn]
    do {
        let (r, path) = try resolve(args[2])
        let parts = Array(args[5...])
        guard let b = bindings(for: r).first(where: { $0.manager == args[3] }) else {
            throw HelperError("manager \(args[3]) does not load \(r.rawValue)")
        }
        guard let variant = variantConfig(b, r, path, parts) else {
            throw HelperError("manager \(args[3]) does not load \(([args[2]] + parts).joined(separator: " with "))")
        }
        guard let config = try JSONSerialization.jsonObject(with: Data(args[4].utf8)) as? JSON else {
            throw HelperError("the config is a JSON object")
        }
        functions = try await b.load(r, try loadConfig(b, r, config, variant))
    } catch {
        emit(["error": "\(explained(error))"])
        exit(1)
    }
    serveCalls(functions)
case (2, "kits"):
    emit([
        "version": argmaxVersion,
        "kits": Dictionary(uniqueKeysWithValues: kits.map { ($0.name, ["functions": $0.functions, "refused": $0.refused]) }),
    ])
case (4..., "kit-check"):
    emit(await kitCheck(args))
case (6..., "kit-serve"):
    let functions: [String: Fn]
    do {
        functions = try await kitServe(args)
    } catch {
        emit(["error": "\(explained(error))"])
        exit(1)
    }
    serveCalls(functions)
default:
    FileHandle.standardError.write(
        Data("usage: mhp-coreml version | repos | check <repo> | serve <repo> <manager> <config> | kits | kit-check <model> <revision> | kit-serve <model> <revision> <kit> <config>\n".utf8))
    exit(2)
}
