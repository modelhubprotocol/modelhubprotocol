// mhp-coreml: the FluidAudio runtime of the mhp reference hub.
//
//   mhp-coreml version                        FluidAudio's version
//   mhp-coreml repos                          every FluidAudio repository, with its revision,
//                                             the managers that load it, their functions, and
//                                             the variants named by a path under it, with
//                                             the managers that load each
//   mhp-coreml check <model> [<part>...]      loads the model (a repository, or a variant's
//                                             path under it, and the parts that set a variant
//                                             apart: variants.swift) with each manager that
//                                             loads it; one line {"loaded": [...], "errors": {...}}
//   mhp-coreml serve <model> <manager> <config> [<part>...]
//                                             loads it with that manager and its config
//                                             (JSON), writes {"ready": true}, then reads
//                                             {"function": ..., "arguments": {...}} lines and answers
//                                             with {"piece": ...} lines and one {"result": ...}
//                                             or {"error": "..."} line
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

// ---- arguments ----

extension Dictionary where Key == String, Value == Any {
    func has(_ k: String) -> Bool { self[k] != nil && !(self[k] is NSNull) }

    func string(_ k: String) throws -> String {
        guard let v = self[k] as? String else { throw HelperError("\(k) is a string") }
        return v
    }
    func string(_ k: String, _ d: String) throws -> String { has(k) ? try string(k) : d }
    func optString(_ k: String) throws -> String? { has(k) ? try string(k) : nil }

    func number(_ k: String) throws -> NSNumber {
        guard let v = self[k] as? NSNumber, CFGetTypeID(v) != CFBooleanGetTypeID() else {
            throw HelperError("\(k) is a number")
        }
        return v
    }
    func float(_ k: String) throws -> Float { try number(k).floatValue }
    func float(_ k: String, _ d: Float) throws -> Float { has(k) ? try float(k) : d }
    func optFloat(_ k: String) throws -> Float? { has(k) ? try float(k) : nil }
    func double(_ k: String) throws -> Double { try number(k).doubleValue }
    func double(_ k: String, _ d: Double) throws -> Double { has(k) ? try double(k) : d }
    func optDouble(_ k: String) throws -> Double? { has(k) ? try double(k) : nil }
    func int(_ k: String) throws -> Int { try number(k).intValue }
    func int(_ k: String, _ d: Int) throws -> Int { has(k) ? try int(k) : d }
    func optInt(_ k: String) throws -> Int? { has(k) ? try int(k) : nil }
    func int32(_ k: String, _ d: Int32) throws -> Int32 { has(k) ? Int32(try int(k)) : d }
    func uint64(_ k: String) throws -> UInt64 { try number(k).uint64Value }
    func uint64(_ k: String, _ d: UInt64) throws -> UInt64 { has(k) ? try uint64(k) : d }
    func optUInt64(_ k: String) throws -> UInt64? { has(k) ? try uint64(k) : nil }

    func bool(_ k: String) throws -> Bool {
        guard let v = self[k] as? NSNumber, CFGetTypeID(v) == CFBooleanGetTypeID() else {
            throw HelperError("\(k) is true or false")
        }
        return v.boolValue
    }
    func bool(_ k: String, _ d: Bool) throws -> Bool { has(k) ? try bool(k) : d }
    func optBool(_ k: String) throws -> Bool? { has(k) ? try bool(k) : nil }

    func object(_ k: String) throws -> JSON {
        guard let v = self[k] as? JSON else { throw HelperError("\(k) is an object") }
        return v
    }
    func optObject(_ k: String) throws -> JSON? { has(k) ? try object(k) : nil }
    func objects(_ k: String) throws -> [JSON] {
        guard let v = self[k] as? [JSON] else { throw HelperError("\(k) is an array of objects") }
        return v
    }
    func strings(_ k: String) throws -> [String] {
        guard let v = self[k] as? [String] else { throw HelperError("\(k) is an array of strings") }
        return v
    }
    func optStrings(_ k: String) throws -> [String]? { has(k) ? try strings(k) : nil }
    func ints(_ k: String) throws -> [Int] {
        guard let v = self[k] as? [NSNumber] else { throw HelperError("\(k) is an array of integers") }
        return v.map(\.intValue)
    }
    func floats(_ k: String) throws -> [Float] {
        guard let v = self[k] as? [NSNumber] else { throw HelperError("\(k) is an array of numbers") }
        return v.map(\.floatValue)
    }

    /// Float samples: base64 float32 little-endian.
    func samples(_ k: String) throws -> [Float] {
        guard let s = self[k] as? String, let d = Data(base64Encoded: s), d.count % 4 == 0 else {
            throw HelperError("\(k) is base64 float32 little-endian samples")
        }
        return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
    func optSamples(_ k: String) throws -> [Float]? { has(k) ? try samples(k) : nil }
    func data(_ k: String) throws -> Data {
        guard let s = self[k] as? String, let d = Data(base64Encoded: s) else { throw HelperError("\(k) is base64 data") }
        return d
    }

    /// A value named by its Swift case name, in snake case.
    func choice<T>(_ k: String, _ cases: [String: T]) throws -> T {
        guard let s = self[k] as? String, let v = cases[s] else {
            throw HelperError("\(k) is one of \(cases.keys.sorted().joined(separator: ", "))")
        }
        return v
    }
    func choice<T>(_ k: String, _ cases: [String: T], _ d: T) throws -> T { has(k) ? try choice(k, cases) : d }
    func optChoice<T>(_ k: String, _ cases: [String: T]) throws -> T? { has(k) ? try choice(k, cases) : nil }

    /// Refuses keys a function does not take, so a misspelt argument is not
    /// silently left at its default.
    func only(_ keys: String...) throws -> JSON {
        let extra = Set(self.keys).subtracting(keys)
        if !extra.isEmpty {
            throw HelperError("unknown argument \(extra.sorted().joined(separator: ", ")); this takes \(keys.joined(separator: ", "))")
        }
        return self
    }
}

// Setters: a field the JSON names replaces the value, which keeps the
// library's own default otherwise.
func set(_ j: JSON, _ k: String, _ v: inout Int) throws { if j.has(k) { v = try j.int(k) } }
func set(_ j: JSON, _ k: String, _ v: inout Int?) throws { if j.has(k) { v = try j.int(k) } }
func set(_ j: JSON, _ k: String, _ v: inout Float) throws { if j.has(k) { v = try j.float(k) } }
func set(_ j: JSON, _ k: String, _ v: inout Float?) throws { if j.has(k) { v = try j.float(k) } }
func set(_ j: JSON, _ k: String, _ v: inout Double) throws { if j.has(k) { v = try j.double(k) } }
func set(_ j: JSON, _ k: String, _ v: inout Bool) throws { if j.has(k) { v = try j.bool(k) } }
func set(_ j: JSON, _ k: String, _ v: inout String) throws { if j.has(k) { v = try j.string(k) } }

/// Cases of a String raw-value enum by raw value.
func rawCases<T: CaseIterable & RawRepresentable>(_ t: T.Type) -> [String: T] where T.RawValue == String {
    Dictionary(uniqueKeysWithValues: T.allCases.map { ($0.rawValue, $0) })
}

/// The case names of an enum, in snake case.
func namedCases<T: CaseIterable>(_ t: T.Type) -> [String: T] {
    Dictionary(uniqueKeysWithValues: T.allCases.map { (snake(String(describing: $0)), $0) })
}

let computeUnitsCases: [String: MLComputeUnits] = [
    "cpu_only": .cpuOnly, "cpu_and_gpu": .cpuAndGPU, "all": .all, "cpu_and_neural_engine": .cpuAndNeuralEngine,
]

func modelConfiguration(_ j: JSON?) throws -> MLModelConfiguration? {
    guard let j else { return nil }
    let c = MLModelConfiguration()
    _ = try j.only("compute_units", "allow_low_precision_accumulation_on_gpu")
    if j.has("compute_units") { c.computeUnits = try j.choice("compute_units", computeUnitsCases) }
    if let v = try j.optBool("allow_low_precision_accumulation_on_gpu") { c.allowLowPrecisionAccumulationOnGPU = v }
    return c
}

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
    case let x as [Float]: return x.withUnsafeBufferPointer { Data(buffer: $0) }.base64EncodedString()
    case let x as Data: return x.base64EncodedString()
    case let x as Date: return ISO8601DateFormatter().string(from: x)
    case let x as URL: return x.lastPathComponent
    case let x as MLMultiArray:
        let n = x.count
        var floats = [Float](repeating: 0, count: n)
        for i in 0..<n { floats[i] = x[i].floatValue }
        return ["shape": x.shape.map(\.intValue), "data": out(floats)]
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


// ---- main ----

if let base = ProcessInfo.processInfo.environment["MHP_REGISTRY_URL"] { ModelRegistry.baseURL = base }
if ProcessInfo.processInfo.environment["MHP_OFFLINE"] == "1" { ModelHub.offlineMode = true }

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
    emit(["ready": true])
    while let line = readLine() {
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
default:
    FileHandle.standardError.write(
        Data("usage: mhp-coreml version | repos | check <repo> | serve <repo> <manager> <config>\n".utf8))
    exit(2)
}
