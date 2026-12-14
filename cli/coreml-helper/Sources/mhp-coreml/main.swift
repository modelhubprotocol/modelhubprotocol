// Core ML worker for the mhp reference hub.
//
// One process per model: `mhp-coreml <model-dir> <kind>`. Reads one JSON request
// per line on stdin and writes one JSON response per line on stdout, like the MLX
// worker: {"capability": ..., "input": {...}} -> {"output": {...}} or {"error": "..."}.
//
// Kinds: "parakeet-v2" (speech.transcribe with FluidAudio's Parakeet TDT 0.6B v2).

import FluidAudio
import Foundation

func emit(_ obj: [String: Any]) {
    let data = try! JSONSerialization.data(withJSONObject: obj)
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write("\n".data(using: .utf8)!)
}

func path(from url: String) -> String {
    url.hasPrefix("file://") ? String(url.dropFirst("file://".count)) : url
}

let args = CommandLine.arguments
guard args.count >= 3 else {
    FileHandle.standardError.write("usage: mhp-coreml <model-dir> <kind>\n".data(using: .utf8)!)
    exit(2)
}
let modelDir = URL(fileURLWithPath: args[1])
let kind = args[2]

/// FluidAudio looks for its files in a folder with a fixed name and downloads its
/// own copy when that folder is missing. Show it the hub's copy under that name:
/// a temporary folder of symbolic links, so the model is never downloaded twice.
func staged(_ dir: URL, as name: String) throws -> URL {
    let fm = FileManager.default
    let stage = fm.temporaryDirectory.appendingPathComponent("mhp-coreml-\(getpid())").appendingPathComponent(name)
    try? fm.removeItem(at: stage)
    try fm.createDirectory(at: stage, withIntermediateDirectories: true)
    for item in try fm.contentsOfDirectory(atPath: dir.path) where item != "model.json" {
        try fm.createSymbolicLink(at: stage.appendingPathComponent(item), withDestinationURL: dir.appendingPathComponent(item))
    }
    return stage
}

let semaphore = DispatchSemaphore(value: 0)
Task {
    do {
        guard kind == "parakeet-v2" else { throw NSError(domain: "mhp", code: 1, userInfo: [NSLocalizedDescriptionKey: "unknown kind \(kind)"]) }
        let models = try await AsrModels.load(from: try staged(modelDir, as: "parakeet-tdt-0.6b-v2"), version: .v2)
        let asr = AsrManager(config: .default, models: models)
        emit(["ready": true])
        while let line = readLine() {
            do {
                guard let req = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                      let cap = req["capability"] as? String else { throw NSError(domain: "mhp", code: 2, userInfo: [NSLocalizedDescriptionKey: "bad request"]) }
                let input = req["input"] as? [String: Any] ?? [:]
                guard cap == "speech.transcribe" else { throw NSError(domain: "mhp", code: 3, userInfo: [NSLocalizedDescriptionKey: "this model does not run \(cap)"]) }
                let audio = URL(fileURLWithPath: path(from: input["audio_url"] as? String ?? ""))
                var state = try TdtDecoderState()
                let result = try await asr.transcribe(audio, decoderState: &state, language: nil)
                emit(["output": ["text": result.text, "duration": result.duration, "confidence": result.confidence]])
            } catch {
                emit(["error": "\(error)"])
            }
        }
    } catch {
        emit(["error": "load failed: \(error)"])
    }
    semaphore.signal()
}
semaphore.wait()
