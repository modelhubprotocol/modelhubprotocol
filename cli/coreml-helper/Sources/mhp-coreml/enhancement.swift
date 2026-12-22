// Speech enhancement (LocalVqeManager) and form decisions (CuaS1FormsManager).

import FluidAudio
import Foundation

func localVqeConfig(_ j: JSON) throws -> LocalVqeConfig {
    _ = try j.only("variant", "chunk", "compute_units")
    let d = LocalVqeConfig.default
    return LocalVqeConfig(
        variant: try j.choice("variant", rawCases(LocalVqeVariant.self), d.variant),
        chunk: try j.choice("chunk", rawCases(LocalVqeChunk.self), d.chunk),
        computeUnits: try j.choice("compute_units", computeUnitsCases, d.computeUnits))
}

/// `release` drops an object a function made (a stream, a session) when the
/// app is done with it.
func releaseFn() -> Fn {
    { a in
        await handles.remove(try a.only("id").string("id"))
        return NSNull()
    }
}

let enhancementBindings: [Binding] = [
    Binding(
        manager: "LocalVqeManager", repos: [.localVqe],
        functions: ["process", "make_stream", "stream_reset", "stream_enhance", "stream_flush", "release"],
        load: { _, config in
            let vqe = try await LocalVqeManager(config: try localVqeConfig(config), progressHandler: progress)
            return [
                "process": { a in
                    _ = try a.only("mic", "reference")
                    if a.has("reference") {
                        return try await vqe.process(mic: try a.samples("mic"), reference: try a.samples("reference"))
                    }
                    return try await vqe.process(mic: try a.samples("mic"))
                },
                "make_stream": { a in
                    _ = try a.only()
                    return ["stream": await handles.add(try await vqe.makeStream())]
                },
                "stream_reset": { a in
                    try await handle(try a.only("stream"), "stream", as: LocalVqeStream.self).reset()
                    return NSNull()
                },
                "stream_enhance": { a in
                    _ = try a.only("stream", "mic", "reference")
                    return try await handle(a, "stream", as: LocalVqeStream.self).enhance(
                        mic: try a.samples("mic"), reference: try a.samples("reference"))
                },
                "stream_flush": { a in
                    try await handle(try a.only("stream"), "stream", as: LocalVqeStream.self).flush()
                },
                "release": releaseFn(),
            ]
        }),
]

let decisionBindings: [Binding] = [
    Binding(
        manager: "CuaS1FormsManager", repos: [.cuaS1Forms], functions: ["score"],
        load: { _, config in
            _ = try config.only("compute_units")
            let m = try await CuaS1FormsManager.load(
                computeUnits: try config.choice("compute_units", computeUnitsCases, .cpuAndNeuralEngine),
                progressHandler: progress)
            return [
                "score": { a in
                    _ = try a.only("context", "options")
                    return try await m.score(context: try a.string("context"), options: try a.strings("options"))
                }
            ]
        }),
]
