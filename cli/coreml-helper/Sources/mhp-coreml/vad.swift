// Voice activity detection: VadManager (Silero) and FsmnVadManager.

import FluidAudio
import Foundation

func vadConfig(_ j: JSON) throws -> VadConfig {
    _ = try j.only("default_threshold", "debug_mode", "compute_units")
    let d = VadConfig.default
    return VadConfig(
        defaultThreshold: try j.float("default_threshold", d.defaultThreshold),
        debugMode: try j.bool("debug_mode", d.debugMode),
        computeUnits: try j.choice("compute_units", computeUnitsCases, d.computeUnits))
}

func vadSegmentationConfig(_ j: JSON?) throws -> VadSegmentationConfig {
    guard let j else { return .default }
    _ = try j.only(
        "min_speech_duration", "min_silence_duration", "max_speech_duration", "speech_padding",
        "silence_threshold_for_split", "negative_threshold", "negative_threshold_offset",
        "min_silence_at_max_speech", "use_max_possible_silence_at_max_speech")
    let d = VadSegmentationConfig.default
    return VadSegmentationConfig(
        minSpeechDuration: try j.double("min_speech_duration", d.minSpeechDuration),
        minSilenceDuration: try j.double("min_silence_duration", d.minSilenceDuration),
        maxSpeechDuration: try j.double("max_speech_duration", d.maxSpeechDuration),
        speechPadding: try j.double("speech_padding", d.speechPadding),
        silenceThresholdForSplit: try j.float("silence_threshold_for_split", d.silenceThresholdForSplit),
        negativeThreshold: j.has("negative_threshold") ? try j.float("negative_threshold") : d.negativeThreshold,
        negativeThresholdOffset: try j.float("negative_threshold_offset", d.negativeThresholdOffset),
        minSilenceAtMaxSpeech: try j.double("min_silence_at_max_speech", d.minSilenceAtMaxSpeech),
        useMaxPossibleSilenceAtMaxSpeech: try j.bool(
            "use_max_possible_silence_at_max_speech", d.useMaxPossibleSilenceAtMaxSpeech))
}

func vadState(_ j: JSON) throws -> VadState {
    _ = try j.only("hidden_state", "cell_state", "context")
    return VadState(
        hiddenState: try j.samples("hidden_state"), cellState: try j.samples("cell_state"),
        context: try j.optSamples("context") ?? Array(repeating: 0, count: VadState.contextLength))
}

func vadStreamState(_ j: JSON) throws -> VadStreamState {
    _ = try j.only("model_state", "triggered", "temp_end_sample", "processed_samples")
    return VadStreamState(
        modelState: try j.optObject("model_state").map(vadState) ?? .initial(),
        triggered: try j.bool("triggered", false),
        tempEndSample: try j.optInt("temp_end_sample"),
        processedSamples: try j.int("processed_samples", 0))
}

func vadResult(_ j: JSON) throws -> VadResult {
    _ = try j.only("probability", "is_voice_active", "processing_time", "output_state")
    return VadResult(
        probability: try j.float("probability"), isVoiceActive: try j.bool("is_voice_active"),
        processingTime: try j.double("processing_time", 0), outputState: try vadState(try j.object("output_state")))
}

let vadBindings: [Binding] = [
    Binding(
        manager: "VadManager", repos: [.vad],
        functions: [
            "process", "make_stream_state", "process_streaming_chunk", "segment_speech",
            "segment_speech_from_vad_results", "segment_speech_audio",
        ],
        load: { _, config in
            let vad = try await VadManager(config: try vadConfig(config), progressHandler: progress)
            return [
                "process": { a in try await vad.process(try a.only("samples").samples("samples")) },
                "make_stream_state": { a in _ = try a.only(); return await vad.makeStreamState() },
                "process_streaming_chunk": { a in
                    _ = try a.only("audio_chunk", "state", "config", "return_seconds", "time_resolution")
                    return try await vad.processStreamingChunk(
                        try a.samples("audio_chunk"),
                        state: try a.optObject("state").map(vadStreamState) ?? .initial(),
                        config: try vadSegmentationConfig(try a.optObject("config")),
                        returnSeconds: try a.bool("return_seconds", false),
                        timeResolution: try a.int("time_resolution", 1))
                },
                "segment_speech": { a in
                    _ = try a.only("samples", "config")
                    return try await vad.segmentSpeech(
                        try a.samples("samples"), config: try vadSegmentationConfig(try a.optObject("config")))
                },
                "segment_speech_from_vad_results": { a in
                    _ = try a.only("vad_results", "total_samples", "config")
                    return await vad.segmentSpeech(
                        from: try a.objects("vad_results").map(vadResult), totalSamples: try a.int("total_samples"),
                        config: try vadSegmentationConfig(try a.optObject("config")))
                },
                "segment_speech_audio": { a in
                    _ = try a.only("samples", "config")
                    return try await vad.segmentSpeechAudio(
                        try a.samples("samples"), config: try vadSegmentationConfig(try a.optObject("config")))
                },
            ]
        }),
    Binding(
        manager: "FsmnVadManager", repos: [.fsmnVad], functions: ["detect"],
        load: { _, config in
            _ = try config.only()
            let vad = try await FsmnVadManager.load(progressHandler: progress)
            return ["detect": { a in try await vad.detect(audio: try a.only("audio").samples("audio")) }]
        }),
]
