// Streaming Parakeet and Nemotron transcription: SlidingWindowAsrManager,
// StreamingEouAsrManager, StreamingNemotronAsrManager,
// StreamingNemotronMultilingualAsrManager, UnifiedAsrManager and
// StreamingUnifiedAsrManager. Their callbacks (partial transcripts, end of
// utterance, encoder outputs, transcription updates), when the load config
// asks for them, come back as pieces of the call that set them off.

import AVFoundation
import CoreML
import FluidAudio
import Foundation

/// An audio buffer from samples: {"samples": base64 float32, "sample_rate": 16000}.
func pcmBuffer(_ a: JSON, _ k: String = "samples") throws -> AVAudioPCMBuffer {
    let samples = try a.samples(k)
    let rate = try a.double("sample_rate", 16000)
    guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false),
        let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(max(samples.count, 1)))
    else { throw HelperError("could not make an audio buffer") }
    buf.frameLength = AVAudioFrameCount(samples.count)
    samples.withUnsafeBufferPointer { src in
        buf.floatChannelData![0].update(from: src.baseAddress!, count: samples.count)
    }
    return buf
}

func noArgs(_ body: @escaping () async throws -> Any) -> Fn {
    { a in
        _ = try a.only()
        return try await body()
    }
}

let encoderOutputCallback: StreamingEncoderOutputCallback = { outputs, frames, origin in
    piece("encoder_output", ["outputs": outputs, "local_frames": ["lower": frames.lowerBound, "upper": frames.upperBound], "global_origin": origin])
}

func slidingWindowConfig(_ j: JSON?) throws -> SlidingWindowAsrConfig {
    guard let j else { return .default }
    _ = try j.only(
        "chunk_seconds", "hypothesis_chunk_seconds", "left_context_seconds", "right_context_seconds",
        "min_context_for_confirmation", "confirmation_threshold", "tdt_config", "language")
    let d = SlidingWindowAsrConfig.default
    return SlidingWindowAsrConfig(
        chunkSeconds: try j.double("chunk_seconds", d.chunkSeconds),
        hypothesisChunkSeconds: try j.double("hypothesis_chunk_seconds", d.hypothesisChunkSeconds),
        leftContextSeconds: try j.double("left_context_seconds", d.leftContextSeconds),
        rightContextSeconds: try j.double("right_context_seconds", d.rightContextSeconds),
        minContextForConfirmation: try j.double("min_context_for_confirmation", d.minContextForConfirmation),
        confirmationThreshold: try j.double("confirmation_threshold", d.confirmationThreshold),
        tdtConfig: j.has("tdt_config") ? try tdtConfig(try j.object("tdt_config")) : nil,
        language: try j.optChoice("language", tokenLanguages))
}

/// Vocabulary boosting, which these managers configure on themselves.
func configureBoostingFn(_ ctc: CtcModels, _ configure: @escaping (CustomVocabularyContext, CtcModels, VocabularyRescorer.Config?, VocabularyBoostingSession.Thresholds) async throws -> Void) -> Fn {
    { a in
        _ = try a.only("vocabulary", "config", "thresholds")
        try await configure(
            try vocabulary(try a.object("vocabulary")), ctc, try rescorerConfig(try a.optObject("config")),
            try boostingThresholds(try a.optObject("thresholds")))
        return NSNull()
    }
}

let slidingWindowAsrManagerBinding = Binding(
    manager: "SlidingWindowAsrManager", repos: Array(asrVersions.keys).sorted { $0.rawValue < $1.rawValue },
    functions: [
        "configure_vocabulary_boosting", "start_streaming", "stream_audio", "transcription_updates", "finish", "reset",
        "cancel",
    ],
    load: loadSlidingWindow)

/// Its transcription updates come as an async sequence: the helper collects
/// them, and transcription_updates returns those since the last call.
actor UpdateBuffer {
    var items: [SlidingWindowTranscriptionUpdate] = []
    func add(_ u: SlidingWindowTranscriptionUpdate) { items.append(u) }
    func drain() -> [SlidingWindowTranscriptionUpdate] {
        defer { items = [] }
        return items
    }
}

func loadSlidingWindow(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("config", "configuration", "encoder_precision", "encoder_compute_units", "ctc_variant")
    let models = try await AsrModels.downloadAndLoad(
        configuration: try modelConfiguration(try config.optObject("configuration")), version: asrVersions[repo]!,
        encoderPrecision: try config.choice("encoder_precision", rawCases(ParakeetEncoderPrecision.self), .int8),
        encoderComputeUnits: try config.optChoice("encoder_compute_units", computeUnitsCases),
        progressHandler: progress)
    let m = SlidingWindowAsrManager(config: try slidingWindowConfig(try config.optObject("config")))
    try await m.loadModels(models)
    let ctc = try await loadCtcModels(config)
    let updates = UpdateBuffer()
    Task {
        for await u in await m.transcriptionUpdates { await updates.add(u) }
    }
    var f: [String: Fn] = [:]
    if let ctc {
        f["configure_vocabulary_boosting"] = configureBoostingFn(ctc) { v, c, r, t in
            try await m.configureVocabularyBoosting(vocabulary: v, ctcModels: c, config: r, thresholds: t)
        }
    }
    // The source is a label FluidAudio keeps; the audio is what the app sends.
    f["start_streaming"] = { a in
        _ = try a.only("source")
        try await m.startStreaming(source: try a.choice("source", ["microphone": AudioSource.microphone, "system": .system], .microphone))
        return NSNull()
    }
    f["stream_audio"] = { a in
        _ = try a.only("samples", "sample_rate")
        await m.streamAudio(try pcmBuffer(a))
        return NSNull()
    }
    f["transcription_updates"] = noArgs { await updates.drain() }
    f["finish"] = noArgs { try await m.finish() }
    f["reset"] = noArgs {
        try await m.reset()
        return NSNull()
    }
    f["cancel"] = noArgs {
        await m.cancel()
        return NSNull()
    }
    return f
}

let eouRepos: [Repo: StreamingChunkSize] = [.parakeetEou160: .ms160, .parakeetEou320: .ms320, .parakeetEou1280: .ms1280]

let streamingEouAsrManagerBinding = Binding(
    manager: "StreamingEouAsrManager", repos: [.parakeetEou1280, .parakeetEou160, .parakeetEou320],
    functions: [
        "get_token_timestamps_ms", "get_raw_token_strings", "get_eou_timestamps_ms", "append_audio", "process_audio_buffer",
        "process_buffered_audio", "finish", "reset", "rearm", "inject_silence", "get_partial_transcript",
    ],
    load: loadStreamingEou)

func loadStreamingEou(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("configuration", "eou_debounce_ms", "eou", "partial", "partial_transcript")
    let m = StreamingEouAsrManager(
        configuration: try modelConfiguration(try config.optObject("configuration")) ?? MLModelConfiguration(),
        chunkSize: eouRepos[repo]!, eouDebounceMs: try config.int("eou_debounce_ms", 1280))
    try await m.loadModels(progressHandler: progress)
    if try config.bool("eou", false) { await m.setEouCallback { piece("eou", $0) } }
    if try config.bool("partial", false) { await m.setPartialCallback { piece("partial", $0) } }
    if try config.bool("partial_transcript", false) { await m.setPartialTranscriptCallback { piece("partial_transcript", $0) } }
    var f: [String: Fn] = [:]
    f["get_token_timestamps_ms"] = noArgs { await m.getTokenTimestampsMs() }
    f["get_raw_token_strings"] = noArgs { await m.getRawTokenStrings() }
    f["get_eou_timestamps_ms"] = noArgs { await m.getEouTimestampsMs() }
    f["append_audio"] = { a in
        _ = try a.only("samples", "sample_rate")
        try await m.appendAudio(try pcmBuffer(a))
        return NSNull()
    }
    f["process_audio_buffer"] = { a in
        _ = try a.only("samples", "sample_rate")
        return try await m.process(audioBuffer: try pcmBuffer(a))
    }
    f["process_buffered_audio"] = noArgs {
        try await m.processBufferedAudio()
        return NSNull()
    }
    f["finish"] = noArgs { try await m.finish() }
    f["reset"] = noArgs {
        await m.reset()
        return NSNull()
    }
    f["rearm"] = { a in
        _ = try a.only("keep_transcript")
        try await m.rearm(keepTranscript: try a.bool("keep_transcript", true))
        return NSNull()
    }
    f["inject_silence"] = { a in
        await m.injectSilence(try a.only("seconds").double("seconds"))
        return NSNull()
    }
    f["get_partial_transcript"] = noArgs { await m.getPartialTranscript() }
    return f
}

let nemotronRepos: [Repo: NemotronChunkSize] = [
    .nemotronStreaming560: .ms560, .nemotronStreaming1120: .ms1120, .nemotronStreaming2240: .ms2240,
]

let streamingNemotronAsrManagerBinding = Binding(
    manager: "StreamingNemotronAsrManager", repos: [.nemotronStreaming1120, .nemotronStreaming2240, .nemotronStreaming560],
    functions: [
        "reset", "append_audio", "process_audio_buffer", "process_buffered_audio", "finish", "finish_with_token_timings",
        "get_partial_transcript", "get_token_timings",
    ],
    load: loadStreamingNemotron)

func loadStreamingNemotron(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("configuration", "partial", "partial_transcript", "encoder_output")
    let m = StreamingNemotronAsrManager(
        configuration: try modelConfiguration(try config.optObject("configuration")), requestedChunkSize: nemotronRepos[repo]!)
    try await m.loadModels(progressHandler: progress)
    if try config.bool("partial", false) { await m.setPartialCallback { piece("partial", $0) } }
    if try config.bool("partial_transcript", false) { await m.setPartialTranscriptCallback { piece("partial_transcript", $0) } }
    if try config.bool("encoder_output", false) { await m.setEncoderOutputCallback(encoderOutputCallback) }
    var f: [String: Fn] = [:]
    f["reset"] = noArgs {
        await m.reset()
        return NSNull()
    }
    f["append_audio"] = { a in
        _ = try a.only("samples", "sample_rate")
        try await m.appendAudio(try pcmBuffer(a))
        return NSNull()
    }
    f["process_audio_buffer"] = { a in
        _ = try a.only("samples", "sample_rate")
        return try await m.process(audioBuffer: try pcmBuffer(a))
    }
    f["process_buffered_audio"] = noArgs {
        try await m.processBufferedAudio()
        return NSNull()
    }
    f["finish"] = noArgs { try await m.finish() }
    f["finish_with_token_timings"] = noArgs { try await m.finishWithTokenTimings() }
    f["get_partial_transcript"] = noArgs { await m.getPartialTranscript() }
    f["get_token_timings"] = noArgs { await m.getTokenTimings() }
    return f
}

let streamingNemotronMultilingualAsrManagerBinding = Binding(
    manager: "StreamingNemotronMultilingualAsrManager", repos: [.nemotronMultilingual],
    functions: [
        "set_language", "set_forced_prefix", "forced_prefix_enabled", "set_prompt_id", "prompt_id", "detected_language",
        "reset", "append_audio", "process_audio_buffer", "process_samples", "finish", "last_decode_stats",
        "get_partial_transcript", "finish_with_token_timings",
    ],
    load: loadStreamingNemotronMultilingual)

/// FluidAudio downloads one language and chunk size of this repository at a
/// time, with downloadVariant, and loads it from there.
func loadStreamingNemotronMultilingual(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("configuration", "language_code", "chunk_ms", "split_encoder", "partial")
    let split = try config.bool("split_encoder", false)
    let dir = try await StreamingNemotronMultilingualAsrManager.downloadVariant(
        languageCode: try config.string("language_code", "auto"), chunkMs: try config.int("chunk_ms", 2240),
        includeEncoder: !split, progressHandler: progress)
    let splitDir: URL? = split ? try await StreamingNemotronMultilingualAsrManager.downloadSplitEncoder(progressHandler: progress) : nil
    let m = StreamingNemotronMultilingualAsrManager(configuration: try modelConfiguration(try config.optObject("configuration")))
    try await m.loadModels(from: dir, splitEncoderDirectory: splitDir)
    if try config.bool("partial", false) { await m.setPartialCallback { piece("partial", $0) } }
    var f: [String: Fn] = [:]
    f["set_language"] = { a in
        _ = try a.only("language")
        await m.setLanguage(try a.optString("language"))
        return NSNull()
    }
    f["set_forced_prefix"] = { a in
        await m.setForcedPrefix(try a.only("enabled").bool("enabled"))
        return NSNull()
    }
    f["forced_prefix_enabled"] = noArgs { await m.forcedPrefixEnabled() }
    f["set_prompt_id"] = { a in
        await m.setPromptId(try a.only("prompt_id").int("prompt_id"))
        return NSNull()
    }
    f["prompt_id"] = noArgs { await m.promptId() }
    f["detected_language"] = noArgs { await m.detectedLanguage() as Any }
    f["reset"] = noArgs {
        await m.reset()
        return NSNull()
    }
    f["append_audio"] = { a in
        _ = try a.only("samples", "sample_rate")
        try await m.appendAudio(try pcmBuffer(a))
        return NSNull()
    }
    f["process_audio_buffer"] = { a in
        _ = try a.only("samples", "sample_rate")
        return try await m.process(audioBuffer: try pcmBuffer(a))
    }
    f["process_samples"] = { a in try await m.process(samples: try a.only("samples").samples("samples")) }
    f["finish"] = noArgs { try await m.finish() }
    f["last_decode_stats"] = noArgs { await m.lastDecodeStats() }
    f["get_partial_transcript"] = noArgs { await m.getPartialTranscript() }
    f["finish_with_token_timings"] = noArgs { try await m.finishWithTokenTimings() }
    return f
}

func unifiedConfig(_ repo: Repo, _ j: JSON?) throws -> UnifiedConfig {
    let j = j ?? [:]
    _ = try j.only(
        "left_frames", "chunk_frames", "right_frames", "sample_rate", "frame_samples", "mel_features", "decoder_layers",
        "decoder_hidden", "blank_idx", "max_symbols_per_frame", "seam_timing_realignment", "language")
    let family: UnifiedModelFamily =
        repo == .nemotronUnified
        ? .nemotronMultilingual(try j.choice("language", rawCases(NemotronUnifiedLanguage.self), .auto)) : .parakeetEnglish
    if repo != .nemotronUnified && j.has("language") { throw HelperError("language is for the Nemotron unified model") }
    let d = UnifiedConfig(family: family)
    return UnifiedConfig(
        leftFrames: try j.int("left_frames", d.leftFrames), chunkFrames: try j.int("chunk_frames", d.chunkFrames),
        rightFrames: try j.int("right_frames", d.rightFrames), sampleRate: try j.int("sample_rate", d.sampleRate),
        frameSamples: try j.int("frame_samples", d.frameSamples), melFeatures: try j.int("mel_features", d.melFeatures),
        decoderLayers: try j.int("decoder_layers", d.decoderLayers), decoderHidden: try j.int("decoder_hidden", d.decoderHidden),
        blankIdx: try j.optInt("blank_idx"), maxSymbolsPerFrame: try j.int("max_symbols_per_frame", d.maxSymbolsPerFrame),
        seamTimingRealignment: try j.bool("seam_timing_realignment", d.seamTimingRealignment), family: family)
}

let unifiedAsrManagerBinding = Binding(
    manager: "UnifiedAsrManager", repos: [.nemotronUnified, .parakeetUnified],
    functions: [
        "configure_vocabulary_boosting", "transcribe", "transcribe_detailed", "transcribe_with_timings",
        "transcribe_buffer", "reset", "append_audio", "process_buffered_audio", "finish", "get_partial_transcript",
    ],
    load: loadUnified)

func loadUnified(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("configuration", "config", "encoder_precision", "partial_transcript", "ctc_variant")
    let m = UnifiedAsrManager(
        configuration: try modelConfiguration(try config.optObject("configuration")),
        config: try unifiedConfig(repo, try config.optObject("config")),
        encoderPrecision: try config.choice("encoder_precision", rawCases(UnifiedEncoderPrecision.self), .int8))
    try await m.loadModels(progressHandler: progress)
    let ctc = try await loadCtcModels(config)
    if try config.bool("partial_transcript", false) { await m.setPartialTranscriptCallback { piece("partial_transcript", $0) } }
    var f: [String: Fn] = [:]
    if let ctc {
        f["configure_vocabulary_boosting"] = configureBoostingFn(ctc) { v, c, r, t in
            try await m.configureVocabularyBoosting(vocabulary: v, ctcModels: c, config: r, thresholds: t)
        }
    }
    f["transcribe"] = { a in try await m.transcribe(try a.only("samples").samples("samples")) }
    f["transcribe_detailed"] = { a in try await m.transcribeDetailed(try a.only("samples").samples("samples")) }
    f["transcribe_with_timings"] = { a in try await m.transcribeWithTimings(try a.only("samples").samples("samples")) }
    f["transcribe_buffer"] = { a in
        _ = try a.only("samples", "sample_rate")
        return try await m.transcribe(try pcmBuffer(a))
    }
    f["reset"] = noArgs {
        try await m.reset()
        return NSNull()
    }
    f["append_audio"] = { a in
        _ = try a.only("samples", "sample_rate")
        try await m.appendAudio(try pcmBuffer(a))
        return NSNull()
    }
    f["process_buffered_audio"] = noArgs {
        try await m.processBufferedAudio()
        return NSNull()
    }
    f["finish"] = noArgs { try await m.finish() }
    f["get_partial_transcript"] = noArgs { await m.getPartialTranscript() }
    return f
}

let streamingUnifiedAsrManagerBinding = Binding(
    manager: "StreamingUnifiedAsrManager", repos: [.nemotronUnified, .parakeetUnified],
    functions: [
        "configure_vocabulary_boosting", "append_audio", "process_buffered_audio", "finish", "get_partial_transcript",
        "consume_token_timings", "consume_word_timings", "consume_vocabulary_replacements", "reset",
    ],
    load: loadStreamingUnified)

func loadStreamingUnified(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only(
        "configuration", "config", "encoder_precision", "decoding", "partial_transcript", "encoder_output", "ctc_variant")
    let m = StreamingUnifiedAsrManager(
        configuration: try modelConfiguration(try config.optObject("configuration")),
        config: try unifiedConfig(repo, try config.optObject("config")),
        encoderPrecision: try config.choice("encoder_precision", rawCases(UnifiedEncoderPrecision.self), .int8),
        decoding: try config.choice("decoding", ["greedy": UnifiedStreamingDecoding.greedy, "beam_search": .beamSearch], .greedy))
    try await m.loadModels(progressHandler: progress)
    let ctc = try await loadCtcModels(config)
    if try config.bool("partial_transcript", false) { await m.setPartialTranscriptCallback { piece("partial_transcript", $0) } }
    if try config.bool("encoder_output", false) { await m.setEncoderOutputCallback(encoderOutputCallback) }
    var f: [String: Fn] = [:]
    if let ctc {
        f["configure_vocabulary_boosting"] = configureBoostingFn(ctc) { v, c, r, t in
            try await m.configureVocabularyBoosting(vocabulary: v, ctcModels: c, config: r, thresholds: t)
        }
    }
    f["append_audio"] = { a in
        _ = try a.only("samples", "sample_rate")
        try await m.appendAudio(try pcmBuffer(a))
        return NSNull()
    }
    f["process_buffered_audio"] = noArgs {
        try await m.processBufferedAudio()
        return NSNull()
    }
    f["finish"] = noArgs { try await m.finish() }
    f["get_partial_transcript"] = noArgs { await m.getPartialTranscript() }
    f["consume_token_timings"] = noArgs { await m.consumeTokenTimings() }
    f["consume_word_timings"] = noArgs { await m.consumeWordTimings() }
    f["consume_vocabulary_replacements"] = noArgs { await m.consumeVocabularyReplacements() }
    f["reset"] = noArgs {
        try await m.reset()
        return NSNull()
    }
    return f
}

let parakeetBindings: [Binding] = [
    asrManagerBinding, ctcKeywordSpotterBinding, slidingWindowAsrManagerBinding, streamingEouAsrManagerBinding,
    streamingNemotronAsrManagerBinding, streamingNemotronMultilingualAsrManagerBinding, unifiedAsrManagerBinding,
    streamingUnifiedAsrManagerBinding,
]
