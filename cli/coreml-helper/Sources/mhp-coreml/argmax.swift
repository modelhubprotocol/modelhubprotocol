// argmax-oss-swift: WhisperKit, SpeakerKit and TTSKit.
//
// The kits load models from any repository laid out as theirs, and download
// what a model needs themselves (WhisperKit its tokenizer from the Whisper
// repository its model's size names, TTSKit its tokenizer from Qwen's). The
// hub is that download's source: every request of the kits goes to the
// endpoint they are given, which during a check or a download is the hub's
// source (HF_ENDPOINT). The kits have no offline switch of their own: when
// serving (MHP_OFFLINE=1) the helper gives them an endpoint no request can
// reach, so a request fails in the process and nothing leaves the Mac.
//
//   mhp-coreml kits                                  every kit, with its functions
//   mhp-coreml kit-check <model> <revision> [<part>...]
//                                                    loads the model with each kit whose
//                                                    layout it has, downloading through
//                                                    the source; one line
//                                                    {"loaded": [...], "errors": {...}}
//   mhp-coreml kit-serve <model> <revision> <kit> <config> [<part>...]
//                                                    loads it offline and serves the line
//                                                    protocol
//
// <model> is the repository and the folder the URL names ("org/name" or
// "org/name/path"); each <part> is a folder of the same repository
// ("org/name/path") that sets a variant apart from the kit's default set.
//
// Not exposed, with the reason: the kits' downloads and model listings
// (network); loading and unloading (the hub's load and unload do it);
// functions that record from the microphone or play to the speakers
// (AudioStreamTranscriber, the AudioProcessor's recording, TTSKit's play: the app sends the model its data,
// and the hub never opens the microphone or speakers); TTSKit's
// save_prompt_cache and load_prompt_cache (they write and read files in the
// model's folder); the task factories (WhisperKit's setup_transcribe_task,
// TTSKit's create_task and setup_generate_task), whose objects are the steps
// transcribe and generate run and are not data.

import CoreML
import Foundation
import SpeakerKit
import TTSKit
import WhisperKit

/// The version of argmax-oss-swift this helper is built with: Package.swift's pin.
let argmaxVersion = "1.2.0"

/// The endpoint the kits download from.
let kitEndpoint: String = {
    if ProcessInfo.processInfo.environment["MHP_OFFLINE"] == "1" {
        // An address URLSession cannot fetch: every request fails at once.
        let none = "mhp-offline://no-network"
        setenv("HF_ENDPOINT", none, 1)
        return none
    }
    return ProcessInfo.processInfo.environment["HF_ENDPOINT"] ?? ""
}()

// ---- names ----

/// A model's name for the kits: its repository and the folder its URL names.
struct KitModel {
    let repo: String
    let path: String
    let revision: String
    /// The parts' folders, relative to the repository.
    let parts: [String]

    init(_ name: String, _ revision: String, _ parts: [String]) throws {
        let c = name.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        guard c.count >= 2, !c[0].isEmpty, !c[1].isEmpty else { throw HelperError("a model is org/name or org/name/path: \(name)") }
        repo = c[0] + "/" + c[1]
        path = c.dropFirst(2).joined(separator: "/")
        self.revision = revision
        var ps: [String] = []
        for p in parts {
            guard p.hasPrefix(repo + "/"), p.count > repo.count + 1 else {
                throw HelperError("the kits load a model's parts from its own repository, \(repo); \(p) is not in it")
            }
            ps.append(String(p.dropFirst(repo.count + 1)))
        }
        self.parts = ps
    }
}

/// The folder the kits keep a repository's files in, under the model's home.
func repoFolder(_ home: URL, _ repo: String) -> URL {
    HubApiWrapper(downloadBase: home).localRepoLocation(HubApiWrapper.Repo(id: repo))
}

func modelHome() throws -> URL {
    guard let h = ProcessInfo.processInfo.environment["CFFIXED_USER_HOME"] else {
        throw HelperError("CFFIXED_USER_HOME names the model's home")
    }
    return URL(fileURLWithPath: h, isDirectory: true)
}

// ---- shared arguments ----

let logLevels: [String: Logging.LogLevel] = ["debug": .debug, "info": .info, "error": .error, "none": .none]

/// The JSON keys of an object a call gives, with null kept: a field set to
/// null sets an optional to nil where the kit's default is a value.
extension Dictionary where Key == String, Value == Any {
    func nullable(_ k: String, _ d: Float?) throws -> Float? {
        guard let v = self[k] else { return d }
        if v is NSNull { return nil }
        return try float(k)
    }
    func nullableInt(_ k: String, _ d: Int?) throws -> Int? {
        guard let v = self[k] else { return d }
        if v is NSNull { return nil }
        return try int(k)
    }
    func optInts(_ k: String) throws -> [Int]? { has(k) ? try ints(k) : nil }
    func optFloats(_ k: String) throws -> [Float]? { has(k) ? try floats(k) : nil }
    /// Arrays of float samples: each base64 float32 little-endian.
    func sampleArrays(_ k: String) throws -> [[Float]] {
        guard let v = self[k] as? [String] else { throw HelperError("\(k) is an array of base64 float32 little-endian samples") }
        return try v.map { s in
            guard let d = Data(base64Encoded: s), d.count % 4 == 0 else {
                throw HelperError("\(k) is an array of base64 float32 little-endian samples")
            }
            return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
    }
}

/// The call being served: a stop line asks it to stop (main.swift). The
/// kits' callbacks answer false to stop, nil to carry on.
func keepGoing() -> Bool? { stopping.requested ? false : nil }

// ---- WhisperKit ----

let decodingTasks: [String: DecodingTask] = ["transcribe": .transcribe, "translate": .translate]
let chunkingStrategies = rawCases(ChunkingStrategy.self)

/// DecodingOptions, by its fields in snake case; a field left out keeps
/// WhisperKit's default.
func decodingOptions(_ j: JSON?) throws -> DecodingOptions? {
    guard let j else { return nil }
    _ = try j.only(
        "verbose", "task", "language", "temperature", "temperature_increment_on_fallback", "temperature_fallback_count",
        "sample_length", "top_k", "use_prefill_prompt", "detect_language", "skip_special_tokens", "without_timestamps",
        "word_timestamps", "max_initial_timestamp", "max_window_seek", "clip_timestamps", "window_clip_time",
        "prompt_tokens", "prefix_tokens", "suppress_blank", "suppress_tokens", "compression_ratio_threshold",
        "log_prob_threshold", "first_token_log_prob_threshold", "no_speech_threshold", "concurrent_worker_count",
        "chunking_strategy")
    let d = DecodingOptions()
    return DecodingOptions(
        verbose: try j.bool("verbose", d.verbose), task: try j.choice("task", decodingTasks, d.task),
        language: try j.optString("language"), temperature: try j.float("temperature", d.temperature),
        temperatureIncrementOnFallback: try j.float("temperature_increment_on_fallback", d.temperatureIncrementOnFallback),
        temperatureFallbackCount: try j.int("temperature_fallback_count", d.temperatureFallbackCount),
        sampleLength: try j.int("sample_length", d.sampleLength), topK: try j.int("top_k", d.topK),
        usePrefillPrompt: try j.bool("use_prefill_prompt", d.usePrefillPrompt),
        detectLanguage: try j.optBool("detect_language"),
        skipSpecialTokens: try j.bool("skip_special_tokens", d.skipSpecialTokens),
        withoutTimestamps: try j.bool("without_timestamps", d.withoutTimestamps),
        wordTimestamps: try j.bool("word_timestamps", d.wordTimestamps),
        maxInitialTimestamp: try j.nullable("max_initial_timestamp", d.maxInitialTimestamp),
        maxWindowSeek: try j.nullableInt("max_window_seek", d.maxWindowSeek),
        clipTimestamps: try j.optFloats("clip_timestamps") ?? d.clipTimestamps,
        windowClipTime: try j.float("window_clip_time", d.windowClipTime),
        promptTokens: try j.optInts("prompt_tokens"), prefixTokens: try j.optInts("prefix_tokens"),
        suppressBlank: try j.bool("suppress_blank", d.suppressBlank),
        suppressTokens: try j.optInts("suppress_tokens"),
        compressionRatioThreshold: try j.nullable("compression_ratio_threshold", d.compressionRatioThreshold),
        logProbThreshold: try j.nullable("log_prob_threshold", d.logProbThreshold),
        firstTokenLogProbThreshold: try j.nullable("first_token_log_prob_threshold", d.firstTokenLogProbThreshold),
        noSpeechThreshold: try j.nullable("no_speech_threshold", d.noSpeechThreshold),
        concurrentWorkerCount: try j.optInt("concurrent_worker_count"),
        chunkingStrategy: try j.optChoice("chunking_strategy", chunkingStrategies))
}

/// AudioInputOptions: channel_mode is "sum_channels", {"sum_channels": [channels]}
/// or {"specific_channel": n}; audio_loading_mode is "full_file", "incremental"
/// or {"incremental": {"chunk_duration_seconds": s, "max_buffered_chunks": n}}.
func audioInputOptions(_ j: JSON?) throws -> AudioInputOptions? {
    guard let j else { return nil }
    _ = try j.only("channel_mode", "audio_loading_mode")
    var o = AudioInputOptions()
    switch j["channel_mode"] {
    case nil, is NSNull: break
    case let s as String where s == "sum_channels": o.channelMode = .sumChannels(nil)
    case let c as JSON where c.count == 1 && c["sum_channels"] != nil:
        o.channelMode = .sumChannels(try c.optInts("sum_channels"))
    case let c as JSON where c.count == 1 && c["specific_channel"] != nil:
        o.channelMode = .specificChannel(try c.int("specific_channel"))
    default:
        throw HelperError("channel_mode is \"sum_channels\", {\"sum_channels\": [channels]} or {\"specific_channel\": n}")
    }
    switch j["audio_loading_mode"] {
    case nil, is NSNull: break
    case let s as String where s == "full_file": o.audioLoadingMode = .fullFile
    case let s as String where s == "incremental": o.audioLoadingMode = .incremental
    case let c as JSON where c.count == 1 && c["incremental"] is JSON:
        let i = try (c["incremental"] as! JSON).only("chunk_duration_seconds", "max_buffered_chunks")
        o.audioLoadingMode = .incremental(
            chunkDurationSeconds: try i.double("chunk_duration_seconds", AudioInputOptions.AudioLoadingMode.defaultChunkDurationSeconds),
            maxBufferedChunks: try i.int("max_buffered_chunks", AudioInputOptions.AudioLoadingMode.defaultMaxBufferedChunks))
    default:
        throw HelperError("audio_loading_mode is \"full_file\", \"incremental\" or {\"incremental\": {\"chunk_duration_seconds\": s, \"max_buffered_chunks\": n}}")
    }
    return o
}

/// A transcription result as the app gets it, and back: its public fields.
func transcriptionResultJSON(_ r: TranscriptionResult) -> Any {
    ["text": r.text, "segments": out(r.segments), "language": r.language, "timings": out(r.timings), "seek_time": out(r.seekTime as Any)]
}

let snakeDecoder: JSONDecoder = {
    let d = JSONDecoder()
    d.keyDecodingStrategy = .convertFromSnakeCase
    return d
}()

/// A transcription result the app sends back, as transcribe gave it.
func transcriptionResult(_ j: JSON) throws -> TranscriptionResult {
    _ = try j.only("text", "segments", "language", "timings", "seek_time")
    let segments = try snakeDecoder.decode(
        [TranscriptionSegment].self, from: JSONSerialization.data(withJSONObject: j["segments"] ?? []))
    let timings = j.has("timings")
        ? try snakeDecoder.decode(TranscriptionTimings.self, from: JSONSerialization.data(withJSONObject: try j.object("timings")))
        : TranscriptionTimings()
    return TranscriptionResult(
        text: try j.string("text", ""), segments: segments, language: try j.string("language", ""), timings: timings,
        seekTime: try j.optFloat("seek_time"))
}

func resultsJSON(_ rs: [Result<[TranscriptionResult], Error>]) -> [Any] {
    rs.map {
        switch $0 {
        case .success(let r): return ["result": r.map(transcriptionResultJSON)]
        case .failure(let e): return ["error": "\(explained(e))"]
        }
    }
}

let transcriptionCallback: TranscriptionCallback = { p in
    piece("progress", p)
    return keepGoing()
}
let segmentCallback: SegmentDiscoveryCallback = { s in piece("segments", s) }

func whisperConfig(_ config: JSON) throws -> (ModelComputeOptions?, AudioInputOptions?, VoiceActivityDetector?, Bool?, Bool, Logging.LogLevel) {
    _ = try config.only("compute_options", "audio_input_options", "voice_activity_detector", "prewarm", "verbose", "log_level")
    var compute: ModelComputeOptions?
    if let c = try config.optObject("compute_options") {
        _ = try c.only("mel_compute", "audio_encoder_compute", "text_decoder_compute")
        let d = ModelComputeOptions()
        compute = ModelComputeOptions(
            melCompute: try c.choice("mel_compute", computeUnitsCases, d.melCompute),
            audioEncoderCompute: try c.choice("audio_encoder_compute", computeUnitsCases, d.audioEncoderCompute),
            textDecoderCompute: try c.choice("text_decoder_compute", computeUnitsCases, d.textDecoderCompute))
    }
    var vad: VoiceActivityDetector?
    if let v = try config.optObject("voice_activity_detector") {
        guard v.count == 1, let e = v["energy_vad"] as? JSON else {
            throw HelperError("voice_activity_detector is {\"energy_vad\": {sample_rate, frame_length, frame_overlap, energy_threshold}}")
        }
        _ = try e.only("sample_rate", "frame_length", "frame_overlap", "energy_threshold")
        vad = EnergyVAD(
            sampleRate: try e.int("sample_rate", WhisperKit.sampleRate), frameLength: try e.float("frame_length", 0.1),
            frameOverlap: try e.float("frame_overlap", 0.0), energyThreshold: try e.float("energy_threshold", 0.02))
    }
    return (
        compute, try audioInputOptions(try config.optObject("audio_input_options")), vad, try config.optBool("prewarm"),
        try config.bool("verbose", false), try config.choice("log_level", logLevels, .info)
    )
}

/// The three models WhisperKit loads from a model's folder
/// (WhisperKit.loadModelComponents).
let whisperModels = ["MelSpectrogram", "AudioEncoder", "TextDecoder"]

func hasWhisperLayout(_ m: KitModel, _ files: [String]) -> Bool { whisperLayout(m.path, files) }

func whisperLayout(_ path: String, _ files: [String]) -> Bool {
    !path.isEmpty && whisperModels.allSatisfy { name in
        files.contains { $0.hasPrefix("\(path)/\(name).mlmodelc/") || $0.hasPrefix("\(path)/\(name).mlpackage/") }
    }
}

func loadWhisperKit(_ m: KitModel, _ config: JSON, serving: Bool) async throws -> [String: Fn] {
    guard m.parts.isEmpty else { throw HelperError("a WhisperKit model is one folder; it has no parts") }
    let home = try modelHome()
    let (compute, input, vad, prewarm, verbose, level) = try whisperConfig(config)
    let folder: URL
    if serving {
        folder = repoFolder(home, m.repo).appendingPathComponent(m.path, isDirectory: true)
    } else {
        // WhisperKit downloads its models at main (WhisperKit.download).
        guard m.revision == "main" else { throw HelperError("WhisperKit downloads its models at main, not \(m.revision)") }
        folder = try await WhisperKit.download(variant: m.path, downloadBase: home, from: m.repo, endpoint: kitEndpoint) { p in
            piece("progress", p.fractionCompleted)
        }
        guard folder.lastPathComponent == m.path else {
            throw HelperError("WhisperKit took the folder \(folder.lastPathComponent) for \(m.path)")
        }
    }
    let wk = try await WhisperKit(
        WhisperKitConfig(
            modelEndpoint: kitEndpoint, modelFolder: folder.path, tokenizerFolder: home, computeOptions: compute,
            audioInputConfig: input, voiceActivityDetector: vad, verbose: verbose, logLevel: level, prewarm: prewarm,
            load: true, download: false))
    wk.transcriptionStateCallback = { s in piece("transcription_state", s) }
    return whisperFunctions(wk).merging(whisperComponentFunctions(wk)) { a, _ in a }
}

func whisperFunctions(_ wk: WhisperKit) -> [String: Fn] {
    [
        "transcribe": { a in
            _ = try a.only("audio", "audio_array_offset", "decode_options")
            let r = try await wk.transcribe(
                audioArray: try a.samples("audio"), audioArrayOffset: try a.int("audio_array_offset", 0),
                decodeOptions: try decodingOptions(try a.optObject("decode_options")), callback: transcriptionCallback,
                segmentCallback: segmentCallback)
            return r.map(transcriptionResultJSON)
        },
        "transcribe_audio_arrays": { a in
            _ = try a.only("audio_arrays", "decode_options")
            let r = await wk.transcribe(
                audioArrays: try a.sampleArrays("audio_arrays"), decodeOptions: try decodingOptions(try a.optObject("decode_options")),
                callback: transcriptionCallback)
            return r.map { $0.map { $0.map(transcriptionResultJSON) } as Any }
        },
        "transcribe_with_results": { a in
            _ = try a.only("audio_arrays", "decode_options")
            return resultsJSON(
                await wk.transcribeWithResults(
                    audioArrays: try a.sampleArrays("audio_arrays"),
                    decodeOptions: try decodingOptions(try a.optObject("decode_options")), callback: transcriptionCallback))
        },
        "transcribe_with_options": { a in
            _ = try a.only("audio_arrays", "decode_options_array", "seek_offsets")
            let arrays = try a.sampleArrays("audio_arrays")
            let options: [DecodingOptions?] =
                a.has("decode_options_array")
                ? try (a["decode_options_array"] as? [Any] ?? { throw HelperError("decode_options_array is an array of decode options or null") }())
                    .map { $0 is NSNull ? nil : try decodingOptions($0 as? JSON ?? { throw HelperError("decode_options_array holds decode options or null") }()) }
                : [nil]
            return resultsJSON(
                await wk.transcribeWithOptions(
                    audioArrays: arrays, decodeOptionsArray: options, seekOffsets: try a.optInts("seek_offsets"),
                    callback: transcriptionCallback))
        },
        "transcribe_audio_file": { a in
            _ = try a.only("audio_file", "audio_input_options", "decode_options")
            let input = try audioInputOptions(try a.optObject("audio_input_options"))
            let options = try decodingOptions(try a.optObject("decode_options"))
            return try await withAudioFile(a, "audio_file") { url in
                try await wk.transcribe(
                    audioPath: url.path, audioInputOptions: input, decodeOptions: options, callback: transcriptionCallback)
            }.map(transcriptionResultJSON)
        },
        "transcribe_audio_files": { a in
            _ = try a.only("audio_files", "audio_input_options", "decode_options")
            let input = try audioInputOptions(try a.optObject("audio_input_options"))
            let options = try decodingOptions(try a.optObject("decode_options"))
            return try await withAudioFiles(a, "audio_files") { urls in
                await wk.transcribe(
                    audioPaths: urls.map(\.path), audioInputOptions: input, decodeOptions: options, callback: transcriptionCallback)
            }.map { $0.map { $0.map(transcriptionResultJSON) } as Any }
        },
        "transcribe_audio_files_with_results": { a in
            _ = try a.only("audio_files", "audio_input_options", "decode_options")
            let input = try audioInputOptions(try a.optObject("audio_input_options"))
            let options = try decodingOptions(try a.optObject("decode_options"))
            return resultsJSON(
                try await withAudioFiles(a, "audio_files") { urls in
                    await wk.transcribeWithResults(
                        audioPaths: urls.map(\.path), audioInputOptions: input, decodeOptions: options, callback: transcriptionCallback)
                })
        },
        "run_transcribe_task": { a in
            _ = try a.only("audio", "decode_options")
            return try await wk.runTranscribeTask(
                audioArray: try a.samples("audio"), decodeOptions: try decodingOptions(try a.optObject("decode_options")),
                callback: transcriptionCallback, segmentCallback: segmentCallback
            ).map(transcriptionResultJSON)
        },
        "detect_language": { a in
            let r = try await wk.detectLangauge(audioArray: try a.only("audio").samples("audio"))
            return ["language": r.language, "lang_probs": r.langProbs]
        },
        "detect_language_audio_file": { a in
            let r = try await withAudioFile(try a.only("audio_file"), "audio_file") { try await wk.detectLanguage(audioPath: $0.path) }
            return ["language": r.language, "lang_probs": r.langProbs]
        },
        "clear_state": noArgs {
            wk.clearState()
            return NSNull()
        },
        "device_name": noArgs { WhisperKit.deviceName() },
        "recommended_models": noArgs { WhisperKit.recommendedModels() },
    ]
}

/// Runs body with the bytes of each item of argument k (base64 audio files)
/// in files of the helper's own, as withAudioFile does for one.
func withAudioFiles<T>(_ a: JSON, _ k: String, _ body: ([URL]) async throws -> T) async throws -> T {
    guard let items = a[k] as? [String] else { throw HelperError("\(k) is an array of base64 audio files") }
    func nest(_ i: Int, _ urls: [URL]) async throws -> T {
        if i == items.count { return try await body(urls) }
        return try await withAudioFile(["f": items[i]], "f") { try await nest(i + 1, urls + [$0]) }
    }
    return try await nest(0, [])
}

// ---- SpeakerKit ----

/// The three models SpeakerKit's Pyannote pipeline loads, with its defaults
/// for this Mac (PyannoteConfig.swift).
func speakerModelInfos(_ m: KitModel, _ config: JSON) throws -> (ModelInfo, ModelInfo, ModelInfo) {
    let segUnits = try config.optChoice("segmenter_compute_units", computeUnitsCases)
    let embUnits = try config.optChoice("embedder_compute_units", computeUnitsCases)
    var seg = ModelInfo.segmenter(), emb = ModelInfo.embedder(), plda = ModelInfo.plda()
    var named = Set<String>()
    for p in m.parts {
        let c = p.split(separator: "/").map(String.init)
        guard c.count == 3 else {
            throw HelperError("a SpeakerKit part is a model's folder <name>/<version>/<variant>, such as \(seg.description): \(p)")
        }
        guard named.insert(c[0]).inserted else { throw HelperError("the parts name \(c[0]) twice") }
        switch c[0] {
        case seg.name: seg = ModelInfo(version: c[1], variant: c[2], name: c[0], computeUnits: seg.computeUnits)
        case emb.name: emb = ModelInfo(version: c[1], variant: c[2], name: c[0], computeUnits: emb.computeUnits)
        case plda.name: plda = ModelInfo(version: c[1], variant: c[2], name: c[0], computeUnits: plda.computeUnits)
        default: throw HelperError("SpeakerKit loads \(seg.name), \(emb.name) and \(plda.name); \(p) is none of them")
        }
    }
    if let u = segUnits { seg = ModelInfo(version: seg.version, variant: seg.variant, name: seg.name, computeUnits: u) }
    if let u = embUnits { emb = ModelInfo(version: emb.version, variant: emb.variant, name: emb.name, computeUnits: u) }
    return (seg, emb, plda)
}

func hasSpeakerLayout(_ m: KitModel, _ files: [String]) -> Bool {
    m.path.isEmpty && [ModelInfo.segmenter().name, ModelInfo.embedder().name, ModelInfo.plda().name].allSatisfy { n in
        files.contains { $0.hasPrefix(n + "/") }
    }
}

let speakerCentroidSources: [String: SpeakerCentroidSource] = ["final_assignment": .finalAssignment, "trainable_only": .trainableOnly]

func diarizationOptions(_ j: JSON?) throws -> PyannoteDiarizationOptions? {
    guard let j else { return nil }
    _ = try j.only(
        "number_of_speakers", "min_active_offset", "cluster_distance_threshold", "min_cluster_size",
        "use_exclusive_reconciliation", "centroid_source", "clip_timestamps")
    let d = PyannoteDiarizationOptions()
    return PyannoteDiarizationOptions(
        numberOfSpeakers: try j.optInt("number_of_speakers"), minActiveOffset: try j.optFloat("min_active_offset"),
        clusterDistanceThreshold: try j.optFloat("cluster_distance_threshold"), minClusterSize: try j.optInt("min_cluster_size"),
        useExclusiveReconciliation: try j.bool("use_exclusive_reconciliation", d.useExclusiveReconciliation),
        centroidSource: try j.choice("centroid_source", speakerCentroidSources, d.centroidSource),
        clipTimestamps: try j.optFloats("clip_timestamps") ?? d.clipTimestamps)
}

/// "segment", "subsegment", or {"subsegment": {"between_word_threshold": s}}.
func speakerInfoStrategy(_ v: Any?) throws -> SpeakerInfoStrategy {
    switch v {
    case nil, is NSNull: return .subsegment
    case let s as String where s == "segment": return .segment
    case let s as String where s == "subsegment": return .subsegment
    case let o as JSON where o.count == 1 && o["subsegment"] is JSON:
        let s = try (o["subsegment"] as! JSON).only("between_word_threshold")
        guard case .subsegment(let d) = SpeakerInfoStrategy.subsegment else { return .subsegment }
        return .subsegment(betweenWordThreshold: try s.float("between_word_threshold", d))
    default:
        throw HelperError("strategy is \"segment\", \"subsegment\" or {\"subsegment\": {\"between_word_threshold\": s}}")
    }
}

func transcription(_ a: JSON, _ k: String) throws -> [TranscriptionResult] {
    try a.objects(k).map(transcriptionResult)
}

func loadSpeakerKit(_ m: KitModel, _ config: JSON, serving: Bool) async throws -> [String: Fn] {
    _ = try config.only(
        "segmenter_compute_units", "embedder_compute_units", "full_redundancy", "concurrent_segmenter_workers",
        "concurrent_embedder_workers", "verbose", "log_level")
    let home = try modelHome()
    let (seg, emb, plda) = try speakerModelInfos(m, config)
    let d = PyannoteConfig()
    let pc = PyannoteConfig(
        downloadBase: serving ? nil : home.path, modelRepo: m.repo,
        modelFolder: serving ? repoFolder(home, m.repo).path : nil, download: !serving, modelEndpoint: kitEndpoint,
        downloadRevision: m.revision, load: true, verbose: try config.bool("verbose", false),
        logLevel: try config.choice("log_level", logLevels, .info),
        fullRedundancy: try config.bool("full_redundancy", d.fullRedundancy),
        concurrentSegmenterWorkers: try config.int("concurrent_segmenter_workers", d.concurrentSegmenterWorkers),
        concurrentEmbedderWorkers: try config.optInt("concurrent_embedder_workers"))
    pc.diarizer = SpeakerKitDiarizer.pyannote(config: pc, segmenterModelInfo: seg, embedderModelInfo: emb, pldaModelInfo: plda)
    let sk = try await SpeakerKit(pc)
    let progressPiece: @Sendable (Progress) -> Void = { p in piece("progress", p.fractionCompleted) }
    func kept(_ a: JSON) async throws -> DiarizationResult { try await handle(a, "diarization", as: DiarizationResult.self) }
    return [
        "diarize": { a in
            _ = try a.only("audio", "options")
            let r = try await sk.diarize(
                audioArray: try a.samples("audio"), options: try diarizationOptions(try a.optObject("options")),
                progressCallback: progressPiece)
            var o = out(r) as? JSON ?? [:]
            o["diarization"] = await handles.add(r)
            return o
        },
        "update_segments": { a in
            _ = try a.only("diarization", "min_active_offset")
            var r = try await kept(a)
            r.updateSegments(minActiveOffset: try a.float("min_active_offset"))
            await handles.set(try a.string("diarization"), r)
            return r.segments
        },
        "centroid_cosine_distance": { a in
            _ = try a.only("diarization", "a", "b")
            return try await kept(a).centroidCosineDistance(between: try a.int("a"), and: try a.int("b")) as Any
        },
        "nearest_speaker_centroid": { a in
            _ = try a.only("diarization", "embedding")
            return try await kept(a).nearestSpeakerCentroid(to: try a.samples("embedding")) as Any
        },
        "add_speaker_info": { a in
            _ = try a.only("diarization", "transcription", "strategy")
            return try await kept(a).addSpeakerInfo(to: try transcription(a, "transcription"), strategy: try speakerInfoStrategy(a["strategy"]))
        },
        "generate_rttm": { a in
            _ = try a.only("diarization", "strategy", "transcription", "file_name")
            return SpeakerKit.generateRTTM(
                from: try await kept(a), strategy: try speakerInfoStrategy(a["strategy"]),
                transcription: a.has("transcription") ? try transcription(a, "transcription") : nil,
                fileName: try a.string("file_name", "audio")
            ).map { ["line": $0.description, "fields": out($0)] }
        },
        "release": { a in
            await handles.remove(try a.only("diarization").string("diarization"))
            return NSNull()
        },
    ]
}

// ---- TTSKit ----

let speechDecoderModes: [String: Qwen3SpeechDecoderMode] = ["latency_optimized": .latencyOptimized, "throughput_optimized": .throughputOptimized]
let multiCodeDecoderModes: [String: Qwen3MultiCodeDecoderMode] = ["stepped": .stepped, "fused": .fused]

func hasTTSLayout(_ m: KitModel, _ files: [String]) -> Bool {
    m.path.isEmpty && files.contains { $0.hasPrefix(Qwen3TTSConstants.modelFamilyDir + "/") }
}

/// TTSKit's config for the model: its default set, with each part's
/// component at the part's version and variant. TTSKit loads one version
/// for every component.
func ttsConfig(_ m: KitModel, _ config: JSON, home: URL, serving: Bool) throws -> TTSKitConfig {
    _ = try config.only(
        "speech_decoder_mode", "multi_code_decoder_mode", "compute_options", "seed", "prewarm", "verbose", "log_level")
    var version: String?
    var variants: [String: String] = [:]
    for p in m.parts {
        let c = p.split(separator: "/").map(String.init)
        guard c.count == 4, c[0] == Qwen3TTSConstants.modelFamilyDir, TTSKitConfig.componentNames.contains(c[1]) else {
            throw HelperError(
                "a TTSKit part is a component's folder \(Qwen3TTSConstants.modelFamilyDir)/<component>/<version>/<variant>, the components being \(TTSKitConfig.componentNames.joined(separator: ", ")): \(p)")
        }
        guard variants[c[1]] == nil else { throw HelperError("the parts name \(c[1]) twice") }
        if let v = version, v != c[2] { throw HelperError("TTSKit loads one version for every component; the parts name \(v) and \(c[2])") }
        version = c[2]
        variants[c[1]] = c[3]
    }
    let model = version.flatMap { v in TTSModelVariant.allCases.first { $0.versionDir == v } } ?? .qwen3TTS_0_6b
    var compute = ComputeOptions()
    if let c = try config.optObject("compute_options") {
        _ = try c.only("embedder_compute_units", "code_decoder_compute_units", "multi_code_decoder_compute_units", "speech_decoder_compute_units")
        compute = ComputeOptions(
            embedderComputeUnits: try c.choice("embedder_compute_units", computeUnitsCases, compute.embedderComputeUnits),
            codeDecoderComputeUnits: try c.choice("code_decoder_compute_units", computeUnitsCases, compute.codeDecoderComputeUnits),
            multiCodeDecoderComputeUnits: try c.choice("multi_code_decoder_compute_units", computeUnitsCases, compute.multiCodeDecoderComputeUnits),
            speechDecoderComputeUnits: try c.choice("speech_decoder_compute_units", computeUnitsCases, compute.speechDecoderComputeUnits))
    }
    // TTSKit fetches its tokenizer with the Hub client's own defaults: into
    // Documents/huggingface of the model's home.
    let tokenizer = serving
        ? HubApiWrapper.shared.localRepoLocation(HubApiWrapper.Repo(id: model.tokenizerRepo)) : nil
    return TTSKitConfig(
        model: model, modelFolder: serving ? repoFolder(home, m.repo) : nil, downloadBase: serving ? nil : home,
        modelRepo: m.repo, tokenizerFolder: tokenizer, modelEndpoint: kitEndpoint, versionDir: version,
        codeDecoderVariant: variants["code_decoder"], multiCodeDecoderVariant: variants["multi_code_decoder"],
        codeEmbedderVariant: variants["code_embedder"], multiCodeEmbedderVariant: variants["multi_code_embedder"],
        textProjectorVariant: variants["text_projector"], speechDecoderVariant: variants["speech_decoder"],
        speechDecoderMode: try config.choice("speech_decoder_mode", speechDecoderModes, .latencyOptimized),
        multiCodeDecoderMode: try config.choice("multi_code_decoder_mode", multiCodeDecoderModes, .stepped),
        computeOptions: compute, verbose: try config.bool("verbose", false),
        logLevel: try config.choice("log_level", logLevels, .info), downloadRevision: m.revision, download: !serving,
        prewarm: try config.optBool("prewarm"), load: true, seed: try config.optUInt64("seed"))
}

let textChunkingStrategies = rawCases(TextChunkingStrategy.self)

/// GenerationOptions, by its fields in snake case.
func generationOptions(_ j: JSON?) throws -> GenerationOptions {
    let d = GenerationOptions()
    guard let j else { return d }
    _ = try j.only(
        "temperature", "top_k", "repetition_penalty", "max_new_tokens", "concurrent_worker_count", "chunking_strategy",
        "target_chunk_size", "min_chunk_size", "instruction", "force_legacy_embed_path")
    return GenerationOptions(
        temperature: try j.float("temperature", d.temperature), topK: try j.int("top_k", d.topK),
        repetitionPenalty: try j.float("repetition_penalty", d.repetitionPenalty),
        maxNewTokens: try j.int("max_new_tokens", d.maxNewTokens),
        concurrentWorkerCount: try j.int("concurrent_worker_count", d.concurrentWorkerCount),
        chunkingStrategy: try j.optChoice("chunking_strategy", textChunkingStrategies),
        targetChunkSize: try j.optInt("target_chunk_size"), minChunkSize: try j.optInt("min_chunk_size"),
        instruction: try j.optString("instruction"), forceLegacyEmbedPath: try j.bool("force_legacy_embed_path", d.forceLegacyEmbedPath))
}

let speechCallback: SpeechCallback = { p in
    piece("progress", p)
    return keepGoing()
}

/// A prompt cache as the app sees it: its public fields. TTSKit keeps the
/// cache itself and reuses it in generate for the same voice, language and
/// instruction.
func promptCacheJSON(_ c: TTSPromptCache) -> JSON {
    ["voice": c.voice, "language": c.language, "instruction": c.instruction as Any? ?? NSNull(), "prefix_length": c.prefixLength]
}

func loadTTSKit(_ m: KitModel, _ config: JSON, serving: Bool) async throws -> [String: Fn] {
    let tts = try await TTSKit(try ttsConfig(m, config, home: try modelHome(), serving: serving))
    let speakers = rawCases(Qwen3Speaker.self)
    let languages = rawCases(Qwen3Language.self)
    return [
        "generate": { a in
            _ = try a.only("text", "voice", "language", "options")
            return try await tts.generate(
                text: try a.string("text"), voice: try a.optString("voice"), language: try a.optString("language"),
                options: try generationOptions(try a.optObject("options")), callback: speechCallback)
        },
        "generate_with_speaker": { a in
            _ = try a.only("text", "speaker", "language", "options")
            return try await tts.generate(
                text: try a.string("text"), speaker: try a.choice("speaker", speakers),
                language: try a.choice("language", languages, .english), options: try generationOptions(try a.optObject("options")),
                callback: speechCallback)
        },
        "build_prompt_cache": { a in
            _ = try a.only("voice", "language", "instruction")
            return promptCacheJSON(
                try await tts.buildPromptCache(
                    voice: try a.optString("voice"), language: try a.optString("language"), instruction: try a.optString("instruction")))
        },
        "build_prompt_cache_with_speaker": { a in
            _ = try a.only("speaker", "language", "instruction")
            return promptCacheJSON(
                try await tts.buildPromptCache(
                    speaker: try a.choice("speaker", speakers), language: try a.choice("language", languages),
                    instruction: try a.optString("instruction")))
        },
        "clear_state": noArgs {
            tts.clearState()
            return NSNull()
        },
        "recommended_models": noArgs { TTSKit.recommendedModels() },
    ]
}

// ---- the kits ----

struct Kit {
    let name: String
    let functions: [String]
    /// The kit's functions that record from the microphone or play to the
    /// speakers, with the reason they are refused.
    let refused: [String: String]
    /// Whether a model's files are laid out as this kit loads them.
    let lays: (KitModel, [String]) -> Bool
    let load: (KitModel, JSON, Bool) async throws -> [String: Fn]
}

let kits: [Kit] = [
    Kit(
        name: "WhisperKit",
        functions: [
            "transcribe", "transcribe_audio_arrays", "transcribe_with_results", "transcribe_with_options",
            "transcribe_audio_file", "transcribe_audio_files", "transcribe_audio_files_with_results", "run_transcribe_task",
            "detect_language", "detect_language_audio_file", "clear_state", "device_name", "recommended_models",
        ] + whisperComponentNames,
        refused: whisperComponentRefused.merging([
            "start_stream_transcription": "AudioStreamTranscriber's start_stream_transcription records from the microphone"
        ]) { a, _ in a }.mapValues(noDevices),
        lays: hasWhisperLayout, load: loadWhisperKit),
    Kit(
        name: "SpeakerKit",
        functions: [
            "diarize", "update_segments", "centroid_cosine_distance", "nearest_speaker_centroid", "add_speaker_info",
            "generate_rttm", "release",
        ],
        refused: [:],
        lays: hasSpeakerLayout, load: loadSpeakerKit),
    Kit(
        name: "TTSKit",
        functions: [
            "generate", "generate_with_speaker", "build_prompt_cache", "build_prompt_cache_with_speaker", "clear_state",
            "recommended_models",
        ],
        refused: [
            "play": "TTSKit's play plays to the speakers",
            "play_with_speaker": "TTSKit's play plays to the speakers",
        ].mapValues(noDevices),
        lays: hasTTSLayout, load: loadTTSKit),
]

/// Why a function that opens the microphone or speakers is refused.
func noDevices(_ what: String) -> String {
    what + "; the hub never opens the microphone or speakers: the app sends the model its data and plays what it answers"
}

/// The files of the model's repository: its listing from the source during
/// a check before download or a download, the files stored in the model's
/// home offline.
func kitFiles(_ m: KitModel) async throws -> [String] {
    if ProcessInfo.processInfo.environment["MHP_OFFLINE"] == "1" { return storedFiles(repoFolder(try modelHome(), m.repo)) }
    return try await HubApiWrapper(endpoint: kitEndpoint).getFilenames(from: HubApiWrapper.Repo(id: m.repo), revision: m.revision)
}

/// The files stored under a repository's folder, by their path in it.
func storedFiles(_ folder: URL) -> [String] {
    let root = folder.resolvingSymlinksInPath()
    guard let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.isRegularFileKey]) else { return [] }
    var files: [String] = []
    for case let u as URL in e where (try? u.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true {
        let rel = String(u.resolvingSymlinksInPath().path.dropFirst(root.path.count + 1))
        if !rel.hasPrefix(".cache/") { files.append(rel) }
    }
    return files
}

/// The folders of a repository that WhisperKit loads as a model.
func whisperFolders(_ files: [String]) -> [String] {
    let folders = Set(files.compactMap { f -> String? in
        let c = f.split(separator: "/")
        return c.count > 2 ? String(c[0]) : nil
    })
    return folders.filter { whisperLayout($0, files) }.sorted()
}

/// kit-check: loads the model with every kit whose layout it has: through
/// the source before download and during it, offline from the model's home
/// for a recheck (MHP_OFFLINE=1).
func kitCheck(_ args: [String]) async -> JSON {
    do {
        let m = try KitModel(args[2], args[3], Array(args[4...]))
        FileManager.default.changeCurrentDirectoryPath(try modelHome().path)
        let files = try await kitFiles(m)
        let laid = kits.filter { $0.lays(m, files) }
        if laid.isEmpty {
            let folders = whisperFolders(files)
            if m.path.isEmpty, !folders.isEmpty {
                return [
                    "loaded": [], "folder_required": true,
                    "errors": ["*": "\(m.repo) holds WhisperKit models side by side; name one by its folder's URL: \(folders.joined(separator: ", "))"],
                ]
            }
            return ["loaded": [], "errors": ["*": "no kit of argmax-oss-swift \(argmaxVersion) loads \(args[2]): its files are laid out as none of WhisperKit, SpeakerKit and TTSKit load them"], "unsupported": true]
        }
        let offline = ProcessInfo.processInfo.environment["MHP_OFFLINE"] == "1"
        var loaded: [String] = []
        var errors: [String: String] = [:]
        for k in laid {
            do {
                _ = try await k.load(m, [:], offline)
                loaded.append(k.name)
            } catch {
                errors[k.name] = "\(explained(error))"
            }
        }
        return ["loaded": loaded, "errors": errors]
    } catch {
        return ["loaded": [], "errors": ["*": "\(explained(error))"]]
    }
}

/// kit-serve: loads the model with one kit, offline.
func kitServe(_ args: [String]) async throws -> [String: Fn] {
    let m = try KitModel(args[2], args[3], Array(args[6...]))
    guard let k = kits.first(where: { $0.name == args[4] }) else {
        throw HelperError("no kit \(args[4]); the kits are \(kits.map(\.name).joined(separator: ", "))")
    }
    guard let config = try JSONSerialization.jsonObject(with: Data(args[5].utf8)) as? JSON else {
        throw HelperError("the config is a JSON object")
    }
    return try await k.load(m, config, true)
}
