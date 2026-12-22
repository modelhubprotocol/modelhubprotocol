// Speaker diarization: DiarizerManager, OfflineDiarizerManager,
// SortformerDiarizer, OfflineSortformerDiarizer, LSEENDDiarizer and
// Nemotron3Diarizer; speaker embeddings: CampPlusEmbedder.

import CoreML
import FluidAudio
import Foundation

func diarizerConfig(_ j: JSON) throws -> DiarizerConfig {
    _ = try j.only(
        "clustering_threshold", "min_speech_duration", "min_embedding_update_duration", "min_silence_gap", "num_clusters",
        "min_active_frames_count", "debug_mode", "chunk_duration", "chunk_overlap", "expose_chunk_embeddings")
    var c = DiarizerConfig.default
    try set(j, "clustering_threshold", &c.clusteringThreshold)
    try set(j, "min_speech_duration", &c.minSpeechDuration)
    try set(j, "min_embedding_update_duration", &c.minEmbeddingUpdateDuration)
    try set(j, "min_silence_gap", &c.minSilenceGap)
    try set(j, "num_clusters", &c.numClusters)
    try set(j, "min_active_frames_count", &c.minActiveFramesCount)
    try set(j, "debug_mode", &c.debugMode)
    try set(j, "chunk_duration", &c.chunkDuration)
    try set(j, "chunk_overlap", &c.chunkOverlap)
    try set(j, "expose_chunk_embeddings", &c.exposeChunkEmbeddings)
    return c
}

/// The offline diarizer's config, by its sections. Its export section, which
/// writes embeddings to a file, is not one an app may set.
func offlineDiarizerConfig(_ j: JSON) throws -> OfflineDiarizerConfig {
    _ = try j.only("segmentation", "embedding", "clustering", "vbx", "post_processing", "zero_vote_reembed", "expose_chunk_embeddings")
    var c = OfflineDiarizerConfig.default
    if let s = try j.optObject("segmentation") {
        _ = try s.only(
            "window_duration_seconds", "sample_rate", "min_duration_on", "min_duration_off", "step_ratio",
            "speech_onset_threshold", "speech_offset_threshold", "batch_size")
        try set(s, "window_duration_seconds", &c.segmentation.windowDurationSeconds)
        try set(s, "sample_rate", &c.segmentation.sampleRate)
        try set(s, "min_duration_on", &c.segmentation.minDurationOn)
        try set(s, "min_duration_off", &c.segmentation.minDurationOff)
        try set(s, "step_ratio", &c.segmentation.stepRatio)
        try set(s, "speech_onset_threshold", &c.segmentation.speechOnsetThreshold)
        try set(s, "speech_offset_threshold", &c.segmentation.speechOffsetThreshold)
        try set(s, "batch_size", &c.segmentation.batchSize)
    }
    if let e = try j.optObject("embedding") {
        _ = try e.only("batch_size", "exclude_overlap", "min_segment_duration_seconds", "skip_strategy", "min_active_ratio")
        try set(e, "batch_size", &c.embedding.batchSize)
        try set(e, "exclude_overlap", &c.embedding.excludeOverlap)
        try set(e, "min_segment_duration_seconds", &c.embedding.minSegmentDurationSeconds)
        try set(e, "min_active_ratio", &c.embedding.minActiveRatio)
        switch e["skip_strategy"] {
        case nil: break
        case let s as String where s == "none": c.embedding.skipStrategy = .none
        case let o as JSON where o["mask_similarity"] is JSON:
            let m = o["mask_similarity"] as! JSON
            c.embedding.skipStrategy = .maskSimilarity(threshold: try m.only("threshold").float("threshold"))
        default: throw HelperError("embedding.skip_strategy is none or {mask_similarity: {threshold}}")
        }
    }
    if let k = try j.optObject("clustering") {
        _ = try k.only(
            "threshold", "warm_start_fa", "warm_start_fb", "min_speakers", "max_speakers", "num_speakers",
            "constrained_assignment")
        try set(k, "threshold", &c.clustering.threshold)
        try set(k, "warm_start_fa", &c.clustering.warmStartFa)
        try set(k, "warm_start_fb", &c.clustering.warmStartFb)
        try set(k, "min_speakers", &c.clustering.minSpeakers)
        try set(k, "max_speakers", &c.clustering.maxSpeakers)
        try set(k, "num_speakers", &c.clustering.numSpeakers)
        try set(k, "constrained_assignment", &c.clustering.constrainedAssignment)
    }
    if let v = try j.optObject("vbx") {
        _ = try v.only("max_iterations", "convergence_tolerance")
        try set(v, "max_iterations", &c.vbx.maxIterations)
        try set(v, "convergence_tolerance", &c.vbx.convergenceTolerance)
    }
    if let p = try j.optObject("post_processing") {
        _ = try p.only("min_gap_duration_seconds", "exclusive_segments")
        try set(p, "min_gap_duration_seconds", &c.postProcessing.minGapDurationSeconds)
        try set(p, "exclusive_segments", &c.postProcessing.exclusiveSegments)
    }
    if let z = try j.optObject("zero_vote_reembed") {
        _ = try z.only("enabled", "min_duration_seconds")
        try set(z, "enabled", &c.zeroVoteReembed.enabled)
        try set(z, "min_duration_seconds", &c.zeroVoteReembed.minDurationSeconds)
    }
    try set(j, "expose_chunk_embeddings", &c.exposeChunkEmbeddings)
    try c.validate()
    return c
}

func timelineConfig(_ j: JSON?, _ d: DiarizerTimelineConfig) throws -> DiarizerTimelineConfig {
    guard let j else { return d }
    _ = try j.only(
        "num_speakers", "frame_duration_seconds", "onset_threshold", "offset_threshold", "onset_pad_frames",
        "offset_pad_frames", "min_frames_on", "min_frames_off", "max_stored_frames", "activity_type", "store_segments",
        "onset_pad_seconds", "offset_pad_seconds", "min_duration_on", "min_duration_off")
    var c = d
    try set(j, "num_speakers", &c.numSpeakers)
    try set(j, "frame_duration_seconds", &c.frameDurationSeconds)
    try set(j, "onset_threshold", &c.onsetThreshold)
    try set(j, "offset_threshold", &c.offsetThreshold)
    try set(j, "onset_pad_frames", &c.onsetPadFrames)
    try set(j, "offset_pad_frames", &c.offsetPadFrames)
    try set(j, "min_frames_on", &c.minFramesOn)
    try set(j, "min_frames_off", &c.minFramesOff)
    try set(j, "max_stored_frames", &c.maxStoredFrames)
    if j.has("activity_type") {
        c.activityType = try j.choice("activity_type", ["sigmoids": DiarizerActivityType.sigmoids, "logits": .logits])
    }
    try set(j, "store_segments", &c.storeSegments)
    try set(j, "onset_pad_seconds", &c.onsetPadSeconds)
    try set(j, "offset_pad_seconds", &c.offsetPadSeconds)
    try set(j, "min_duration_on", &c.minDurationOn)
    try set(j, "min_duration_off", &c.minDurationOff)
    return c
}

let sortformerPrecisions = rawCases(ModelNames.Sortformer.ModelPrecision.self)
let sortformerVariants: [String: SortformerConfig] = [
    "fast_v2": .fastV2, "fast_v2_1": .fastV2_1, "balanced_v2": .balancedV2, "balanced_v2_1": .balancedV2_1,
    "high_context_v2": .highContextV2, "high_context_v2_1": .highContextV2_1, "efficient_v2_1": .efficientV2_1,
]

/// A Sortformer config: a preset by name, then fields.
func sortformerConfig(_ j: JSON?) throws -> SortformerConfig {
    let j = j ?? [:]
    _ = try j.only(
        "preset", "precision", "chunk_len", "chunk_left_context", "chunk_right_context", "fifo_len", "spkcache_len",
        "spkcache_update_period", "spkcache_sil_frames_per_spk", "debug_mode", "silence_threshold", "pred_score_threshold",
        "scores_boost_latest", "strong_boost_rate", "weak_boost_rate", "min_pos_scores_rate")
    var c = try j.choice("preset", sortformerVariants, .default)
    if j.has("precision") { c.precision = try j.choice("precision", sortformerPrecisions) }
    try set(j, "chunk_len", &c.chunkLen)
    try set(j, "chunk_left_context", &c.chunkLeftContext)
    try set(j, "chunk_right_context", &c.chunkRightContext)
    try set(j, "fifo_len", &c.fifoLen)
    try set(j, "spkcache_len", &c.spkcacheLen)
    try set(j, "spkcache_update_period", &c.spkcacheUpdatePeriod)
    try set(j, "spkcache_sil_frames_per_spk", &c.spkcacheSilFramesPerSpk)
    try set(j, "debug_mode", &c.debugMode)
    try set(j, "silence_threshold", &c.silenceThreshold)
    try set(j, "pred_score_threshold", &c.predScoreThreshold)
    try set(j, "scores_boost_latest", &c.scoresBoostLatest)
    try set(j, "strong_boost_rate", &c.strongBoostRate)
    try set(j, "weak_boost_rate", &c.weakBoostRate)
    try set(j, "min_pos_scores_rate", &c.minPosScoresRate)
    return c
}

let nemotron3Presets: [String: Nemotron3Config] = [
    "offline": .offline, "low": .low, "very_low": .veryLow, "ultra_low": .ultraLow, "fast": .fast,
    "efficient": .efficient, "fast24": .fast24, "fast32": .fast32, "fast128": .fast128,
]

func nemotron3Config(_ j: JSON?) throws -> Nemotron3Config {
    let j = j ?? [:]
    _ = try j.only(
        "preset", "silence_threshold", "pred_score_threshold", "scores_boost_latest", "strong_boost_rate",
        "weak_boost_rate", "min_pos_scores_rate", "spkcache_sil_frames_per_spk", "debug_mode")
    var c = try j.choice("preset", nemotron3Presets, .offline)
    try set(j, "silence_threshold", &c.silenceThreshold)
    try set(j, "pred_score_threshold", &c.predScoreThreshold)
    try set(j, "scores_boost_latest", &c.scoresBoostLatest)
    try set(j, "strong_boost_rate", &c.strongBoostRate)
    try set(j, "weak_boost_rate", &c.weakBoostRate)
    try set(j, "min_pos_scores_rate", &c.minPosScoresRate)
    try set(j, "spkcache_sil_frames_per_spk", &c.spkcacheSilFramesPerSpk)
    try set(j, "debug_mode", &c.debugMode)
    return c
}

func speaker(_ j: JSON) throws -> Speaker {
    let d = JSONDecoder()
    d.keyDecodingStrategy = .convertFromSnakeCase
    return try d.decode(Speaker.self, from: JSONSerialization.data(withJSONObject: j))
}

/// The enroll, add, process and finalize functions the streaming
/// diarizers (Sortformer, LS-EEND) share.
func streamingDiarizerFns(
    enroll: @escaping ([Float], Double?, String?, Bool) throws -> DiarizerSpeaker?,
    add: @escaping ([Float], Double?) throws -> Void,
    process: @escaping () throws -> DiarizerTimelineUpdate?,
    processSamples: @escaping ([Float], Double?) throws -> DiarizerTimelineUpdate?,
    finalize: @escaping () throws -> DiarizerTimelineUpdate?,
    complete: @escaping ([Float], Double?, Bool?, Bool, Bool) throws -> DiarizerTimeline,
    reset: @escaping () -> Void
) -> [String: Fn] {
    var f: [String: Fn] = [:]
    f["enroll_speaker"] = { a in
        _ = try a.only("samples", "source_sample_rate", "name", "overwriting_assigned_speaker_name")
        return try enroll(
            try a.samples("samples"), try a.optDouble("source_sample_rate"), try a.optString("name"),
            try a.bool("overwriting_assigned_speaker_name", true)) as Any
    }
    f["add_audio"] = { a in
        _ = try a.only("samples", "source_sample_rate")
        try add(try a.samples("samples"), try a.optDouble("source_sample_rate"))
        return NSNull()
    }
    f["process"] = noArgs { try process() as Any }
    f["process_samples"] = { a in
        _ = try a.only("samples", "source_sample_rate")
        return try processSamples(try a.samples("samples"), try a.optDouble("source_sample_rate")) as Any
    }
    f["finalize_session"] = noArgs { try finalize() as Any }
    f["process_complete"] = { a in
        _ = try a.only("samples", "source_sample_rate", "keeping_enrolled_speakers", "finalize_on_completion", "progress")
        return try complete(
            try a.samples("samples"), try a.optDouble("source_sample_rate"), try a.optBool("keeping_enrolled_speakers"),
            try a.bool("finalize_on_completion", true), try a.bool("progress", false))
    }
    f["reset"] = noArgs {
        reset()
        return NSNull()
    }
    return f
}

let streamingDiarizerFunctions = [
    "enroll_speaker", "add_audio", "process", "process_samples", "finalize_session", "process_complete", "reset",
]

func diarizationProgress(_ want: Bool) -> ((Int, Int, Int) -> Void)? {
    want ? { a, b, c in piece("progress", [a, b, c]) } : nil
}

let diarizerManagerBinding = Binding(
    manager: "DiarizerManager", repos: [.diarizer],
    functions: [
        "validate_embedding", "validate_audio", "initialize_known_speakers", "extract_speaker_embedding",
        "perform_complete_diarization", "find_speaker", "find_matching_speakers", "find_mergeable_pairs", "has_speaker",
        "get_all_speakers", "get_speaker_list", "get_speaker",
    ],
    load: loadDiarizerManager)

func loadDiarizerManager(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("config", "configuration")
    let models = try await DiarizerModels.downloadIfNeeded(
        configuration: try modelConfiguration(try config.optObject("configuration")), progressHandler: progress)
    let m = DiarizerManager(config: try diarizerConfig(try config.optObject("config") ?? [:]))
    m.initialize(models: models)
    var f: [String: Fn] = [:]
    f["validate_embedding"] = { a in m.validateEmbedding(try a.only("embedding").samples("embedding")) }
    f["validate_audio"] = { a in m.validateAudio(try a.only("samples").samples("samples")) }
    f["initialize_known_speakers"] = { a in
        m.initializeKnownSpeakers(try a.only("speakers").objects("speakers").map(speaker))
        return NSNull()
    }
    f["extract_speaker_embedding"] = { a in try m.extractSpeakerEmbedding(from: try a.only("audio").samples("audio")) }
    f["perform_complete_diarization"] = { a in
        _ = try a.only("samples", "sample_rate", "at_time", "progress")
        let want = try a.bool("progress", false)
        return try m.performCompleteDiarization(
            try a.samples("samples"), sampleRate: try a.int("sample_rate", 16000), atTime: try a.double("at_time", 0),
            progressHandler: want ? { piece("progress", $0) } : nil)
    }
    let sm = m.speakerManager
    f["find_speaker"] = { a in
        _ = try a.only("embedding", "speaker_threshold")
        return sm.findSpeaker(with: try a.samples("embedding"), speakerThreshold: try a.optFloat("speaker_threshold"))
    }
    f["find_matching_speakers"] = { a in
        _ = try a.only("embedding", "speaker_threshold")
        return sm.findMatchingSpeakers(with: try a.samples("embedding"), speakerThreshold: try a.optFloat("speaker_threshold"))
    }
    f["find_mergeable_pairs"] = { a in
        _ = try a.only("speaker_threshold", "exclude_if_both_permanent")
        return sm.findMergeablePairs(
            speakerThreshold: try a.optFloat("speaker_threshold"),
            excludeIfBothPermanent: try a.bool("exclude_if_both_permanent", true))
    }
    f["has_speaker"] = { a in sm.hasSpeaker(try a.only("speaker_id").string("speaker_id")) }
    f["get_all_speakers"] = noArgs { sm.getAllSpeakers() }
    f["get_speaker_list"] = noArgs { sm.getSpeakerList() }
    f["get_speaker"] = { a in sm.getSpeaker(for: try a.only("speaker_id").string("speaker_id")) as Any }
    return f
}

let offlineDiarizerManagerBinding = Binding(
    manager: "OfflineDiarizerManager", repos: [.diarizer],
    functions: ["process", "prepare", "prepare_window", "cluster", "embed_spans", "release"],
    load: loadOfflineDiarizer)

func loadOfflineDiarizer(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("config", "configuration")
    let m = OfflineDiarizerManager(config: try offlineDiarizerConfig(try config.optObject("config") ?? [:]))
    try await m.prepareModels(configuration: try modelConfiguration(try config.optObject("configuration")))
    var f: [String: Fn] = [:]
    func callback(_ a: JSON) throws -> (@Sendable (Int, Int) -> Void)? {
        try a.bool("progress", false) ? { @Sendable done, total in piece("progress", [done, total]) } : nil
    }
    f["process"] = { a in
        _ = try a.only("audio", "progress")
        return try await m.process(audio: try a.samples("audio"), progressCallback: try callback(a))
    }
    f["prepare"] = { a in
        _ = try a.only("audio", "progress")
        let p = try await m.prepare(audio: try a.samples("audio"), progressCallback: try callback(a))
        return ["prepared": await handles.add(p)]
    }
    f["prepare_window"] = { a in try await m.prepareWindow(audio: try a.only("audio").samples("audio")) }
    f["cluster"] = { a in try m.cluster(try await handle(try a.only("prepared"), "prepared", as: PreparedDiarization.self)) }
    f["embed_spans"] = { a in
        _ = try a.only("audio", "spans")
        let spans: [Range<TimeInterval>] = try a.objects("spans").map {
            _ = try $0.only("lower", "upper")
            return try $0.double("lower")..<(try $0.double("upper"))
        }
        return try await m.embedSpans(audioSource: ArrayAudioSampleSource(samples: try a.samples("audio")), spans: spans)
    }
    f["release"] = releaseFn()
    return f
}

let sortformerDiarizerBinding = Binding(
    manager: "SortformerDiarizer", repos: [.sortformer], functions: streamingDiarizerFunctions,
    load: loadSortformer)

func loadSortformer(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("config", "timeline_config", "compute_units")
    let c = try sortformerConfig(try config.optObject("config"))
    let models = try await SortformerModels.loadFromHuggingFace(
        config: c, computeUnits: try config.optChoice("compute_units", computeUnitsCases), progressHandler: progress)
    let d = SortformerDiarizer(
        config: c, timelineConfig: try timelineConfig(try config.optObject("timeline_config"), .sortformerDefault))
    d.initialize(models: models)
    return streamingDiarizerFns(
        enroll: { try d.enrollSpeaker(withAudio: $0, sourceSampleRate: $1, named: $2, overwritingAssignedSpeakerName: $3) },
        add: { try d.addAudio($0, sourceSampleRate: $1) },
        process: { try d.process() },
        processSamples: { try d.process(samples: $0, sourceSampleRate: $1) },
        finalize: { try d.finalizeSession() },
        complete: {
            try d.processComplete(
                $0, sourceSampleRate: $1, keepingEnrolledSpeakers: $2, finalizeOnCompletion: $3,
                progressCallback: diarizationProgress($4))
        },
        reset: { d.reset() })
}

let offlineSortformerDiarizerBinding = Binding(
    manager: "OfflineSortformerDiarizer", repos: [.sortformer], functions: ["process_complete"],
    load: loadOfflineSortformer)

func loadOfflineSortformer(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("precision", "overlap_output_frames", "timeline_config", "compute_units")
    let c = OfflineSortformerConfig(
        precision: try config.choice("precision", sortformerPrecisions, .fp16),
        overlapOutputFrames: try config.int("overlap_output_frames", 100))
    let d = OfflineSortformerDiarizer(
        config: c,
        timelineConfig: config.has("timeline_config")
            ? try timelineConfig(try config.object("timeline_config"), .sortformerDefault) : nil)
    try await d.initializeFromHuggingFace(
        computeUnits: try config.choice("compute_units", computeUnitsCases, .all), progressHandler: progress)
    var f: [String: Fn] = [:]
    f["process_complete"] = { a in
        _ = try a.only("samples", "source_sample_rate")
        return try d.processComplete(try a.samples("samples"), sourceSampleRate: try a.optDouble("source_sample_rate"))
    }
    return f
}

let lseendRepos: [Repo: LSEENDVariant] = [
    .lseendAmi: .ami, .lseendCallHome: .callhome, .lseendDihard2: .dihard2, .lseendDihard3: .dihard3,
]

let lseendDiarizerBinding = Binding(
    manager: "LSEENDDiarizer", repos: [.lseendAmi, .lseendCallHome, .lseendDihard2, .lseendDihard3],
    functions: streamingDiarizerFunctions, load: loadLSEEND)

func loadLSEEND(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("step_size", "timeline_config", "compute_units")
    let steps = Dictionary(uniqueKeysWithValues: LSEENDStepSize.allCases.map { (snake(String(describing: $0)), $0) })
    let d = LSEENDDiarizer(
        timelineConfig: config.has("timeline_config")
            ? try timelineConfig(try config.object("timeline_config"), .sortformerDefault) : nil)
    try await d.initialize(
        variant: lseendRepos[repo]!, stepSize: try config.choice("step_size", steps, .step100ms),
        computeUnits: try config.choice("compute_units", computeUnitsCases, .cpuOnly), progressHandler: progress)
    return streamingDiarizerFns(
        enroll: { try d.enrollSpeaker(withAudio: $0, sourceSampleRate: $1, named: $2, overwritingAssignedSpeakerName: $3) },
        add: { try d.addAudio($0, sourceSampleRate: $1) },
        process: { try d.process() },
        processSamples: { try d.process(samples: $0, sourceSampleRate: $1) },
        finalize: { try d.finalizeSession() },
        complete: {
            try d.processComplete(
                $0, sourceSampleRate: $1, keepingEnrolledSpeakers: $2, finalizeOnCompletion: $3,
                progressCallback: diarizationProgress($4))
        },
        reset: { d.reset() })
}

let nemotron3DiarizerBinding = Binding(
    manager: "Nemotron3Diarizer", repos: [.nemotron3Diarization],
    functions: ["reset", "process_complete", "append_audio", "process_buffered_audio", "finish_stream", "step", "segments"],
    load: loadNemotron3)

func loadNemotron3(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("config", "compute_units")
    let c = try nemotron3Config(try config.optObject("config"))
    let models = try await Nemotron3Models.loadFromHuggingFace(
        config: c, computeUnits: try config.choice("compute_units", computeUnitsCases, .all), progressHandler: progress)
    let d = Nemotron3Diarizer(config: c, models: models)
    var f: [String: Fn] = [:]
    f["reset"] = noArgs {
        d.reset()
        return NSNull()
    }
    f["process_complete"] = { a in
        _ = try a.only("audio", "speech_mask")
        let mask: [Bool]? = a.has("speech_mask") ? try (a["speech_mask"] as? [Bool]).orThrow("speech_mask is an array of booleans") : nil
        return try d.processComplete(try a.samples("audio"), speechMask: mask)
    }
    f["append_audio"] = { a in
        d.appendAudio(try a.only("samples").samples("samples"))
        return NSNull()
    }
    f["process_buffered_audio"] = noArgs { try d.processBufferedAudio() }
    f["finish_stream"] = noArgs { try d.finishStream() }
    f["step"] = { a in
        _ = try a.only("chunk_features", "chunk_mel_length", "left_offset_mel", "right_offset_mel")
        return try d.step(
            chunkFeatures: try a.samples("chunk_features"), chunkMelLength: try a.int("chunk_mel_length"),
            leftOffsetMel: try a.int("left_offset_mel"), rightOffsetMel: try a.int("right_offset_mel"))
    }
    f["segments"] = { a in
        _ = try a.only("probabilities", "frame_count", "num_speakers", "threshold", "frame_seconds", "min_duration_seconds")
        return Nemotron3Diarizer.segments(
            probabilities: try a.samples("probabilities"), frameCount: try a.int("frame_count"),
            numSpeakers: try a.int("num_speakers", 8), threshold: try a.float("threshold", 0.5),
            frameSeconds: try a.float("frame_seconds", 0.01), minDurationSeconds: try a.float("min_duration_seconds", 0.2))
    }
    return f
}

let campPlusEmbedderBinding = Binding(
    manager: "CampPlusEmbedder", repos: [.campPlus], functions: ["embed"],
    load: { _, config in
        _ = try config.only()
        let e = try await CampPlusEmbedder.load(progressHandler: progress)
        return ["embed": { a in try await e.embed(audio: try a.only("audio").samples("audio")) }]
    })

extension Optional {
    func orThrow(_ why: String) throws -> Wrapped {
        guard let v = self else { throw HelperError(why) }
        return v
    }
}

let diarizerBindings: [Binding] = [
    diarizerManagerBinding, offlineDiarizerManagerBinding, sortformerDiarizerBinding, offlineSortformerDiarizerBinding,
    lseendDiarizerBinding, nemotron3DiarizerBinding, campPlusEmbedderBinding,
]
