// Parakeet TDT batch transcription (AsrManager), CTC keyword spotting
// (CtcKeywordSpotter) and the shared vocabulary boosting types.

import CoreML
import FluidAudio
import Foundation

func tdtConfig(_ j: JSON?) throws -> TdtConfig {
    guard let j else { return .default }
    _ = try j.only(
        "include_token_duration", "max_symbols_per_step", "duration_bins", "blank_id", "boundary_search_frames",
        "max_tokens_per_chunk", "consecutive_blank_limit")
    let d = TdtConfig.default
    return TdtConfig(
        includeTokenDuration: try j.bool("include_token_duration", d.includeTokenDuration),
        maxSymbolsPerStep: try j.int("max_symbols_per_step", d.maxSymbolsPerStep),
        durationBins: j.has("duration_bins") ? try j.ints("duration_bins") : d.durationBins,
        blankId: try j.int("blank_id", d.blankId),
        boundarySearchFrames: try j.int("boundary_search_frames", d.boundarySearchFrames),
        maxTokensPerChunk: try j.int("max_tokens_per_chunk", d.maxTokensPerChunk),
        consecutiveBlankLimit: try j.int("consecutive_blank_limit", d.consecutiveBlankLimit))
}

let resamplerQualities: [String: AudioConverter.ResamplerQuality] = ["fast": .fast, "balanced": .balanced, "best": .best]

func asrConfig(_ j: JSON?) throws -> ASRConfig {
    guard let j else { return .default }
    _ = try j.only(
        "sample_rate", "tdt_config", "encoder_hidden_size", "parallel_chunk_concurrency", "streaming_enabled",
        "streaming_threshold", "mel_chunk_context", "dual_decode_arbitration", "seam_gap_repair",
        "seam_gap_repair_min_gap_seconds", "seam_timing_realignment", "resampler_quality")
    let d = ASRConfig.default
    return ASRConfig(
        sampleRate: try j.int("sample_rate", d.sampleRate), tdtConfig: try tdtConfig(try j.optObject("tdt_config")),
        encoderHiddenSize: try j.int("encoder_hidden_size", d.encoderHiddenSize),
        parallelChunkConcurrency: try j.int("parallel_chunk_concurrency", d.parallelChunkConcurrency),
        streamingEnabled: try j.bool("streaming_enabled", d.streamingEnabled),
        streamingThreshold: try j.int("streaming_threshold", d.streamingThreshold),
        melChunkContext: try j.optBool("mel_chunk_context"),
        dualDecodeArbitration: try j.bool("dual_decode_arbitration", d.dualDecodeArbitration),
        seamGapRepair: try j.bool("seam_gap_repair", d.seamGapRepair),
        seamGapRepairMinGapSeconds: try j.double("seam_gap_repair_min_gap_seconds", d.seamGapRepairMinGapSeconds),
        seamTimingRealignment: try j.bool("seam_timing_realignment", d.seamTimingRealignment),
        resamplerQuality: try j.choice("resampler_quality", resamplerQualities, d.resamplerQuality))
}

func rescorerConfig(_ j: JSON?) throws -> VocabularyRescorer.Config? {
    guard let j else { return nil }
    _ = try j.only(
        "use_adaptive_thresholds", "reference_token_count", "short_term_cbw_taper_pivot",
        "short_term_cbw_taper_exponent", "spotter_rescue_min_similarity", "spotter_rescue_multi_word_min_similarity",
        "spotter_rescue_enabled", "confident_word_bias_gate")
    let d = VocabularyRescorer.Config.default
    return VocabularyRescorer.Config(
        useAdaptiveThresholds: try j.bool("use_adaptive_thresholds", d.useAdaptiveThresholds),
        referenceTokenCount: try j.int("reference_token_count", d.referenceTokenCount),
        shortTermCbwTaperPivot: try j.int("short_term_cbw_taper_pivot", d.shortTermCbwTaperPivot),
        shortTermCbwTaperExponent: try j.float("short_term_cbw_taper_exponent", d.shortTermCbwTaperExponent),
        spotterRescueMinSimilarity: try j.float("spotter_rescue_min_similarity", d.spotterRescueMinSimilarity),
        spotterRescueMultiWordMinSimilarity: try j.float(
            "spotter_rescue_multi_word_min_similarity", d.spotterRescueMultiWordMinSimilarity),
        spotterRescueEnabled: try j.bool("spotter_rescue_enabled", d.spotterRescueEnabled),
        confidentWordBiasGate: try j.bool("confident_word_bias_gate", d.confidentWordBiasGate))
}

func boostingThresholds(_ j: JSON?) throws -> VocabularyBoostingSession.Thresholds {
    guard let j else { return .default }
    _ = try j.only("cbw", "min_similarity", "margin_seconds", "detection_min_score")
    let d = VocabularyBoostingSession.Thresholds.default
    return VocabularyBoostingSession.Thresholds(
        cbw: try j.optFloat("cbw") ?? d.cbw, minSimilarity: try j.optFloat("min_similarity") ?? d.minSimilarity,
        marginSeconds: try j.double("margin_seconds", d.marginSeconds),
        detectionMinScore: try j.float("detection_min_score", d.detectionMinScore))
}

func tokenTiming(_ j: JSON) throws -> TokenTiming {
    try snakeDecoder.decode(TokenTiming.self, from: JSONSerialization.data(withJSONObject: j))
}

let ctcVariants: [String: CtcModelVariant] = ["ctc110m": .ctc110m, "ctc06b": .ctc06b]

/// The CTC model vocabulary boosting runs on, when the app asked for the
/// model with it as a part (its repository's URL in parts: ctcPartVariants,
/// which sets ctc_variant), or nil: a model asked without it loads, and its
/// check fetches, only its own files, and its vocabulary boosting functions
/// are refused (`partFunctions`).
func loadCtcModels(_ config: JSON) async throws -> CtcModels? {
    guard config.has("ctc_variant") else { return nil }
    return try await CtcModels.downloadAndLoad(
        variant: try config.choice("ctc_variant", ctcVariants, .ctc110m), progressHandler: progress)
}

/// The functions each manager has only with a part, and the parts any one of
/// which gives them: vocabulary boosting runs on a CTC model, asked for as a
/// part. The hub refuses these functions on a model asked without the part.
let partFunctions: [String: [String: [String]]] = {
    let ctc = ctcPartVariants(.parakeetV2).flatMap(\.parts).sorted()
    let boosting = ["configure_vocabulary_boosting": ctc]
    return [
        "AsrManager": [
            "make_vocabulary_boosting_session": ctc, "vocabulary_has_ctc_rescoring_candidates": ctc,
            "vocabulary_rescore": ctc,
        ],
        "SlidingWindowAsrManager": boosting, "UnifiedAsrManager": boosting, "StreamingUnifiedAsrManager": boosting,
    ]
}()

let asrVersions: [Repo: AsrModelVersion] = [
    .parakeetV2: .v2, .parakeetV3: .v3, .parakeetRedux: .redux, .parakeetUltra: .ultra, .phonon2: .phonon2,
    .phonon25: .phonon25, .bark3: .bark3, .bark3Clean: .bark3Clean, .parakeetTdtCtc110m: .tdtCtc110m,
    .parakeetJa: .tdtJa,
]

let tokenLanguages = rawCases(Language.self)

let asrManagerBinding = Binding(
    manager: "AsrManager", repos: Array(asrVersions.keys).sorted { $0.rawValue < $1.rawValue },
    functions: [
        "transcribe", "make_decoder_state", "make_window_reuse_context", "window_reuse_statistics",
        "set_custom_vocabulary", "reset", "make_vocabulary_boosting_session", "vocabulary_has_ctc_rescoring_candidates",
        "vocabulary_rescore", "release",
    ],
    load: loadAsrManager)

func loadAsrManager(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only(
        "config", "configuration", "encoder_precision", "encoder_compute_units", "window_progress", "ctc_variant")
    let models = try await AsrModels.downloadAndLoad(
        configuration: try modelConfiguration(try config.optObject("configuration")), version: asrVersions[repo]!,
        encoderPrecision: try config.choice("encoder_precision", rawCases(ParakeetEncoderPrecision.self), .int8),
        encoderComputeUnits: try config.optChoice("encoder_compute_units", computeUnitsCases),
        progressHandler: progress)
    let asr = AsrManager(config: try asrConfig(try config.optObject("config")), models: models)
    if try config.bool("window_progress", false) {
        await asr.setWindowHandler { p in piece("window_progress", p) }
    }
    let ctc = try await loadCtcModels(config)
    var f: [String: Fn] = [:]
    f["make_decoder_state"] = { a in
        _ = try a.only("decoder_layers")
        return ["decoder_state": await handles.add(try TdtDecoderState(decoderLayers: try a.int("decoder_layers", 2)))]
    }
    // The decoder state carries over between calls: it is kept in the helper.
    f["transcribe"] = { a in
        _ = try a.only("audio_samples", "decoder_state", "language", "reuse")
        let id = try a.string("decoder_state")
        var state = try await handles.get(id, as: TdtDecoderState.self)
        let reuse: BatchWindowReuseContext? =
            a.has("reuse") ? try await handle(a, "reuse", as: BatchWindowReuseContext.self) : nil
        let result = try await asr.transcribe(
            try a.samples("audio_samples"), decoderState: &state, language: try a.optChoice("language", tokenLanguages),
            reuse: reuse)
        await handles.set(id, state)
        return result
    }
    f["make_window_reuse_context"] = { a in
        _ = try a.only("maximum_entries")
        return ["reuse": await handles.add(BatchWindowReuseContext(maximumEntries: try a.int("maximum_entries", 16)))]
    }
    f["window_reuse_statistics"] = { a in
        let r = try await handle(try a.only("reuse"), "reuse", as: BatchWindowReuseContext.self)
        return await r.statistics()
    }
    f["set_custom_vocabulary"] = { a in
        await asr.setCustomVocabulary(try a.only("terms").objects("terms").map(vocabularyTerm))
        return NSNull()
    }
    f["reset"] = { a in
        _ = try a.only()
        await asr.reset()
        return NSNull()
    }
    if let ctc {
        f["make_vocabulary_boosting_session"] = { a in
            _ = try a.only("vocabulary", "config", "thresholds")
            let session = try await VocabularyBoostingSession(
                vocabulary: try vocabulary(try a.object("vocabulary")), ctcModels: ctc,
                config: try rescorerConfig(try a.optObject("config")),
                thresholds: try boostingThresholds(try a.optObject("thresholds")))
            return ["session": await handles.add(session)]
        }
        f["vocabulary_has_ctc_rescoring_candidates"] = { a in
            _ = try a.only("session", "text", "token_timings")
            let s = try await handle(a, "session", as: VocabularyBoostingSession.self)
            return s.hasCTCRescoringCandidates(
                text: try a.string("text"), tokenTimings: try a.objects("token_timings").map(tokenTiming))
        }
        f["vocabulary_rescore"] = { a in
            _ = try a.only("session", "text", "token_timings", "audio_samples")
            let s = try await handle(a, "session", as: VocabularyBoostingSession.self)
            let r = await s.rescore(
                text: try a.string("text"), tokenTimings: try a.objects("token_timings").map(tokenTiming),
                audioSamples: try a.samples("audio_samples"))
            return r as Any
        }
    }
    f["release"] = releaseFn()
    return f
}

let ctcRepos: [Repo: CtcModelVariant] = [.parakeetCtc110m: .ctc110m, .parakeetCtc06b: .ctc06b]

let ctcKeywordSpotterBinding = Binding(
    manager: "CtcKeywordSpotter", repos: [.parakeetCtc06b, .parakeetCtc110m],
    functions: ["spot_keywords_with_log_probs", "spot_keywords_from_log_probs"],
    load: loadCtcKeywordSpotter)

func loadCtcKeywordSpotter(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("blank_id")
    let models = try await CtcModels.downloadAndLoad(variant: ctcRepos[repo]!, progressHandler: progress)
    let spotter: CtcKeywordSpotter
    if config.has("blank_id") {
        spotter = CtcKeywordSpotter(models: models, blankId: try config.int("blank_id"))
    } else {
        spotter = CtcKeywordSpotter(models: models)
    }
    var f: [String: Fn] = [:]
    f["spot_keywords_with_log_probs"] = { a in
        _ = try a.only("audio_samples", "custom_vocabulary", "min_score")
        return try await spotter.spotKeywordsWithLogProbs(
            audioSamples: try a.samples("audio_samples"), customVocabulary: try vocabulary(try a.object("custom_vocabulary")),
            minScore: try a.optFloat("min_score"))
    }
    f["spot_keywords_from_log_probs"] = { a in
        _ = try a.only("log_probs", "frame_duration", "custom_vocabulary", "min_score")
        guard let rows = a["log_probs"] as? [Any] else { throw HelperError("log_probs is an array of base64 float32 rows") }
        let logProbs: [[Float]] = try rows.map { try ["r": $0].samples("r") }
        return spotter.spotKeywordsFromLogProbs(
            logProbs: logProbs, frameDuration: try a.double("frame_duration"),
            customVocabulary: try vocabulary(try a.object("custom_vocabulary")), minScore: try a.optFloat("min_score"))
    }
    return f
}
