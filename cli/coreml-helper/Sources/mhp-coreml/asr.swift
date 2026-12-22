// Speech recognition other than Parakeet: Canary, Cohere Transcribe, LFM3
// Audio, Nemotron Transcribe Lite, Paraformer and SenseVoice.

import CoreML
import FluidAudio
import Foundation

/// Speech segments: [{"start_time": s, "end_time": s}].
func vadSegments(_ a: JSON, _ k: String) throws -> [VadSegment] {
    try a.objects(k).map {
        _ = try $0.only("start_time", "end_time")
        return VadSegment(startTime: try $0.double("start_time"), endTime: try $0.double("end_time"))
    }
}

func vocabularyTerm(_ j: JSON) throws -> CustomVocabularyTerm {
    _ = try j.only("text", "weight", "aliases", "token_ids", "ctc_token_ids", "min_similarity", "never_replace")
    return CustomVocabularyTerm(
        text: try j.string("text"), weight: try j.optFloat("weight"), aliases: try j.optStrings("aliases"),
        tokenIds: j.has("token_ids") ? try j.ints("token_ids") : nil,
        ctcTokenIds: j.has("ctc_token_ids") ? try j.ints("ctc_token_ids") : nil,
        minSimilarity: try j.optFloat("min_similarity"), neverReplace: try j.optStrings("never_replace"))
}

/// A custom vocabulary, by the fields of CustomVocabularyContext.
func vocabulary(_ j: JSON) throws -> CustomVocabularyContext {
    _ = try j.only("terms", "alpha", "min_ctc_score", "min_similarity", "min_combined_confidence", "min_term_length")
    let d = CustomVocabularyContext(terms: [])
    return CustomVocabularyContext(
        terms: try j.objects("terms").map(vocabularyTerm),
        alpha: try j.float("alpha", d.alpha), minCtcScore: try j.float("min_ctc_score", d.minCtcScore),
        minSimilarity: try j.float("min_similarity", d.minSimilarity),
        minCombinedConfidence: try j.float("min_combined_confidence", d.minCombinedConfidence),
        minTermLength: try j.int("min_term_length", d.minTermLength))
}

let canaryLanguages = rawCases(CanaryLanguage.self)

let cohereDecoderVariants: [String: CoherePipeline.DecoderVariant] = [
    "v5": .v5, "v5_int8": .v5Int8, "v4": .v4, "v3": .v3, "v2": .v2, "v1": .v1,
]

func cohereChunking(_ v: Any?) throws -> CoherePipeline.ChunkingMode {
    switch v {
    case nil: return .automatic
    case let s as String where s == "automatic": return .automatic
    case let s as String where s == "sliding": return .sliding
    case let o as JSON where o.keys.count == 1 && o["pause_aligned"] is JSON:
        let p = o["pause_aligned"] as! JSON
        _ = try p.only("max_seconds", "search_seconds")
        let d = CoherePipeline.ChunkingMode.pauseAligned()
        guard case .pauseAligned(let maxD, let searchD) = d else { return d }
        return .pauseAligned(
            maxSeconds: try p.float("max_seconds", maxD), searchSeconds: try p.float("search_seconds", searchD))
    default:
        throw HelperError("chunking is automatic, sliding or {pause_aligned: {max_seconds, search_seconds}}")
    }
}

let cohereRepos: [Repo: CohereAsrConfig.Model] = [
    .cohereTranscribeCoreml: .transcribeMarch2026, .cohereTranscribe2NanoCoreml: .transcribe2Nano,
    .cohereTranscribe2Coreml: .transcribe2,
]

func lfm3ComputeUnits(_ j: JSON?) throws -> LFM3AudioComputeUnits {
    guard let j else { return .default }
    _ = try j.only("language_model", "offline_encoder", "live_encoder", "depth_decoder", "codec")
    let d = LFM3AudioComputeUnits.default
    return LFM3AudioComputeUnits(
        languageModel: try j.choice("language_model", computeUnitsCases, d.languageModel),
        offlineEncoder: try j.choice("offline_encoder", computeUnitsCases, d.offlineEncoder),
        liveEncoder: try j.choice("live_encoder", computeUnitsCases, d.liveEncoder),
        depthDecoder: try j.choice("depth_decoder", computeUnitsCases, d.depthDecoder),
        codec: try j.choice("codec", computeUnitsCases, d.codec))
}

// Canary: its transcribe with a VadManager, and its keyword booster with
// CTC models, need those models too: the manager loads them, so the
// check fetches them with Canary's.
let canaryManagerBinding = Binding(
    manager: "CanaryManager", repos: [.canary1bV2],
    functions: ["transcribe", "transcribe_speech_segments", "transcribe_with_vad", "keyword_boost"],
    load: { _, config in
        _ = try config.only("precision", "source", "target", "pnc", "vad", "keyword_booster")
        let precision = try config.choice("precision", rawCases(CanaryPrecision.self), .int4)
        let canary: CanaryManager
        if config.has("source") || config.has("target") {
            canary = try await CanaryManager.load(
                precision: precision, source: try config.choice("source", canaryLanguages),
                target: try config.choice("target", canaryLanguages), pnc: try config.bool("pnc", true),
                progressHandler: progress)
        } else {
            canary = try await CanaryManager.load(precision: precision, progressHandler: progress)
        }
        let vad = try await VadManager(config: try vadConfig(try config.optObject("vad") ?? [:]), progressHandler: progress)
        let kb = try config.optObject("keyword_booster") ?? [:]
        _ = try kb.only("min_score", "min_similarity", "insert_on_miss", "insert_score_floor")
        let booster = try await CanaryKeywordBooster.load(
            minScore: try kb.float("min_score", -15.0), minSimilarity: try kb.float("min_similarity", 0.60),
            insertOnMiss: try kb.bool("insert_on_miss", true), insertScoreFloor: try kb.float("insert_score_floor", -6.0))
        return [
            "transcribe": { a in try await canary.transcribe(audio: try a.only("audio").samples("audio")) },
            "transcribe_speech_segments": { a in
                _ = try a.only("audio", "speech_segments")
                return try await canary.transcribe(
                    audio: try a.samples("audio"), speechSegments: try vadSegments(a, "speech_segments"))
            },
            "transcribe_with_vad": { a in
                _ = try a.only("audio", "segmentation")
                return try await canary.transcribe(
                    audio: try a.samples("audio"), vad: vad,
                    segmentation: try a.optObject("segmentation").map(vadSegmentationConfig)
                        ?? CanaryConfig.vadSegmentation())
            },
            "keyword_boost": { a in
                _ = try a.only("transcript", "audio_samples", "vocabulary")
                return try await booster.boost(
                    transcript: try a.string("transcript"), audioSamples: try a.samples("audio_samples"),
                    vocabulary: try vocabulary(try a.object("vocabulary")))
            },
        ]
    })

// Cohere Transcribe has no manager: FluidAudio downloads its repository
// with ModelHub.download, and CoherePipeline loads it from there.
let coherePipelineBinding = Binding(
    manager: "CoherePipeline", repos: Array(cohereRepos.keys).sorted { $0.rawValue < $1.rawValue },
    functions: ["transcribe", "transcribe_long", "make_window_reuse_context", "window_reuse_statistics", "release"],
    load: { repo, config in
        _ = try config.only(
            "decoder_variant", "compute_units", "encoder_compute_units", "decoder_compute_units",
            "word_timestamps", "alignment_compute_units")
        let root = MLModelConfigurationUtils.defaultModelsDirectory()
        let decoder = try config.optChoice("decoder_variant", cohereDecoderVariants)
        if !ModelHub.offlineMode {
            // A decoder variant's bundle, with the repository's default set.
            try await ModelHub.download(
                repo, to: root, additionalModelNames: decoder.map { [$0.compiledFileName] } ?? [], progressHandler: progress)
        }
        var dir = root.appendingPathComponent(repo.folderName, isDirectory: true)
        if let sub = repo.subPath { dir = dir.appendingPathComponent(sub, isDirectory: true) }
        let models = try await CoherePipeline.loadModels(
            encoderDir: dir, decoderDir: dir, vocabDir: dir, model: cohereRepos[repo]!,
            decoderVariant: decoder,
            computeUnits: try config.optChoice("compute_units", computeUnitsCases),
            encoderComputeUnits: try config.optChoice("encoder_compute_units", computeUnitsCases),
            decoderComputeUnits: try config.optChoice("decoder_compute_units", computeUnitsCases),
            wordTimestamps: try config.bool("word_timestamps", true),
            alignmentComputeUnits: try config.choice("alignment_compute_units", computeUnitsCases, .cpuAndGPU))
        let pipeline = CoherePipeline()
        let languages = rawCases(CohereAsrConfig.Language.self)
        func language(_ a: JSON) throws -> CohereAsrConfig.Language? {
            // A language, or null for detection (2.0 models).
            if let v = a["language"], v is NSNull { return nil }
            return try a.choice("language", languages, .english)
        }
        return [
            "transcribe": { a in
                _ = try a.only("audio", "language", "transcript_mode", "max_new_tokens", "repetition_penalty", "no_repeat_ngram")
                return try await pipeline.transcribe(
                    audio: try a.samples("audio"), models: models, language: try language(a),
                    transcriptMode: try a.choice("transcript_mode", rawCases(CohereAsrConfig.TranscriptMode.self), .verbatim),
                    maxNewTokens: try a.optInt("max_new_tokens"), repetitionPenalty: try a.optFloat("repetition_penalty"),
                    noRepeatNgram: try a.optInt("no_repeat_ngram"))
            },
            "transcribe_long": { a in
                _ = try a.only(
                    "audio", "language", "transcript_mode", "max_new_tokens", "repetition_penalty", "no_repeat_ngram",
                    "chunking", "skip_silent_windows", "max_concurrency", "reuse")
                let reuse: CohereWindowReuseContext? =
                    a.has("reuse") ? try await handle(a, "reuse", as: CohereWindowReuseContext.self) : nil
                return try await pipeline.transcribeLong(
                    audio: try a.samples("audio"), models: models, language: try language(a),
                    transcriptMode: try a.choice("transcript_mode", rawCases(CohereAsrConfig.TranscriptMode.self), .verbatim),
                    maxNewTokens: try a.optInt("max_new_tokens"), repetitionPenalty: try a.optFloat("repetition_penalty"),
                    noRepeatNgram: try a.optInt("no_repeat_ngram"), chunking: try cohereChunking(a["chunking"]),
                    skipSilentWindows: try a.bool("skip_silent_windows", false),
                    maxConcurrency: try a.int("max_concurrency", 1), reuse: reuse)
            },
            "make_window_reuse_context": { a in
                _ = try a.only("maximum_entries")
                return ["reuse": await handles.add(CohereWindowReuseContext(maximumEntries: try a.int("maximum_entries", 16)))]
            },
            "window_reuse_statistics": { a in
                try await handle(try a.only("reuse"), "reuse", as: CohereWindowReuseContext.self).statistics()
            },
            "release": releaseFn(),
        ]
    })

let lfm3AudioManagerBinding = Binding(
    manager: "LFM3AudioManager", repos: [.lfm3Audio, .lfm3AudioCoreAI],
    functions: [
        "transcribe", "start_live_transcription", "append_live_audio", "finish_live_transcription",
        "cancel_live_transcription", "synthesize",
    ],
    load: loadLFM3Audio)

func loadLFM3Audio(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
        _ = try config.only("include_speech", "compute_units")
        let backend: LFM3AudioBackend = repo == .lfm3AudioCoreAI ? .coreAI : .coreML
        let m = try await LFM3AudioManager.downloadAndLoad(
            backend: backend, includeSpeech: try config.bool("include_speech", true),
            computeUnits: try lfm3ComputeUnits(try config.optObject("compute_units")), progressHandler: progress)
        var f: [String: Fn] = [:]
        f["transcribe"] = { a in
                _ = try a.only("samples", "language")
                let language: String? = a["language"] is NSNull ? nil : try a.string("language", "English")
                let result: LFM3AudioTranscription = try await m.transcribe(try a.samples("samples"), language: language)
                return result
        }
        f["start_live_transcription"] = { a in
                _ = try a.only()
                try await m.startLiveTranscription()
                return NSNull()
        }
        f["append_live_audio"] = { a in
                let text: String = try await m.appendLiveAudio(try a.only("samples").samples("samples"))
                return text
        }
        f["finish_live_transcription"] = { a in
                _ = try a.only()
                let text: String = try await m.finishLiveTranscription()
                return text
        }
        f["cancel_live_transcription"] = { a in
                _ = try a.only()
                await m.cancelLiveTranscription()
                return NSNull()
        }
        // onAudio's chunks come back as pieces.
        f["synthesize"] = { a in
            _ = try a.only("text", "voice", "language", "seed", "max_frames", "stream")
            let text = try a.string("text")
            let voice: LFM3AudioVoice = try a.choice("voice", rawCases(LFM3AudioVoice.self), LFM3AudioVoice.female)
            let language = try a.string("language", "American English")
            let seed = try a.optUInt64("seed")
            let maxFrames = try a.int("max_frames", 1500)
            if try a.bool("stream", false) {
                let streamed: LFM3AudioSynthesis = try await m.synthesize(
                    text, voice: voice, language: language, seed: seed, maxFrames: maxFrames,
                    onAudio: { @Sendable chunk in piece("audio", chunk) })
                return streamed
            }
            let result: LFM3AudioSynthesis = try await m.synthesize(
                text, voice: voice, language: language, seed: seed, maxFrames: maxFrames)
            return result
        }
        return f
}

let nemotronTranscribeLiteManagerBinding = Binding(
    manager: "NemotronTranscribeLiteManager", repos: [.nemotron35TranscribeLite],
    functions: ["warmup", "transcribe"],
    load: { _, config in
        _ = try config.only("compute_units")
        let m = try await NemotronTranscribeLiteManager.load(
            computeUnits: try config.choice("compute_units", computeUnitsCases, .cpuAndGPU), progressHandler: progress)
        return [
            "warmup": { a in
                _ = try a.only()
                try await m.warmup()
                return NSNull()
            },
            "transcribe": { a in try await m.transcribe(audio: try a.only("audio").samples("audio")) },
        ]
    })

let paraformerManagerBinding = Binding(
    manager: "ParaformerManager", repos: [.paraformerLargeZh],
    functions: ["transcribe", "transcribe_with_timestamps"],
    load: { _, config in
        _ = try config.only("precision", "preprocessor_compute_units")
        let m = try await ParaformerManager.load(
            precision: try config.choice("precision", ["fp16": ParaformerPrecision.fp16, "int8": .int8], .fp16),
            preprocessorComputeUnits: try config.choice(
                "preprocessor_compute_units", computeUnitsCases, ParaformerModels.defaultPreprocessorComputeUnits),
            progressHandler: progress)
        return [
            "transcribe": { a in try await m.transcribe(audio: try a.only("audio").samples("audio")) },
            "transcribe_with_timestamps": { a in
                try await m.transcribeWithTimestamps(audio: try a.only("audio").samples("audio"))
            },
        ]
    })

let senseVoiceManagerBinding = Binding(
    manager: "SenseVoiceManager", repos: [.senseVoiceSmall],
    functions: ["transcribe", "transcribe_detailed"],
    load: { _, config in
        _ = try config.only("precision", "language", "text_norm")
        let models = try await SenseVoiceModels.downloadAndLoad(
            precision: try config.choice("precision", ["fp16": SenseVoiceEncoderPrecision.fp16, "int8": .int8, "fp32": .fp32], .fp16),
            progressHandler: progress)
        let m = SenseVoiceManager(
            models: models, language: try config.int32("language", SenseVoiceConfig.defaultLanguage),
            textNorm: try config.int32("text_norm", SenseVoiceConfig.defaultTextNorm))
        return [
            "transcribe": { a in try await m.transcribe(audio: try a.only("audio").samples("audio")) },
            "transcribe_detailed": { a in try await m.transcribeDetailed(audio: try a.only("audio").samples("audio")) },
        ]
    })

let asrBindings: [Binding] = [
    canaryManagerBinding, coherePipelineBinding, lfm3AudioManagerBinding, nemotronTranscribeLiteManagerBinding,
    paraformerManagerBinding, senseVoiceManagerBinding,
]
