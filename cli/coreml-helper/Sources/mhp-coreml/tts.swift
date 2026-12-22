// Text to speech: KokoroAneManager, MultilingualG2PModel, InflectManager,
// ParadeeManager, Supertonic3Manager, NeuTtsManager, ChatterboxManager,
// ChatterboxNanoManager, PocketTtsSmallManager and StyleTTS2Manager.
//
// Each load also fetches the parts these managers otherwise fetch on first
// use (voice packs, lexicons, G2P models, buckets), so the check before
// download fetches them and the model then runs offline.

import CoreML
import FluidAudio
import Foundation

func seed(_ a: JSON) throws -> UInt64 { try a.uint64("seed", UInt64.random(in: 0..<UInt64.max)) }

// MARK: Kokoro ANE

let kokoroComputeUnitPresets: [String: KokoroAneComputeUnits] = [
    "default": .default, "cpu_and_gpu": .cpuAndGpu, "all_ane": .allAne, "cpu_only": .cpuOnly,
    "ane_tail_gpu": .aneTailGpu, "ane_tail_cpu": .aneTailCpu,
]

/// A preset by name, or the compute units of each stage.
func kokoroComputeUnits(_ j: JSON) throws -> KokoroAneComputeUnits {
    switch j["compute_units"] {
    case nil, is NSNull: return .default
    case is String: return try j.choice("compute_units", kokoroComputeUnitPresets)
    default:
        let s = try j.object("compute_units")
        _ = try s.only("albert", "post_albert", "alignment", "prosody", "noise", "vocoder", "tail")
        var c = KokoroAneComputeUnits.default
        if s.has("albert") { c.albert = try s.choice("albert", computeUnitsCases) }
        if s.has("post_albert") { c.postAlbert = try s.choice("post_albert", computeUnitsCases) }
        if s.has("alignment") { c.alignment = try s.choice("alignment", computeUnitsCases) }
        if s.has("prosody") { c.prosody = try s.choice("prosody", computeUnitsCases) }
        if s.has("noise") { c.noise = try s.choice("noise", computeUnitsCases) }
        if s.has("vocoder") { c.vocoder = try s.choice("vocoder", computeUnitsCases) }
        if s.has("tail") { c.tail = try s.choice("tail", computeUnitsCases) }
        return c
    }
}

/// The variants each Kokoro ANE repository holds.
let kokoroVariants: [Repo: [KokoroAneVariant]] = [
    .kokoroAne: [.english, .spanish, .french], .kokoroAneZh: [.mandarin], .kokoroAneJa: [.japanese],
]

/// Every part a Kokoro ANE repository's variants use: models, every known
/// voice pack, the G2P models and lexicons of each language.
func fetchKokoroParts(_ repo: Repo) async throws {
    try await KokoroAneResourceDownloader.ensureG2PAssets(progressHandler: progress)
    for british in [false, true] {
        guard await KokoroAneResourceDownloader.ensureEnglishLexicon(british: british) != nil else {
            throw HelperError("the \(british ? "British" : "American") English lexicon could not be fetched")
        }
    }
    for variant in kokoroVariants[repo]! {
        let dir = try await KokoroAneResourceDownloader.ensureModels(variant: variant, progressHandler: progress)
        for voice in variant.knownVoices {
            _ = try await KokoroAneResourceDownloader.ensureVoicePack(voice, repoDirectory: dir, variant: variant)
        }
        switch variant {
        case .french:
            _ = try await KokoroAneResourceDownloader.ensureLexiconCache(KokoroAneConstants.frenchLexiconCacheFile)
            try await KokoroAneResourceDownloader.ensureMultilingualG2PAssets(progressHandler: progress)
        case .spanish:
            _ = try await KokoroAneResourceDownloader.ensureLexiconCache(KokoroAneConstants.spanishLexiconCacheFile)
        case .mandarin:
            _ = try await KokoroAneResourceDownloader.ensureMandarinG2P(repoDirectory: dir, progressHandler: progress)
            guard await KokoroAneResourceDownloader.ensureMandarinJiebaHmm(repoDirectory: dir) != nil,
                await KokoroAneResourceDownloader.ensureMandarinG2pw(repoDirectory: dir) != nil
            else { throw HelperError("the Mandarin G2P parts could not be fetched") }
        case .japanese:
            _ = try await KokoroAneResourceDownloader.ensureJapaneseG2P(repoDirectory: dir)
        case .english:
            break
        }
    }
}

let kokoroAneManagerBinding = Binding(
    manager: "KokoroAneManager", repos: [.kokoroAne, .kokoroAneJa, .kokoroAneZh],
    functions: [
        "is_available", "set_default_voice", "set_mandarin_custom_lexicon", "set_punctuation_pauses", "set_chunk_policy",
        "set_english_custom_lexicon", "english_phonemes", "prepare_english_frontend", "synthesize", "synthesize_detailed",
        "synthesize_streaming", "phonemes", "synthesize_from_phonemes", "synthesize_from_phonemes_detailed",
    ],
    load: loadKokoroAne)

func loadKokoroAne(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only(
        "variant", "default_voice", "compute_units", "version", "vocoder_precision", "folded_generator", "preload_voices",
        "prewarm")
    try await fetchKokoroParts(repo)
    let variants = kokoroVariants[repo]!
    let variant = try config.choice(
        "variant", Dictionary(uniqueKeysWithValues: variants.map { ($0.rawValue, $0) }), variants[0])
    let prewarmCases: [String: KokoroAnePrewarm] = ["stages": .stages, "base_albert": .baseAlbert]
    var prewarm: KokoroAnePrewarm = []
    for p in try config.optStrings("prewarm") ?? [] {
        guard let v = prewarmCases[p] else { throw HelperError("prewarm is a list of: stages, base_albert") }
        prewarm.insert(v)
    }
    let m = KokoroAneManager(
        variant: variant, defaultVoice: try config.optString("default_voice"), computeUnits: try kokoroComputeUnits(config),
        version: try config.choice("version", rawCases(KokoroAneVersion.self), .legacy),
        vocoderPrecision: try config.choice("vocoder_precision", rawCases(KokoroAneVocoderPrecision.self), .automatic),
        foldedGenerator: try config.bool("folded_generator", true))
    try await m.initialize(preloadVoices: try config.optStrings("preload_voices").map(Set.init), prewarm: prewarm)
    func text(_ a: JSON, _ k: String) throws -> (String, String?, Float) {
        _ = try a.only(k, "voice", "speed")
        return (try a.string(k), try a.optString("voice"), try a.float("speed", KokoroAneConstants.defaultSpeed))
    }
    var f: [String: Fn] = [:]
    f["is_available"] = noArgs { await m.isAvailable() }
    f["set_default_voice"] = { a in
        await m.setDefaultVoice(try a.only("voice").string("voice"))
        return NSNull()
    }
    f["set_mandarin_custom_lexicon"] = { a in
        _ = try a.only("entries")
        guard let raw = a["entries"] as? [String: [String]] else {
            throw HelperError("entries maps a word to its pinyin syllables")
        }
        await m.setMandarinCustomLexicon(try MandarinCustomLexicon(entries: raw))
        return NSNull()
    }
    f["set_punctuation_pauses"] = { a in
        _ = try a.only("pauses")
        let pauses = try a.object("pauses")
        var p: [Character: Duration] = [:]
        for (k, _) in pauses {
            guard k.count == 1 else { throw HelperError("pauses maps one punctuation character to seconds") }
            p[Character(k)] = .milliseconds(Int64((try pauses.double(k) * 1000).rounded()))
        }
        await m.setPunctuationPauses(p)
        return NSNull()
    }
    f["set_chunk_policy"] = { a in
        let cases: [String: KokoroAneChunkPolicy] = [
            "sentence_per_chunk": .sentencePerChunk, "packed": .packed, "first_sentence_then_packed": .firstSentenceThenPacked,
        ]
        await m.setChunkPolicy(try a.only("policy").choice("policy", cases))
        return NSNull()
    }
    f["set_english_custom_lexicon"] = { a in
        _ = try a.only("entries")
        guard let entries = a["entries"] as? [String: String] else {
            throw HelperError("entries maps a word to its phonemes")
        }
        await m.setEnglishCustomLexicon(entries)
        return NSNull()
    }
    f["english_phonemes"] = { a in try await m.englishPhonemes(for: try a.only("text").string("text")) }
    f["prepare_english_frontend"] = noArgs {
        try await m.prepareEnglishFrontend()
        return NSNull()
    }
    f["synthesize"] = { a in
        let (t, v, s) = try text(a, "text")
        return try await m.synthesize(text: t, voice: v, speed: s)
    }
    f["synthesize_detailed"] = { a in
        let (t, v, s) = try text(a, "text")
        return try await m.synthesizeDetailed(text: t, voice: v, speed: s)
    }
    f["synthesize_streaming"] = { a in
        let (t, v, s) = try text(a, "text")
        for try await chunk in m.synthesizeStreaming(text: t, voice: v, speed: s) { piece("chunk", chunk) }
        return NSNull()
    }
    f["phonemes"] = { a in try await m.phonemes(for: try a.only("text").string("text")) }
    f["synthesize_from_phonemes"] = { a in
        let (p, v, s) = try text(a, "phonemes")
        return try await m.synthesizeFromPhonemes(p, voice: v, speed: s)
    }
    f["synthesize_from_phonemes_detailed"] = { a in
        let (p, v, s) = try text(a, "phonemes")
        return try await m.synthesizeFromPhonemesDetailed(p, voice: v, speed: s)
    }
    return f
}

/// The multilingual G2P model, which FluidAudio reads from the kokoro
/// repository's root.
let multilingualG2PModelBinding = Binding(
    manager: "MultilingualG2PModel", repos: [.kokoro], functions: ["phonemize", "ensure_models_available"],
    load: { _, config in
        _ = try config.only()
        try await KokoroAneResourceDownloader.ensureMultilingualG2PAssets(progressHandler: progress)
        let m = MultilingualG2PModel.shared(directory: nil)
        try await m.ensureModelsAvailable()
        var f: [String: Fn] = [:]
        f["phonemize"] = { a in
            _ = try a.only("word", "language")
            return try await m.phonemize(
                word: try a.string("word"), language: try a.choice("language", rawCases(MultilingualG2PLanguage.self)))
                as Any
        }
        f["ensure_models_available"] = noArgs {
            try await m.ensureModelsAvailable()
            return NSNull()
        }
        return f
    })

// MARK: Inflect, Paradee

let inflectRepos: [Repo: InflectVariant] = [.inflectMicro: .micro, .inflectNano: .nano]

let inflectManagerBinding = Binding(
    manager: "InflectManager", repos: [.inflectMicro, .inflectNano], functions: ["synthesize", "synthesize_ipa"],
    load: { repo, config in
        _ = try config.only("compute_units", "noise_scale", "speed")
        let m = InflectManager(
            variant: inflectRepos[repo]!, computeUnits: try config.choice("compute_units", computeUnitsCases, .cpuAndGPU),
            noiseScale: try config.float("noise_scale", InflectConstants.defaultNoiseScale),
            speed: try config.float("speed", InflectConstants.defaultSpeed))
        try await m.initialize()
        var f: [String: Fn] = [:]
        f["synthesize"] = { a in
            _ = try a.only("text", "noise_seed")
            return try await m.synthesize(text: try a.string("text"), noiseSeed: try a.uint64("noise_seed", 0))
        }
        f["synthesize_ipa"] = { a in
            _ = try a.only("ipa", "noise_seed")
            return try await m.synthesize(ipa: try a.string("ipa"), noiseSeed: try a.uint64("noise_seed", 0))
        }
        return f
    })

let paradeeRepos: [Repo: (ParadeeVersion, ParadeeVariant)] = [
    .paradeeInt8: (.v10, .int8), .paradeeFp32: (.v10, .fp32), .paradeeV12Int8: (.v12, .int8),
    .paradeeV12Fp32: (.v12, .fp32), .paradeeV13Int8: (.v13, .int8), .paradeeV13Fp32: (.v13, .fp32),
]

let paradeeManagerBinding = Binding(
    manager: "ParadeeManager", repos: Array(paradeeRepos.keys).sorted { $0.rawValue < $1.rawValue },
    functions: ["is_available", "synthesize", "synthesize_phonemes", "phonemes"],
    load: loadParadee)

func loadParadee(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("compute_units")
    let (version, variant) = paradeeRepos[repo]!
    let m = ParadeeManager(
        version: version, variant: variant, computeUnits: try config.choice("compute_units", computeUnitsCases, .cpuOnly))
    try await m.initialize(voices: Set(version.voices))
    try await KokoroAneResourceDownloader.ensureG2PAssets(progressHandler: progress)
    for british in [false, true] {
        guard await KokoroAneResourceDownloader.ensureEnglishLexicon(british: british) != nil else {
            throw HelperError("the \(british ? "British" : "American") English lexicon could not be fetched")
        }
    }
    let voices = rawCases(ParadeeVoice.self)
    var f: [String: Fn] = [:]
    f["is_available"] = noArgs { await m.isAvailable() }
    f["synthesize"] = { a in
        _ = try a.only("text", "voice", "speed", "noise_seed")
        return try await m.synthesize(
            text: try a.string("text"), voice: try a.choice("voice", voices, .afHeart),
            speed: try a.float("speed", ParadeeConstants.defaultSpeed), noiseSeed: try a.uint64("noise_seed", 0))
    }
    f["synthesize_phonemes"] = { a in
        _ = try a.only("phonemes", "voice", "speed", "noise_seed")
        return try await m.synthesize(
            phonemes: try a.string("phonemes"), voice: try a.choice("voice", voices, .afHeart),
            speed: try a.float("speed", ParadeeConstants.defaultSpeed), noiseSeed: try a.uint64("noise_seed", 0))
    }
    f["phonemes"] = { a in
        _ = try a.only("text", "voice")
        return try await m.phonemes(for: try a.string("text"), voice: try a.choice("voice", voices, .afHeart))
    }
    return f
}

// MARK: Supertonic 3

func supertonicEstimator(_ j: JSON) throws -> Supertonic3VectorEstimator {
    let q = rawCases(Supertonic3Quantization.self)
    switch j["vector_estimator"] {
    case nil, is NSNull: return .default
    case let s as String where s == "fp16_dynamic": return .fp16Dynamic
    case let o as JSON where o.count == 1 && (o["dynamic"] is String || o["ane_bucketed"] is String):
        return o["dynamic"] != nil ? .dynamic(try o.choice("dynamic", q)) : .aneBucketed(try o.choice("ane_bucketed", q))
    default: throw HelperError("vector_estimator is fp16_dynamic, {dynamic: int8|int6|int4} or {ane_bucketed: int8|int6|int4}")
    }
}

let supertonic3ManagerBinding = Binding(
    manager: "Supertonic3Manager", repos: [.supertonic3], functions: ["synthesize"], load: loadSupertonic3)

func loadSupertonic3(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("compute_units", "vector_estimator")
    let m = Supertonic3Manager(
        computeUnits: try config.choice("compute_units", computeUnitsCases, .cpuAndNeuralEngine),
        vectorEstimator: try supertonicEstimator(config))
    try await m.initialize()
    var styles: [String: Supertonic3VoiceStyle] = [:]
    for voice in Supertonic3Voice.allCases {
        styles[voice.rawValue] = try await Supertonic3ResourceDownloader.loadVoiceStyle(voice, progressHandler: progress)
    }
    let known = styles
    var f: [String: Fn] = [:]
    // The style is one of the model's voices by name, or a style's values.
    f["synthesize"] = { a in
        _ = try a.only("text", "language", "style", "total_steps", "speed", "silence_duration", "max_chunk_length")
        let style: Supertonic3VoiceStyle
        if let name = a["style"] as? String {
            style = try known[name].orThrow("style is one of \(known.keys.sorted().joined(separator: ", ")) or its values")
        } else {
            let s = try a.object("style")
            _ = try s.only("name", "ttl_values", "ttl_dims", "dp_values", "dp_dims")
            style = Supertonic3VoiceStyle(
                name: try s.string("name"), ttlValues: try s.samples("ttl_values"), ttlDims: try s.ints("ttl_dims"),
                dpValues: try s.samples("dp_values"), dpDims: try s.ints("dp_dims"))
        }
        return try await m.synthesize(
            text: try a.string("text"), language: try a.string("language"), style: style,
            totalSteps: try a.int("total_steps", Supertonic3Constants.defaultTotalSteps),
            speed: try a.float("speed", Supertonic3Constants.defaultSpeed),
            silenceDuration: try a.float("silence_duration", Supertonic3Constants.defaultSilenceDuration),
            maxChunkLength: try a.optInt("max_chunk_length"))
    }
    return f
}

// MARK: NeuTTS, Chatterbox

let neuTtsManagerBinding = Binding(
    manager: "NeuTtsManager", repos: [.neuTts], functions: ["synthesize"],
    load: { _, config in
        _ = try config.only()
        let m = NeuTtsManager()
        try await m.initialize(progressHandler: progress)
        return [
            "synthesize": { a in
                _ = try a.only("text", "speaker", "emotion", "temperature", "top_k", "seed")
                return try await m.synthesize(
                    text: try a.string("text"), speaker: try a.string("speaker", NeuTtsConstants.defaultSpeaker),
                    emotion: try a.string("emotion", NeuTtsConstants.defaultEmotion),
                    temperature: try a.float("temperature", NeuTtsConstants.temperature),
                    topK: try a.int("top_k", NeuTtsConstants.topK), seed: try seed(a))
            }
        ]
    })

let chatterboxManagerBinding = Binding(
    manager: "ChatterboxManager", repos: [.chatterbox], functions: ["synthesize"],
    load: { _, config in
        _ = try config.only()
        let m = ChatterboxManager()
        try await m.initialize(progressHandler: progress)
        return [
            "synthesize": { a in
                _ = try a.only("text", "language", "cfg_weight", "temperature", "repetition_penalty", "min_p", "top_p", "seed")
                return try await m.synthesize(
                    text: try a.string("text"), language: try a.string("language", ChatterboxConstants.defaultLanguage),
                    cfgWeight: try a.float("cfg_weight", ChatterboxConstants.cfgWeight),
                    temperature: try a.float("temperature", ChatterboxConstants.temperature),
                    repetitionPenalty: try a.float("repetition_penalty", ChatterboxConstants.repetitionPenalty),
                    minP: try a.float("min_p", ChatterboxConstants.minP), topP: try a.float("top_p", ChatterboxConstants.topP),
                    seed: try seed(a))
            }
        ]
    })

let chatterboxNanoManagerBinding = Binding(
    manager: "ChatterboxNanoManager", repos: [.chatterboxNano], functions: ["synthesize"],
    load: { _, config in
        _ = try config.only("output_capacity")
        let m = ChatterboxNanoManager(
            outputCapacity: try config.choice("output_capacity", rawCases(ChatterboxNanoOutputCapacity.self), .standard))
        try await m.initialize(progressHandler: progress)
        return [
            "synthesize": { a in
                _ = try a.only("text", "temperature", "top_k", "top_p", "repetition_penalty", "seed")
                return try await m.synthesize(
                    text: try a.string("text"), temperature: try a.float("temperature", ChatterboxNanoConstants.temperature),
                    topK: try a.int("top_k", ChatterboxNanoConstants.topK),
                    topP: try a.float("top_p", ChatterboxNanoConstants.topP),
                    repetitionPenalty: try a.float("repetition_penalty", ChatterboxNanoConstants.repetitionPenalty),
                    seed: try seed(a))
            }
        ]
    })

// MARK: Pocket TTS (small packs)

/// Audio frames of a session, collected as they come; session_frames
/// returns those since the last call.
actor FrameBuffer {
    var items: [PocketTtsSynthesizer.AudioFrame] = []
    var done = false
    var failure: String?
    func add(_ f: PocketTtsSynthesizer.AudioFrame) { items.append(f) }
    func end(_ error: Error?) {
        done = true
        failure = error.map { "\($0)" }
    }
    func drain() -> JSON {
        defer { items = [] }
        var r: JSON = ["frames": items, "finished": done]
        if let failure { r["error"] = failure }
        return r
    }
}

struct SmallSession {
    let session: PocketTtsSmallSession
    let frames: FrameBuffer
}

let pocketTtsSmallManagerBinding = Binding(
    manager: "PocketTtsSmallManager", repos: [.pocketTts],
    functions: [
        "set_default_voice", "available_voices", "make_session", "session_enqueue", "session_finish", "session_cancel",
        "session_frames", "synthesize_streaming", "synthesize", "synthesize_samples", "release",
    ],
    load: loadPocketTtsSmall)

func loadPocketTtsSmall(_ repo: Repo, _ config: JSON) async throws -> [String: Fn] {
    _ = try config.only("model", "default_voice", "compute_units", "mimi_precision")
    let m = PocketTtsSmallManager(
        model: try config.choice("model", rawCases(PocketTtsSmallModel.self), .english7m),
        defaultVoice: try config.optString("default_voice"),
        computeUnits: try config.choice("compute_units", computeUnitsCases, .cpuAndNeuralEngine),
        mimiPrecision: try config.choice("mimi_precision", rawCases(PocketTtsSmallMimiPrecision.self), .fp32))
    try await m.initialize(progressHandler: progress)
    func voice(_ a: JSON) throws -> (String?, Float?, UInt64?) {
        (try a.optString("voice"), try a.optFloat("temperature"), try a.optUInt64("seed"))
    }
    var f: [String: Fn] = [:]
    f["set_default_voice"] = { a in
        await m.setDefaultVoice(try a.only("voice").string("voice"))
        return NSNull()
    }
    f["available_voices"] = noArgs { try await m.availableVoices() }
    f["make_session"] = { a in
        _ = try a.only("voice", "temperature", "seed")
        let (v, t, s) = try voice(a)
        let session = try await m.makeSession(voice: v, temperature: t, seed: s)
        let buffer = FrameBuffer()
        Task {
            do {
                for try await frame in session.frames { await buffer.add(frame) }
                await buffer.end(nil)
            } catch { await buffer.end(error) }
        }
        return ["session": await handles.add(SmallSession(session: session, frames: buffer))]
    }
    f["session_enqueue"] = { a in
        _ = try a.only("session", "text")
        try await handle(a, "session", as: SmallSession.self).session.enqueue(try a.string("text"))
        return NSNull()
    }
    f["session_finish"] = { a in
        try await handle(try a.only("session"), "session", as: SmallSession.self).session.finish()
        return NSNull()
    }
    f["session_cancel"] = { a in
        await (try await handle(try a.only("session"), "session", as: SmallSession.self)).session.cancel()
        return NSNull()
    }
    f["session_frames"] = { a in await (try await handle(try a.only("session"), "session", as: SmallSession.self)).frames.drain() }
    f["synthesize_streaming"] = { a in
        _ = try a.only("text", "voice", "temperature", "seed")
        let (v, t, s) = try voice(a)
        for try await frame in try await m.synthesizeStreaming(text: try a.string("text"), voice: v, temperature: t, seed: s) {
            piece("frame", frame)
        }
        return NSNull()
    }
    f["synthesize"] = { a in
        _ = try a.only("text", "voice", "temperature", "seed", "de_ess")
        let (v, t, s) = try voice(a)
        return try await m.synthesize(
            text: try a.string("text"), voice: v, temperature: t, seed: s, deEss: try a.bool("de_ess", true))
    }
    f["synthesize_samples"] = { a in
        _ = try a.only("text", "voice", "temperature", "seed", "de_ess")
        let (v, t, s) = try voice(a)
        return try await m.synthesizeSamples(
            text: try a.string("text"), voice: v, temperature: t, seed: s, deEss: try a.bool("de_ess", true))
    }
    f["release"] = releaseFn()
    return f
}

// MARK: StyleTTS 2

/// The variants that read the reference audio from a file take the file's
/// bytes instead: the helper writes them to a file of its own for the call.
let styleTTS2ManagerBinding = Binding(
    manager: "StyleTTS2Manager", repos: [.styletts2],
    functions: [
        "synthesize_text_reference_audio", "synthesize_ipa_reference_audio", "synthesize_tokens_reference_audio",
        "synthesize_tokens_reference_mel", "reference_mel",
    ],
    load: { _, config in
        _ = try config.only("compute_units")
        let m = StyleTTS2Manager(computeUnits: try config.choice("compute_units", computeUnitsCases, .cpuAndNeuralEngine))
        try await m.initialize()
        let dir = try await StyleTTS2ResourceDownloader.ensureDefaultModels(progressHandler: progress)
        for t in StyleTTS2Constants.bucketTokenSizes { try await StyleTTS2ResourceDownloader.ensureBucket(forT: t, in: dir) }
        func blend(_ a: JSON) throws -> (Float, Float, UInt64) {
            (try a.float("alpha", StyleTTS2Constants.defaultAlpha), try a.float("beta", StyleTTS2Constants.defaultBeta),
             try a.uint64("noise_seed", 0))
        }
        return [
            "synthesize_text_reference_audio": { a in
                _ = try a.only("text", "reference_audio", "alpha", "beta", "noise_seed")
                let (alpha, beta, seed) = try blend(a)
                let text = try a.string("text")
                return try await withAudioFile(a, "reference_audio") {
                    try await m.synthesize(text: text, referenceAudioURL: $0, alpha: alpha, beta: beta, noiseSeed: seed)
                }
            },
            "synthesize_ipa_reference_audio": { a in
                _ = try a.only("ipa", "reference_audio", "alpha", "beta", "noise_seed")
                let (alpha, beta, seed) = try blend(a)
                let ipa = try a.string("ipa")
                return try await withAudioFile(a, "reference_audio") {
                    try await m.synthesize(ipa: ipa, referenceAudioURL: $0, alpha: alpha, beta: beta, noiseSeed: seed)
                }
            },
            "synthesize_tokens_reference_audio": { a in
                _ = try a.only("token_ids", "reference_audio", "alpha", "beta", "noise_seed")
                let (alpha, beta, seed) = try blend(a)
                let ids = try a.ints("token_ids").map(Int32.init)
                return try await withAudioFile(a, "reference_audio") {
                    try await m.synthesize(tokenIds: ids, referenceAudioURL: $0, alpha: alpha, beta: beta, noiseSeed: seed)
                }
            },
            "synthesize_tokens_reference_mel": { a in
                _ = try a.only("token_ids", "reference_mel", "reference_mel_frames", "alpha", "beta", "noise_seed")
                let (alpha, beta, seed) = try blend(a)
                return try await m.synthesize(
                    tokenIds: try a.ints("token_ids").map(Int32.init), referenceMel: try a.samples("reference_mel"),
                    referenceMelFrames: try a.int("reference_mel_frames"), alpha: alpha, beta: beta, noiseSeed: seed)
            },
            "reference_mel": { a in
                _ = try a.only("reference_audio")
                let (mel, frames) = try await withAudioFile(a, "reference_audio") { try await m.referenceMel(from: $0) }
                return ["mel": mel, "frames": frames] as JSON
            },
        ]
    })

// MARK: LuxTTS

/// LuxTTS clones the voice of a prompt clip, which it reads from a file: the
/// app sends the clip's bytes, and the helper writes them to a file of its own
/// for the call.
let luxTtsManagerBinding = Binding(
    manager: "LuxTtsManager", repos: [.luxtts],
    functions: ["is_available", "synthesize_text", "synthesize_phonemes", "synthesize_token_ids", "english_g2p_phonemize"],
    load: { _, config in
        _ = try config.only("compute_units", "variant")
        let m = LuxTtsManager(
            variant: try config.string("variant", ModelNames.LuxTts.defaultVariant),
            computeUnitsOverride: try config.optChoice("compute_units", computeUnitsCases))
        try await m.initialize(progressHandler: progress)
        func voice(_ a: JSON) throws -> (Float, UInt64, Int) {
            (try a.float("speed", LuxTtsConstants.defaultSpeed), try a.uint64("seed", LuxTtsConstants.defaultSeed),
             try a.int("max_redraws", LuxTtsConstants.spuriousPauseRetries))
        }
        var f: [String: Fn] = [:]
        f["is_available"] = noArgs { await m.isAvailable }
        f["synthesize_text"] = { a in
            _ = try a.only("text", "prompt_audio", "prompt_text", "speed", "seed", "max_redraws")
            let (speed, seed, redraws) = try voice(a)
            let text = try a.string("text"), promptText = try a.string("prompt_text")
            return try await withAudioFile(a, "prompt_audio") {
                try await m.synthesize(
                    text: text, promptAudio: $0, promptText: promptText, speed: speed, seed: seed, maxRedraws: redraws)
            }
        }
        f["synthesize_phonemes"] = { a in
            _ = try a.only("phonemes", "prompt_audio", "prompt_phonemes", "speed", "seed", "max_redraws", "extra_pause_allowance")
            let (speed, seed, redraws) = try voice(a)
            let phonemes = try a.string("phonemes"), promptPhonemes = try a.string("prompt_phonemes")
            let extra = try a.int("extra_pause_allowance", 0)
            return try await withAudioFile(a, "prompt_audio") {
                try await m.synthesize(
                    phonemes: phonemes, promptAudio: $0, promptPhonemes: promptPhonemes, speed: speed, seed: seed,
                    maxRedraws: redraws, extraPauseAllowance: extra)
            }
        }
        f["synthesize_token_ids"] = { a in
            _ = try a.only("token_ids", "prompt_audio", "prompt_token_ids", "speed", "seed", "max_redraws", "extra_pause_allowance")
            let (speed, seed, redraws) = try voice(a)
            let ids = try a.ints("token_ids"), promptIds = try a.ints("prompt_token_ids")
            let extra = try a.int("extra_pause_allowance", 0)
            return try await withAudioFile(a, "prompt_audio") {
                try await m.synthesize(
                    tokenIds: ids, promptAudio: $0, promptTokenIds: promptIds, speed: speed, seed: seed,
                    maxRedraws: redraws, extraPauseAllowance: extra)
            }
        }
        f["english_g2p_phonemize"] = { a in try await m.englishG2p().phonemize(text: try a.only("text").string("text")) }
        return f
    })

let ttsBindings: [Binding] = [
    kokoroAneManagerBinding, multilingualG2PModelBinding, inflectManagerBinding, paradeeManagerBinding,
    supertonic3ManagerBinding, neuTtsManagerBinding, chatterboxManagerBinding, chatterboxNanoManagerBinding,
    pocketTtsSmallManagerBinding, styleTTS2ManagerBinding, luxTtsManagerBinding,
]
