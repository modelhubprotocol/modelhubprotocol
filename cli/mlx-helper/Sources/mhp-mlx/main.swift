// mhp-mlx: the mlx-swift-lm runtime of the mhp reference hub.
//
//   mhp-mlx version                  mlx-swift-lm's version
//   mhp-mlx check <dir>              loads the model with each of mlx-swift-lm's model
//                                    libraries; one line {"loaded": [...], "errors": {...}}
//   mhp-mlx serve <dir> <library>    loads it with that library, writes {"ready": true},
//                                    then reads {"function": ..., "arguments": {...}} lines
//                                    and answers with {"piece": ...} lines and one
//                                    {"result": ...} or {"error": "..."} line
//
// The functions are mlx-swift-lm's own; the helper turns JSON into their
// arguments and their results into JSON, and adds no prompt and reads no answer.
// Images, video frames and audio travel in the request, never as paths.

import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXEmbedders
import MLXLLM
import MLXLMCommon
import MLXRerankers
import MLXVLM
import Tokenizers

/// The version of mlx-swift-lm this helper is built with: Package.swift's pin.
let mlxSwiftLMVersion = "3.33.0"

/// The helper's answers go to the hub on the stdout it was started with. Its
/// libraries' own writes to stdout (Core ML's runtime prints exceptions there)
/// go to stderr instead, so every line the hub reads is the helper's.
let answers: FileHandle = {
    let fd = dup(STDOUT_FILENO)
    dup2(STDERR_FILENO, STDOUT_FILENO)
    return FileHandle(fileDescriptor: fd, closeOnDealloc: true)
}()

let libraries = ["MLXLLM", "MLXVLM", "MLXEmbedders", "MLXRerankers"]

func emit(_ object: Any) {
    var data =
        (try? JSONSerialization.data(withJSONObject: object, options: [.fragmentsAllowed]))
        ?? Data(#"{"error":"unencodable output"}"#.utf8)
    data.append(0x0A)
    answers.write(data)
}

struct HelperError: Error, CustomStringConvertible {
    let description: String
    init(_ d: String) { description = d }
}

/// Adapts the swift-transformers tokenizer to the protocol mlx-swift-lm loads
/// models with.
struct TransformersTokenizerLoader: MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        TransformersTokenizer(upstream: try await AutoTokenizer.from(modelFolder: directory))
    }
}

struct TransformersTokenizer: MLXLMCommon.Tokenizer {
    let upstream: any Tokenizers.Tokenizer

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

/// `withError`, except that when `body` throws after an MLX error, the MLX error
/// is thrown: a later error is only its consequence.
func withMLXError<R>(_ body: (ErrorBox) async throws -> R) async throws -> R {
    try await withError { mlxError in
        do {
            return try await body(mlxError)
        } catch {
            try mlxError.check()
            throw error
        }
    }
}

// ---- JSON in ----

typealias JSON = [String: Any]

/// A JSON value as the Sendable values mlx-swift-lm takes for tools and context.
func sendable(_ v: Any) -> any Sendable {
    switch v {
    case let d as [String: Any]: return d.mapValues(sendable) as [String: any Sendable]
    case let a as [Any]: return a.map(sendable) as [any Sendable]
    case let s as String: return s
    case let n as NSNumber:
        if CFGetTypeID(n) == CFBooleanGetTypeID() { return n.boolValue }
        if n.doubleValue.rounded() == n.doubleValue && abs(n.doubleValue) < 1e15 { return n.intValue }
        return n.doubleValue
    default: return String(describing: v)
    }
}

func int(_ j: JSON, _ k: String) -> Int? { (j[k] as? NSNumber)?.intValue }
func float(_ j: JSON, _ k: String) -> Float? { (j[k] as? NSNumber)?.floatValue }
func bool(_ j: JSON, _ k: String) -> Bool? { (j[k] as? NSNumber)?.boolValue }

func data(_ v: Any?, _ what: String) throws -> Data {
    guard let s = v as? String, let d = Data(base64Encoded: s) else {
        throw HelperError("\(what) must be base64 data")
    }
    return d
}

/// An image: base64 data, or {"data": base64, "label": "..."}.
func image(_ v: Any?) throws -> UserInput.Image {
    var label: String? = nil
    var raw = v
    if let o = v as? JSON {
        raw = o["data"]
        label = o["label"] as? String
    }
    let d = try data(raw, "an image")
    guard let ci = CIImage(data: d) else { throw HelperError("an image could not be decoded") }
    return UserInput.Image(source: .ciImage(ci), label: label)
}

/// Audio as float32 little-endian samples, base64.
func audio(_ v: Any?) throws -> UserInput.Audio {
    let d = try data(v, "audio")
    let samples = d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    return .array(MLXArray(samples))
}

/// A video as frames: [{"image": base64, "time": seconds}].
func video(_ v: Any?) throws -> UserInput.Video {
    guard let frames = v as? [JSON] else { throw HelperError("a video is an array of frames") }
    return .frames(
        try frames.map {
            UserInput.VideoFrame(
                image: try image($0["image"]),
                timeStamp: CMTime(seconds: ($0["time"] as? NSNumber)?.doubleValue ?? 0, preferredTimescale: 600))
        })
}

func message(_ m: JSON) throws -> Chat.Message {
    guard let roleName = m["role"] as? String, let role = Chat.Message.Role(rawValue: roleName) else {
        throw HelperError("a message needs a role: system, user, assistant or tool")
    }
    let content = m["content"] as? String ?? ""
    let images = try (m["images"] as? [Any] ?? []).map(image)
    let videos = try (m["videos"] as? [Any] ?? []).map(video)
    let audios = try (m["audios"] as? [Any] ?? []).map(audio)
    switch role {
    case .tool:
        return .tool(content, id: m["tool_call_id"] as? String, name: m["name"] as? String)
    case .assistant:
        let calls = try (m["tool_calls"] as? [Any]).map {
            try JSONDecoder().decode([ToolCall].self, from: JSONSerialization.data(withJSONObject: $0))
        }
        return .assistant(content, images: images, videos: videos, toolCalls: calls)
    default:
        return Chat.Message(role: role, content: content, images: images, videos: videos, audios: audios)
    }
}

func tools(_ a: JSON) -> [[String: any Sendable]]? {
    (a["tools"] as? [Any])?.map { sendable($0) as? [String: any Sendable] ?? [:] }
}

/// UserInput from {"chat": [...]} (Chat.Message), {"messages": [...]} (the
/// model's own message dictionaries) or {"prompt": "..."}, with images,
/// videos, audios, tools, additional_context and processing.
func userInput(_ a: JSON) throws -> UserInput {
    let context = (a["additional_context"] as? JSON).map { $0.mapValues(sendable) }
    let images = try (a["images"] as? [Any] ?? []).map(image)
    let videos = try (a["videos"] as? [Any] ?? []).map(video)
    let audios = try (a["audios"] as? [Any] ?? []).map(audio)
    var input: UserInput
    if let chat = a["chat"] as? [JSON] {
        input = UserInput(chat: try chat.map(message), tools: tools(a), additionalContext: context)
    } else if let messages = a["messages"] as? [JSON] {
        input = UserInput(
            messages: messages.map { $0.mapValues(sendable) }, images: images, videos: videos, audios: audios,
            tools: tools(a), additionalContext: context)
    } else if let prompt = a["prompt"] as? String {
        input = UserInput(
            prompt: prompt, images: images, videos: videos, audios: audios, tools: tools(a), additionalContext: context)
    } else {
        throw HelperError("generate takes chat, messages or prompt")
    }
    if let p = a["processing"] as? JSON {
        if let r = p["resize"] as? [NSNumber] {
            guard r.count == 2 else { throw HelperError("processing.resize is [width, height]") }
            input.processing.resize = CGSize(width: r[0].doubleValue, height: r[1].doubleValue)
        }
        if let v = int(p, "min_pixels") { input.processing.minPixels = v }
        if let v = int(p, "max_pixels") { input.processing.maxPixels = v }
        if let v = p["video"] as? JSON {
            if let n = int(v, "target_frames") { input.processing.video.targetFrames = n }
            if let f = (v["target_frames_per_second"] as? NSNumber)?.doubleValue {
                input.processing.video.targetFramesPerSecond = f
            }
        }
        if let au = p["audio"] as? JSON {
            if let r = (au["sample_rate"] as? NSNumber)?.doubleValue { input.processing.audio.sampleRate = r }
            if let c = int(au, "channels") { input.processing.audio.channels = c }
            switch au["audio_format"] as? String {
            case nil, "linear_pcm": break
            default: throw HelperError("processing.audio.audio_format is linear_pcm")
            }
        }
    }
    return input
}

func oneOf<T>(_ v: Any?, _ what: String, _ cases: [String: T]) throws -> T? {
    guard let v else { return nil }
    guard let s = v as? String, let c = cases[s] else {
        throw HelperError("\(what) is one of \(cases.keys.sorted().joined(separator: ", "))")
    }
    return c
}

/// A tagged value: "name" or {"name": {...}}.
func tagged(_ v: Any?) -> (String, JSON)? {
    if let s = v as? String { return (s, [:]) }
    if let o = v as? JSON, o.count == 1, let (k, x) = o.first { return (k, x as? JSON ?? [:]) }
    return nil
}

func kvCache(_ j: JSON) throws -> KVCacheConfiguration {
    var c = KVCacheConfiguration()
    if let cap = j["capacity"] as? JSON {
        guard let max = int(cap, "max_tokens") else { throw HelperError("kv_cache.capacity needs max_tokens") }
        c.capacity = try .init(maxTokens: max, preservedPrefixTokens: int(cap, "preserved_prefix_tokens") ?? 4)
    }
    if let r = j["rewind"] as? JSON {
        guard let max = int(r, "max_tokens") else { throw HelperError("kv_cache.rewind needs max_tokens") }
        c.rewind = try .init(maxTokens: max)
    }
    if let v = try oneOf(
        j["compatibility"], "kv_cache.compatibility",
        ["allow_partial": KVCacheConfiguration.CompatibilityPolicy.allowPartial,
         "require_at_least_one_layer": .requireAtLeastOneLayer, "require_all_layers": .requireAllLayers])
    {
        c.compatibility = v
    }
    if let raw = j["strategy"] {
        guard let (name, o) = tagged(raw) else { throw HelperError("kv_cache.strategy is a name or {name: {...}}") }
        let start = int(o, "compression_start") ?? 0
        switch name {
        case "full_precision":
            c.strategy = .fullPrecision
        case "affine":
            guard let bits = int(o, "bits") else { throw HelperError("kv_cache.strategy.affine needs bits") }
            c.strategy = .affine(try .init(bits: bits, groupSize: int(o, "group_size") ?? 64, compressionStart: start))
        case "turbo_quant":
            let keys: [String: TurboQuantKVCacheConfiguration.KeyPrecision] = [
                "fp16": .fp16, "two_bit": .twoBit, "three_bit": .threeBit, "four_bit": .fourBit,
                "affine_eight_bit": .affineEightBit,
            ]
            let values: [String: TurboQuantKVCacheConfiguration.ValuePrecision] = [
                "two_bit": .twoBit, "three_bit": .threeBit, "four_bit": .fourBit,
            ]
            guard let k = try oneOf(o["key_precision"], "turbo_quant.key_precision", keys),
                let v = try oneOf(o["value_precision"], "turbo_quant.value_precision", values)
            else { throw HelperError("kv_cache.strategy.turbo_quant needs key_precision and value_precision") }
            c.strategy = .turboQuant(try .init(keyPrecision: k, valuePrecision: v, compressionStart: start))
        case "variance_normalized":
            c.strategy = .varianceNormalized(
                try .init(
                    keyBits: int(o, "key_bits") ?? 4, valueBits: int(o, "value_bits") ?? 2,
                    tileSize: int(o, "tile_size") ?? 128, sinkhornIterations: int(o, "sinkhorn_iterations") ?? 8,
                    compressionStart: start))
        default:
            throw HelperError("kv_cache.strategy is full_precision, affine, turbo_quant or variance_normalized")
        }
    }
    return c
}

func diffusion(_ j: JSON) throws -> BlockDiffusionParameters {
    var d = BlockDiffusionParameters()
    if let t = float(j, "temperature") { d.temperature = t }
    if let raw = j["sampler"] {
        switch tagged(raw) {
        case ("entropy_bound", _)?: d.sampler = .entropyBound
        case ("confidence_threshold", let o)?: d.sampler = .confidenceThreshold(threshold: float(o, "threshold") ?? 0.9)
        default: throw HelperError("diffusion.sampler is entropy_bound or {confidence_threshold: {threshold}}")
        }
    }
    if let raw = j["canvas"] {
        switch tagged(raw) {
        case ("full", _)?: d.canvas = .full
        case ("adaptive", let o)?:
            d.canvas = .adaptive(minimumLength: int(o, "minimum_length"), maximumLength: int(o, "maximum_length"))
        default: throw HelperError("diffusion.canvas is full or {adaptive: {minimum_length, maximum_length}}")
        }
    }
    return d
}

/// GenerateParameters, every field by its own name in snake case. The
/// prefill's progress and prefix callbacks, when asked for, come back as
/// pieces.
func parameters(_ a: JSON) throws -> GenerateParameters {
    var p = GenerateParameters()
    guard let j = a["parameters"] as? JSON else { return p }
    if let v = int(j, "max_tokens") { p.maxTokens = v }
    if let v = int(j, "max_kv_size") { p.maxKVSize = v }
    if let v = int(j, "kv_bits") { p.kvBits = v }
    if let v = int(j, "kv_group_size") { p.kvGroupSize = v }
    if let v = int(j, "quantized_kv_start") { p.quantizedKVStart = v }
    if let v = j["kv_scheme"] as? String { p.kvScheme = v }
    if let v = j["kv_cache"] as? JSON { p.kvCache = try kvCache(v) }
    if let v = float(j, "temperature") { p.temperature = v }
    if let v = float(j, "top_p") { p.topP = v }
    if let v = int(j, "top_k") { p.topK = v }
    if let v = float(j, "min_p") { p.minP = v }
    if let v = int(j, "log_probabilities") { p.logProbabilities = v }
    if let v = (j["seed"] as? NSNumber)?.uint64Value { p.seed = v }
    if let v = float(j, "repetition_penalty") { p.repetitionPenalty = v }
    if let v = int(j, "repetition_context_size") { p.repetitionContextSize = v }
    if let v = float(j, "presence_penalty") { p.presencePenalty = v }
    if let v = int(j, "presence_context_size") { p.presenceContextSize = v }
    if let v = float(j, "frequency_penalty") { p.frequencyPenalty = v }
    if let v = int(j, "frequency_context_size") { p.frequencyContextSize = v }
    if let pre = j["prefill"] as? JSON {
        if let v = int(pre, "step_size") { p.prefill.stepSize = v }
        if let v = try oneOf(
            pre["chunking"], "prefill.chunking",
            ["balanced": PrefillParameters.Chunking.balanced, "remainder": .remainder, "unchunked": .unchunked])
        {
            p.prefill.chunking = v
        }
        if bool(pre, "progress") == true {
            p.prefill.progress = { processed, total in
                emit(["piece": ["prefill_progress": ["processed": processed, "total": total]]])
            }
        }
        if bool(pre, "prefix") == true {
            p.prefill.prefix = { positions in emit(["piece": ["prefill_prefix": ["positions": positions]]]) }
        }
    }
    if let t = j["tool_call_policy"] as? JSON {
        if let v = try oneOf(
            t["recovery"], "tool_call_policy.recovery",
            Dictionary(uniqueKeysWithValues: ToolCallRecoveryPolicy.allCases.map { ($0.rawValue, $0) }))
        {
            p.toolCallPolicy.recovery = v
        }
        if let v = try oneOf(
            t["validation"], "tool_call_policy.validation",
            Dictionary(uniqueKeysWithValues: ToolCallValidationPolicy.allCases.map { ($0.rawValue, $0) }))
        {
            p.toolCallPolicy.validation = v
        }
    }
    if let v = j["diffusion"] as? JSON { p.diffusion = try diffusion(v) }
    return p
}

// ---- JSON out ----

func encodable<T: Encodable>(_ v: T) -> Any {
    guard let d = try? JSONEncoder().encode(v), let o = try? JSONSerialization.jsonObject(with: d, options: [.fragmentsAllowed])
    else { return String(describing: v) }
    return o
}

func info(_ i: GenerateCompletionInfo) -> JSON {
    var o: JSON = [
        "prompt_token_count": i.promptTokenCount, "generation_token_count": i.generationTokenCount,
        "evicted_token_count": i.evictedTokenCount, "prompt_time": i.promptTime,
        "generate_time": i.generateTime, "stop_reason": String(describing: i.stopReason),
    ]
    if let v = i.reasoningTokenCount { o["reasoning_token_count"] = v }
    if let v = i.answerTokenCount { o["answer_token_count"] = v }
    if let v = i.proposedDraftTokens { o["proposed_draft_tokens"] = v }
    if let v = i.acceptedDraftTokens { o["accepted_draft_tokens"] = v }
    if let v = i.passthroughReason { o["passthrough_reason"] = v }
    return o
}

// ---- the libraries ----

/// A served library: its functions by name. The helper serves these and no
/// others, and `mhp-mlx libraries` lists them, so the hub keeps no list.
protocol Served {
    static var functions: [String: (Self, JSON) async throws -> Any] { get }
}

extension Served {
    func call(_ function: String, _ a: JSON) async throws -> Any {
        guard let f = Self.functions[function] else { throw HelperError("unknown function \(function)") }
        return try await f(self, a)
    }
}

/// MLXLLM and MLXVLM: a ModelContainer.
struct LanguageModelServed: Served {
    let container: ModelContainer

    static let functions: [String: (Self, JSON) async throws -> Any] = [
        "generate": { try await $0.run($1, tokens: false) },
        "generate_tokens": { try await $0.run($1, tokens: true) },
        "encode": { try await $0.encode($1) },
        "decode": { try await $0.decode($1) },
        "apply_chat_template": { try await $0.applyChatTemplate($1) },
    ]

    /// generate, or generate_tokens when tokens is true.
    func run(_ a: JSON, tokens: Bool) async throws -> Any {
        // The arguments cross into the container as bytes: UserInput is not Sendable.
        let encoded = try JSONSerialization.data(withJSONObject: a)
        _ = try userInput(a)
        _ = try parameters(a)
        return try await container.perform { context in
            try await withMLXError { error in
                defer { Memory.clearCache() }
                let a = try JSONSerialization.jsonObject(with: encoded) as? JSON ?? [:]
                let params = try parameters(a)
                let prepared = try await context.processor.prepare(input: try userInput(a))
                try error.check()
                var last: Any = NSNull()
                if tokens {
                    for await event in try generateTokens(
                        input: prepared, parameters: params, context: context,
                        includeStopToken: bool(a, "include_stop_token") ?? false) {
                        switch event {
                        case .token(let t): emit(["piece": ["token": t]])
                        case .info(let i): last = info(i)
                        }
                    }
                } else {
                    for await event in try generate(input: prepared, parameters: params, context: context, tools: tools(a)) {
                        switch event {
                        case .chunk(let s): emit(["piece": ["chunk": s]])
                        case .reasoning(let s): emit(["piece": ["reasoning": s]])
                        case .toolCall(let c): emit(["piece": ["tool_call": encodable(c)]])
                        case .rejectedToolCall(let r): emit(["piece": ["rejected_tool_call": encodable(r)]])
                        case .steering(let s): emit(["piece": ["steering": String(describing: s)]])
                        case .info(let i): last = info(i)
                        }
                    }
                }
                try error.check()
                return ["info": last] as JSON
            }
        }
    }

    func encode(_ a: JSON) async throws -> Any {
        guard let text = a["text"] as? String else { throw HelperError("encode takes text") }
        let special = bool(a, "add_special_tokens") ?? true
        return await container.perform { ["tokens": $0.tokenizer.encode(text: text, addSpecialTokens: special)] }
    }

    func decode(_ a: JSON) async throws -> Any {
        guard let ids = a["tokens"] as? [NSNumber] else { throw HelperError("decode takes tokens") }
        let skip = bool(a, "skip_special_tokens") ?? false
        return await container.perform {
            ["text": $0.tokenizer.decode(tokenIds: ids.map(\.intValue), skipSpecialTokens: skip)]
        }
    }

    func applyChatTemplate(_ a: JSON) async throws -> Any {
        guard let messages = a["messages"] as? [Any] else { throw HelperError("apply_chat_template takes messages") }
        let ms = messages.map { sendable($0) as? [String: any Sendable] ?? [:] }
        let tools = (a["tools"] as? [Any])?.map { sendable($0) as? [String: any Sendable] ?? [:] }
        let context = (a["additional_context"] as? JSON).map { $0.mapValues(sendable) }
        return try await container.perform {
            ["tokens": try $0.tokenizer.applyChatTemplate(messages: ms, tools: tools, additionalContext: context)]
        }
    }
}

func matrix(_ v: Any?, _ what: String) throws -> [[Int]] {
    guard let rows = v as? [[NSNumber]], !rows.isEmpty, rows.allSatisfy({ $0.count == rows[0].count }) else {
        throw HelperError("\(what) is an array of equal-length arrays of integers")
    }
    return rows.map { $0.map(\.intValue) }
}

/// MLXEmbedders: the model's forward pass and its pooling.
struct EmbedderServed: Served {
    let container: EmbedderModelContainer

    static let functions: [String: (Self, JSON) async throws -> Any] = [
        "embed": { try await $0.embed($1) },
        "encode": { try await $0.encode($1) },
        "decode": { try await $0.decode($1) },
    ]

    func embed(_ a: JSON) async throws -> Any {
        let ids = try matrix(a["input_ids"], "input_ids")
        let mask = try a["attention_mask"].map { try matrix($0, "attention_mask") }
        let types = try a["token_type_ids"].map { try matrix($0, "token_type_ids") }
        let positions = try a["position_ids"].map { try matrix($0, "position_ids") }
        let normalize = bool(a, "normalize") ?? false
        let layerNorm = bool(a, "apply_layer_norm") ?? false
        return try await container.perform { context -> JSON in
            try await withMLXError { error in
                defer { Memory.clearCache() }
                let arr = { (m: [[Int]]) in stacked(m.map { MLXArray($0) }) }
                let maskArray = mask.map { stacked($0.map { MLXArray($0.map { $0 != 0 }) }) }
                let out = context.model(
                    arr(ids), positionIds: positions.map(arr), tokenTypeIds: types.map(arr),
                    attentionMask: maskArray)
                let pooled = context.pooling(out, mask: maskArray, normalize: normalize, applyLayerNorm: layerNorm)
                pooled.eval()
                try error.check()
                return ["embeddings": pooled.map { $0.asArray(Float.self) }]
            }
        }
    }

    func encode(_ a: JSON) async throws -> Any {
        guard let text = a["text"] as? String else { throw HelperError("encode takes text") }
        let special = bool(a, "add_special_tokens") ?? true
        return await container.perform { ["tokens": $0.tokenizer.encode(text: text, addSpecialTokens: special)] }
    }

    func decode(_ a: JSON) async throws -> Any {
        guard let ids = a["tokens"] as? [NSNumber] else { throw HelperError("decode takes tokens") }
        let skip = bool(a, "skip_special_tokens") ?? false
        return await container.perform {
            ["text": $0.tokenizer.decode(tokenIds: ids.map(\.intValue), skipSpecialTokens: skip)]
        }
    }
}

/// MLXRerankers: RerankerContainer's scores and rerank.
struct RerankerServed: Served {
    let container: RerankerContainer

    func options(_ a: JSON) throws -> RerankExecutionOptions {
        var o = RerankExecutionOptions()
        guard let j = a["options"] as? JSON else { return o }
        if let v = int(j, "max_batch_size") { o.maxBatchSize = v }
        if let v = int(j, "max_batch_tokens") { o.maxBatchTokens = v }
        if let v = int(j, "prefill_step_size") { o.prefillStepSize = v }
        switch j["truncation"] as? String {
        case nil: break
        case "truncate": o.truncation = .truncate
        case "error": o.truncation = .error
        default: throw HelperError("options.truncation is truncate or error")
        }
        return o
    }

    func response(_ r: RerankResponse) -> JSON {
        [
            "model_id": r.modelID, "score_kind": String(describing: r.scoreKind),
            "results": r.results.map { ["index": $0.index, "score": $0.score] },
        ]
    }

    static let functions: [String: (Self, JSON) async throws -> Any] = [
        "scores": { try await $0.scores($1) },
        "rerank": { try await $0.rerank($1) },
    ]

    func queryAndDocuments(_ function: String, _ a: JSON) throws -> (String, [String], String?) {
        guard let query = a["query"] as? String, let documents = a["documents"] as? [String] else {
            throw HelperError("\(function) takes query and documents")
        }
        return (query, documents, a["instruction"] as? String)
    }

    func scores(_ a: JSON) async throws -> Any {
        let (query, documents, instruction) = try queryAndDocuments("scores", a)
        return response(
            try await container.scores(query: query, documents: documents, instruction: instruction, options: options(a)))
    }

    func rerank(_ a: JSON) async throws -> Any {
        let (query, documents, instruction) = try queryAndDocuments("rerank", a)
        return response(
            try await container.rerank(
                query: query, documents: documents, instruction: instruction, topK: int(a, "top_k"),
                minimumScore: (a["minimum_score"] as? NSNumber)?.doubleValue, options: options(a)))
    }
}

func load(_ library: String, _ dir: URL) async throws -> any Served {
    let tokenizer = TransformersTokenizerLoader()
    return try await withMLXError { _ in
        switch library {
        case "MLXLLM":
            return LanguageModelServed(container: try await LLMModelFactory.shared.loadContainer(from: dir, using: tokenizer))
        case "MLXVLM":
            return LanguageModelServed(container: try await VLMModelFactory.shared.loadContainer(from: dir, using: tokenizer))
        case "MLXEmbedders":
            return EmbedderServed(container: try await EmbedderModelFactory.shared.loadContainer(from: dir, using: tokenizer))
        case "MLXRerankers":
            return RerankerServed(container: try await RerankerModelFactory.shared.loadContainer(from: dir, using: tokenizer))
        default:
            throw HelperError("unknown library \(library); the libraries are \(libraries.joined(separator: ", "))")
        }
    }
}

let args = CommandLine.arguments
switch (args.count, args.count > 1 ? args[1] : "") {
case (2, "version"):
    answers.write(Data((mlxSwiftLMVersion + "\n").utf8))
case (2, "libraries"):
    // Each library and the functions the helper serves for it.
    emit([
        "MLXLLM": LanguageModelServed.functions.keys.sorted(), "MLXVLM": LanguageModelServed.functions.keys.sorted(),
        "MLXEmbedders": EmbedderServed.functions.keys.sorted(), "MLXRerankers": RerankerServed.functions.keys.sorted(),
    ])
case (3, "check"):
    let dir = URL(fileURLWithPath: args[2])
    var loaded: [String] = []
    var errors: [String: String] = [:]
    for library in libraries {
        do {
            _ = try await load(library, dir)
            loaded.append(library)
        } catch {
            errors[library] = "\(error)"
        }
        Memory.clearCache()
    }
    emit(["loaded": loaded, "errors": errors])
case (4, "serve"):
    let served: any Served
    do {
        served = try await load(args[3], URL(fileURLWithPath: args[2]))
    } catch {
        emit(["error": "\(error)"])
        exit(1)
    }
    emit(["ready": true])
    while let line = readLine() {
        do {
            guard let req = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? JSON,
                let function = req["function"] as? String
            else { throw HelperError("bad request") }
            emit(["result": try await served.call(function, req["arguments"] as? JSON ?? [:])])
        } catch {
            emit(["error": "\(error)"])
        }
    }
default:
    FileHandle.standardError.write(Data("usage: mhp-mlx version | libraries | check <dir> | serve <dir> <library>\n".utf8))
    exit(2)
}
