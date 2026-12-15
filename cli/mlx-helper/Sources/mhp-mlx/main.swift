// mhp-mlx: the MLX engine of the mhp reference hub, on mlx-swift-lm.
//
// One process per model: mhp-mlx <model dir> <lm|vlm>. It writes {"ready": true}
// once the model is loaded, then reads one JSON request per line on stdin,
// {"capability": ..., "input": {...}, "stream": bool}, and answers with zero or
// more {"piece": {...}} lines (only when streaming text) and one {"output": {...}}
// or {"error": "..."} line.
//
// text.generate (lm and vlm): the prompt as one user message through the
// model's chat template, max_tokens default 128; a vision model answers it with
// no image. vision.describe (vlm): the prompt (default
// "Describe this image.") with the image, max_tokens default 256. vision.ground
// (vlm): UI-Venus's grounding prompt; the answer's [x,y] is on a 0..1000 grid and
// is scaled to the image's pixels. Decoding is greedy (temperature 0).

import CoreGraphics
import Foundation
import ImageIO
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import Tokenizers

func emit(_ object: [String: Any]) {
    var data = (try? JSONSerialization.data(withJSONObject: object)) ?? Data(#"{"error":"unencodable output"}"#.utf8)
    data.append(0x0A)
    FileHandle.standardOutput.write(data)
}

struct HelperError: Error, CustomStringConvertible {
    let description: String
    init(_ d: String) { description = d }
}

/// Adapts the swift-transformers tokenizer to the protocol mlx-swift-lm loads
/// models with (as Cue's MLXGroundingModel does).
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
/// is thrown: a later error is only its consequence (as Cue's MLXGroundingModel).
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

/// The image pixel budget the model was published with: max_pixels, then
/// size.max_pixels, then size.longest_edge, from preprocessor_config.json when
/// present, else processor_config.json. nil when the model publishes none, which
/// leaves MLXVLM's own default.
func publishedPixelBudget(_ dir: URL) -> Int? {
    for name in ["preprocessor_config.json", "processor_config.json"] {
        let url = dir.appendingPathComponent(name)
        guard let data = try? Data(contentsOf: url),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }
        if let v = obj["max_pixels"] as? Int { return v }
        if let size = obj["size"] as? [String: Any] {
            if let v = size["max_pixels"] as? Int { return v }
            if let v = size["longest_edge"] as? Int { return v }
        }
        return nil
    }
    return nil
}

func imageURL(_ input: [String: Any]) throws -> URL {
    let raw = input["image_url"] as? String ?? ""
    let path = raw.hasPrefix("file://") ? String(raw.dropFirst("file://".count)) : raw
    guard !path.isEmpty else { throw HelperError("image_url is required") }
    return URL(fileURLWithPath: path)
}

func pixelSize(_ url: URL) throws -> (Int, Int) {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
          let w = props[kCGImagePropertyPixelWidth] as? Int,
          let h = props[kCGImagePropertyPixelHeight] as? Int else {
        throw HelperError("cannot read the image at \(url.path)")
    }
    return (w, h)
}

let groundPrompt =
    "Output the center point of the position corresponding to the following instruction: \n%@. \n\n"
    + "The output should just be the coordinates of a point, in the format [x,y]. Additionally, if the task "
    + "is infeasible (e.g., the task is not related to the image), the output should be [-1,-1]."

func intInput(_ input: [String: Any], _ key: String, _ fallback: Int) -> Int {
    if let v = input[key] as? Int, v > 0 { return v }
    if let v = input[key] as? Double, v > 0 { return Int(v) }
    return fallback
}

/// Generates from a prepared input, decoding the raw token stream (not the text
/// stream, whose tool-call parser can turn an answer into a tool call). Each new
/// piece of text goes to `piece` when given.
func generate(_ context: ModelContext, _ userInput: UserInput, maxTokens: Int,
              piece: ((String) -> Void)?) async throws -> String {
    try await withMLXError { error in
        defer { Memory.clearCache() }
        let prepared = try await context.processor.prepare(input: userInput)
        try error.check()
        let iterator = try TokenIterator(
            input: prepared, model: context.model,
            parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0.0))
        try error.check()
        let (stream, task) = withErrorHandler({ message in
            error.firstError = MLXError.caught(message)
            withUnsafeCurrentTask { $0?.cancel() }
        }) {
            generateTokenTask(
                promptTokenCount: prepared.text.tokens.size,
                modelConfiguration: context.configuration,
                tokenizer: context.tokenizer,
                iterator: iterator)
        }
        var tokens: [Int] = []
        var detokenizer = NaiveStreamingDetokenizer(tokenizer: context.tokenizer)
        for await event in stream {
            guard case .token(let token) = event else { continue }
            tokens.append(token)
            if let piece {
                detokenizer.append(token: token)
                if let text = detokenizer.next(), !text.isEmpty { piece(text) }
            }
        }
        await task.value
        try error.check()
        if let piece, let rest = detokenizer.finish(), !rest.isEmpty { piece(rest) }
        return context.tokenizer.decode(tokenIds: tokens)
    }
}

func runLM(_ context: ModelContext, _ cap: String, _ input: [String: Any], stream: Bool) async throws -> [String: Any] {
    guard cap == "text.generate" else { throw HelperError("text model does not run \(cap)") }
    let prompt = input["prompt"] as? String ?? ""
    let userInput = UserInput(chat: [.user(prompt)])
    let text = try await generate(context, userInput, maxTokens: intInput(input, "max_tokens", 128),
                                  piece: stream ? { emit(["piece": ["text": $0]]) } : nil)
    return ["text": text]
}

func runVLM(_ context: ModelContext, _ cap: String, _ input: [String: Any], maxPixels: Int?, stream: Bool) async throws -> [String: Any] {
    if cap == "text.generate" {
        return try await runLM(context, cap, input, stream: stream)
    }
    let url = try imageURL(input)
    func ask(_ prompt: String, _ maxTokens: Int) async throws -> String {
        var userInput = UserInput(prompt: prompt, images: [.url(url)])
        if let maxPixels { userInput.processing.maxPixels = maxPixels }
        return try await generate(context, userInput, maxTokens: maxTokens, piece: nil)
    }
    switch cap {
    case "vision.describe":
        let text = try await ask(input["prompt"] as? String ?? "Describe this image.", intInput(input, "max_tokens", 256))
        return ["text": text.trimmingCharacters(in: .whitespacesAndNewlines)]
    case "vision.ground":
        let (w, h) = try pixelSize(url)
        let raw = try await ask(String(format: groundPrompt, input["query"] as? String ?? ""), 64)
        let regex = try NSRegularExpression(pattern: #"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]"#)
        let matches = regex.matches(in: raw, range: NSRange(raw.startIndex..., in: raw))
        guard let last = matches.last,
              let xr = Range(last.range(at: 1), in: raw), let yr = Range(last.range(at: 2), in: raw),
              let nx = Int(raw[xr]), let ny = Int(raw[yr]) else {
            throw HelperError("no point in the answer: \(raw)")
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if nx == -1 && ny == -1 { return ["found": false, "raw": trimmed] }
        // UI-Venus answers on a 0..1000 grid; scale to the image's pixels.
        return ["found": true,
                "x": Int((Double(nx) * Double(w) / 1000).rounded(.toNearestOrEven)),
                "y": Int((Double(ny) * Double(h) / 1000).rounded(.toNearestOrEven)),
                "raw": trimmed]
    default:
        throw HelperError("vision model does not run \(cap)")
    }
}

let args = CommandLine.arguments
guard args.count == 3, args[2] == "lm" || args[2] == "vlm" else {
    FileHandle.standardError.write(Data("usage: mhp-mlx <model dir> <lm|vlm>\n".utf8))
    exit(2)
}
let modelDir = URL(fileURLWithPath: args[1])
let kind = args[2]

let container: ModelContainer
do {
    container = try await withMLXError { _ in
        kind == "vlm"
            ? try await VLMModelFactory.shared.loadContainer(from: modelDir, using: TransformersTokenizerLoader())
            : try await LLMModelFactory.shared.loadContainer(from: modelDir, using: TransformersTokenizerLoader())
    }
} catch {
    FileHandle.standardError.write(Data("mhp-mlx: cannot load \(modelDir.path): \(error)\n".utf8))
    exit(1)
}
let maxPixels = kind == "vlm" ? publishedPixelBudget(modelDir) : nil
emit(["ready": true])

while let line = readLine() {
    do {
        guard let req = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
              let cap = req["capability"] as? String else { throw HelperError("bad request") }
        let input = req["input"] as? [String: Any] ?? [:]
        let stream = req["stream"] as? Bool ?? false
        let output: [String: Any] = try await container.perform { context in
            kind == "vlm"
                ? try await runVLM(context, cap, input, maxPixels: maxPixels, stream: stream && cap == "text.generate")
                : try await runLM(context, cap, input, stream: stream && cap == "text.generate")
        }
        emit(["output": output])
    } catch {
        emit(["error": "\(type(of: error)): \(error)"])
    }
}
