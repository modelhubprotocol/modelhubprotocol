// WhisperKit's components, each by its own public functions (and the
// AudioProcessor's public properties, read and, where they can be, set): the
// AudioProcessor, FeatureExtractor, AudioEncoder, TextDecoder, the tokenizer
// and the SegmentSeeker of the loaded WhisperKit. A function is named
// "<component>.<function>", in snake case.
//
// Tensors (MLMultiArray) travel as {"shape": [...], "data_type": "float16" |
// "float32" | "float64" | "int32", "data": base64 float32 little-endian}, as
// results give them; an audio buffer (AVAudioPCMBuffer) as {"sample_rate": r,
// "channels": [base64 float32 samples, one per channel]}. A TextDecoder's
// decoder inputs are state the calls share, kept by the helper: a call that
// makes them answers {"decoder_inputs": id, ...their fields}, and "release"
// drops them.
//
// Refused, with the reason: the AudioProcessor's functions that record from
// the microphone or set it up (start, resume, pause and stop recording, the
// engine, the input, the audio session, the record permission). Not exposed:
// the TextDecoder's unload_model (the hub's unload unloads the model).

import AVFoundation
import CoreGraphics
import CoreML
import Foundation
import ImageIO
import UniformTypeIdentifiers
import WhisperKit

// ---- tensors and audio buffers ----

let tensorTypes: [String: MLMultiArrayDataType] = ["float16": .float16, "float32": .float32, "float64": .double, "int32": .int32]

/// A tensor from {"shape", "data", "data_type"}: the data are float32 values,
/// stored in the tensor's own type (float32 when none is named).
func tensor(_ a: JSON, _ k: String) throws -> MLMultiArray {
    let t = try a.object(k)
    _ = try t.only("shape", "data", "data_type")
    let shape = try t.ints("shape")
    let values = try t.samples("data")
    let type = try t.choice("data_type", tensorTypes, .float32)
    guard !shape.isEmpty, shape.allSatisfy({ $0 > 0 }), shape.reduce(1, *) == values.count else {
        throw HelperError("\(k): its shape \(shape) does not hold its \(values.count) values")
    }
    let m = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: type)
    let p = m.dataPointer
    switch type {
    case .float16:
        let d = p.assumingMemoryBound(to: Float16.self)
        for i in values.indices { d[i] = Float16(values[i]) }
    case .double:
        let d = p.assumingMemoryBound(to: Double.self)
        for i in values.indices { d[i] = Double(values[i]) }
    case .int32:
        let d = p.assumingMemoryBound(to: Int32.self)
        for i in values.indices { d[i] = Int32(values[i]) }
    default:
        values.withUnsafeBufferPointer { p.assumingMemoryBound(to: Float.self).update(from: $0.baseAddress!, count: values.count) }
    }
    return m
}

func optTensor(_ a: JSON, _ k: String) throws -> MLMultiArray? { a.has(k) ? try tensor(a, k) : nil }

/// An audio buffer from {"sample_rate", "channels"}: float32, one array of
/// samples per channel, all of one length.
func audioBuffer(_ a: JSON, _ k: String) throws -> AVAudioPCMBuffer {
    let b = try a.object(k)
    _ = try b.only("sample_rate", "channels")
    guard let encoded = b["channels"] as? [String], !encoded.isEmpty else {
        throw HelperError("\(k).channels is an array of base64 float32 samples, one per channel")
    }
    let channels = try b.sampleArrays("channels")
    let frames = channels[0].count
    guard channels.allSatisfy({ $0.count == frames }) else { throw HelperError("\(k): its channels are not of one length") }
    guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: try b.double("sample_rate"), channels: AVAudioChannelCount(channels.count), interleaved: false),
        let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(max(frames, 1)))
    else { throw HelperError("\(k): no audio buffer of that format") }
    buf.frameLength = AVAudioFrameCount(frames)
    for (c, samples) in channels.enumerated() where frames > 0 {
        samples.withUnsafeBufferPointer { buf.floatChannelData![c].update(from: $0.baseAddress!, count: frames) }
    }
    return buf
}

/// A WAV or other audio file's bytes as AVAudioFile, for the call.
func withAVAudioFile<T>(_ a: JSON, _ k: String, _ body: (AVAudioFile) async throws -> T) async throws -> T {
    try await withAudioFile(a, k) { try await body(try AVAudioFile(forReading: $0)) }
}

let channelModeHelp = "channel_mode is \"sum_channels\", {\"sum_channels\": [channels]} or {\"specific_channel\": n}"

func channelMode(_ a: JSON, _ k: String = "channel_mode") throws -> ChannelMode {
    switch a[k] {
    case nil, is NSNull: return .sumChannels(nil)
    case let s as String where s == "sum_channels": return .sumChannels(nil)
    case let c as JSON where c.count == 1 && c["sum_channels"] != nil: return .sumChannels(try c.optInts("sum_channels"))
    case let c as JSON where c.count == 1 && c["specific_channel"] != nil: return .specificChannel(try c.int("specific_channel"))
    default: throw HelperError(channelModeHelp)
    }
}

func frameCount(_ a: JSON, _ k: String) throws -> AVAudioFrameCount? {
    guard let n = try a.optInt(k) else { return nil }
    guard n > 0, n <= Int(UInt32.max) else { throw HelperError("\(k) is a count of frames") }
    return AVAudioFrameCount(n)
}

// ---- results ----

/// A decoding result the app sends back, as decode_text gave it.
func decodingResult(_ j: JSON) throws -> DecodingResult {
    _ = try j.only(
        "language", "language_probs", "tokens", "token_log_probs", "text", "avg_log_prob", "no_speech_prob", "temperature",
        "compression_ratio", "cache", "timings", "fallback")
    var probs: [String: Float] = [:]
    for (k, v) in try j.optObject("language_probs") ?? [:] {
        guard let n = v as? NSNumber else { throw HelperError("language_probs holds numbers") }
        probs[k] = n.floatValue
    }
    var tokenLogProbs: [[Int: Float]] = []
    for o in j.has("token_log_probs") ? try j.objects("token_log_probs") : [] {
        var d: [Int: Float] = [:]
        for (k, v) in o {
            guard let id = Int(k), let n = v as? NSNumber else { throw HelperError("token_log_probs holds {token id: log probability} objects") }
            d[id] = n.floatValue
        }
        tokenLogProbs.append(d)
    }
    var cache: DecodingCache?
    if let c = try j.optObject("cache") {
        _ = try c.only("key_cache", "value_cache", "alignment_weights")
        cache = DecodingCache(keyCache: try optTensor(c, "key_cache"), valueCache: try optTensor(c, "value_cache"), alignmentWeights: try optTensor(c, "alignment_weights"))
    }
    var fallback: DecodingFallback?
    if let f = try j.optObject("fallback") {
        _ = try f.only("needs_fallback", "fallback_reason")
        fallback = DecodingFallback(needsFallback: try f.bool("needs_fallback"), fallbackReason: try f.string("fallback_reason", ""))
    }
    return DecodingResult(
        language: try j.string("language", ""), languageProbs: probs, tokens: try j.has("tokens") ? j.ints("tokens") : [],
        tokenLogProbs: tokenLogProbs, text: try j.string("text", ""), avgLogProb: try j.float("avg_log_prob", 0),
        noSpeechProb: try j.float("no_speech_prob", 0), temperature: try j.float("temperature", 0),
        compressionRatio: try j.float("compression_ratio", 0), cache: cache, timings: try timings(j), fallback: fallback)
}

func timings(_ j: JSON) throws -> TranscriptionTimings? {
    guard j.has("timings") else { return nil }
    return try snakeDecoder.decode(TranscriptionTimings.self, from: JSONSerialization.data(withJSONObject: try j.object("timings")))
}

func decoded<T: Decodable>(_ t: T.Type, _ a: JSON, _ k: String) throws -> T {
    guard let v = a[k] else { throw HelperError("\(k) is missing") }
    do {
        return try snakeDecoder.decode(T.self, from: JSONSerialization.data(withJSONObject: v))
    } catch {
        throw HelperError("\(k): \(error)")
    }
}

/// The decoder inputs as JSON: their handle and their fields.
func decoderInputsJSON(_ id: String, _ d: any DecodingInputsType) -> Any {
    var o = out(d) as? JSON ?? [:]
    o["decoder_inputs"] = id
    return o
}

/// A logits filter as JSON: its kind and its fields, the tokenizer left out.
func logitsFilterJSON(_ f: any LogitsFiltering) -> JSON {
    var fields: JSON = [:]
    var mirror: Mirror? = Mirror(reflecting: f)
    while let m = mirror {
        for c in m.children {
            guard let l = c.label, !(c.value is any WhisperTokenizer) else { continue }
            fields[snake(l)] = out(c.value)
        }
        mirror = m.superclassMirror
    }
    return ["filter": String(describing: type(of: f)), "fields": fields]
}

/// A greedy token sampler, the sampler WhisperKit decodes with:
/// {"temperature", "eot_token", "decoding_options"}.
func tokenSampler(_ a: JSON, _ k: String) throws -> GreedyTokenSampler {
    let s = try a.object(k)
    _ = try s.only("temperature", "eot_token", "decoding_options")
    return GreedyTokenSampler(
        temperature: FloatType(try s.float("temperature")), eotToken: try s.int("eot_token"),
        decodingOptions: try decodingOptions(try s.optObject("decoding_options")) ?? DecodingOptions())
}

/// Checks a KV cache update before it runs: TextDecoder.updateKVCache writes
/// to the tensors' memory as the shapes say, unchecked.
func checkKVCacheUpdate(_ key: MLMultiArray, _ keySlice: MLMultiArray, _ value: MLMultiArray, _ valueSlice: MLMultiArray, _ index: Int) throws {
    for t in [key, keySlice, value, valueSlice] where t.dataType != .float16 || t.shape.count != 4 {
        throw HelperError("the KV cache and its slices are float16 tensors of four dimensions")
    }
    let k = key.shape.map(\.intValue), ks = keySlice.shape.map(\.intValue)
    guard value.shape == key.shape, valueSlice.shape == keySlice.shape, ks[1] == k[1], index >= 0, index + ks[3] <= k[3] else {
        throw HelperError("the slices are [1, \(key.shape[1]), 1, n] and fit the cache [1, \(key.shape[1]), 1, \(key.shape[3])] at insert_at_index")
    }
}

func checkAlignmentUpdate(_ tensor: MLMultiArray, _ slice: MLMultiArray, _ index: Int) throws {
    guard tensor.dataType == .float16, slice.dataType == .float16, tensor.shape.count == 2, slice.shape.count == 2 else {
        throw HelperError("the alignment weights and their slice are float16 tensors of two dimensions")
    }
    let t = tensor.shape.map(\.intValue), s = slice.shape.map(\.intValue)
    guard index >= -1, index + 1 < t[0], s[1] >= t[1] else {
        throw HelperError("the slice holds a row of \(t[1]) and insert_at_index + 1 is a row of the alignment weights")
    }
}

/// process_buffer divides by min_buffer_length × relative_energy_window, and
/// a frame count is made of min_buffer_length: both are counts, and their
/// product a count too.
func checkBufferSizes(_ minBufferLength: Int, _ window: Int) throws {
    let (product, overflow) = minBufferLength.multipliedReportingOverflow(by: window)
    guard minBufferLength > 0, minBufferLength <= Int(UInt32.max), window > 0, !overflow, product > 0 else {
        throw HelperError("min_buffer_length and relative_energy_window are counts above 0, their product a count too")
    }
}

func png(_ image: CGImage) throws -> String {
    let data = NSMutableData()
    guard let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else { throw HelperError("could not write a PNG") }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else { throw HelperError("could not write a PNG") }
    return (data as Data).base64EncodedString()
}

// ---- the components' functions ----

func whisperComponentFunctions(_ wk: WhisperKit) -> [String: Fn] {
    let ap = { () throws -> AudioProcessor in
        guard let p = wk.audioProcessor as? AudioProcessor else { throw HelperError("WhisperKit's audio processor is not an AudioProcessor") }
        return p
    }
    let tok = { () throws -> any WhisperTokenizer in
        guard let t = wk.tokenizer else { throw HelperError("WhisperKit has no tokenizer loaded") }
        return t
    }
    func inputs(_ a: JSON) async throws -> any DecodingInputsType {
        try await handle(a, "decoder_inputs", as: (any DecodingInputsType).self)
    }
    var f: [String: Fn] = [
        // AudioProcessor, on the WhisperKit's own.
        "audio_processor.pad_or_trim": { a in
            _ = try a.only("audio", "start_at", "to_length")
            return try ap().padOrTrim(fromArray: try a.samples("audio"), startAt: try a.int("start_at"), toLength: try a.int("to_length")) as Any
        },
        "audio_processor.process_buffer": { a in
            try ap().processBuffer(try a.only("buffer").samples("buffer"))
            return NSNull()
        },
        "audio_processor.purge_audio_samples": { a in
            try ap().purgeAudioSamples(keepingLast: try a.only("keeping_last").int("keeping_last"))
            return NSNull()
        },
        "audio_processor.set_input_suppressed": { a in
            try ap().setInputSuppressed(try a.only("is_suppressed").bool("is_suppressed"))
            return NSNull()
        },
        "audio_processor.suppress_input_if_needed": { a in
            var buffer = try a.only("buffer").samples("buffer")
            try ap().suppressInputIfNeeded(&buffer)
            return buffer
        },
        "audio_processor.load_audio": { a in
            _ = try a.only("audio_file", "channel_mode", "start_time", "end_time", "max_read_frame_size")
            let mode = try channelMode(a)
            let start = a["start_time"] is NSNull ? nil : try a.double("start_time", 0)
            let end = try a.optDouble("end_time"), size = try frameCount(a, "max_read_frame_size")
            return try await withAudioFile(a, "audio_file") {
                try AudioProcessor.loadAudio(fromPath: $0.path, channelMode: mode, startTime: start, endTime: end, maxReadFrameSize: size)
            }
        },
        "audio_processor.load_audio_from_file": { a in
            _ = try a.only("audio_file", "channel_mode", "start_time", "end_time", "max_read_frame_size")
            let mode = try channelMode(a)
            let start = a["start_time"] is NSNull ? nil : try a.double("start_time", 0)
            let end = try a.optDouble("end_time"), size = try frameCount(a, "max_read_frame_size")
            return try await withAVAudioFile(a, "audio_file") {
                try AudioProcessor.loadAudio(fromFile: $0, channelMode: mode, startTime: start, endTime: end, maxReadFrameSize: size)
            }
        },
        "audio_processor.load_audio_as_float_array": { a in
            _ = try a.only("audio_file", "channel_mode", "start_time", "end_time")
            let mode = try channelMode(a)
            let start = a["start_time"] is NSNull ? nil : try a.double("start_time", 0)
            let end = try a.optDouble("end_time")
            return try await withAudioFile(a, "audio_file") {
                try AudioProcessor.loadAudioAsFloatArray(fromPath: $0.path, channelMode: mode, startTime: start, endTime: end)
            }
        },
        "audio_processor.load_audio_at": { a in
            _ = try a.only("audio_files", "channel_mode")
            let mode = try channelMode(a)
            return try await withAudioFiles(a, "audio_files") { urls in
                await AudioProcessor.loadAudio(at: urls.map(\.path), channelMode: mode)
            }.map { r -> Any in
                switch r {
                case .success(let s): return ["result": out(s)]
                case .failure(let e): return ["error": "\(explained(e))"]
                }
            }
        },
        "audio_processor.load_audio_async": { a in
            try await withAudioFile(try a.only("audio_file"), "audio_file") { try await AudioProcessor.loadAudioAsync(fromPath: $0.path) }
        },
        "audio_processor.resample_audio_from_file": { a in
            _ = try a.only("audio_file", "to_sample_rate", "channel_count", "channel_mode", "frame_count", "max_read_frame_size")
            let rate = try a.double("to_sample_rate"), channels = AVAudioChannelCount(try a.int("channel_count")), mode = try channelMode(a)
            let frames = try frameCount(a, "frame_count")
            let size = try frameCount(a, "max_read_frame_size") ?? Constants.defaultAudioReadFrameSize
            return try await withAVAudioFile(a, "audio_file") {
                AudioProcessor.resampleAudio(fromFile: $0, toSampleRate: rate, channelCount: channels, channelMode: mode, frameCount: frames, maxReadFrameSize: size) as Any
            }
        },
        "audio_processor.resample_audio": { a in
            _ = try a.only("buffer", "to_sample_rate", "channel_count")
            return AudioProcessor.resampleAudio(
                fromBuffer: try audioBuffer(a, "buffer"), toSampleRate: try a.double("to_sample_rate"),
                channelCount: AVAudioChannelCount(try a.int("channel_count"))) as Any
        },
        "audio_processor.resample_buffer": { a in
            // The converter is AVAudioConverter from the buffer's format to
            // float32 at the sample rate and channels named.
            _ = try a.only("buffer", "to_sample_rate", "channel_count")
            let buf = try audioBuffer(a, "buffer")
            guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: try a.double("to_sample_rate"), channels: AVAudioChannelCount(try a.int("channel_count")), interleaved: false),
                let converter = AVAudioConverter(from: buf.format, to: format)
            else { throw HelperError("no converter to that format") }
            return try AudioProcessor.resampleBuffer(buf, with: converter)
        },
        "audio_processor.convert_to_mono": { a in
            _ = try a.only("buffer", "mode")
            return AudioProcessor.convertToMono(try audioBuffer(a, "buffer"), mode: try channelMode(a, "mode")) as Any
        },
        "audio_processor.is_voice_detected": { a in
            _ = try a.only("relative_energy", "next_buffer_in_seconds", "silence_threshold")
            return AudioProcessor.isVoiceDetected(
                in: try a.floats("relative_energy"), nextBufferInSeconds: try a.float("next_buffer_in_seconds"), silenceThreshold: try a.float("silence_threshold"))
        },
        "audio_processor.calculate_non_silent_chunks": { a in
            AudioProcessor.calculateNonSilentChunks(in: try a.only("signal").samples("signal"))
        },
        "audio_processor.calculate_voice_activity_in_chunks": { a in
            _ = try a.only("signal", "chunk_count", "frame_length_samples", "frame_overlap_samples", "energy_threshold")
            return AudioProcessor.calculateVoiceActivityInChunks(
                of: try a.samples("signal"), chunkCount: try a.int("chunk_count"), frameLengthSamples: try a.int("frame_length_samples"),
                frameOverlapSamples: try a.int("frame_overlap_samples", 0), energyThreshold: try a.float("energy_threshold", 0.022))
        },
        "audio_processor.calculate_average_energy": { a in AudioProcessor.calculateAverageEnergy(of: try a.only("signal").samples("signal")) },
        "audio_processor.calculate_energy": { a in AudioProcessor.calculateEnergy(of: try a.only("signal").samples("signal")) },
        "audio_processor.calculate_relative_energy": { a in
            _ = try a.only("signal", "relative_to")
            return AudioProcessor.calculateRelativeEnergy(of: try a.samples("signal"), relativeTo: try a.optFloat("relative_to"))
        },
        "audio_processor.convert_buffer_to_array": { a in
            _ = try a.only("buffer", "chunk_size")
            return AudioProcessor.convertBufferToArray(buffer: try audioBuffer(a, "buffer"), chunkSize: try a.int("chunk_size", 1024))
        },
        "audio_processor.get_audio_devices": noArgs { AudioProcessor.getAudioDevices() },
        // The AudioProcessor's public properties, read: what process_buffer
        // and purge_audio_samples leave.
        "audio_processor.audio_samples": noArgs { Array(try ap().audioSamples) },
        "audio_processor.audio_energy": noArgs {
            try ap().audioEnergy.map { ["rel": $0.rel, "avg": $0.avg, "max": $0.max, "min": $0.min] }
        },
        "audio_processor.relative_energy": noArgs { try ap().relativeEnergy },
        "audio_processor.relative_energy_window": noArgs { try ap().relativeEnergyWindow },
        "audio_processor.min_buffer_length": noArgs { try ap().minBufferLength },
        // And set, those that can be: relative_energy is read only.
        "audio_processor.set_audio_samples": { a in
            try ap().audioSamples = ContiguousArray(try a.only("audio_samples").samples("audio_samples"))
            return NSNull()
        },
        "audio_processor.set_audio_energy": { a in
            let p = try ap()
            p.audioEnergy = try a.only("audio_energy").objects("audio_energy").map { e in
                _ = try e.only("rel", "avg", "max", "min")
                return (rel: try e.float("rel"), avg: try e.float("avg"), max: try e.float("max"), min: try e.float("min"))
            }
            return NSNull()
        },
        "audio_processor.set_relative_energy_window": { a in
            let p = try ap()
            let n = try a.only("relative_energy_window").int("relative_energy_window")
            try checkBufferSizes(p.minBufferLength, n)
            p.relativeEnergyWindow = n
            return NSNull()
        },
        "audio_processor.set_min_buffer_length": { a in
            let p = try ap()
            let n = try a.only("min_buffer_length").int("min_buffer_length")
            try checkBufferSizes(n, p.relativeEnergyWindow)
            p.minBufferLength = n
            return NSNull()
        },
        "audio_processor.pad_or_trim_audio": { a in
            _ = try a.only("audio", "start_at", "to_length", "save_segment")
            return AudioProcessor.padOrTrimAudio(
                fromArray: try a.samples("audio"), startAt: try a.int("start_at", 0), toLength: try a.int("to_length", 480_000),
                saveSegment: try a.bool("save_segment", false)) as Any
        },
        "audio_processor.create_waveform_image": { a in
            _ = try a.only("audio", "width", "height")
            let audio = try a.samples("audio")
            let w = try a.int("width"), h = try a.int("height")
            // createWaveformImage reads width × height pixels of four bytes
            // from the audio's memory.
            guard w > 0, h > 0, w * h <= audio.count else {
                throw HelperError("width × height is at most the count of samples: the image is the samples' bytes")
            }
            return ["png": try png(AudioProcessor.createWaveformImage(fromAudio: audio, withSize: CGSize(width: w, height: h)))]
        },

        // FeatureExtractor, AudioEncoder.
        "feature_extractor.log_mel_spectrogram": { a in
            try await wk.featureExtractor.logMelSpectrogram(fromAudio: try tensor(try a.only("audio"), "audio")) as Any
        },
        "audio_encoder.encode_features": { a in
            try await wk.audioEncoder.encodeFeatures(try tensor(try a.only("features"), "features")) as Any
        },

        // TextDecoder.
        "text_decoder.predict_logits": { a in
            _ = try a.only("input_ids", "cache_length", "key_cache", "value_cache", "kv_cache_update_mask", "encoder_output_embeds", "decoder_key_padding_mask")
            guard let d = wk.textDecoder as? TextDecoder else { throw HelperError("WhisperKit's text decoder is not a TextDecoder") }
            let r = try await d.predictLogits(
                inputIds: try tensor(a, "input_ids"), cacheLength: try tensor(a, "cache_length"), keyCache: try tensor(a, "key_cache"),
                valueCache: try tensor(a, "value_cache"), kvCacheUpdateMask: try tensor(a, "kv_cache_update_mask"),
                encoderOutputEmbeds: try tensor(a, "encoder_output_embeds"), decoderKeyPaddingMask: try tensor(a, "decoder_key_padding_mask"))
            guard let r else { return NSNull() }
            return ["logits": out(r.logits as Any), "cache": out(r.cache as Any)]
        },
        "text_decoder.prepare_decoder_inputs": { a in
            let d = try wk.textDecoder.prepareDecoderInputs(withPrompt: try a.only("initial_prompt").ints("initial_prompt"))
            return decoderInputsJSON(await handles.add(d), d)
        },
        "text_decoder.prefill_decoder_inputs": { a in
            _ = try a.only("decoder_inputs", "options")
            let d = try await wk.textDecoder.prefillDecoderInputs(try await inputs(a), withOptions: try decodingOptions(try a.optObject("options")))
            let id = try a.string("decoder_inputs")
            await handles.set(id, d)
            return decoderInputsJSON(id, d)
        },
        "text_decoder.decode_text": { a in
            _ = try a.only("encoder_output", "decoder_inputs", "sampler", "options")
            return try await wk.textDecoder.decodeText(
                from: try tensor(a, "encoder_output"), using: try await inputs(a), sampler: try tokenSampler(a, "sampler"),
                options: try decodingOptions(try a.optObject("options")) ?? DecodingOptions(), callback: transcriptionCallback)
        },
        "text_decoder.detect_language": { a in
            _ = try a.only("encoder_output", "decoder_inputs", "sampler", "options", "temperature")
            return try await wk.textDecoder.detectLanguage(
                from: try tensor(a, "encoder_output"), using: try await inputs(a), sampler: try tokenSampler(a, "sampler"),
                options: try decodingOptions(try a.optObject("options")) ?? DecodingOptions(), temperature: FloatType(try a.float("temperature")))
        },
        "text_decoder.update_kv_cache": { a in
            _ = try a.only("key_tensor", "key_slice", "value_tensor", "value_slice", "insert_at_index")
            let k = try tensor(a, "key_tensor"), ks = try tensor(a, "key_slice"), v = try tensor(a, "value_tensor"), vs = try tensor(a, "value_slice")
            let i = try a.int("insert_at_index")
            try checkKVCacheUpdate(k, ks, v, vs, i)
            TextDecoder.updateKVCache(keyTensor: k, keySlice: ks, valueTensor: v, valueSlice: vs, insertAtIndex: i)
            return ["key_tensor": out(k), "value_tensor": out(v)]
        },
        "text_decoder.update_alignment_weights": { a in
            _ = try a.only("alignment_tensor", "alignment_slice", "insert_at_index")
            let t = try tensor(a, "alignment_tensor"), s = try tensor(a, "alignment_slice")
            let i = try a.int("insert_at_index")
            try checkAlignmentUpdate(t, s, i)
            TextDecoder.updateAlignmentWeights(alignmentTensor: t, alignmentSlice: s, insertAtIndex: i)
            return ["alignment_tensor": out(t)]
        },
        "text_decoder.create_logits_filters": { a in
            _ = try a.only("options", "initial_prompt_index")
            guard let d = wk.textDecoder as? TextDecoder else { throw HelperError("WhisperKit's text decoder is not a TextDecoder") }
            return d.createLogitsFilters(
                options: try decodingOptions(try a.optObject("options")) ?? DecodingOptions(), initialPromptIndex: try a.int("initial_prompt_index"),
                tokenizer: try tok()
            ).map(logitsFilterJSON)
        },
        "text_decoder.is_text_without_speech": { a in
            _ = try a.only("no_speech_prob", "first_text_log_prob", "alignment_weights", "rows")
            guard let d = wk.textDecoder as? TextDecoder else { throw HelperError("WhisperKit's text decoder is not a TextDecoder") }
            let w = try tensor(a, "alignment_weights")
            let rows = try a.ints("rows")
            guard w.shape.count == 2, rows.allSatisfy({ $0 >= 0 && $0 < w.shape[0].intValue }) else {
                throw HelperError("rows are rows of the alignment weights, a tensor of two dimensions")
            }
            return d.isTextWithoutSpeech(
                noSpeechProb: try a.float("no_speech_prob"), firstTextLogProb: try a.float("first_text_log_prob"), alignmentWeights: w, rows: rows)
        },

        // The tokenizer.
        "tokenizer.encode": { a in try tok().encode(text: try a.only("text").string("text")) },
        "tokenizer.decode": { a in try tok().decode(tokens: try a.only("tokens").ints("tokens")) },
        "tokenizer.convert_token_to_id": { a in try tok().convertTokenToId(try a.only("token").string("token")) as Any },
        "tokenizer.convert_id_to_token": { a in try tok().convertIdToToken(try a.only("id").int("id")) as Any },
        "tokenizer.split_to_word_tokens": { a in
            let r = try tok().splitToWordTokens(tokenIds: try a.only("token_ids").ints("token_ids"))
            return ["words": r.words, "word_tokens": r.wordTokens]
        },

        // SegmentSeeker.
        "segment_seeker.find_seek_point_and_segments": { a in
            _ = try a.only(
                "decoding_result", "options", "all_segments_count", "current_seek", "segment_size", "sample_rate", "time_token", "special_token")
            let r = wk.segmentSeeker.findSeekPointAndSegments(
                decodingResult: try decodingResult(try a.object("decoding_result")), options: try decodingOptions(try a.optObject("options")) ?? DecodingOptions(),
                allSegmentsCount: try a.int("all_segments_count"), currentSeek: try a.int("current_seek"), segmentSize: try a.int("segment_size"),
                sampleRate: try a.int("sample_rate"), timeToken: try a.int("time_token"), specialToken: try a.int("special_token"), tokenizer: try tok())
            return ["seek": r.0, "segments": out(r.1 as Any)]
        },
        "segment_seeker.add_word_timestamps": { a in
            _ = try a.only(
                "segments", "alignment_weights", "seek", "segment_size", "prepend_punctuations", "append_punctuations", "last_speech_timestamp",
                "options", "timings")
            return try wk.segmentSeeker.addWordTimestamps(
                segments: try decoded([TranscriptionSegment].self, a, "segments"), alignmentWeights: try tensor(a, "alignment_weights"),
                tokenizer: try tok(), seek: try a.int("seek"), segmentSize: try a.int("segment_size"),
                prependPunctuations: try a.string("prepend_punctuations", Constants.defaultPrependPunctuations),
                appendPunctuations: try a.string("append_punctuations", Constants.defaultAppendPunctuations),
                lastSpeechTimestamp: try a.float("last_speech_timestamp"), options: try decodingOptions(try a.optObject("options")) ?? DecodingOptions(),
                timings: try timings(a) ?? TranscriptionTimings()) as Any
        },
    ]
    let seeker = { () throws -> SegmentSeeker in
        guard let s = wk.segmentSeeker as? SegmentSeeker else { throw HelperError("WhisperKit's segment seeker is not a SegmentSeeker") }
        return s
    }
    f["segment_seeker.calculate_word_duration_constraints"] = { a in
        try seeker().calculateWordDurationConstraints(alignment: try decoded([WordTiming].self, try a.only("alignment"), "alignment"))
    }
    f["segment_seeker.truncate_long_words_at_sentence_boundaries"] = { a in
        _ = try a.only("alignment", "max_duration")
        return try seeker().truncateLongWordsAtSentenceBoundaries(try decoded([WordTiming].self, a, "alignment"), maxDuration: try a.float("max_duration"))
    }
    f["segment_seeker.update_segments_with_word_timings"] = { a in
        _ = try a.only("segments", "merged_alignment", "seek", "last_speech_timestamp", "constrained_median_duration", "max_duration")
        return try seeker().updateSegmentsWithWordTimings(
            segments: try decoded([TranscriptionSegment].self, a, "segments"), mergedAlignment: try decoded([WordTiming].self, a, "merged_alignment"),
            seek: try a.int("seek"), lastSpeechTimestamp: try a.float("last_speech_timestamp"),
            constrainedMedianDuration: try a.float("constrained_median_duration"), maxDuration: try a.float("max_duration"), tokenizer: try tok())
    }
    f["release"] = { a in
        await handles.remove(try a.only("decoder_inputs").string("decoder_inputs"))
        return NSNull()
    }
    return f
}

/// The components' functions, in their order, for `mhp-coreml kits`.
let whisperComponentNames = [
    "audio_processor.pad_or_trim", "audio_processor.process_buffer", "audio_processor.purge_audio_samples",
    "audio_processor.set_input_suppressed", "audio_processor.suppress_input_if_needed", "audio_processor.load_audio",
    "audio_processor.load_audio_from_file", "audio_processor.load_audio_as_float_array", "audio_processor.load_audio_at",
    "audio_processor.load_audio_async", "audio_processor.resample_audio_from_file", "audio_processor.resample_audio",
    "audio_processor.resample_buffer", "audio_processor.convert_to_mono", "audio_processor.is_voice_detected",
    "audio_processor.calculate_non_silent_chunks", "audio_processor.calculate_voice_activity_in_chunks",
    "audio_processor.calculate_average_energy", "audio_processor.calculate_energy", "audio_processor.calculate_relative_energy",
    "audio_processor.convert_buffer_to_array", "audio_processor.get_audio_devices", "audio_processor.audio_samples",
    "audio_processor.audio_energy", "audio_processor.relative_energy", "audio_processor.relative_energy_window",
    "audio_processor.min_buffer_length", "audio_processor.set_audio_samples", "audio_processor.set_audio_energy",
    "audio_processor.set_relative_energy_window", "audio_processor.set_min_buffer_length", "audio_processor.pad_or_trim_audio",
    "audio_processor.create_waveform_image",
    "feature_extractor.log_mel_spectrogram", "audio_encoder.encode_features",
    "text_decoder.predict_logits", "text_decoder.prepare_decoder_inputs", "text_decoder.prefill_decoder_inputs",
    "text_decoder.decode_text", "text_decoder.detect_language", "text_decoder.update_kv_cache", "text_decoder.update_alignment_weights",
    "text_decoder.create_logits_filters", "text_decoder.is_text_without_speech",
    "tokenizer.encode", "tokenizer.decode", "tokenizer.convert_token_to_id", "tokenizer.convert_id_to_token", "tokenizer.split_to_word_tokens",
    "segment_seeker.find_seek_point_and_segments", "segment_seeker.add_word_timestamps",
    "segment_seeker.calculate_word_duration_constraints", "segment_seeker.truncate_long_words_at_sentence_boundaries",
    "segment_seeker.update_segments_with_word_timings", "release",
]

/// The AudioProcessor's functions that record from the microphone or set it up.
let whisperComponentRefused: [String: String] = [
    "audio_processor.start_recording_live": "AudioProcessor's start_recording_live records from the microphone",
    "audio_processor.start_streaming_recording_live": "AudioProcessor's start_streaming_recording_live records from the microphone",
    "audio_processor.resume_recording_live": "AudioProcessor's resume_recording_live records from the microphone",
    "audio_processor.pause_recording": "AudioProcessor's pause_recording controls recording from the microphone",
    "audio_processor.stop_recording": "AudioProcessor's stop_recording controls recording from the microphone",
    "audio_processor.setup_engine": "AudioProcessor's setup_engine sets up the microphone",
    "audio_processor.assign_audio_input": "AudioProcessor's assign_audio_input sets up the microphone",
    "audio_processor.setup_audio_session_for_device": "AudioProcessor's setup_audio_session_for_device sets up the microphone",
    "audio_processor.request_record_permission": "AudioProcessor's request_record_permission asks to record from the microphone",
]
