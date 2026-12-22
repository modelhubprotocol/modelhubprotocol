import CoreML
import SpeakerKit
import TTSKit
import WhisperKit
import XCTest
@testable import mhp_coreml

/// The kits' arguments, from JSON: every field by its Swift name in snake
/// case, the kit's default for a field left out, and a misspelt field refused.
final class ArgmaxArgumentTests: XCTestCase {
    func testDecodingOptionsTakeEveryField() throws {
        let o = try XCTUnwrap(
            decodingOptions([
                "verbose": true, "task": "translate", "language": "de", "temperature": 0.5, "temperature_increment_on_fallback": 0.1,
                "temperature_fallback_count": 2, "sample_length": 100, "top_k": 3, "use_prefill_prompt": false, "detect_language": true,
                "skip_special_tokens": true, "without_timestamps": true, "word_timestamps": true, "max_initial_timestamp": NSNull(),
                "max_window_seek": 10, "clip_timestamps": [1, 2], "window_clip_time": 0.5, "prompt_tokens": [1], "prefix_tokens": [2],
                "suppress_blank": false, "suppress_tokens": [3], "compression_ratio_threshold": NSNull(), "log_prob_threshold": -2,
                "first_token_log_prob_threshold": NSNull(), "no_speech_threshold": 0.4, "concurrent_worker_count": 2, "chunking_strategy": "vad",
            ]))
        XCTAssertEqual(o.task, .translate)
        XCTAssertEqual(o.language, "de")
        XCTAssertEqual(o.temperature, 0.5)
        XCTAssertEqual(o.temperatureFallbackCount, 2)
        XCTAssertEqual(o.sampleLength, 100)
        XCTAssertEqual(o.topK, 3)
        XCTAssertFalse(o.usePrefillPrompt)
        XCTAssertEqual(o.detectLanguage, true)
        XCTAssertTrue(o.wordTimestamps)
        XCTAssertNil(o.maxInitialTimestamp)
        XCTAssertEqual(o.maxWindowSeek, 10)
        XCTAssertEqual(o.clipTimestamps, [1, 2])
        XCTAssertEqual(o.promptTokens, [1])
        XCTAssertEqual(o.prefixTokens, [2])
        XCTAssertEqual(o.suppressTokens, [3])
        XCTAssertNil(o.compressionRatioThreshold)
        XCTAssertEqual(o.logProbThreshold, -2)
        XCTAssertNil(o.firstTokenLogProbThreshold)
        XCTAssertEqual(o.noSpeechThreshold, 0.4)
        XCTAssertEqual(o.concurrentWorkerCount, 2)
        XCTAssertEqual(o.chunkingStrategy, .vad)
    }

    func testDecodingOptionsKeepWhisperKitsDefaults() throws {
        let o = try XCTUnwrap(decodingOptions([:]))
        let d = DecodingOptions()
        XCTAssertEqual(o.temperature, d.temperature)
        XCTAssertEqual(o.compressionRatioThreshold, d.compressionRatioThreshold)
        XCTAssertEqual(o.maxInitialTimestamp, d.maxInitialTimestamp)
        XCTAssertEqual(o.noSpeechThreshold, d.noSpeechThreshold)
        XCTAssertNil(try decodingOptions(nil))
    }

    func testAMisspeltArgumentIsRefused() {
        XCTAssertThrowsError(try decodingOptions(["temprature": 0])) { XCTAssertTrue("\($0)".contains("unknown argument temprature")) }
        XCTAssertThrowsError(try generationOptions(["top_p": 1])) { XCTAssertTrue("\($0)".contains("unknown argument top_p")) }
        XCTAssertThrowsError(try diarizationOptions(["speakers": 2])) { XCTAssertTrue("\($0)".contains("unknown argument speakers")) }
        XCTAssertThrowsError(try audioInputOptions(["channels": 1])) { XCTAssertTrue("\($0)".contains("unknown argument channels")) }
    }

    func testAudioInputOptions() throws {
        let a = try XCTUnwrap(audioInputOptions(["channel_mode": ["specific_channel": 1], "audio_loading_mode": ["incremental": ["chunk_duration_seconds": 5, "max_buffered_chunks": 2]]]))
        guard case .specificChannel(1) = a.channelMode else { return XCTFail("\(a.channelMode)") }
        guard case .incremental(5, 2) = a.audioLoadingMode else { return XCTFail("\(a.audioLoadingMode)") }
        let b = try XCTUnwrap(audioInputOptions(["channel_mode": ["sum_channels": [0, 1]], "audio_loading_mode": "full_file"]))
        guard case .sumChannels([0, 1]) = b.channelMode else { return XCTFail("\(b.channelMode)") }
        guard case .fullFile = b.audioLoadingMode else { return XCTFail("\(b.audioLoadingMode)") }
        XCTAssertThrowsError(try audioInputOptions(["channel_mode": "left"]))
    }

    func testGenerationOptionsTakeEveryField() throws {
        let o = try generationOptions([
            "temperature": 0.1, "top_k": 5, "repetition_penalty": 1.2, "max_new_tokens": 50, "concurrent_worker_count": 1,
            "chunking_strategy": "sentence", "target_chunk_size": 40, "min_chunk_size": 10, "instruction": "calm", "force_legacy_embed_path": true,
        ])
        XCTAssertEqual(o.temperature, 0.1, accuracy: 1e-6)
        XCTAssertEqual(o.topK, 5)
        XCTAssertEqual(o.repetitionPenalty, 1.2, accuracy: 1e-6)
        XCTAssertEqual(o.maxNewTokens, 50)
        XCTAssertEqual(o.concurrentWorkerCount, 1)
        XCTAssertEqual(o.chunkingStrategy, .sentence)
        XCTAssertEqual(o.targetChunkSize, 40)
        XCTAssertEqual(o.minChunkSize, 10)
        XCTAssertEqual(o.instruction, "calm")
        XCTAssertTrue(o.forceLegacyEmbedPath)
        XCTAssertEqual(try generationOptions(nil).maxNewTokens, GenerationOptions.defaultMaxNewTokens)
    }

    func testDiarizationOptionsTakeEveryField() throws {
        let o = try XCTUnwrap(
            diarizationOptions([
                "number_of_speakers": 2, "min_active_offset": 0.5, "cluster_distance_threshold": 0.7, "min_cluster_size": 3,
                "use_exclusive_reconciliation": false, "centroid_source": "trainable_only", "clip_timestamps": [0, 10],
            ]))
        XCTAssertEqual(o.numberOfSpeakers, 2)
        XCTAssertEqual(o.minActiveOffset, 0.5)
        XCTAssertEqual(o.clusterDistanceThreshold, 0.7)
        XCTAssertEqual(o.minClusterSize, 3)
        XCTAssertFalse(o.useExclusiveReconciliation)
        XCTAssertEqual(o.centroidSource, .trainableOnly)
        XCTAssertEqual(o.clipTimestamps, [0, 10])
    }

    /// SpeakerKit's parts: each replaces its model in the default set.
    func testSpeakerKitPartsReplaceTheirModel() throws {
        let m = try KitModel("org/speakers", "main", ["org/speakers/speaker_segmenter/pyannote-v3/W32A32"])
        let (seg, emb, plda) = try speakerModelInfos(m, ["embedder_compute_units": "cpu_only"])
        XCTAssertEqual(seg.description, "speaker_segmenter/pyannote-v3/W32A32")
        XCTAssertEqual(emb.description, ModelInfo.embedder().description)
        XCTAssertEqual(emb.computeUnits, .cpuOnly)
        XCTAssertEqual(plda.description, ModelInfo.plda().description)
        XCTAssertThrowsError(try speakerModelInfos(try KitModel("org/speakers", "main", ["org/speakers/speaker_segmenter/a/b", "org/speakers/speaker_segmenter/c/d"]), [:]))
        XCTAssertThrowsError(try KitModel("org/speakers", "main", ["org/other/speaker_segmenter/a/b"]))
    }

    /// TTSKit's parts: each replaces its component's variant, and the
    /// version names the model.
    func testTTSKitPartsReplaceTheirComponent() throws {
        let home = URL(fileURLWithPath: NSTemporaryDirectory())
        let m = try KitModel("org/voices", "main", ["org/voices/qwen3_tts/speech_decoder/12hz-1.7b-customvoice/W8A16"])
        let c = try ttsConfig(m, ["speech_decoder_mode": "throughput_optimized", "seed": 7], home: home, serving: true)
        XCTAssertEqual(c.model, .qwen3TTS_1_7b)
        XCTAssertEqual(c.versionDir, "12hz-1.7b-customvoice")
        XCTAssertEqual(c.speechDecoderVariant, "W8A16")
        XCTAssertEqual(c.codeDecoderVariant, TTSModelVariant.qwen3TTS_1_7b.codeDecoderVariant)
        XCTAssertEqual(c.speechDecoderMode, .throughputOptimized)
        XCTAssertEqual(c.seed, 7)
        XCTAssertFalse(c.download)
        let d = try ttsConfig(try KitModel("org/voices", "main", []), [:], home: home, serving: false)
        XCTAssertEqual(d.model, .qwen3TTS_0_6b)
        XCTAssertTrue(d.download)
    }
}
