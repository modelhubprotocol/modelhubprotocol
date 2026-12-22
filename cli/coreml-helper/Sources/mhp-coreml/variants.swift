// Variants and precisions, named by their URL. A FluidAudio repository's
// variant or precision is named by the folder it has of its own, or else by
// the bundle that sets it apart, as a path under the repository's own name:
// FluidInference/parakeet-tdt-0.6b-v3-coreml/EncoderInt4.mlmodelc is Parakeet
// v3 with its int4 encoder. The repository's name alone is the manager's
// defaults. A variant that several bundles, a folder or another repository
// set apart is named by those parts, each by its own URL next to the model's
// (the hub's parts), as a name like the model's: FluidInference/
// canary-1b-v2-coreml/EncoderInt8.mlmodelc with .../DecoderInt8.mlmodelc
// is Canary at int8. A variant fixes the load options that pick it; an app
// does not set those options, because the variant comes only from the URLs.

import FluidAudio
import Foundation

/// One variant of a repository for a manager: its path under the repository,
/// and the load options that pick it.
struct Variant {
    let path: String
    let config: JSON
}

/// One variant of a repository named by its parts: their names, and the
/// load options that pick it.
struct PartsVariant {
    let parts: [String]
    let config: JSON
}

/// A manager's variants: the load options that pick a variant or precision
/// (`a.b` for option b of option object a), the variants each repository has
/// by path, for variants named by a pattern rather than a list a parser, and
/// the variants named by parts.
struct ManagerVariants {
    let keys: [String]
    var list: (Repo) -> [Variant] = { _ in [] }
    var parse: ((Repo, String) -> Variant?)? = nil
    var byParts: (Repo) -> [PartsVariant] = { _ in [] }
}

/// The Hugging Face repository a FluidAudio repository is in: its first two
/// path components.
func hfRepository(_ repo: Repo) -> String {
    repo.rawValue.split(separator: "/").prefix(2).joined(separator: "/")
}

/// The CTC models vocabulary boosting runs on, by their repository.
func ctcPartVariants(_ repo: Repo) -> [PartsVariant] {
    [(Repo.parakeetCtc110m, "ctc110m"), (Repo.parakeetCtc06b, "ctc06b")].map {
        PartsVariant(parts: [$0.0.rawValue], config: ["ctc_variant": $0.1])
    }
}

/// Canary's precisions, each its encoder and decoder bundles.
let canaryBundles: [(CanaryPrecision, String, String)] = [
    (.int4, ModelNames.Canary.encoderInt4, ModelNames.Canary.decoderInt4),
    (.fp16, ModelNames.Canary.encoder, ModelNames.Canary.decoder),
    (.int8, ModelNames.Canary.encoderInt8, ModelNames.Canary.decoderInt8),
]

/// The Kokoro ANE-v3 folder of each language, in Kokoro's repository: FluidAudio
/// keeps these names to itself (KokoroAneV3Assets), so the helper spells them,
/// and the hub's check confirms FluidAudio fetched the folder named.
let kokoroV3Folders: [KokoroAneVariant: String] = [
    .english: "ANE-v3", .spanish: "ANE-v3", .french: "ANE-v3", .japanese: "ANE-v3/ja", .mandarin: "ANE-v3/zh",
]

/// The Nemotron split encoder's folder: FluidAudio keeps its name to itself
/// (NemotronSplitEncoder.subdirectory); the hub's check confirms it.
let nemotronSplitEncoderFolder = "encoder-split/2240ms"

func unifiedFamily(_ repo: Repo) -> UnifiedModelFamily {
    repo == .nemotronUnified ? .nemotronMultilingual(.auto) : .parakeetEnglish
}

let streamingEncoderPattern = try! NSRegularExpression(pattern: #"_encoder_streaming_(\d+)_(\d+)_(\d+)(_int8)?\.mlmodelc$"#)

/// The streaming Unified encoder of any context, as FluidAudio names it.
func streamingUnifiedVariant(_ repo: Repo, _ path: String) -> Variant? {
    let ns = path as NSString
    guard let m = streamingEncoderPattern.firstMatch(in: path, range: NSRange(location: 0, length: ns.length)) else {
        return nil
    }
    let n = (1...3).map { Int(ns.substring(with: m.range(at: $0)))! }
    let precision: UnifiedEncoderPrecision = m.range(at: 4).location != NSNotFound ? .int8 : .fp16
    guard unifiedFamily(repo).streamingEncoderFile(precision: precision, contextSuffix: "\(n[0])_\(n[1])_\(n[2])") == path
    else { return nil }
    return Variant(
        path: path,
        config: [
            "encoder_precision": precision.rawValue,
            "config": ["left_frames": n[0], "chunk_frames": n[1], "right_frames": n[2]] as JSON,
        ])
}

/// Sortformer's presets, as the helper names them, by FluidAudio's model variant.
let sortformerPresetNames: [(ModelNames.Sortformer.Variant, String)] = [
    (.fastV2, "fast_v2"), (.fastV2_1, "fast_v2_1"), (.balancedV2, "balanced_v2"), (.balancedV2_1, "balanced_v2_1"),
    (.highContextV2, "high_context_v2"), (.highContextV2_1, "high_context_v2_1"), (.efficientV2_1, "efficient_v2_1"),
]

let asrVariants = ManagerVariants(
    keys: ["encoder_precision", "ctc_variant"],
    list: { repo in
        repo != .parakeetV3
            ? []
            : ParakeetEncoderPrecision.allCases.map {
                Variant(path: $0.encoderFileName, config: ["encoder_precision": $0.rawValue])
            }
    },
    byParts: ctcPartVariants)

let variantsByManager: [String: ManagerVariants] = [
    "AsrManager": asrVariants,
    "SlidingWindowAsrManager": asrVariants,
    "UnifiedAsrManager": ManagerVariants(
        keys: ["encoder_precision", "ctc_variant"],
        list: { repo in
            UnifiedEncoderPrecision.allCases.map {
                Variant(path: unifiedFamily(repo).offlineEncoderFile(precision: $0), config: ["encoder_precision": $0.rawValue])
            }
        },
        byParts: ctcPartVariants),
    "StreamingUnifiedAsrManager": ManagerVariants(
        keys: ["encoder_precision", "ctc_variant", "config.left_frames", "config.chunk_frames", "config.right_frames"],
        list: { repo in
            let context = UnifiedConfig(family: unifiedFamily(repo)).contextSuffix
            return UnifiedEncoderPrecision.allCases.compactMap {
                streamingUnifiedVariant(repo, unifiedFamily(repo).streamingEncoderFile(precision: $0, contextSuffix: context))
            }
        },
        parse: streamingUnifiedVariant,
        byParts: ctcPartVariants),
    "CanaryManager": ManagerVariants(
        keys: ["precision"],
        byParts: { repo in
            canaryBundles.map { precision, encoder, decoder in
                PartsVariant(
                    parts: ["\(repo.rawValue)/\(encoder).mlmodelc", "\(repo.rawValue)/\(decoder).mlmodelc"],
                    config: ["precision": precision.rawValue])
            }
        }),
    "CoherePipeline": ManagerVariants(
        keys: ["decoder_variant"],
        list: { _ in
            cohereDecoderVariants.sorted { $0.key < $1.key }.map {
                Variant(path: $0.value.compiledFileName, config: ["decoder_variant": $0.key])
            }
        }),
    "SenseVoiceManager": ManagerVariants(
        keys: ["precision"],
        list: { _ in
            [
                Variant(path: ModelNames.SenseVoice.encoderFile, config: ["precision": "fp16"]),
                Variant(path: ModelNames.SenseVoice.encoderInt8File, config: ["precision": "int8"]),
                Variant(path: ModelNames.SenseVoice.encoderFp32File, config: ["precision": "fp32"]),
            ]
        }),
    "SortformerDiarizer": ManagerVariants(
        keys: ["config.preset", "config.precision"],
        list: { _ in
            sortformerPresetNames.flatMap { variant, preset in
                ModelNames.Sortformer.ModelPrecision.allCases.map {
                    Variant(
                        path: variant.fileName(precision: $0),
                        config: ["config": ["preset": preset, "precision": $0.rawValue] as JSON])
                }
            }
        }),
    "OfflineSortformerDiarizer": ManagerVariants(
        keys: ["precision"],
        list: { _ in
            ModelNames.Sortformer.ModelPrecision.allCases.map {
                Variant(path: ModelNames.Sortformer.offlineBundle(precision: $0), config: ["precision": $0.rawValue])
            }
        }),
    "LSEENDDiarizer": ManagerVariants(
        keys: ["step_size"],
        list: { _ in
            LSEENDStepSize.allCases.map {
                Variant(path: "\($0)", config: ["step_size": snake(String(describing: $0))])
            }
        }),
    "Nemotron3Diarizer": ManagerVariants(
        keys: ["config.preset"],
        list: { _ in
            nemotron3Presets.sorted { $0.key < $1.key }.map {
                Variant(path: "\($0.value.hubSubdirectory)/\($0.value.modelFileName)", config: ["config": ["preset": $0.key] as JSON])
            }
        }),
    "LocalVqeManager": ManagerVariants(
        keys: ["variant", "chunk"],
        list: { _ in
            LocalVqeVariant.allCases.flatMap { v in
                LocalVqeChunk.allCases.map {
                    Variant(
                        path: ModelNames.LocalVQE.modelFile(variant: v, chunk: $0),
                        config: ["variant": v.rawValue, "chunk": $0.rawValue])
                }
            }
        }),
    // A language code picks only the folder: any code of the latin languages
    // is the latin folder, so the folder's variant passes one of them.
    "StreamingNemotronMultilingualAsrManager": ManagerVariants(
        keys: ["language_code", "chunk_ms", "split_encoder"],
        list: { _ in
            [("latin", "en"), ("multilingual", "auto")].flatMap { folder, code in
                [560, 1120, 2240, 4480].map {
                    Variant(path: "\(folder)/\($0)ms", config: ["language_code": code, "chunk_ms": $0])
                }
            }
        },
        byParts: { repo in
            [PartsVariant(parts: ["\(repo.rawValue)/\(nemotronSplitEncoderFolder)"], config: ["split_encoder": true])]
        }),
    "KokoroAneManager": ManagerVariants(
        keys: ["version"],
        byParts: { repo in
            // A repository folder holds one language's model, or several that share it.
            let folders = Set((kokoroVariants[repo] ?? []).compactMap { kokoroV3Folders[$0] })
            return folders.sorted().map {
                PartsVariant(parts: ["\(hfRepository(repo))/\($0)"], config: ["version": KokoroAneVersion.v3.rawValue])
            }
        }),
    "Supertonic3Manager": ManagerVariants(
        keys: ["vector_estimator"],
        list: { _ in
            [Variant(path: ModelNames.Supertonic3.vectorEstimatorFile, config: ["vector_estimator": "fp16_dynamic"])]
                + Supertonic3Quantization.allCases.map {
                    Variant(
                        path: ModelNames.Supertonic3.vectorEstimatorFile(precisionSuffix: $0.rawValue, bucket: nil),
                        config: ["vector_estimator": ["dynamic": $0.rawValue] as JSON])
                }
        },
        byParts: { repo in
            Supertonic3Quantization.allCases.map { q in
                PartsVariant(
                    parts: ModelNames.Supertonic3.aneBuckets.map {
                        "\(repo.rawValue)/\(ModelNames.Supertonic3.vectorEstimatorFile(precisionSuffix: q.rawValue, bucket: $0))"
                    },
                    config: ["vector_estimator": ["ane_bucketed": q.rawValue] as JSON])
            }
        }),
    "ChatterboxNanoManager": ManagerVariants(
        keys: ["output_capacity"],
        byParts: { repo in
            [
                (ChatterboxNanoOutputCapacity.standard, ModelNames.ChatterboxNano.flowFile, ModelNames.ChatterboxNano.vocoderFile),
                (.extended, ModelNames.ChatterboxNano.flowFileExtended, ModelNames.ChatterboxNano.vocoderFileExtended),
            ].map { capacity, flow, vocoder in
                PartsVariant(
                    parts: ["\(repo.rawValue)/\(flow)", "\(repo.rawValue)/\(vocoder)"], config: ["output_capacity": capacity.rawValue])
            }
        }),
    "PocketTtsSmallManager": ManagerVariants(
        keys: ["model"],
        list: { _ in PocketTtsSmallModel.allCases.map { Variant(path: $0.repoSubdirectory, config: ["model": $0.rawValue]) } }),
    "LuxTtsManager": ManagerVariants(
        keys: ["variant"],
        list: { _ in
            [ModelNames.LuxTts.gpuVariant, ModelNames.LuxTts.aneVariant].map { Variant(path: $0, config: ["variant": $0]) }
        }),
]

/// A model's name: a FluidAudio repository, and a variant's path under it.
func resolve(_ name: String) throws -> (Repo, String?) {
    let match = Repo.allCases.filter { name == $0.rawValue || name.hasPrefix($0.rawValue + "/") }
        .max { $0.rawValue.count < $1.rawValue.count }
    guard let repo = match else { throw HelperError("FluidAudio has no repository \(name)") }
    let rest = String(name.dropFirst(repo.rawValue.count))
    return (repo, rest.isEmpty ? nil : String(rest.dropFirst()))
}

/// The load options that pick the manager's variant of the model, by its
/// path and its parts, or nil if the manager has no such variant.
func variantConfig(_ b: Binding, _ repo: Repo, _ path: String?, _ parts: [String]) -> JSON? {
    var config: JSON = [:]
    let v = variantsByManager[b.manager]
    if let path {
        guard let v, let found = v.list(repo).first(where: { $0.path == path })?.config ?? v.parse?(repo, path)?.config
        else { return nil }
        config = found
    }
    if parts.isEmpty { return config }
    guard let v, let found = v.byParts(repo).first(where: { Set($0.parts) == Set(parts) }) else { return nil }
    return merged(config, found.config)
}

/// An app's load options with the variant's: an option that picks a variant
/// or precision is refused, with the reason.
func loadConfig(_ b: Binding, _ repo: Repo, _ config: JSON, _ variant: JSON) throws -> JSON {
    let v = variantsByManager[b.manager]
    for key in v?.keys ?? [] {
        let parts = key.split(separator: ".").map(String.init)
        let set = parts.count == 1 ? config.has(parts[0]) : ((config[parts[0]] as? JSON)?.has(parts[1]) ?? false)
        guard set else { continue }
        let named = !(v?.list(repo).isEmpty ?? true) || v?.parse != nil || !(v?.byParts(repo).isEmpty ?? true)
        throw HelperError(
            named
                ? "\(key) comes from the model's URLs: ask for the variant or precision by its own URL, or by its parts' URLs"
                : "\(key) picks parts that are not the model's: the model has only the parts its URL names")
    }
    return merged(config, variant)
}

/// a with b's values, objects merged key by key.
func merged(_ a: JSON, _ b: JSON) -> JSON {
    var out = a
    for (k, v) in b {
        if let vo = v as? JSON, let ao = out[k] as? JSON {
            out[k] = merged(ao, vo)
        } else {
            out[k] = v
        }
    }
    return out
}

/// Serving runs offline, from the files the model's check fetched: an option
/// or a call that needs other files is refused, with the reason.
func explained(_ error: Error) -> Error {
    let needed: String
    switch error {
    case DownloadError.networkDisabled(let operation): needed = operation
    case DownloadError.modelMissing(let repo, let missing): needed = "\(repo): \(missing.joined(separator: ", "))"
    default: return error
    }
    return HelperError(
        "this needs files the model's check before download did not fetch (\(needed)): "
            + "a variant or precision comes only from the model's URLs")
}
