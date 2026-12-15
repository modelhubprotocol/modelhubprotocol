# mhp: the Model Hub Protocol reference hub

A command-line hub that implements the [Model Hub Protocol](https://modelhubprotocol.com/spec.html) on macOS (Apple Silicon), with tests for the specification.

## Build

```
cd cli
go build -o mhp .
(cd coreml-helper && swift build -c release)   # Core ML engine
(cd mlx-helper && swift build -c release)      # MLX engine
```

## Engines, one per model format

| Format | Engine | Needs |
|---|---|---|
| GGUF | llama.cpp's `llama-server` | `brew install llama.cpp` |
| ONNX | ONNX Runtime | `brew install onnxruntime` |
| MLX | `mhp-mlx`, a Swift helper using mlx-swift-lm 3.33.0 (text.generate, vision.describe, vision.ground) | `mlx-helper` built (or `MHP_MLX_HELPER`); building it needs Xcode's Metal Toolchain |
| Core ML | `mhp-coreml`, a Swift helper using FluidAudio | `coreml-helper` built (or `MHP_COREML_HELPER`) |

`GET /mhp/v1/hub` lists the formats whose engine is installed.

## Run

```
./mhp serve                 # 127.0.0.1:7777, data in ~/.modelhub (MHP_HOME overrides)
./mhp serve --parent-pid <pid>   # also stop when process <pid> exits (an app that runs the hub)
./mhp clients               # who asked to use the hub
./mhp accept <client-id>    # the user accepts a client
./mhp models                # models in the store
```

## Tests

`go test ./...` runs the specification tests against an in-process hub and a fake model source; they need no internet and no engine.
