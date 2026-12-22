# mhp: the Model Hub Protocol reference hub

A command-line hub that implements the [Model Hub Protocol](https://modelhubprotocol.com/spec.html) on macOS (Apple Silicon), with tests for the specification.

## Build

```
cd cli
go build -o mhp .
(cd coreml-helper && swift build -c release)   # Core ML engine
(cd mlx-helper && swift build -c release)      # MLX engine
```

## Runtimes, one per model format

| Format | Runtime | Where the hub finds it |
|---|---|---|
| GGUF | llama.cpp's own server, `llama-server` | `MHP_LLAMA_SERVER`, else `llama/llama-server` next to `mhp`, else `PATH` |
| ONNX | ONNX Runtime, in the hub through its C API (the header of ONNX Runtime 1.32.0 in `onnxruntime/`) | `MHP_ONNXRUNTIME_LIB`, else `libonnxruntime.dylib` next to `mhp`, else Homebrew's |
| MLX | `mhp-mlx`, a Swift helper on mlx-swift-lm 3.33.0 (MLXLLM, MLXVLM, MLXEmbedders, MLXRerankers) | `mlx-helper` built, or `MHP_MLX_HELPER`; building it needs Xcode's Metal Toolchain |
| Core ML | `mhp-coreml`, a Swift helper on FluidAudio 0.18.8, every manager, and on argmax-oss-swift 1.2.0: WhisperKit, SpeakerKit and TTSKit | `coreml-helper` built, or `MHP_COREML_HELPER` |

`GET /mhp/v1/hub` lists the runtimes that can run here, with their versions.

A loaded model's API is its runtime's own: llama-server's HTTP calls that run the model, ONNX Runtime's `get_input_output_info`, `get_model_metadata` and `run`, and the functions of the mlx-swift-lm library, FluidAudio manager or argmax-oss-swift kit that loaded it, as `mhp-mlx libraries`, `mhp-coreml repos` and `mhp-coreml kits` list them (`POST {api}/{function}`, JSON in, JSON out, or NDJSON pieces then the result). Load options shape how the model runs: llama-server's options (`ctx-size`, `n-gpu-layers` and the like), ONNX Runtime's session options, mlx-swift-lm's `library`, FluidAudio's `manager` and `config`, argmax-oss-swift's `kit` and `config`. A client that closes its request stops the call: the hub sends the helper a stop line, and the library stops as it allows. Calls that would record from the microphone or play to the speakers (WhisperKit's streaming and live recording, TTSKit's `play`) are refused with `call_not_allowed`. Options and calls that name files on this computer, and the network address and port, are refused, and so is a call that names an image, audio or video by a URL in place of its data (a `data:` URI or base64): only the hub downloads. llama-server starts with none of the hub's `LLAMA_` environment variables, which it would read as options. A FluidAudio variant or precision is named by its own URL, the tree URL of its folder or of the bundle that sets it apart, or by the parts that set it apart, each by its own URL in `parts`; `mhp-coreml repos` lists them, and a `config` that would pick one is refused. A WhisperKit model is named by its folder's tree URL; a repository URL with no folder is refused with `file_required`, listing the folders. A SpeakerKit or TTSKit model named by its repository URL is the kit's default set, and each component that differs is named in `parts` by its folder's tree URL in the same repository. The kits fetch what they need (WhisperKit its tokenizer, TTSKit Qwen's) through the hub, and serve offline. WhisperKit's components are called by their own functions too, named `<component>.<function>` (`audio_processor.`, `feature_extractor.`, `audio_encoder.`, `text_decoder.`, `tokenizer.`, `segment_seeker.`); a tensor travels as `{shape, data_type, data}` (float16, float32, float64 or int32; the data base64 float32), an audio buffer as `{sample_rate, channels}`, and the decoder's inputs stay in the helper by id until `release`. ONNX Runtime's `run` answers a tensor as `{element_type, dimensions, data}` (or `strings`), a sequence as a list of its values, and a map as an object of its values by key, each value a scalar tensor.

## Run

```
./mhp serve                 # 127.0.0.1:7777, data in ~/.modelhub (MHP_HOME overrides)
./mhp serve --parent-pid <pid>   # also stop when process <pid> exits (an app that runs the hub)
./mhp serve --control-socket <path>   # also serve the user's controls on a unix socket, mode 0600
./mhp clients               # who asked to use the hub
./mhp accept <client-id>    # the user accepts a client
./mhp models                # models in the store
```

## Control interface

What the user does in a hub's own UI, served only on the unix socket given to `--control-socket` (mode 0600), never on 127.0.0.1:7777, so a client cannot accept itself:

| Request | What it does |
|---|---|
| `GET /control/v1/clients` | every client, its status and when the user last accepted it (never its token) |
| `POST /control/v1/clients/{id}/accept`, `/reject` | the user's decision on a client |
| `DELETE /control/v1/clients/{id}` | remove a client: its registration, token, usage records and recorded needs; the models it used stay; if it comes back it registers as new and waits for acceptance |
| `GET /control/v1/events` | server-sent events: `client_registered` when a new client registers, and `changed` (with `what`: `clients`, `models`, `downloads` or `needs`) after every change, at most twice a second for a download in progress, so a UI updates on events and never polls |
| `GET /control/v1/downloads` | every download kept (in `downloads.json`), with the clients that asked for it and when |
| `POST /control/v1/downloads/{id}/cancel`, `/retry` | cancel a running download, which goes with everything it fetched; retry a failed one (a cancelled one is refused with `not_retryable`: a new request starts it again) |
| `GET /control/v1/models` | every model, its capabilities (the identifiers the apps reported), its size on disk, and the clients that asked for it or ran it (`usage.json`, kept on this computer and never shown to clients): the capabilities each reported and when, its loads, run counts and time per call, and failed calls with the last 20 errors; empty for a model no client uses |
| `DELETE /control/v1/models/{id}` | delete a model and its usage records, apps using it included (refused with `download_running` while its download is in progress; cancel the download instead) |
| `POST /control/v1/models/{id}/check` | run the runtime's check again on the stored model's own files, downloading nothing (FluidAudio and argmax-oss-swift run offline on the model's home), and store the ways it loads the model now; a check that fails (`load_failed`) changes nothing |
| `GET /control/v1/needs` | the model URL (and parts) and capability combination of each `resolve` that answered `missing`, per client, with a count and when (`needs.json`) |
| `GET /control/v1/disk` | for each client, the disk space of the models only it uses; and the models no client uses |

## Tests

`go test ./...` runs the specification tests against an in-process hub and a fake Hugging Face that serves files the tests build. The runtime tests download real small models from Hugging Face through the hub into its store, `~/.modelhub/models` (ggml-org/tiny-llamas, onnx-community/silero-vad, mlx-community/SmolLM-135M-Instruct-4bit, FluidInference/silero-vad-coreml), with the test hub's clients, usage, needs and downloads in a home of its own, and run them in the runtimes above; a test whose runtime is missing is skipped. `MHP_TEST_FLUIDAUDIO_MANAGERS=1` also runs 15 FluidAudio managers, each with its smallest model, downloaded the same way. `TestEveryWhisperKitFunctionWithSpeech` runs on argmaxinc/whisperkit-coreml's openai_whisper-large-v3-v20240930_626MB from the store, with speech from macOS's `say`; while it is not stored, `MHP_TEST_WHISPERKIT_LOCAL_COPY` names a folder holding a copy of its repositories (argmaxinc/whisperkit-coreml and openai/whisper-large-v3, each in a folder by its name), served as below, and a file the copy does not hold fails the test rather than being downloaded. `TestEveryMLXVLMFunctionWithAPicture` runs on mlx-community/Qwen2-VL-2B-Instruct-4bit from the store; while it is not stored, `MHP_TEST_MLX_LOCAL_COPY` names a folder holding a copy of its files, served to the hub in place of Hugging Face's, which the hub checks against Hugging Face's checksums and stores.
