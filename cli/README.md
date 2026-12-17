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
| `POST /control/v1/clients/{id}/accept`, `/reject`, `/revoke` | the user's decision on a client |
| `DELETE /control/v1/clients/{id}` | remove a client: its registration, token, usage records and recorded needs; the models it used stay; if it comes back it registers as new and waits for acceptance |
| `GET /control/v1/events` | server-sent events: `client_registered` when a new client registers, and `changed` (with `what`: `clients`, `models` or `downloads`) after every change, at most twice a second for a download in progress, so a UI updates on events and never polls |
| `GET /control/v1/downloads` | every download kept (in `downloads.json`), with the clients that asked for it and when |
| `POST /control/v1/downloads/{id}/cancel`, `/retry` | cancel a running download; retry a failed or cancelled one |
| `GET /control/v1/models` | every model, its size on disk, and the clients that asked for it or ran it (`usage.json`, kept on this computer and never shown to clients): their use cases and when, run counts and time per use case, failed runs with the last 20 errors, and remembered fit tests; empty for a model no client uses |
| `DELETE /control/v1/models/{id}` | delete a model and its usage records, apps using it included (refused while its download runs) |
| `GET /control/v1/needs` | needs nothing on this computer could serve (a `resolve` that answered `missing`), per client, with a count and when (`needs.json`) |
| `GET /control/v1/disk` | for each client, the disk space of the models only it uses; and the models no client uses |

## Tests

`go test ./...` runs the specification tests against an in-process hub and a fake model source; they need no internet and no engine.
