package main

// The four runtimes, each with a real small model the hub downloads from
// Hugging Face into its store, ~/.modelhub/models: the check before download
// is the runtime's own load on a stand-in, a model the runtime cannot load
// (a file built here, served by the fake Hugging Face) is refused before
// download, and a loaded model answers through the runtime's own API.
//
// The runtimes: llama-server at MHP_LLAMA_SERVER, the ONNX Runtime library
// at MHP_ONNXRUNTIME_LIB, and the helpers built in mlx-helper and
// coreml-helper (or MHP_MLX_HELPER, MHP_COREML_HELPER).

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

func needRuntime(t *testing.T, format string) {
	t.Helper()
	if err := runtimes[format].Available(); err != nil {
		t.Skipf("%s: %v", format, err)
	}
}

// helpers are found next to the test binary's source folder.
func useBuiltHelpers(t *testing.T) {
	for env, p := range map[string]string{
		"MHP_MLX_HELPER":    "mlx-helper/.build/release/mhp-mlx",
		"MHP_COREML_HELPER": "coreml-helper/.build/release/mhp-coreml",
	} {
		if os.Getenv(env) == "" {
			abs, _ := filepath.Abs(p)
			t.Setenv(env, abs)
		}
	}
}

const stories = "https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories260K.gguf"

func TestLlamaCppCheckLoadAndCall(t *testing.T) {
	needRuntime(t, "gguf")
	// A header that reads, of an architecture llama.cpp does not know.
	broken := setupHub(t, newFakeHF().add("org/broken", "broken.gguf",
		gguf(map[string]string{"general.architecture": "llamz", "general.name": "broken"}, 4<<10)))
	code, out := broken.do("POST", "/mhp/v1/models/download", broken.app("a"), ask("https://huggingface.co/org/broken/blob/main/broken.gguf", and("chat")))
	if code != 422 || errCode(out) != "load_failed" || !strings.Contains(errMessage(out), "llama.cpp did not load the model") {
		t.Fatalf("a model llama.cpp cannot load: %d %v", code, out)
	}
	if broken.hf.wholeDownloads("org/broken") != 0 {
		t.Error("the refused model was downloaded")
	}

	h := setupRealHub(t)
	tok := h.app("a")
	_, d := h.download(tok, ask(stories, and("chat")))
	if d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	id := d["model_id"].(string)
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": map[string]any{"ctx-size": 256, "n-gpu-layers": 0}}); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	code, out = h.do("POST", "/mhp/v1/models/"+id+"/api/completion", tok, map[string]any{"prompt": "Once upon a time", "n_predict": 8, "temperature": 0})
	if code != 200 {
		t.Fatalf("completion: %d %v", code, out)
	}
	if _, ok := out["content"].(string); !ok {
		t.Errorf("llama-server's own answer: %v", out)
	}
	// The runtime's own answer to a call it refuses passes back unchanged.
	code, out = h.do("POST", "/mhp/v1/models/"+id+"/api/tokenize", tok, map[string]any{"content": "hello", "with_pieces": true})
	if code != 200 || out["tokens"] == nil {
		t.Errorf("tokenize: %d %v", code, out)
	}
	if code, out := h.do("GET", "/mhp/v1/models/"+id+"/api/slots", tok, nil); code != 403 || errCode(out) != "call_not_allowed" {
		t.Errorf("slots: %d %v", code, out)
	}
	if code, _ := h.do("POST", "/mhp/v1/models/"+id+"/unload", tok, nil); code != 200 {
		t.Errorf("unload: %d", code)
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/completion", tok, map[string]any{"prompt": "x"}); code != 409 || errCode(out) != "not_loaded" {
		t.Errorf("after unload: %d %v", code, out)
	}
	if l := leftovers(t, h.store); len(l) != 0 {
		t.Errorf("left behind: %v", l)
	}
}

const sileroONNX = "https://huggingface.co/onnx-community/silero-vad/blob/main/onnx/model.onnx"

func f32(n int, v float32) string {
	b := make([]byte, 4*n)
	for i := 0; i < n; i++ {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	return base64.StdEncoding.EncodeToString(b)
}

// Point 5 with media: every place llama-server reads media from refuses a
// URL (it would download an http(s) one by itself, or read a file:// one),
// and passes a data: URI or base64.
func TestLlamaCppMediaByURLIsRefused(t *testing.T) {
	part := func(p map[string]any) map[string]any {
		return map[string]any{"messages": []any{map[string]any{"role": "user", "content": []any{p}}}}
	}
	for _, url := range []string{"https://example.com/a.png", "http://127.0.0.1/a.wav", "file:///etc/hosts", "ftp://h/a", "httpexample"} {
		for name, body := range map[string]any{
			"image_url":        part(map[string]any{"type": "image_url", "image_url": map[string]any{"url": url}}),
			"input_audio.data": part(map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": url, "format": "wav"}}),
			"input_audio.url":  part(map[string]any{"type": "input_audio", "input_audio": map[string]any{"url": url}}),
			"input_video":      part(map[string]any{"type": "input_video", "input_video": map[string]any{"url": url}}),
			"video_url":        part(map[string]any{"type": "video_url", "video_url": map[string]any{"url": url}}),
			"input_image":      map[string]any{"input": []any{map[string]any{"role": "user", "content": []any{map[string]any{"type": "input_image", "image_url": url}}}}},
			"rerank image":     map[string]any{"query": "q", "documents": []any{map[string]any{"image": []any{"data:image/png;base64,AA==", url}}}},
		} {
			b, _ := json.Marshal(body)
			if e := llamaMediaByURL(b); e == nil || e.Code != "call_not_allowed" || !strings.Contains(e.Message, "only the hub downloads") {
				t.Errorf("%s %s: %v", name, url, e)
			}
		}
	}
	b, _ := json.Marshal(map[string]any{"messages": []any{map[string]any{"role": "user", "content": []any{map[string]any{"type": "image",
		"source": map[string]any{"type": "url", "url": "https://example.com/a.png"}}}}}})
	if e := llamaMediaByURL(b); e == nil || e.Code != "call_not_allowed" {
		t.Errorf("an Anthropic image source of type url: %v", e)
	}
	for name, body := range map[string]any{
		"data: URI":           part(map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,iVBORw0KGgo="}}),
		"base64 audio":        part(map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": "UklGRiQAAABXQVZF", "format": "wav"}}),
		"a URL in the text":   part(map[string]any{"type": "text", "text": "read https://example.com/a.png"}),
		"an Anthropic base64": map[string]any{"messages": []any{map[string]any{"role": "user", "content": []any{map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}}}}},
		"a tool's schema":     map[string]any{"tools": []any{map[string]any{"type": "function", "function": map[string]any{"name": "f", "parameters": map[string]any{"properties": map[string]any{"image_url": map[string]any{"type": "string"}}}}}}},
		"a prompt":            map[string]any{"prompt": "see file:///etc/hosts"},
	} {
		b, _ := json.Marshal(body)
		if e := llamaMediaByURL(b); e != nil {
			t.Errorf("%s: refused: %v", name, e)
		}
	}
}

// The refusal on the real server, before llama-server sees the call; a data:
// URI goes to llama-server, which answers it itself. The hub's LLAMA_
// variables do not reach llama-server: an API key there would lock the
// hub's own calls out.
func TestLlamaCppRefusesMediaByURLAndTakesNoEnvironmentOptions(t *testing.T) {
	needRuntime(t, "gguf")
	t.Setenv("LLAMA_API_KEY", "not-the-hubs")
	t.Setenv("LLAMA_ARG_API_KEY", "not-the-hubs")
	h := setupRealHub(t)
	tok := h.app("a")
	_, d := h.download(tok, ask(stories, and("chat")))
	if d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	id := d["model_id"].(string)
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": map[string]any{"ctx-size": 256, "n-gpu-layers": 0}}); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	defer h.do("POST", "/mhp/v1/models/"+id+"/unload", tok, nil)
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/completion", tok, map[string]any{"prompt": "Once", "n_predict": 1}); code != 200 {
		t.Errorf("a call with LLAMA_API_KEY in the hub's environment: %d %v", code, out)
	}
	msg := func(url string) map[string]any {
		return map[string]any{"messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "what is this"},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": url}}}}}}
	}
	code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/v1/chat/completions", tok, msg("https://example.com/a.png"))
	if code != 403 || errCode(out) != "call_not_allowed" || !strings.Contains(errMessage(out), "image_url.url names media by a URL") {
		t.Errorf("an image by URL: %d %v", code, out)
	}
	code, out = h.do("POST", "/mhp/v1/models/"+id+"/api/v1/chat/completions", tok, msg("data:image/png;base64,iVBORw0KGgo="))
	if code == 403 || errCode(out) == "call_not_allowed" || !strings.Contains(fmt.Sprint(out), "image input is not supported") {
		t.Errorf("an image as data goes to llama-server: %d %v", code, out)
	}
}

func TestOnnxRuntimeCheckLoadAndCall(t *testing.T) {
	needRuntime(t, "onnx")
	model := scalarONNX()
	cut := setupHub(t, newFakeHF().add("org/cut", "model.onnx", model[:len(model)/2])) // cut short: not a model
	code, out := cut.do("POST", "/mhp/v1/models/download", cut.app("a"), ask("https://huggingface.co/org/cut/blob/main/model.onnx", and("vad")))
	if code != 422 || errCode(out) != "load_failed" {
		t.Errorf("a cut model: %d %v", code, out)
	}
	if cut.hf.wholeDownloads("org/cut") != 0 {
		t.Error("the refused model was downloaded")
	}

	h := setupRealHub(t)
	tok := h.app("a")
	code, out = h.do("POST", "/mhp/v1/models/download", tok, ask("https://huggingface.co/onnx-community/silero-vad", and("vad")))
	if code != 400 || errCode(out) != "file_required" {
		t.Errorf("a repository of several ONNX models: %d %v", code, out)
	}
	_, d := h.download(tok, ask(sileroONNX, and("vad")))
	if d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	id := d["model_id"].(string)
	opts := map[string]any{"intra_op_num_threads": 1, "graph_optimization_level": "all", "config_entries": map[string]any{"session.intra_op.allow_spinning": "0"}}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": opts}); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	for _, bad := range []map[string]any{
		{"config_entries": map[string]any{"session.optimized_model_filepath": "/tmp/x.onnx"}},
		{"config_entries": map[string]any{"optimization.memory_optimizer_config": "/etc/hosts"}},
		{"optimized_model_filepath": "/tmp/x.onnx"},
		{"execution_providers": []any{map[string]any{"name": "CoreML", "options": map[string]any{"ModelCacheDirectory": "/tmp"}}}},
		{"enable_profiling": true},
	} {
		if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": bad}); code != 400 {
			t.Errorf("options %v: %d %v, want 400", bad, code, out)
		}
	}
	h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": opts})
	code, out = h.do("POST", "/mhp/v1/models/"+id+"/api/get_input_output_info", tok, nil)
	if code != 200 || len(out["inputs"].([]any)) != 3 {
		t.Fatalf("io info: %d %v", code, out)
	}
	code, out = h.do("POST", "/mhp/v1/models/"+id+"/api/get_model_metadata", tok, nil)
	if _, ok := out["custom_metadata_map"].(map[string]any); code != 200 || !ok || out["producer_name"] == nil {
		t.Errorf("metadata: %d %v", code, out)
	}
	code, out = h.do("POST", "/mhp/v1/models/"+id+"/api/run", tok, map[string]any{"inputs": map[string]any{
		"input": map[string]any{"element_type": "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT", "dimensions": []int{1, 512}, "data": f32(512, 0)},
		"state": map[string]any{"element_type": "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT", "dimensions": []int{2, 1, 128}, "data": f32(256, 0)},
		"sr":    map[string]any{"element_type": "ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64", "dimensions": []int{}, "data": base64.StdEncoding.EncodeToString(binary.LittleEndian.AppendUint64(nil, 16000))},
	}})
	if code != 200 || out["outputs"] == nil {
		t.Errorf("run: %d %v", code, out)
	}
	if l := leftovers(t, h.store); len(l) != 0 {
		t.Errorf("left behind: %v", l)
	}
}

const smolLM = "https://huggingface.co/mlx-community/SmolLM-135M-Instruct-4bit"

func TestMLXCheckLoadAndCall(t *testing.T) {
	useBuiltHelpers(t)
	needRuntime(t, "mlx")
	// A config that names an architecture none of the libraries knows.
	odd := setupHub(t, newFakeHF().
		add("org/odd", "config.json", []byte(`{"model_type":"no_such_architecture","hidden_size":8}`)).
		add("org/odd", "model.safetensors", safetensors(16)))
	code, out := odd.do("POST", "/mhp/v1/models/download", odd.app("a"), ask("https://huggingface.co/org/odd", and("chat")))
	if code != 422 || errCode(out) != "load_failed" {
		t.Errorf("an architecture no library knows: %d %v", code, out)
	}
	if odd.hf.wholeDownloads("org/odd") != 0 {
		t.Error("the refused model was downloaded")
	}

	h := setupRealHub(t)
	tok := h.app("a")
	_, d := h.download(tok, ask(smolLM, and("chat")))
	if d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	id := d["model_id"].(string)
	m, _ := h.store.Model(id)
	if !contains(m.Loaders, "MLXLLM") {
		t.Errorf("loaders %v, want MLXLLM among them", m.Loaders)
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": map[string]any{"library": "MLXLLM"}}); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	code, out = h.do("POST", "/mhp/v1/models/"+id+"/api/encode", tok, map[string]any{"text": "hello"})
	if code != 200 {
		t.Errorf("encode: %d %v", code, out)
	}
	code, body := h.raw("POST", "/mhp/v1/models/"+id+"/api/generate", tok,
		[]byte(`{"chat":[{"role":"user","content":"Say hi."}],"parameters":{"max_tokens":4,"temperature":0}}`))
	if code != 200 {
		t.Fatalf("generate: %d %s", code, body)
	}
	lines := 0
	var last map[string]any
	sc := bufio.NewScanner(bytes.NewReader(body))
	for sc.Scan() {
		lines++
		last = nil
		_ = json.Unmarshal(sc.Bytes(), &last)
	}
	if lines < 2 || last == nil || last["info"] == nil {
		t.Errorf("generate: %d lines, last %v; want pieces then the library's info", lines, last)
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/load_file", tok, map[string]any{"path": "/etc/hosts"}); code != 403 {
		t.Errorf("a function the library does not have: %d %v", code, out)
	}
	if l := leftovers(t, h.store); len(l) != 0 {
		t.Errorf("left behind: %v", l)
	}
}

// The hub serves the functions mhp-mlx lists for a library, and every one of
// them can be called, on a stored model of each library: SmolLM (MLXLLM),
// SmolVLM 256M (MLXVLM, with text: mlx-swift-lm 3.33.0's Idefics3 traps on
// this model's pictures, its image token being 49190, not the 49153 the
// processor puts in the prompt), LFM2.5 Embedding 350M
// (MLXEmbedders) and Qwen3 Reranker 0.6B (MLXRerankers). A function the
// helper does not list is refused before it reaches the helper.
func TestEveryFunctionMLXServesCanBeCalled(t *testing.T) {
	useBuiltHelpers(t)
	needRuntime(t, "mlx")
	out, err := exec.Command(mlxHelper(), "libraries").Output()
	if err != nil {
		t.Fatal(err)
	}
	var listed map[string][]string
	if err := json.Unmarshal(out, &listed); err != nil {
		t.Fatal(err)
	}
	for _, lib := range []string{"MLXLLM", "MLXVLM", "MLXEmbedders", "MLXRerankers"} {
		if len(listed[lib]) == 0 {
			t.Errorf("mhp-mlx lists no functions for %s", lib)
		}
	}
	chat := `{"chat":[{"role":"user","content":"Say hi."}],"parameters":{"max_tokens":2,"temperature":0}}`
	language := map[string]string{
		"generate":            chat,
		"generate_tokens":     chat,
		"encode":              `{"text":"hello"}`,
		"decode":              `{"tokens":[1,2]}`,
		"apply_chat_template": `{"messages":[{"role":"user","content":"hi"}]}`,
	}
	documents := `{"query":"What is a cat?","documents":["A cat is a small animal.","The sky is blue."],"top_k":1}`
	cases := []struct {
		lib, url, tag string
		calls         map[string]string
	}{
		{"MLXLLM", smolLM, "chat", language},
		{"MLXVLM", "https://huggingface.co/mlx-community/SmolVLM-256M-Instruct-4bit", "vision", language},
		{"MLXEmbedders", "https://huggingface.co/mlx-community/LFM2.5-Embedding-350M-4bit", "embed", map[string]string{
			"embed":  `{"input_ids":[[1,2,3]],"attention_mask":[[1,1,1]],"normalize":true}`,
			"encode": `{"text":"hello"}`,
			"decode": `{"tokens":[1,2]}`,
		}},
		{"MLXRerankers", "https://huggingface.co/mlx-community/Qwen3-Reranker-0.6B-4bit", "rerank", map[string]string{
			"scores": documents,
			"rerank": documents,
		}},
	}
	h := setupRealHub(t)
	tok := h.app("a")
	for _, c := range cases {
		t.Run(c.lib, func(t *testing.T) {
			_, d := h.download(tok, ask(c.url, and(c.tag)))
			if d["status"] != "done" {
				t.Fatalf("download: %v", d)
			}
			id := d["model_id"].(string)
			// The check runs again on the stored files: a model stored by a
			// hub whose check missed a library gets it, with nothing
			// downloaded.
			m, apiErr := h.srv.Recheck(context.Background(), id)
			if apiErr != nil {
				t.Fatalf("recheck: %v", apiErr)
			}
			if !slices.Contains(m.Loaders, c.lib) {
				t.Fatalf("the recheck found %v, not %s", m.Loaders, c.lib)
			}
			if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": map[string]any{"library": c.lib}}); code != 200 {
				t.Fatalf("load: %d %v", code, out)
			}
			defer h.do("POST", "/mhp/v1/models/"+id+"/unload", tok, nil)
			for _, f := range listed[c.lib] {
				body, ok := c.calls[f]
				if !ok {
					t.Errorf("%s's %s: the test has no call for it", c.lib, f)
					continue
				}
				code, answer := h.raw("POST", "/mhp/v1/models/"+id+"/api/"+f, tok, []byte(body))
				if code != 200 || bytes.Contains(answer, []byte(`"error"`)) {
					t.Errorf("%s's %s: %d %.300s", c.lib, f, code, answer)
				}
			}
			if code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/score", tok, map[string]any{"query": "q", "documents": []string{"d"}}); code != 403 || errCode(out) != "call_not_allowed" {
				t.Errorf("a function the helper does not serve: %d %v", code, out)
			}
		})
	}
}

const sileroCoreML = "https://huggingface.co/FluidInference/silero-vad-coreml"

func TestFluidAudioCheckLoadAndCall(t *testing.T) {
	useBuiltHelpers(t)
	needRuntime(t, "coreml")
	h := setupRealHub(t)
	tok := h.app("a")
	_, d := h.download(tok, ask(sileroCoreML, and("vad")))
	if d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	id := d["model_id"].(string)
	m, _ := h.store.Model(id)
	if strings.Join(m.Loaders, ",") != "VadManager" || len(m.Files) == 0 {
		t.Errorf("loaders %v, files %v", m.Loaders, m.Files)
	}
	for _, f := range m.Files {
		if !strings.HasPrefix(m.Checksums[f], "sha256:") && !strings.HasPrefix(m.Checksums[f], "git-sha1:") {
			t.Errorf("%s has no checksum", f)
		}
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": map[string]any{"config": map[string]any{"default_threshold": 0.6}}}); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	code, body := h.raw("POST", "/mhp/v1/models/"+id+"/api/process", tok, []byte(`{"samples":"`+f32(16000, 0)+`"}`))
	if code != 200 {
		t.Fatalf("process: %d %s", code, body)
	}
	var results []map[string]any
	if err := json.Unmarshal(body, &results); err != nil || len(results) == 0 || results[0]["probability"] == nil {
		t.Errorf("process answered %s, want FluidAudio's list of VadResult", body)
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/process", tok, map[string]any{"audio_url": "file:///etc/hosts"}); code != 422 {
		t.Errorf("an argument the function does not take: %d %v", code, out)
	}
	if l := leftovers(t, h.store); len(l) != 0 {
		t.Errorf("left behind: %v", l)
	}
}

// pb builds protobuf bytes: tag-length-value fields, for a small ONNX model.
type pb []byte

func (p pb) varint(field int, v uint64) pb {
	p = binary.AppendUvarint(p, uint64(field<<3))
	return binary.AppendUvarint(p, v)
}

func (p pb) msg(field int, b []byte) pb {
	p = binary.AppendUvarint(p, uint64(field<<3|2))
	p = binary.AppendUvarint(p, uint64(len(b)))
	return append(p, b...)
}

func (p pb) str(field int, s string) pb { return p.msg(field, []byte(s)) }

// onnxValueInfo is a float tensor's ValueInfoProto: with dims nil, no shape
// is declared; with dims empty, a scalar.
func onnxValueInfo(name string, dims []uint64) pb {
	tensor := pb{}.varint(1, 1) // elem_type FLOAT
	if dims != nil {
		shape := pb{}
		for _, d := range dims {
			shape = shape.msg(1, pb{}.varint(1, d))
		}
		if len(dims) == 0 {
			tensor = tensor.msg(2, nil)
		} else {
			tensor = tensor.msg(2, shape)
		}
	}
	return pb{}.str(1, name).msg(2, pb{}.msg(1, tensor))
}

// scalarONNX is a model of two Identity nodes: x to y, a float scalar, and v
// (two floats) to z, an output whose shape the graph does not declare.
func scalarONNX() []byte {
	graph := pb{}.
		msg(1, pb{}.str(1, "x").str(2, "y").str(4, "Identity")).
		msg(1, pb{}.str(1, "v").str(2, "z").str(4, "Identity")).
		str(2, "g").
		msg(11, onnxValueInfo("x", []uint64{})).
		msg(11, onnxValueInfo("v", []uint64{2})).
		msg(12, onnxValueInfo("y", []uint64{})).
		msg(12, onnxValueInfo("z", nil))
	return pb{}.varint(1, 8).msg(8, pb{}.str(1, "").varint(2, 13)).msg(7, graph)
}

// identityONNX is a model of one Identity node: x to y, scalars of an
// element type (TensorProto.DataType).
func identityONNX(elemType uint64) []byte {
	info := func(name string) pb {
		return pb{}.str(1, name).msg(2, pb{}.msg(1, pb{}.varint(1, elemType).msg(2, nil)))
	}
	graph := pb{}.msg(1, pb{}.str(1, "x").str(2, "y").str(4, "Identity")).str(2, "g").msg(11, info("x")).msg(12, info("y"))
	return pb{}.varint(1, 8).msg(8, pb{}.str(1, "").varint(2, 13)).msg(7, graph)
}

// constantONNX is a model with no inputs: a Constant node gives s, the
// string scalar "hi".
func constantONNX() []byte {
	value := pb{}.varint(2, 8).str(6, "hi") // a TensorProto of data_type STRING, no dims
	constant := pb{}.str(2, "s").str(4, "Constant").msg(5, pb{}.str(1, "value").msg(5, value).varint(20, 4))
	info := pb{}.str(1, "s").msg(2, pb{}.msg(1, pb{}.varint(1, 8).msg(2, nil)))
	graph := pb{}.msg(1, constant).str(2, "g").msg(12, info)
	return pb{}.varint(1, 8).msg(8, pb{}.str(1, "").varint(2, 13)).msg(7, graph)
}

// externalONNX is a model of one Identity node from w, a float initializer
// of one value whose data is in an external file at location.
func externalONNX(location string) []byte {
	entry := func(k, v string) pb { return pb{}.str(1, k).str(2, v) }
	w := pb{}.varint(1, 1).varint(2, 1).str(8, "w").
		msg(13, entry("location", location)).msg(13, entry("offset", "0")).msg(13, entry("length", "4")).
		varint(14, 1) // data_location EXTERNAL
	graph := pb{}.msg(1, pb{}.str(1, "w").str(2, "y").str(4, "Identity")).str(2, "g").msg(5, w).
		msg(12, onnxValueInfo("y", []uint64{1}))
	return pb{}.varint(1, 8).msg(8, pb{}.str(1, "").varint(2, 13)).msg(7, graph)
}

// Point 5 with a model's external data: ONNX Runtime reads it only from the
// model's own folder, and refuses a location that is absolute or leaves it,
// so a model cannot make it read another file on the Mac.
func TestOnnxRuntimeReadsExternalDataOnlyInTheModelsFolder(t *testing.T) {
	needRuntime(t, "onnx")
	o := &onnxRuntime{}
	root := t.TempDir()
	dir := filepath.Join(root, "model")
	value := binary.LittleEndian.AppendUint32(nil, math.Float32bits(1.5))
	for _, f := range []string{filepath.Join(root, "outside.bin"), filepath.Join(dir, "inside.bin")} {
		if err := os.MkdirAll(filepath.Dir(f), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(f, value, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, c := range []struct{ location, refusal string }{
		{"inside.bin", ""},
		{"../outside.bin", "escapes model directory"},
		{filepath.Join(root, "outside.bin"), "Absolute path not allowed"},
	} {
		if err := os.WriteFile(filepath.Join(dir, "model.onnx"), externalONNX(c.location), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := o.Check(context.Background(), dir, &Model{Main: "model.onnx"})
		switch {
		case c.refusal == "" && err != nil:
			t.Errorf("%s: %v", c.location, err)
		case c.refusal != "" && (err == nil || !strings.Contains(err.Error(), c.refusal)):
			t.Errorf("%s: %v, want %q", c.location, err, c.refusal)
		}
	}
}

// loadedONNX downloads and loads a model the test builds, on its own hub.
func loadedONNX(t *testing.T, repo string, model []byte) (hubT, string, string) {
	t.Helper()
	h := setupHub(t, newFakeHF().add(repo, "model.onnx", model))
	tok := h.app("a")
	_, d := h.download(tok, ask("https://huggingface.co/"+repo+"/blob/main/model.onnx", and("echo")))
	if d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	id := d["model_id"].(string)
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, nil); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	return h, tok, id
}

// Point 5 with every element type: a scalar of float16, bfloat16 or string
// goes in and comes back as ONNX Runtime made it, and a model with no
// inputs runs.
func TestOnnxRuntimeScalarsOfEveryType(t *testing.T) {
	needRuntime(t, "onnx")
	for _, c := range []struct {
		elemType uint64
		name     string
		tensor   map[string]any
	}{
		{10, "FLOAT16", map[string]any{"data": base64.StdEncoding.EncodeToString([]byte{0x00, 0x3e})}},  // 1.5
		{16, "BFLOAT16", map[string]any{"data": base64.StdEncoding.EncodeToString([]byte{0xc0, 0x3f})}}, // 1.5
		{8, "STRING", map[string]any{"strings": []string{"a\x00b"}}},
	} {
		h, tok, id := loadedONNX(t, "org/identity-"+strings.ToLower(c.name), identityONNX(c.elemType))
		x := map[string]any{"element_type": "ONNX_TENSOR_ELEMENT_DATA_TYPE_" + c.name, "dimensions": []int{}}
		for k, v := range c.tensor {
			x[k] = v
		}
		code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/run", tok, map[string]any{"inputs": map[string]any{"x": x}})
		if code != 200 {
			t.Errorf("%s: run: %d %v", c.name, code, out)
			continue
		}
		y := out["outputs"].(map[string]any)["y"].(map[string]any)
		if y["element_type"] != x["element_type"] || len(y["dimensions"].([]any)) != 0 || fmt.Sprint(y["data"], y["strings"]) != fmt.Sprint(c.tensor["data"], c.tensor["strings"]) {
			t.Errorf("%s: y is %v, want x %v", c.name, y, x)
		}
	}
	h, tok, id := loadedONNX(t, "org/constant", constantONNX())
	code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/run", tok, map[string]any{"inputs": map[string]any{}})
	if code != 200 {
		t.Fatalf("a run with no inputs: %d %v", code, out)
	}
	sv := out["outputs"].(map[string]any)["s"].(map[string]any)
	if sv["element_type"] != "ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING" || len(sv["dimensions"].([]any)) != 0 || fmt.Sprint(sv["strings"]) != "[hi]" {
		t.Errorf("the string scalar s: %v", sv)
	}
}

// sequenceAndMapONNX is a model of x, two floats [1, 2]: a SequenceConstruct
// gives seq, the sequence [x, x], and a ZipMap (ai.onnx.ml) gives maps, a
// sequence of one map of the class labels "a" and "b" to x's values, and
// imaps the same by the labels -1 and 7.
func sequenceAndMapONNX() []byte {
	floats := func(dims ...uint64) pb {
		shape := pb{}
		for _, d := range dims {
			shape = shape.msg(1, pb{}.varint(1, d))
		}
		return pb{}.msg(1, pb{}.varint(1, 1).msg(2, shape))
	}
	seqType := pb{}.msg(4, pb{}.msg(1, floats(1, 2)))
	mapType := pb{}.msg(4, pb{}.msg(1, pb{}.msg(5, pb{}.varint(1, 8).msg(2, pb{}.msg(1, pb{}.varint(1, 1).msg(2, nil))))))
	zipmap := pb{}.str(1, "x").str(2, "maps").str(4, "ZipMap").str(7, "ai.onnx.ml").
		msg(5, pb{}.str(1, "classlabels_strings").str(9, "a").str(9, "b").varint(20, 8))
	imapType := pb{}.msg(4, pb{}.msg(1, pb{}.msg(5, pb{}.varint(1, 7).msg(2, pb{}.msg(1, pb{}.varint(1, 1).msg(2, nil))))))
	izipmap := pb{}.str(1, "x").str(2, "imaps").str(4, "ZipMap").str(7, "ai.onnx.ml").
		msg(5, pb{}.str(1, "classlabels_int64s").varint(8, ^uint64(0)).varint(8, 7).varint(20, 7))
	graph := pb{}.msg(1, pb{}.str(1, "x").str(1, "x").str(2, "seq").str(4, "SequenceConstruct")).msg(1, zipmap).msg(1, izipmap).str(2, "g").
		msg(11, pb{}.str(1, "x").msg(2, floats(1, 2))).
		msg(12, pb{}.str(1, "seq").msg(2, seqType)).
		msg(12, pb{}.str(1, "maps").msg(2, mapType)).
		msg(12, pb{}.str(1, "imaps").msg(2, imapType))
	return pb{}.varint(1, 8).msg(8, pb{}.str(1, "").varint(2, 13)).msg(8, pb{}.str(1, "ai.onnx.ml").varint(2, 1)).msg(7, graph)
}

// Point 5 with sequence and map outputs: a sequence comes back as a list of
// its values, a map as an object of its values by key.
func TestOnnxRuntimeSequenceAndMapOutputs(t *testing.T) {
	needRuntime(t, "onnx")
	h, tok, id := loadedONNX(t, "org/seqmap", sequenceAndMapONNX())
	two := base64.StdEncoding.EncodeToString(binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(nil, math.Float32bits(0.25)), math.Float32bits(0.75)))
	x := map[string]any{"element_type": "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT", "dimensions": []int{1, 2}, "data": two}
	code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/run", tok, map[string]any{"inputs": map[string]any{"x": x}})
	if code != 200 {
		t.Fatalf("run: %d %v", code, out)
	}
	outs := out["outputs"].(map[string]any)
	seq, _ := outs["seq"].([]any)
	if len(seq) != 2 || seq[0].(map[string]any)["data"] != x["data"] || fmt.Sprint(seq[1].(map[string]any)["dimensions"]) != "[1 2]" {
		t.Errorf("seq: %v", outs["seq"])
	}
	maps, _ := outs["maps"].([]any)
	if len(maps) != 1 {
		t.Fatalf("maps: %v", outs["maps"])
	}
	m := maps[0].(map[string]any)
	a, _ := m["a"].(map[string]any)
	b, _ := m["b"].(map[string]any)
	if len(m) != 2 || a["data"] != f32(1, 0.25) || b["data"] != f32(1, 0.75) || len(a["dimensions"].([]any)) != 0 {
		t.Errorf("maps[0]: %v", m)
	}
	imaps, _ := outs["imaps"].([]any)
	if len(imaps) != 1 {
		t.Fatalf("imaps: %v", outs["imaps"])
	}
	im := imaps[0].(map[string]any)
	neg, _ := im["-1"].(map[string]any)
	seven, _ := im["7"].(map[string]any)
	if len(im) != 2 || neg["data"] != f32(1, 0.25) || seven["data"] != f32(1, 0.75) {
		t.Errorf("imaps[0]: %v", im)
	}
}

// Point 5 with ONNX Runtime's scalar outputs: run answers a scalar the graph
// declares with the runtime's own value, as it answers any tensor, and an
// output whose shape the graph does not declare still comes back as made.
// The custom metadata read frees every key and the key list, a failed
// lookup included.
func TestOnnxMetadataFreesEveryKey(t *testing.T) {
	keys := []string{"a", "b", "c", "d"}
	for failAt := -1; failAt < len(keys); failAt++ {
		freed := map[int]int{}
		lists := 0
		got, err := metadataMap(keys,
			func(i int) (string, bool, error) {
				if i == failAt {
					return "", false, fmt.Errorf("lookup %d failed", i)
				}
				return "v" + keys[i], i != 2, nil
			},
			func(i int) { freed[i]++ },
			func() { lists++ })
		for i := range keys {
			if freed[i] != 1 {
				t.Errorf("failing at %d: key %d freed %d times", failAt, i, freed[i])
			}
		}
		if lists != 1 {
			t.Errorf("failing at %d: the key list freed %d times", failAt, lists)
		}
		if failAt >= 0 && (err == nil || got != nil) {
			t.Errorf("failing at %d: %v %v", failAt, got, err)
		}
		if failAt < 0 && (err != nil || fmt.Sprint(got) != "map[a:va b:vb d:vd]") {
			t.Errorf("no failure: %v %v", got, err)
		}
	}
}

func TestOnnxRuntimeScalarOutputs(t *testing.T) {
	needRuntime(t, "onnx")
	h := setupHub(t, newFakeHF().add("org/scalar", "model.onnx", scalarONNX()))
	tok := h.app("a")
	_, d := h.download(tok, ask("https://huggingface.co/org/scalar/blob/main/model.onnx", and("echo")))
	if d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	id := d["model_id"].(string)
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, nil); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	two := base64.StdEncoding.EncodeToString(binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(nil, math.Float32bits(1.5)), math.Float32bits(-2)))
	code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/run", tok, map[string]any{"inputs": map[string]any{
		"x": map[string]any{"element_type": "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT", "dimensions": []int{}, "data": f32(1, 0.25)},
		"v": map[string]any{"element_type": "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT", "dimensions": []int{2}, "data": two},
	}})
	if code != 200 {
		t.Fatalf("run: %d %v", code, out)
	}
	outs := out["outputs"].(map[string]any)
	y, z := outs["y"].(map[string]any), outs["z"].(map[string]any)
	if y["element_type"] != "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT" || len(y["dimensions"].([]any)) != 0 || y["data"] != f32(1, 0.25) {
		t.Errorf("the scalar output y: %v", y)
	}
	if fmt.Sprint(z["dimensions"]) != "[2]" || z["data"] != two {
		t.Errorf("the output z of undeclared shape: %v", z)
	}
	// Only y: the scalar alone.
	code, out = h.do("POST", "/mhp/v1/models/"+id+"/api/run", tok, map[string]any{"output_names": []string{"y"}, "inputs": map[string]any{
		"x": map[string]any{"element_type": "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT", "dimensions": []int{}, "data": f32(1, 7)},
		"v": map[string]any{"element_type": "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT", "dimensions": []int{2}, "data": two},
	}})
	if code != 200 || out["outputs"].(map[string]any)["y"].(map[string]any)["data"] != f32(1, 7) {
		t.Errorf("run for y alone: %d %v", code, out)
	}
}

const qwen2VL = "https://huggingface.co/mlx-community/Qwen2-VL-2B-Instruct-4bit"

// Every MLXVLM function is called with a picture, on Qwen2-VL 2B. The test
// takes the model from the store; when it is not stored yet,
// MHP_TEST_MLX_LOCAL_COPY names a folder holding a copy of its files, which
// a source in front of Hugging Face serves to the hub in their place: the
// hub reads the repository's listing and checksums from Hugging Face,
// checks the copy against them and stores the model in ~/.modelhub/models.
// A file the copy does not hold comes from Hugging Face, and the test names
// it.
func TestEveryMLXVLMFunctionWithAPicture(t *testing.T) {
	useBuiltHelpers(t)
	needRuntime(t, "mlx")
	home, _ := os.UserHomeDir()
	models := filepath.Join(home, ".modelhub", "models")
	id := StoredModelID(mustURL(t, qwen2VL), nil)
	var h hubT
	if _, err := os.Stat(filepath.Join(models, id, "model.json")); err == nil {
		h = setupRealHub(t)
	} else {
		dir := os.Getenv("MHP_TEST_MLX_LOCAL_COPY")
		if dir == "" {
			t.Skip("Qwen2-VL 2B is not stored: set MHP_TEST_MLX_LOCAL_COPY to a folder holding a copy of its files")
		}
		src := &localCopy{repos: map[string]string{"mlx-community/Qwen2-VL-2B-Instruct-4bit": dir}}
		ts := httptest.NewServer(src)
		t.Cleanup(ts.Close)
		h = setupHubIn(t, nil, models)
		t.Setenv("MHP_HF_ENDPOINT", ts.URL)
		h.srv.dl.hf = NewHF()
		t.Cleanup(func() {
			src.mu.Lock()
			defer src.mu.Unlock()
			t.Logf("served from the copy: %d bytes; from Hugging Face: listings %d bytes, files %v", src.local, src.listings, src.remote)
		})
	}
	tok := h.app("a")
	_, d := h.download(tok, ask(qwen2VL, and("vision")))
	if d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": map[string]any{"library": "MLXVLM"}}); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	defer h.do("POST", "/mhp/v1/models/"+id+"/unload", tok, nil)
	look := `{"chat":[{"role":"user","content":"What colour is the square? One word.","images":["` + squarePNG(t) + `"]}],"parameters":{"max_tokens":8,"temperature":0}}`
	calls := map[string]string{
		"generate":            look,
		"generate_tokens":     look,
		"encode":              `{"text":"hello"}`,
		"decode":              `{"tokens":[1,2]}`,
		"apply_chat_template": `{"messages":[{"role":"user","content":"hi"}]}`,
	}
	out, err := exec.Command(mlxHelper(), "libraries").Output()
	if err != nil {
		t.Fatal(err)
	}
	var listed map[string][]string
	if err := json.Unmarshal(out, &listed); err != nil {
		t.Fatal(err)
	}
	for _, f := range listed["MLXVLM"] {
		body, ok := calls[f]
		if !ok {
			t.Errorf("MLXVLM's %s: the test has no call for it", f)
			continue
		}
		code, answer := h.raw("POST", "/mhp/v1/models/"+id+"/api/"+f, tok, []byte(body))
		if code != 200 || bytes.Contains(answer, []byte(`"error"`)) {
			t.Errorf("MLXVLM's %s: %d %.300s", f, code, answer)
		}
		if f == "generate" {
			t.Logf("generate: %.300s", answer)
		}
	}
}

// squarePNG is a red square on white, 224 pixels a side, base64.
func squarePNG(t *testing.T) string {
	img := image.NewRGBA(image.Rect(0, 0, 224, 224))
	for y := 0; y < 224; y++ {
		for x := 0; x < 224; x++ {
			c := color.RGBA{255, 255, 255, 255}
			if x >= 56 && x < 168 && y >= 56 && y < 168 {
				c = color.RGBA{220, 30, 30, 255}
			}
			img.Set(x, y, c)
		}
	}
	var b bytes.Buffer
	if err := png.Encode(&b, img); err != nil {
		t.Fatal(err)
	}
	return base64.StdEncoding.EncodeToString(b.Bytes())
}

// localCopy is a source in front of Hugging Face: it passes the API (the
// listings and checksums) through, and serves a file of a repository from a
// copy of its files when the copy holds it, else from Hugging Face. repos
// names each repository's copy, by the repository. With copyOnly set, a
// file of a repository the copy does not hold is not fetched: it is
// answered 404, and named in remote.
type localCopy struct {
	repos    map[string]string
	copyOnly bool
	mu       sync.Mutex
	local    int64
	listings int64
	remote   []string
}

func (c *localCopy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	for repo, dir := range c.repos {
		rest, ok := strings.CutPrefix(r.URL.Path, "/"+repo+"/resolve/")
		if !ok {
			continue
		}
		if _, p, ok := strings.Cut(rest, "/"); ok && safeFileName(p) {
			if f, err := os.Open(filepath.Join(dir, filepath.FromSlash(p))); err == nil {
				defer f.Close()
				fi, _ := f.Stat()
				cw := &countingWriter{ResponseWriter: w}
				http.ServeContent(cw, r, p, fi.ModTime(), f)
				c.mu.Lock()
				c.local += cw.n
				c.mu.Unlock()
				return
			}
			c.mu.Lock()
			c.remote = append(c.remote, repo+"/"+p)
			c.mu.Unlock()
			if c.copyOnly {
				http.NotFound(w, r)
				return
			}
		}
	}
	up, _ := url.Parse("https://huggingface.co")
	proxy := httputil.NewSingleHostReverseProxy(up)
	director := proxy.Director
	proxy.Director = func(q *http.Request) { director(q); q.Host = up.Host }
	cw := &countingWriter{ResponseWriter: w}
	proxy.ServeHTTP(cw, r)
	if strings.HasPrefix(r.URL.Path, "/api/") {
		c.mu.Lock()
		c.listings += cw.n
		c.mu.Unlock()
	}
}

type countingWriter struct {
	http.ResponseWriter
	n int64
}

func (w *countingWriter) Write(b []byte) (int, error) {
	n, err := w.ResponseWriter.Write(b)
	w.n += int64(n)
	return n, err
}
