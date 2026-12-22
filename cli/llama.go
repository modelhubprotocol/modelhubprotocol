package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ---- llama.cpp, through its own server, llama-server ----

type llamaRuntime struct {
	once    sync.Once
	version string
}

func init() { registerRuntime(&llamaRuntime{}) }

func (*llamaRuntime) Name() string      { return "llama.cpp" }
func (*llamaRuntime) Formats() []string { return []string{"gguf"} }

// llamaServerPath is llama-server: MHP_LLAMA_SERVER, else llama/llama-server
// next to the mhp binary (as ModelDock ships it), else on PATH.
func llamaServerPath() string {
	if p := os.Getenv("MHP_LLAMA_SERVER"); p != "" {
		return p
	}
	if exe, err := os.Executable(); err == nil {
		p := filepath.Join(filepath.Dir(exe), "llama", "llama-server")
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	p, _ := exec.LookPath("llama-server")
	return p
}

func (*llamaRuntime) Available() error {
	if llamaServerPath() == "" {
		return fmt.Errorf("llama-server not found (set MHP_LLAMA_SERVER)")
	}
	return nil
}

var llamaBuild = regexp.MustCompile(`build (\d+)`)

// Version is the release, b<build>, from llama-server --version.
func (l *llamaRuntime) Version() string {
	l.once.Do(func() {
		out, _ := exec.Command(llamaServerPath(), "--version").CombinedOutput()
		if m := llamaBuild.FindSubmatch(out); m != nil {
			l.version = "b" + string(m[1])
		}
	})
	return l.version
}

// llamaServer is one llama-server process.
type llamaServer struct {
	cmd    *exec.Cmd
	port   int
	exited chan struct{}
	stderr *tailBuffer
}

func startLlama(ctx context.Context, args []string) (*llamaServer, error) {
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	args = append(args, "--host", "127.0.0.1", "--port", fmt.Sprint(port))
	cmd := exec.Command(llamaServerPath(), args...)
	cmd.Env = llamaEnv(os.Environ())
	s := &llamaServer{cmd: cmd, port: port, exited: make(chan struct{}), stderr: &tailBuffer{max: 16 << 10}}
	cmd.Stdout = s.stderr
	cmd.Stderr = s.stderr
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	go func() { _ = cmd.Wait(); close(s.exited) }()
	if err := waitHTTP(ctx, fmt.Sprintf("http://127.0.0.1:%d/health", port), s.exited); err != nil {
		s.Close()
		<-s.exited
		return nil, fmt.Errorf("llama-server did not load the model: %s", llamaReason(s.stderr.String()))
	}
	return s, nil
}

// llamaEnv is the hub's environment without the variables llama-server
// reads as its options or keys (LLAMA_ARG_*, LLAMA_API_KEY and the other
// LLAMA_ ones): its options are only the ones the hub passes.
func llamaEnv(env []string) []string {
	var out []string
	for _, kv := range env {
		if !strings.HasPrefix(kv, "LLAMA_") {
			out = append(out, kv)
		}
	}
	return out
}

// llamaReason is the part of llama-server's log that says why a load failed.
func llamaReason(log string) string {
	var why []string
	for _, l := range strings.Split(log, "\n") {
		ll := strings.ToLower(l)
		if strings.Contains(ll, "error") || strings.Contains(ll, "failed") || strings.Contains(ll, "unknown") || strings.Contains(ll, "corrupted") {
			why = append(why, strings.TrimSpace(l))
		}
	}
	if len(why) == 0 {
		return lastLines(log, 5)
	}
	if len(why) > 6 {
		why = why[:6]
	}
	return strings.Join(why, "\n")
}

func (s *llamaServer) Close() {
	if s.cmd.Process != nil {
		_ = s.cmd.Process.Kill()
	}
}

func llamaArgs(dir string, m *Model) []string {
	args := []string{"-m", filepath.Join(dir, m.Main)}
	if m.Projector != "" {
		args = append(args, "--mmproj", filepath.Join(dir, m.Projector))
	}
	return args
}

// Check loads the stand-in with a small context and no warm-up run, so the
// load allocates little and computes nothing.
func (*llamaRuntime) Check(ctx context.Context, dir string, m *Model) ([]string, error) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Minute)
	defer cancel()
	s, err := startLlama(ctx, append(llamaArgs(dir, m), "-c", "256", "--no-warmup"))
	if err != nil {
		return nil, err
	}
	s.Close()
	<-s.exited
	return nil, nil
}

// llamaOptions are the llama-server options an app may set at load, by their
// long names: the ones that shape how the model runs. Not among them, and
// refused: options that name a file or folder (--model, --lora, --grammar-file
// and the like), that download or reach the network (--hf-repo, --model-url,
// --rpc, --connect), the address, port, keys and CORS, which belong to the hub,
// the built-in tools, MCP and web UI, the router mode, logging, and the
// options that print and exit.
var llamaOptions = map[string]bool{}

func init() {
	for _, o := range strings.Fields(`
threads threads-batch cpu-mask cpu-range cpu-strict prio poll cpu-mask-batch cpu-range-batch
cpu-strict-batch prio-batch poll-batch ctx-size predict n-predict batch-size ubatch-size keep
swa-full flash-attn perf no-perf escape no-escape rope-scaling rope-scale rope-freq-base
rope-freq-scale yarn-orig-ctx yarn-ext-factor yarn-attn-factor yarn-beta-slow yarn-beta-fast
kv-offload no-kv-offload repack no-repack no-host cache-type-k cache-type-v load-mode lazy-mode
numa device override-tensor cpu-moe n-cpu-moe moe-cache-mib moe-cache-cpu-share n-cpu-ffn
gpu-layers n-gpu-layers split-mode tensor-split main-gpu fit fit-target fit-ctx check-tensors
override-kv op-offload no-op-offload
samplers seed sampler-seq sampling-seq ignore-eos temp temperature top-k top-p min-p top-nsigma
top-n-sigma xtc-probability xtc-threshold typical typical-p repeat-last-n repeat-penalty
presence-penalty frequency-penalty dry-multiplier dry-base dry-allowed-length dry-penalty-last-n
dry-sequence-breaker adaptive-target adaptive-decay dynatemp-range dynatemp-exp mirostat
mirostat-lr mirostat-ent logit-bias grammar json-schema backend-sampling
spec-type spec-draft-n-max spec-draft-n-min spec-draft-n-ubatch spec-draft-p-split draft-p-split
spec-draft-p-min draft-p-min spec-draft-sampling spec-synth-len spec-synth-rates
spec-ngram-mod-n-min spec-ngram-mod-n-max spec-ngram-mod-n-match spec-ngram-simple-size-n
spec-ngram-simple-size-m spec-ngram-simple-min-hits spec-ngram-map-k-size-n spec-ngram-map-k-size-m
spec-ngram-map-k-min-hits spec-ngram-map-k4v-size-n spec-ngram-map-k4v-size-m spec-ngram-map-k4v-min-hits
kv-unified-per-slot ctx-checkpoints swa-checkpoints checkpoint-min-step cache-ram kv-unified
no-kv-unified cache-idle-slots no-cache-idle-slots context-shift no-context-shift reverse-prompt
special warmup no-warmup spm-infill pooling parallel cont-batching no-cont-batching
mmproj-offload no-mmproj-offload mmproj-device image-min-tokens image-max-tokens
mtmd-batch-max-tokens video-fps video-timestamp-interval embd-normalize embedding embeddings
rerank reranking chat-template-kwargs cache-prompt no-cache-prompt cache-reuse jinja no-jinja
reasoning-format reasoning reasoning-effort reasoning-budget reasoning-budget-message
reasoning-preserve no-reasoning-preserve chat-template skip-chat-parsing no-skip-chat-parsing
prefill-assistant no-prefill-assistant chat-input-special no-chat-input-special
slot-prompt-similarity sleep-idle-seconds tts-lang tts-voice`) {
		llamaOptions[o] = true
	}
}

// llamaOptionArgs turns load options into llama-server arguments: a name
// with true is the option alone, a string or number is its value, and an
// array of them repeats the option.
func llamaOptionArgs(options map[string]any) ([]string, *APIError) {
	names := make([]string, 0, len(options))
	for k := range options {
		names = append(names, k)
	}
	sort.Strings(names)
	var args []string
	for _, k := range names {
		if !llamaOptions[k] {
			return nil, &APIError{400, "option_not_allowed", "llama.cpp option " + k + " is not one an app may set: options that name files, reach the network or change the server are the hub's"}
		}
		value := func(v any) (string, bool) {
			switch x := v.(type) {
			case string:
				return x, true
			case float64:
				return strconv.FormatFloat(x, 'f', -1, 64), true
			}
			return "", false
		}
		switch v := options[k].(type) {
		case bool:
			if !v {
				return nil, &APIError{400, "bad_request", "llama.cpp option " + k + ": true sets it; to turn it off use its no- form"}
			}
			args = append(args, "--"+k)
		case []any:
			for _, x := range v {
				s, ok := value(x)
				if !ok {
					return nil, &APIError{400, "bad_request", "llama.cpp option " + k + ": an array holds strings or numbers"}
				}
				args = append(args, "--"+k, s)
			}
		default:
			s, ok := value(v)
			if !ok {
				return nil, &APIError{400, "bad_request", "llama.cpp option " + k + ": a value is true, a string, a number or an array of them"}
			}
			args = append(args, "--"+k, s)
		}
	}
	return args, nil
}

// Load starts llama-server for the model with the app's options.
func (*llamaRuntime) Load(m *Model, dir string, options map[string]any) (Loaded, *APIError) {
	opts, apiErr := llamaOptionArgs(options)
	if apiErr != nil {
		return nil, apiErr
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	s, err := startLlama(ctx, append(llamaArgs(dir, m), opts...))
	if err != nil {
		return nil, &APIError{422, "runtime_error", err.Error()}
	}
	target, _ := url.Parse(fmt.Sprintf("http://127.0.0.1:%d", s.port))
	proxy := httputil.NewSingleHostReverseProxy(target)
	proxy.FlushInterval = -1 // streams pass as they come
	return &llamaLoaded{server: s, proxy: proxy}, nil
}

type llamaLoaded struct {
	server *llamaServer
	proxy  *httputil.ReverseProxy
}

// llamaCalls are the llama-server calls that run the model: the data goes in
// the request. Not listed, and refused: /slots (saves and restores state in
// files), changes to /props and /lora-adapters, /models (which model it
// serves), /tools, /cors-proxy and the web UI.
var llamaCalls = map[string]bool{
	"GET /health": true, "GET /v1/health": true, "GET /props": true,
	"POST /completion": true, "POST /completions": true, "POST /v1/completions": true,
	"POST /chat/completions": true, "POST /v1/chat/completions": true,
	"POST /chat/completions/input_tokens": true, "POST /v1/chat/completions/input_tokens": true,
	"POST /responses": true, "POST /v1/responses": true,
	"POST /responses/input_tokens": true, "POST /v1/responses/input_tokens": true,
	"POST /v1/messages": true, "POST /v1/messages/count_tokens": true,
	"POST /embedding": true, "POST /embeddings": true, "POST /v1/embeddings": true,
	"POST /rerank": true, "POST /reranking": true, "POST /v1/rerank": true, "POST /v1/reranking": true,
	"POST /infill": true, "POST /tokenize": true, "POST /detokenize": true, "POST /apply-template": true,
	"POST /audio/speech": true, "POST /v1/audio/speech": true,
	"POST /audio/transcriptions": true, "POST /v1/audio/transcriptions": true,
}

func (l *llamaLoaded) Serve(w http.ResponseWriter, r *http.Request, path string) {
	if !llamaCalls[r.Method+" "+path] {
		writeErr(w, &APIError{403, "call_not_allowed", r.Method + " " + path + " is not a call that runs the model"})
		return
	}
	if r.Method == "POST" {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			writeErr(w, &APIError{400, "bad_request", err.Error()})
			return
		}
		if apiErr := llamaMediaByURL(body); apiErr != nil {
			writeErr(w, apiErr)
			return
		}
		r.Body = io.NopCloser(bytes.NewReader(body))
		r.ContentLength = int64(len(body))
	}
	select {
	case <-l.server.exited:
		writeErr(w, &APIError{409, "not_loaded", "the model's runtime stopped; load it again"})
		return
	default:
	}
	out := r.Clone(r.Context())
	out.URL.Path = path
	out.URL.RawPath = ""
	// The hub's token is for the hub, not the runtime.
	out.Header.Del("Authorization")
	l.proxy.ServeHTTP(w, out)
}

// llamaMediaByURL refuses a request that names media by a URL: llama-server
// downloads an http(s) URL in an image, audio or video part by itself, and
// reads a file:// one from --media-path. Apps send media as data, a data: URI
// or base64; only the hub downloads. The places llama-server reads media
// from: a chat content part's image_url (a string or its url), input_audio,
// input_video and video_url (their data or url), the Responses API's
// input_image image_url, an Anthropic image source of type url, and a rerank
// document's image (a string or a list). A body that is not JSON (a form
// with an uploaded file) carries its media as data.
func llamaMediaByURL(body []byte) *APIError {
	var v any
	if json.Unmarshal(body, &v) != nil {
		return nil
	}
	var found string
	check := func(field string, x any) {
		// llama-server takes a string that starts with http as a URL; base64
		// has no colon, so any other string with one names a scheme.
		if s, ok := x.(string); ok && found == "" && !strings.HasPrefix(s, "data:") && (strings.HasPrefix(s, "http") || strings.Contains(s, ":")) {
			found = field
		}
	}
	var walk func(any)
	walk = func(x any) {
		switch x := x.(type) {
		case []any:
			for _, e := range x {
				walk(e)
			}
		case map[string]any:
			for k, e := range x {
				switch k {
				case "image_url":
					check(k, e)
					if o, ok := e.(map[string]any); ok {
						check(k+".url", o["url"])
					}
				case "input_audio", "input_video", "video_url":
					check(k, e)
					if o, ok := e.(map[string]any); ok {
						check(k+".data", o["data"])
						check(k+".url", o["url"])
					}
				case "source":
					if o, ok := e.(map[string]any); ok && o["type"] == "url" && found == "" {
						found = "source (type url)"
					}
				case "image":
					check(k, e)
					if l, ok := e.([]any); ok {
						for _, s := range l {
							check(k, s)
						}
					}
				}
				walk(e)
			}
		}
	}
	walk(v)
	if found == "" {
		return nil
	}
	return &APIError{403, "call_not_allowed", found + " names media by a URL: apps send media as data, in a data: URI or base64, and only the hub downloads"}
}

func (l *llamaLoaded) Close() {
	l.server.Close()
	<-l.server.exited
}
