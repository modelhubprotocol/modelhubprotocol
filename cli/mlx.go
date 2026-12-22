package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os/exec"
	"strings"
	"sync"
	"time"
)

// ---- mlx-swift-lm, through the Swift helper mhp-mlx ----
//
// mhp-mlx loads a model with one of mlx-swift-lm's model libraries, MLXLLM,
// MLXVLM, MLXEmbedders or MLXRerankers, and exposes that library's functions.
//
//   mhp-mlx version                    mlx-swift-lm's version
//   mhp-mlx libraries                  each library and the functions it serves
//   mhp-mlx check <dir>                loads the model with each library; one JSON
//                                      line: {"loaded": [...], "errors": {...}}
//   mhp-mlx serve <dir> <library>      loads it and serves the line protocol

type mlxRuntime struct {
	once      sync.Once
	version   string
	functions map[string][]string
	err       error
}

func init() { registerRuntime(&mlxRuntime{}) }

func (*mlxRuntime) Name() string      { return "mlx-swift-lm" }
func (*mlxRuntime) Formats() []string { return []string{"mlx"} }

func mlxHelper() string { return helperPath("MHP_MLX_HELPER", "mlx-helper", "mhp-mlx") }

func (r *mlxRuntime) Available() error {
	if mlxHelper() == "" {
		return fmt.Errorf("mhp-mlx not found (build mlx-helper or set MHP_MLX_HELPER)")
	}
	r.load()
	return r.err
}

// load reads the helper's version and, from mhp-mlx libraries, the functions
// it serves for each library: the hub serves those and keeps no list.
func (r *mlxRuntime) load() {
	r.once.Do(func() {
		r.version = helperVersion(mlxHelper())
		out, err := exec.Command(mlxHelper(), "libraries").Output()
		if err != nil {
			r.err = fmt.Errorf("mhp-mlx libraries: %w", err)
			return
		}
		r.err = json.Unmarshal(out, &r.functions)
	})
}

func (r *mlxRuntime) Version() string {
	r.load()
	return r.version
}

// helperCheck runs `<helper> check <args>` and reads its answer: the ways the
// model loads, and why each other way did not.
func helperCheck(ctx context.Context, env []string, helper string, args ...string) ([]string, error) {
	cmd := exec.CommandContext(ctx, helper, append([]string{"check"}, args...)...)
	cmd.Env = append(cmd.Environ(), env...)
	stderr := &tailBuffer{max: 8 << 10}
	cmd.Stderr = stderr
	out, err := cmd.Output()
	var res struct {
		Loaded []string          `json:"loaded"`
		Errors map[string]string `json:"errors"`
	}
	if jerr := json.Unmarshal(lastLine(out), &res); jerr != nil {
		if err == nil {
			err = jerr
		}
		return nil, fmt.Errorf("%v: %s", err, lastLines(stderr.String(), 5))
	}
	if len(res.Loaded) == 0 {
		var why []string
		for k, v := range res.Errors {
			why = append(why, k+": "+v)
		}
		if len(why) == 0 {
			why = append(why, "no loader took the model")
		}
		return nil, fmt.Errorf("%s", strings.Join(sortedStrings(why), "\n"))
	}
	return res.Loaded, nil
}

func lastLine(b []byte) []byte {
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	return []byte(lines[len(lines)-1])
}

func (*mlxRuntime) Check(ctx context.Context, dir string, m *Model) ([]string, error) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Minute)
	defer cancel()
	return helperCheck(ctx, nil, mlxHelper(), dir)
}

// loaderOption is the way to load a model a client names in its load options
// (key), or the only way when there is one.
func loaderOption(m *Model, key string, options map[string]any) (string, *APIError) {
	if v, ok := options[key]; ok {
		s, _ := v.(string)
		for _, l := range m.Loaders {
			if s == l {
				return s, nil
			}
		}
		return "", &APIError{400, "bad_request", fmt.Sprintf("%s %q does not load this model; these do: %s", key, s, strings.Join(m.Loaders, ", "))}
	}
	if len(m.Loaders) == 1 {
		return m.Loaders[0], nil
	}
	return "", &APIError{400, "option_required", fmt.Sprintf("several %ss load this model; name one in options.%s: %s", key, key, strings.Join(m.Loaders, ", "))}
}

func (r *mlxRuntime) Load(m *Model, dir string, options map[string]any) (Loaded, *APIError) {
	lib, apiErr := loaderOption(m, "library", options)
	if apiErr != nil {
		return nil, apiErr
	}
	for k := range options {
		if k != "library" {
			return nil, &APIError{400, "bad_request", "mlx-swift-lm's load option is library"}
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	p, err := startHelper(ctx, nil, mlxHelper(), "serve", dir, lib)
	if err != nil {
		return nil, &APIError{422, "runtime_error", err.Error()}
	}
	r.load()
	return &helperLoaded{p: p, functions: r.functions[lib]}, nil
}

// helperLoaded is a model served by a Swift helper.
type helperLoaded struct {
	p         *helperProc
	functions []string
	// refused are the runtime's functions that open the microphone or the
	// speakers, with the reason.
	refused map[string]string
}

func (h *helperLoaded) Serve(w http.ResponseWriter, r *http.Request, path string) {
	if why, ok := h.refused[strings.Trim(path, "/")]; ok {
		writeErr(w, &APIError{403, "call_not_allowed", why})
		return
	}
	serveHelper(h.p, w, r, path, func(f string) bool {
		for _, x := range h.functions {
			if x == f {
				return true
			}
		}
		return false
	})
}

func (h *helperLoaded) Close() {
	h.p.Close()
	<-h.p.done
}
