package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os/exec"
	"sort"
	"strings"
	"sync"
	"time"
)

// ---- argmax-oss-swift (WhisperKit, SpeakerKit, TTSKit), through mhp-coreml ----
//
// The kits load Core ML models from any repository laid out as theirs, and
// download what a model needs themselves, from other repositories too
// (WhisperKit its tokenizer, TTSKit Qwen's). The hub is that download's
// source, as for FluidAudio: mhp-coreml points the kits' endpoint at a
// fluidSource (HF_ENDPOINT), which applies the hub's rules to every file, in
// the model's home (CFFIXED_USER_HOME). Before download the same source
// serves stand-ins. Serving, the kits run offline (MHP_OFFLINE=1).
//
//   mhp-coreml kits                                   {"version": ..., "kits": {"<kit>": {"functions": [...]}}}
//   mhp-coreml kit-check <model> <revision> [<part>]  loads the model with each kit whose layout
//                                                     it has; {"loaded": [...], "errors": {...}}
//   mhp-coreml kit-serve <model> <revision> <kit> <config> [<part>]
//                                                     loads it offline and serves the line protocol
//
// <model> is the URL's repository and folder; each <part> is a folder of the
// same repository that sets a component apart from the kit's default set.

type argmaxRuntime struct {
	once    sync.Once
	version string
	kits    map[string]argmaxKit
	err     error
}

// argmaxKit is a kit as mhp-coreml lists it: its functions, and those it
// refuses because they open the microphone or speakers.
type argmaxKit struct {
	Functions []string          `json:"functions"`
	Refused   map[string]string `json:"refused"`
}

var argmax = &argmaxRuntime{}

func (*argmaxRuntime) Name() string      { return "argmax-oss-swift" }
func (*argmaxRuntime) Formats() []string { return []string{"coreml"} }

func (a *argmaxRuntime) Available() error {
	if coremlHelper() == "" {
		return fmt.Errorf("mhp-coreml not found (build coreml-helper or set MHP_COREML_HELPER)")
	}
	a.load()
	return a.err
}

func (a *argmaxRuntime) load() {
	a.once.Do(func() {
		out, err := exec.Command(coremlHelper(), "kits").Output()
		if err != nil {
			a.err = fmt.Errorf("mhp-coreml kits: %w", err)
			return
		}
		var k struct {
			Version string               `json:"version"`
			Kits    map[string]argmaxKit `json:"kits"`
		}
		if a.err = json.Unmarshal(out, &k); a.err == nil {
			a.version, a.kits = k.Version, k.Kits
		}
	})
}

func (a *argmaxRuntime) Version() string {
	a.load()
	return a.version
}

// runtimeFor is the runtime that runs a stored or planned model: the one it
// names, else its format's.
func runtimeFor(m *Model) (Runtime, bool) {
	if m.Runtime == argmax.Name() {
		return argmax, true
	}
	rt, ok := runtimes[m.Format]
	return rt, ok
}

// Part is the kits' name for a part of a model: a folder of the model's own
// repository, named by its tree URL at the model's revision.
func (a *argmaxRuntime) Part(u, p *ModelURL) (string, *APIError) {
	if p.IsFile || p.Path == "" {
		return "", &APIError{400, "bad_request", "an argmax-oss-swift model's parts are component folders, named by their tree URL: " + p.String()}
	}
	if p.Repo != u.Repo || p.Revision != u.Revision {
		return "", &APIError{400, "bad_request", fmt.Sprintf("argmax-oss-swift loads a model's parts from its own repository at its revision, %s at %s: %s", u.Repo, u.Revision, p.String())}
	}
	return p.Repo + "/" + p.Path, nil
}

// kitCheck runs `mhp-coreml kit-check` with env. The refusal is set when no
// kit takes files laid out as the model's, or when the URL names a
// repository of WhisperKit models and none of them.
func kitCheck(ctx context.Context, env []string, m *Model) (loaded []string, refused *APIError, err error) {
	cmd := exec.CommandContext(ctx, coremlHelper(), append([]string{"kit-check", m.KitModel, m.Revision}, m.KitParts...)...)
	cmd.Env = append(cmd.Environ(), env...)
	stderr := &tailBuffer{max: 8 << 10}
	cmd.Stderr = stderr
	out, err := cmd.Output()
	var res struct {
		Loaded         []string          `json:"loaded"`
		Errors         map[string]string `json:"errors"`
		Unsupported    bool              `json:"unsupported"`
		FolderRequired bool              `json:"folder_required"`
	}
	if jerr := json.Unmarshal(lastLine(out), &res); jerr != nil {
		if err == nil {
			err = jerr
		}
		return nil, nil, fmt.Errorf("%v: %s", err, lastLines(stderr.String(), 5))
	}
	switch {
	case res.FolderRequired:
		return nil, refusal("file_required", res.Errors["*"]), nil
	case res.Unsupported:
		return nil, refusal("unsupported_model", "a Core ML model neither FluidAudio nor argmax-oss-swift loads: "+res.Errors["*"]), nil
	}
	if len(res.Loaded) == 0 {
		var why []string
		for k, v := range res.Errors {
			why = append(why, k+": "+v)
		}
		sort.Strings(why)
		return nil, nil, errors.New(strings.Join(why, "\n"))
	}
	return res.Loaded, nil, nil
}

// prepare runs the kits' check against a source the hub serves, in home.
func (a *argmaxRuntime) prepare(ctx context.Context, m *Model, home string, src *fluidSource) ([]string, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	srv := &http.Server{Handler: src}
	go func() { _ = srv.Serve(ln) }()
	defer srv.Close()
	src.base = "http://" + ln.Addr().String()
	loaded, refused, err := kitCheck(ctx, []string{"CFFIXED_USER_HOME=" + home, "HF_ENDPOINT=" + src.base}, m)
	if r := src.Refusal(); r != nil {
		return nil, r
	}
	if refused != nil {
		return nil, refused
	}
	if err != nil {
		return nil, err
	}
	// The folder the URL names, and each part, are ones the kits loaded files from.
	fetched := src.Fetched()
	for _, want := range append([]string{m.KitModel}, m.KitParts...) {
		found := false
		for k := range fetched {
			if strings.HasPrefix(k, want+"/") {
				found = true
				break
			}
		}
		if !found {
			return nil, refusal("load_failed", "argmax-oss-swift loaded no file of "+want+", which the request names")
		}
	}
	return loaded, nil
}

func (a *argmaxRuntime) Load(m *Model, dir string, options map[string]any) (Loaded, *APIError) {
	kit, apiErr := loaderOption(m, "kit", options)
	if apiErr != nil {
		return nil, apiErr
	}
	config, _ := options["config"].(map[string]any)
	for k := range options {
		if k != "kit" && k != "config" {
			return nil, &APIError{400, "bad_request", "argmax-oss-swift's load options are kit and config"}
		}
	}
	cfg, _ := json.Marshal(config)
	if config == nil {
		cfg = []byte("{}")
	}
	a.load()
	k, ok := a.kits[kit]
	if !ok {
		return nil, &APIError{422, "runtime_error", "argmax-oss-swift has no kit " + kit}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	p, err := startHelper(ctx, []string{"CFFIXED_USER_HOME=" + fluidHome(dir), "MHP_OFFLINE=1"}, coremlHelper(),
		append([]string{"kit-serve", m.KitModel, m.Revision, kit, string(cfg)}, m.KitParts...)...)
	if err != nil {
		return nil, &APIError{422, "runtime_error", err.Error()}
	}
	return &helperLoaded{p: p, functions: k.Functions, refused: k.Refused}, nil
}
