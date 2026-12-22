package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Runtime is a program or library that runs models of some formats. The hub
// asks it two things: does it load this model (Check, on a stand-in, before
// download), and load it to serve it (Load).
type Runtime interface {
	Name() string
	// Version is the runtime's own version, as it reports it.
	Version() string
	Formats() []string
	// Available says why the runtime cannot run here, or nil.
	Available() error
}

// fileRuntime is a runtime that loads a model from files the hub fetched.
type fileRuntime interface {
	Runtime
	// Check runs the runtime's own load on the model in dir (a stand-in) and
	// names the ways it loads it (for example the libraries that load it).
	Check(ctx context.Context, dir string, m *Model) ([]string, error)
	Load(m *Model, dir string, options map[string]any) (Loaded, *APIError)
}

// Loaded is a model loaded in its runtime.
type Loaded interface {
	// Serve answers a call to the runtime's API: path is the part after
	// /models/{id}/api.
	Serve(w http.ResponseWriter, r *http.Request, path string)
	// Close unloads the model.
	Close()
}

var runtimes = map[string]Runtime{} // by format

func registerRuntime(r Runtime) {
	for _, f := range r.Formats() {
		runtimes[f] = r
	}
}

// RuntimeInfo is a runtime as GET /hub lists it.
type RuntimeInfo struct {
	Name    string   `json:"name"`
	Version string   `json:"version"`
	Formats []string `json:"formats"`
}

// AvailableRuntimes lists the runtimes that can run here.
func AvailableRuntimes() []RuntimeInfo {
	seen := map[string]bool{}
	var out []RuntimeInfo
	var list []Runtime
	for _, f := range []string{"gguf", "mlx", "coreml", "onnx"} {
		if r, ok := runtimes[f]; ok {
			list = append(list, r)
		}
		if f == "coreml" {
			list = append(list, argmax)
		}
	}
	for _, r := range list {
		if seen[r.Name()] || r.Available() != nil {
			continue
		}
		seen[r.Name()] = true
		out = append(out, RuntimeInfo{Name: r.Name(), Version: r.Version(), Formats: r.Formats()})
	}
	return out
}

func freePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}

// helperPath is a built Swift helper: env overrides it; otherwise
// <dir>/.build/release/<name> next to the mhp binary, or <name> next to it.
func helperPath(env, dir, name string) string {
	if p := os.Getenv(env); p != "" {
		return p
	}
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	for _, p := range []string{
		filepath.Join(filepath.Dir(exe), name),
		filepath.Join(filepath.Dir(exe), dir, ".build", "release", name),
	} {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	return ""
}

// helperVersion asks a helper for the version of the library it is built on.
func helperVersion(path string) string {
	if path == "" {
		return ""
	}
	out, err := exec.Command(path, "version").Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

// ---- the line protocol of the Swift helpers ----
//
// A helper serving a model reads one request per line on stdin,
// {"function": "...", "arguments": {...}}, and answers with zero or more
// {"piece": {...}} lines and one {"result": ...} or {"error": "..."} line.
// It writes {"ready": true} once the model is loaded, or {"error": "..."}.
// A {"stop": true} line stops the call being answered, as its library
// allows: the call still ends with its {"result": ...} or {"error": "..."}
// line. The hub sends it when the app stops waiting for the call (it closes
// its request).

type helperProc struct {
	mu   sync.Mutex
	cmd  *exec.Cmd
	in   io.WriteCloser
	out  *bufio.Reader
	dead bool
	done chan struct{}
}

// startHelper starts a helper and waits for its ready line. Its stderr, the
// runtime's own messages, is kept for the error when it does not start.
func startHelper(ctx context.Context, env []string, path string, args ...string) (*helperProc, error) {
	cmd := exec.Command(path, args...)
	cmd.Env = append(os.Environ(), env...)
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	outPipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	stderr := &tailBuffer{max: 8 << 10}
	cmd.Stderr = io.MultiWriter(os.Stderr, stderr)
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	p := &helperProc{cmd: cmd, in: in, out: bufio.NewReaderSize(outPipe, 1<<20), done: make(chan struct{})}
	go func() { _ = cmd.Wait(); close(p.done) }()
	type ready struct {
		line []byte
		err  error
	}
	ch := make(chan ready, 1)
	// The load's progress comes as pieces before the model is ready.
	go func() {
		for {
			l, err := p.out.ReadBytes('\n')
			var piece struct {
				Piece json.RawMessage `json:"piece"`
			}
			if err == nil && json.Unmarshal(l, &piece) == nil && piece.Piece != nil {
				continue
			}
			ch <- ready{l, err}
			return
		}
	}()
	select {
	case <-ctx.Done():
		p.Close()
		return nil, ctx.Err()
	case r := <-ch:
		var msg struct {
			Ready bool   `json:"ready"`
			Error string `json:"error"`
		}
		if r.err == nil && json.Unmarshal(r.line, &msg) == nil && msg.Ready {
			return p, nil
		}
		p.Close()
		<-p.done
		switch {
		case msg.Error != "":
			return nil, errors.New(msg.Error)
		case stderr.String() != "":
			return nil, errors.New(strings.TrimSpace(stderr.String()))
		}
		return nil, fmt.Errorf("%s did not start: %v", filepath.Base(path), r.err)
	}
}

// Call sends one request; piece gets each piece line as it comes. When ctx
// ends before the call does, the helper is told to stop it, and Call reads
// on to the call's last line, so the next call starts clean.
func (p *helperProc) Call(ctx context.Context, function string, args json.RawMessage, piece func([]byte)) (json.RawMessage, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.dead {
		return nil, errNotLoaded
	}
	if len(args) == 0 {
		args = json.RawMessage("{}")
	}
	req, err := json.Marshal(map[string]any{"function": function, "arguments": args})
	if err != nil {
		return nil, err
	}
	if _, err := p.in.Write(append(req, '\n')); err != nil {
		p.dead = true
		return nil, errNotLoaded
	}
	// The stop line, if any, is written before Call returns, so it reaches
	// the helper before the next call does.
	answered, watched := make(chan struct{}), make(chan struct{})
	defer func() { close(answered); <-watched }()
	go func() {
		defer close(watched)
		select {
		case <-ctx.Done():
			_, _ = p.in.Write([]byte(`{"stop":true}` + "\n"))
		case <-answered:
		}
	}()
	for {
		line, err := p.out.ReadBytes('\n')
		if err != nil {
			p.dead = true
			return nil, fmt.Errorf("the runtime stopped: %w", err)
		}
		var resp struct {
			Piece  json.RawMessage `json:"piece"`
			Result json.RawMessage `json:"result"`
			Error  *string         `json:"error"`
		}
		if err := json.Unmarshal(line, &resp); err != nil {
			return nil, fmt.Errorf("the runtime wrote %q: %w", line, err)
		}
		switch {
		case resp.Error != nil:
			return nil, &runtimeError{*resp.Error}
		case resp.Piece != nil:
			if piece != nil {
				piece(resp.Piece)
			}
		default:
			return resp.Result, nil
		}
	}
}

func (p *helperProc) Close() {
	_ = p.in.Close()
	if p.cmd.Process != nil {
		_ = p.cmd.Process.Kill()
	}
}

var errNotLoaded = errors.New("not_loaded")

// runtimeError is an error the runtime itself reported.
type runtimeError struct{ msg string }

func (e *runtimeError) Error() string { return e.msg }

// serveHelper answers POST {api}/{function} through a helper: the request
// body is the function's arguments, the result is the answer. A function
// that answers in pieces answers with one JSON object per line.
func serveHelper(p *helperProc, w http.ResponseWriter, r *http.Request, path string, allowed func(string) bool) {
	function := strings.Trim(path, "/")
	if r.Method != "POST" || function == "" || strings.Contains(function, "/") || !allowed(function) {
		writeErr(w, &APIError{403, "call_not_allowed", "this runtime's API is POST {api}/{function}, with one of its functions"})
		return
	}
	args, err := io.ReadAll(r.Body)
	if err != nil {
		writeErr(w, &APIError{400, "bad_request", err.Error()})
		return
	}
	if len(args) == 0 {
		args = []byte("{}")
	}
	if !json.Valid(args) {
		writeErr(w, &APIError{400, "bad_request", "the arguments must be JSON"})
		return
	}
	flusher, _ := w.(http.Flusher)
	streamed := false
	res, err := p.Call(r.Context(), function, args, func(piece []byte) {
		if !streamed {
			w.Header().Set("Content-Type", "application/x-ndjson")
			w.WriteHeader(200)
			streamed = true
		}
		_, _ = w.Write(append(append([]byte(nil), piece...), '\n'))
		if flusher != nil {
			flusher.Flush()
		}
	})
	if streamed {
		if err != nil {
			b, _ := json.Marshal(map[string]any{"error": map[string]string{"code": "runtime_error", "message": err.Error()}})
			_, _ = w.Write(append(b, '\n'))
			return
		}
		_, _ = w.Write(append(append([]byte(nil), res...), '\n'))
		return
	}
	switch {
	case errors.Is(err, errNotLoaded):
		writeErr(w, &APIError{409, "not_loaded", "the model is not loaded; load it again"})
	case err != nil:
		writeErr(w, &APIError{422, "runtime_error", err.Error()})
	default:
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		_, _ = w.Write(res)
	}
}

// tailBuffer keeps the last max bytes written to it.
type tailBuffer struct {
	mu  sync.Mutex
	max int
	b   []byte
}

func (t *tailBuffer) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.b = append(t.b, p...)
	if len(t.b) > t.max {
		t.b = t.b[len(t.b)-t.max:]
	}
	return len(p), nil
}

func (t *tailBuffer) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return string(t.b)
}

// lastLines is the last n non-empty lines of s.
func lastLines(s string, n int) string {
	var lines []string
	for _, l := range strings.Split(strings.TrimSpace(s), "\n") {
		if strings.TrimSpace(l) != "" {
			lines = append(lines, strings.TrimSpace(l))
		}
	}
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}

// waitHTTP waits until url answers 200, the process exits or ctx ends.
func waitHTTP(ctx context.Context, url string, exited <-chan struct{}) error {
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()
	for {
		resp, err := http.Get(url)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == 200 {
				return nil
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-exited:
			return errors.New("exited")
		case <-tick.C:
		}
	}
}
