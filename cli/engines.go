package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Engine runs models of one format.
type Engine interface {
	Format() string
	// Available reports whether the engine's runtime is installed.
	Available() error
	// Capabilities is what a model can do, decided from the model's own files:
	// its repo, its file list and its config.json (nil when it has none). What
	// clients declare never changes it.
	Capabilities(repo string, files []string, config []byte) []string
	// Run executes one capability on a model with a JSON input and returns a JSON output.
	Run(m *Model, dir, capability string, input map[string]any) (map[string]any, error)
}

// modelCapabilities is what a model of this format can do, or nil when no engine
// runs the format.
func modelCapabilities(format, repo string, files []string, config []byte) []string {
	e, ok := engines[format]
	if !ok {
		return nil
	}
	return e.Capabilities(repo, files, config)
}

// Streamer is an engine that can send its output in pieces as it is produced.
type Streamer interface {
	RunStream(m *Model, dir, capability string, input map[string]any, piece func(map[string]any)) (map[string]any, error)
}

var engines = map[string]Engine{}

func registerEngine(e Engine) { engines[e.Format()] = e }

// SupportedFormats lists the formats whose runtime is installed on this computer.
func SupportedFormats() []string {
	var out []string
	for _, f := range []string{"mlx", "gguf", "onnx", "coreml"} {
		if e, ok := engines[f]; ok && e.Available() == nil {
			out = append(out, f)
		}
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

// ---- GGUF, through llama.cpp's llama-server ----

type ggufEngine struct {
	mu      sync.Mutex
	servers map[string]*llamaServer // by model id
}

type llamaServer struct {
	cmd  *exec.Cmd
	port int
}

func init() { registerEngine(&ggufEngine{servers: map[string]*llamaServer{}}) }

func (e *ggufEngine) Format() string { return "gguf" }

func llamaServerPath() string {
	if p := os.Getenv("MHP_LLAMA_SERVER"); p != "" {
		return p
	}
	p, _ := exec.LookPath("llama-server")
	return p
}

// Capabilities: llama-server generates text.
func (e *ggufEngine) Capabilities(repo string, files []string, config []byte) []string {
	return []string{"text.generate"}
}

func (e *ggufEngine) Available() error {
	if llamaServerPath() == "" {
		return fmt.Errorf("llama-server not found (install llama.cpp)")
	}
	return nil
}

func ggufFile(m *Model, dir string) string {
	for _, f := range m.Files {
		if strings.HasSuffix(f, ".gguf") {
			return filepath.Join(dir, f)
		}
	}
	return ""
}

// server starts (once) a llama-server for the model and waits until it is healthy.
func (e *ggufEngine) server(m *Model, dir string) (*llamaServer, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if s, ok := e.servers[m.ID]; ok && s.cmd.ProcessState == nil {
		return s, nil
	}
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	cmd := exec.Command(llamaServerPath(), "-m", ggufFile(m, dir), "--host", "127.0.0.1", "--port", fmt.Sprint(port), "-c", "4096")
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	go func() { _ = cmd.Wait() }()
	s := &llamaServer{cmd: cmd, port: port}
	deadline := time.Now().Add(120 * time.Second)
	for time.Now().Before(deadline) {
		resp, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d/health", port))
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == 200 {
				e.servers[m.ID] = s
				return s, nil
			}
		}
		time.Sleep(300 * time.Millisecond)
	}
	_ = cmd.Process.Kill()
	return nil, fmt.Errorf("llama-server did not become healthy")
}

func (e *ggufEngine) Run(m *Model, dir, capability string, input map[string]any) (map[string]any, error) {
	if capability != "text.generate" {
		return nil, fmt.Errorf("gguf engine does not run %s", capability)
	}
	s, err := e.server(m, dir)
	if err != nil {
		return nil, err
	}
	prompt, _ := input["prompt"].(string)
	maxTokens := 128
	if v, ok := input["max_tokens"].(float64); ok && v > 0 {
		maxTokens = int(v)
	}
	body, _ := json.Marshal(map[string]any{
		"messages":    []map[string]string{{"role": "user", "content": prompt}},
		"max_tokens":  maxTokens,
		"temperature": 0,
	})
	resp, err := http.Post(fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", s.port), "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	if len(out.Choices) == 0 {
		return nil, fmt.Errorf("no output from llama-server")
	}
	return map[string]any{"text": out.Choices[0].Message.Content}, nil
}

// RunStream streams text.generate from llama-server's OpenAI-compatible endpoint.
func (e *ggufEngine) RunStream(m *Model, dir, capability string, input map[string]any, piece func(map[string]any)) (map[string]any, error) {
	if capability != "text.generate" {
		return nil, fmt.Errorf("gguf engine does not run %s", capability)
	}
	s, err := e.server(m, dir)
	if err != nil {
		return nil, err
	}
	prompt, _ := input["prompt"].(string)
	maxTokens := 128
	if v, ok := input["max_tokens"].(float64); ok && v > 0 {
		maxTokens = int(v)
	}
	body, _ := json.Marshal(map[string]any{
		"messages":    []map[string]string{{"role": "user", "content": prompt}},
		"max_tokens":  maxTokens,
		"temperature": 0,
		"stream":      true,
	})
	resp, err := http.Post(fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", s.port), "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var all strings.Builder
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk) == nil && len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
			all.WriteString(chunk.Choices[0].Delta.Content)
			piece(map[string]any{"text": chunk.Choices[0].Delta.Content})
		}
	}
	return map[string]any{"text": all.String()}, sc.Err()
}

// Unload stops any engine process that has the model loaded, before the model
// is deleted.
func Unload(modelID string) {
	if e, ok := engines["mlx"].(*mlxEngine); ok {
		e.mu.Lock()
		if w, ok := e.workers[modelID]; ok {
			_ = w.cmd.Process.Kill()
			delete(e.workers, modelID)
		}
		e.mu.Unlock()
	}
	if e, ok := engines["coreml"].(*coremlEngine); ok {
		e.mu.Lock()
		if w, ok := e.workers[modelID]; ok {
			_ = w.cmd.Process.Kill()
			delete(e.workers, modelID)
		}
		e.mu.Unlock()
	}
	if e, ok := engines["gguf"].(*ggufEngine); ok {
		e.mu.Lock()
		if s, ok := e.servers[modelID]; ok {
			_ = s.cmd.Process.Kill()
			delete(e.servers, modelID)
		}
		e.mu.Unlock()
	}
}

// StopAll stops engine processes when the hub exits.
func StopAll() {
	if e, ok := engines["mlx"].(*mlxEngine); ok {
		e.stop()
	}
	if e, ok := engines["coreml"].(*coremlEngine); ok {
		e.stop()
	}
	if e, ok := engines["gguf"].(*ggufEngine); ok {
		e.mu.Lock()
		for _, s := range e.servers {
			_ = s.cmd.Process.Kill()
		}
		e.mu.Unlock()
	}
}
