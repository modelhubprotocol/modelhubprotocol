package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
)

// ---- Core ML, through the Swift helper mhp-coreml (FluidAudio) ----

type coremlEngine struct {
	mu      sync.Mutex
	workers map[string]*mlxWorker // same line protocol as the MLX worker
}

func init() { registerEngine(&coremlEngine{workers: map[string]*mlxWorker{}}) }

func (e *coremlEngine) Format() string { return "coreml" }

// coremlHelper is the built Swift helper. MHP_COREML_HELPER overrides it;
// otherwise cli/coreml-helper/.build/release/mhp-coreml next to the mhp binary.
func coremlHelper() string {
	if p := os.Getenv("MHP_COREML_HELPER"); p != "" {
		return p
	}
	if exe, err := os.Executable(); err == nil {
		p := filepath.Join(filepath.Dir(exe), "coreml-helper", ".build", "release", "mhp-coreml")
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// Capabilities: the Core ML helper transcribes speech, with the models it knows.
func (e *coremlEngine) Capabilities(repo string, files []string, config []byte) []string {
	if _, err := coremlKind(&Model{Repo: repo}); err != nil {
		return nil
	}
	return []string{"speech.transcribe"}
}

func (e *coremlEngine) Available() error {
	if coremlHelper() == "" {
		return fmt.Errorf("mhp-coreml helper not built (swift build -c release in cli/coreml-helper)")
	}
	return nil
}

// coremlKind names the model family the helper must load.
func coremlKind(m *Model) (string, error) {
	r := strings.ToLower(m.Repo)
	if strings.Contains(r, "parakeet-tdt-0.6b-v2") {
		return "parakeet-v2", nil
	}
	return "", fmt.Errorf("the Core ML helper does not know model %s yet", m.Repo)
}

func (e *coremlEngine) Run(m *Model, dir, capability string, input map[string]any) (map[string]any, error) {
	kind, err := coremlKind(m)
	if err != nil {
		return nil, err
	}
	e.mu.Lock()
	w, ok := e.workers[m.ID]
	if !ok || w.dead {
		cmd := exec.Command(coremlHelper(), dir, kind)
		in, _ := cmd.StdinPipe()
		out, _ := cmd.StdoutPipe()
		cmd.Stderr = os.Stderr
		if err := cmd.Start(); err != nil {
			e.mu.Unlock()
			return nil, err
		}
		w = &mlxWorker{cmd: cmd, in: in, out: bufio.NewReaderSize(out, 1<<20)}
		line, err := w.out.ReadBytes('\n')
		if err != nil || !strings.Contains(string(line), `"ready"`) {
			_ = cmd.Process.Kill()
			e.mu.Unlock()
			return nil, fmt.Errorf("Core ML helper did not start: %v %s", err, line)
		}
		e.workers[m.ID] = w
	}
	e.mu.Unlock()

	w.mu.Lock()
	defer w.mu.Unlock()
	req, _ := json.Marshal(map[string]any{"capability": capability, "input": input})
	if _, err := w.in.Write(append(req, '\n')); err != nil {
		w.dead = true
		return nil, err
	}
	line, err := w.out.ReadBytes('\n')
	if err != nil {
		w.dead = true
		return nil, err
	}
	var resp struct {
		Output map[string]any `json:"output"`
		Error  string         `json:"error"`
	}
	if err := json.Unmarshal(line, &resp); err != nil {
		return nil, err
	}
	if resp.Error != "" {
		return nil, fmt.Errorf("%s", resp.Error)
	}
	return resp.Output, nil
}

func (e *coremlEngine) stop() {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, w := range e.workers {
		_ = w.cmd.Process.Kill()
	}
}
