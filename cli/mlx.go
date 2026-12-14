package main

import (
	"bufio"
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
)

// ---- MLX, through a Python worker using mlx-lm and mlx-vlm ----

//go:embed mlx_worker.py
var mlxWorkerSource []byte

type mlxEngine struct {
	mu      sync.Mutex
	workers map[string]*mlxWorker
}

type mlxWorker struct {
	mu   sync.Mutex
	cmd  *exec.Cmd
	in   io.WriteCloser
	out  *bufio.Reader
	dead bool
}

func init() { registerEngine(&mlxEngine{workers: map[string]*mlxWorker{}}) }

func (e *mlxEngine) Format() string { return "mlx" }

// mlxPython is the Python that has mlx, mlx-lm and mlx-vlm installed.
// MHP_MLX_PYTHON overrides it; otherwise .venv-mlx next to the repo's cli/ directory.
func mlxPython() string {
	if p := os.Getenv("MHP_MLX_PYTHON"); p != "" {
		return p
	}
	exe, err := os.Executable()
	if err == nil {
		p := filepath.Join(filepath.Dir(filepath.Dir(exe)), ".venv-mlx", "bin", "python")
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

func (e *mlxEngine) Available() error {
	py := mlxPython()
	if py == "" {
		return fmt.Errorf("no Python with MLX found (set MHP_MLX_PYTHON)")
	}
	return nil
}

func (e *mlxEngine) worker(m *Model, dir string) (*mlxWorker, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if w, ok := e.workers[m.ID]; ok && !w.dead {
		return w, nil
	}
	script := filepath.Join(os.TempDir(), "mhp_mlx_worker.py")
	if err := os.WriteFile(script, mlxWorkerSource, 0o600); err != nil {
		return nil, err
	}
	kind := "lm"
	for _, c := range m.Capabilities {
		if strings.HasPrefix(c, "vision.") {
			kind = "vlm"
		}
	}
	cmd := exec.Command(mlxPython(), script, dir, kind)
	in, _ := cmd.StdinPipe()
	outPipe, _ := cmd.StdoutPipe()
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	w := &mlxWorker{cmd: cmd, in: in, out: bufio.NewReaderSize(outPipe, 1<<20)}
	line, err := w.out.ReadBytes('\n')
	if err != nil || !strings.Contains(string(line), `"ready"`) {
		_ = cmd.Process.Kill()
		return nil, fmt.Errorf("MLX worker did not start: %v %s", err, line)
	}
	e.workers[m.ID] = w
	return w, nil
}

func (e *mlxEngine) Run(m *Model, dir, capability string, input map[string]any) (map[string]any, error) {
	return e.RunStream(m, dir, capability, input, nil)
}

// RunStream sends the request; the worker answers with zero or more
// {"piece": {...}} lines (only when streaming) and one final output or error line.
func (e *mlxEngine) RunStream(m *Model, dir, capability string, input map[string]any, piece func(map[string]any)) (map[string]any, error) {
	w, err := e.worker(m, dir)
	if err != nil {
		return nil, err
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	req, _ := json.Marshal(map[string]any{"capability": capability, "input": input, "stream": piece != nil})
	if _, err := w.in.Write(append(req, '\n')); err != nil {
		w.dead = true
		return nil, err
	}
	for {
		line, err := w.out.ReadBytes('\n')
		if err != nil {
			w.dead = true
			return nil, err
		}
		var resp struct {
			Piece  map[string]any `json:"piece"`
			Output map[string]any `json:"output"`
			Error  string         `json:"error"`
		}
		if err := json.Unmarshal(line, &resp); err != nil {
			return nil, err
		}
		switch {
		case resp.Error != "":
			return nil, fmt.Errorf("%s", resp.Error)
		case resp.Piece != nil:
			if piece != nil {
				piece(resp.Piece)
			}
		default:
			return resp.Output, nil
		}
	}
}

func (e *mlxEngine) stop() {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, w := range e.workers {
		_ = w.cmd.Process.Kill()
	}
}
