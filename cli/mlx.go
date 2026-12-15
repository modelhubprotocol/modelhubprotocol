package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
)

// ---- MLX, through mhp-mlx, a Swift helper on mlx-swift-lm ----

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

// mlxHelper is the built Swift helper. MHP_MLX_HELPER overrides it;
// otherwise cli/mlx-helper/.build/release/mhp-mlx next to the mhp binary.
func mlxHelper() string {
	if p := os.Getenv("MHP_MLX_HELPER"); p != "" {
		return p
	}
	if exe, err := os.Executable(); err == nil {
		p := filepath.Join(filepath.Dir(exe), "mlx-helper", ".build", "release", "mhp-mlx")
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// mlxIsVision reports whether an MLX model's config.json describes a model
// that takes images: it has a vision_config.
func mlxIsVision(config []byte) bool {
	var c map[string]json.RawMessage
	if json.Unmarshal(config, &c) != nil {
		return false
	}
	_, ok := c["vision_config"]
	return ok
}

// Capabilities, from config.json: a model with a model_type generates text; one
// that also has a vision_config takes images too (vision.describe, and
// vision.ground with the UI-Venus prompt). Without a readable config.json the
// model cannot be loaded, so it can do nothing.
func (e *mlxEngine) Capabilities(repo string, files []string, config []byte) []string {
	var c struct {
		ModelType string `json:"model_type"`
	}
	if json.Unmarshal(config, &c) != nil || c.ModelType == "" {
		return nil
	}
	if mlxIsVision(config) {
		return []string{"text.generate", "vision.describe", "vision.ground"}
	}
	return []string{"text.generate"}
}

// mlxKind is the loader mhp-mlx needs for the model in dir: "vlm" for a model
// that takes images, else "lm". It comes from config.json, never from the
// capabilities clients asked for.
func mlxKind(dir string) string {
	b, _ := os.ReadFile(filepath.Join(dir, "config.json"))
	if mlxIsVision(b) {
		return "vlm"
	}
	return "lm"
}

func (e *mlxEngine) Available() error {
	if mlxHelper() == "" {
		return fmt.Errorf("mhp-mlx not found (build mlx-helper or set MHP_MLX_HELPER)")
	}
	return nil
}

func (e *mlxEngine) worker(m *Model, dir string) (*mlxWorker, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if w, ok := e.workers[m.ID]; ok && !w.dead {
		return w, nil
	}
	cmd := exec.Command(mlxHelper(), dir, mlxKind(dir))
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
		return nil, fmt.Errorf("mhp-mlx did not start: %v %s", err, line)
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
