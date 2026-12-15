package main

import (
	"strings"
	"testing"
)

// kindProbe stands in for the MLX engine: what a model can do comes from the
// real engine's rule, and a run answers with the loader mhp-mlx would be given.
type kindProbe struct{ real *mlxEngine }

func (kindProbe) Format() string   { return "mlx" }
func (kindProbe) Available() error { return nil }
func (k kindProbe) Capabilities(repo string, files []string, config []byte) []string {
	return k.real.Capabilities(repo, files, config)
}
func (kindProbe) Run(m *Model, dir, capability string, input map[string]any) (map[string]any, error) {
	return map[string]any{"kind": mlxKind(dir), "text": "ok"}, nil
}

func mlxRequest(repo string, caps ...string) map[string]any {
	return map[string]any{"source": "huggingface", "repo": repo, "revision": "main",
		"capabilities": caps, "files": []string{"config.json", "model.safetensors"}}
}

// Spec sections 6 and 8: what a model can do comes from its own files. This
// replays the case found on 2026-12-15: app B asked a text-only MLX model
// (Qwen2.5, model_type qwen2) for vision.describe, the hub took B's word for
// it, loaded the model as a vision model, and app A's text run failed.
func TestNeedsAreMatchedAgainstWhatTheModelCanDo(t *testing.T) {
	real := engines["mlx"].(*mlxEngine)
	registerEngine(kindProbe{real})
	t.Cleanup(func() { registerEngine(real) })
	fake := &fakeHF{files: map[string][]byte{
		"org/qwen-text/config.json":       []byte(`{"model_type": "qwen2"}`),
		"org/qwen-text/model.safetensors": []byte("weights"),
		"org/qwen-new/config.json":        []byte(`{"model_type": "qwen2"}`),
		"org/qwen-new/model.safetensors":  []byte("weights"),
		"org/qwen-vl/config.json":         []byte(`{"model_type": "qwen3_vl", "vision_config": {"depth": 2}}`),
		"org/qwen-vl/model.safetensors":   []byte("weights"),
	}}
	h, store, c, _ := setupControl(t, fake)
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")
	const text = "org--qwen-text@main"

	_, job := h.do("POST", "/mhp/v1/models/download", a, mlxRequest("org/qwen-text", "text.generate"))
	if d := waitDownload(h, a, job["id"].(string)); d["status"] != "done" {
		t.Fatalf("A's download: %v", d)
	}

	// B asks the text-only model for an image need: refused, and nothing changes.
	code, out := h.do("POST", "/mhp/v1/models/download", b, mlxRequest("org/qwen-text", "vision.describe"))
	if code != 400 || errCode(out) != "capability_unsupported" ||
		!strings.Contains(out["error"].(map[string]any)["message"].(string), "can do text.generate; it cannot serve vision.describe") {
		t.Fatalf("B's request: %d %v", code, out)
	}
	if m, _ := store.Model(text); strings.Join(m.Capabilities, ",") != "text.generate" {
		t.Fatalf("the model must still be text only: %v", m.Capabilities)
	}
	if u, _ := store.Usage(text); u["com.example.b"] != nil {
		t.Fatalf("a refused request must not be recorded: %+v", u)
	}
	_, list := c.do("GET", "/control/v1/downloads", nil)
	if jobs := list["downloads"].([]any); len(jobs) != 1 || len(jobs[0].(map[string]any)["requested_by"].([]any)) != 1 {
		t.Fatalf("a refused request must add no download: %v", jobs)
	}
	pref := map[string]any{"source": "huggingface", "repo": "org/qwen-text", "revision": "main"}
	if _, out := h.do("POST", "/mhp/v1/models/resolve", b, map[string]any{"capability": "vision.describe", "preferred": pref}); out["status"] != "missing" {
		t.Fatalf("a text-only model must never be offered for an image need: %v", out)
	}

	// A's text run keeps working, with the text loader.
	code, out = h.do("POST", "/mhp/v1/models/"+text+"/run", a, map[string]any{"capability": "text.generate", "input": map[string]any{"prompt": "hi"}})
	if code != 200 || out["output"].(map[string]any)["kind"] != "lm" {
		t.Fatalf("A's text run: %d %v", code, out)
	}
	if code, _ := h.do("POST", "/mhp/v1/models/"+text+"/run", b, map[string]any{"capability": "vision.describe", "input": map[string]any{}}); code != 400 {
		t.Fatalf("an image run on a text-only model: %d, want 400", code)
	}

	// A model not yet stored is judged from its config.json before any weights
	// are downloaded.
	before := fake.fetches.Load()
	if code, out := h.do("POST", "/mhp/v1/models/download", b, mlxRequest("org/qwen-new", "vision.describe")); code != 400 || errCode(out) != "capability_unsupported" {
		t.Fatalf("a new text-only model asked for an image need: %d %v", code, out)
	}
	if n := fake.fetches.Load() - before; n != 1 {
		t.Fatalf("only config.json may be fetched to decide, %d files were", n)
	}
	if _, err := store.Model("org--qwen-new@main"); err == nil {
		t.Fatal("a refused download must leave nothing in the store")
	}

	// A multimodal model serves an image need and a text need.
	_, job = h.do("POST", "/mhp/v1/models/download", b, mlxRequest("org/qwen-vl", "vision.describe"))
	if d := waitDownload(h, b, job["id"].(string)); d["status"] != "done" {
		t.Fatalf("B's multimodal download: %v", d)
	}
	if m, _ := store.Model("org--qwen-vl@main"); strings.Join(m.Capabilities, ",") != "text.generate,vision.describe,vision.ground" {
		t.Fatalf("a model with a vision_config: %v", m.Capabilities)
	}
	_, out = h.do("POST", "/mhp/v1/models/resolve", b, map[string]any{"capability": "vision.describe"})
	if cands, _ := out["candidates"].([]any); out["status"] != "candidates" || len(cands) != 1 || cands[0].(map[string]any)["id"] != "org--qwen-vl@main" {
		t.Fatalf("only the multimodal model serves an image need: %v", out)
	}
	_, out = h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "text.generate"})
	if cands, _ := out["candidates"].([]any); len(cands) != 2 {
		t.Fatalf("both models serve a text need: %v", out)
	}
	code, out = h.do("POST", "/mhp/v1/models/org--qwen-vl@main/run", a, map[string]any{"capability": "text.generate", "input": map[string]any{"prompt": "hi"}})
	if code != 200 || out["output"].(map[string]any)["kind"] != "vlm" {
		t.Fatalf("a text run on the multimodal model: %d %v", code, out)
	}
	if code, out := h.do("POST", "/mhp/v1/models/download", a, mlxRequest("org/qwen-vl", "text.generate")); code != 202 || out["status"] != "done" {
		t.Fatalf("a text need asked of the stored multimodal model: %d %v", code, out)
	}
}
