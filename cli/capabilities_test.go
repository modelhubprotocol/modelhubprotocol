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

// Spec sections 6, 8 and 9: an app that asks for an exact model gets it; what
// it says it will use it for is info only. This replays the case found on
// 2026-12-15: app B asked the text-only Qwen2.5 (MLX, model_type qwen2) for
// vision.describe, the hub took B's word for it, loaded the model as a vision
// model, and app A's text run failed.
func TestAnExactModelIsHandedOverAndRunsByItsOwnFiles(t *testing.T) {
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
	h, store := setupHF(t, fake)
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")
	const text = "org--qwen-text@main"
	run := func(tok, id, capability string) (int, map[string]any) {
		return h.do("POST", "/mhp/v1/models/"+id+"/run", tok, map[string]any{"capability": capability, "input": map[string]any{"prompt": "hi"}})
	}

	_, job := h.do("POST", "/mhp/v1/models/download", a, mlxRequest("org/qwen-text", "text.generate"))
	if d := waitDownload(h, a, job["id"].(string)); d["status"] != "done" {
		t.Fatalf("A's download: %v", d)
	}

	// B asks for the exact Qwen2.5, saying it will describe images: it gets it,
	// with no questions, and its use case is recorded as info.
	pref := map[string]any{"source": "huggingface", "repo": "org/qwen-text", "revision": "main", "files": []string{"config.json", "model.safetensors"}}
	if _, out := h.do("POST", "/mhp/v1/models/resolve", b, map[string]any{"capability": "vision.describe", "preferred": pref}); out["status"] != "available" {
		t.Fatalf("the exact model asked for must be handed over: %v", out)
	}
	code, out := h.do("POST", "/mhp/v1/models/download", b, mlxRequest("org/qwen-text", "vision.describe"))
	if code != 202 || out["status"] != "done" {
		t.Fatalf("B's request for the exact model: %d %v", code, out)
	}
	if u, _ := store.Usage(text); u["com.example.b"] == nil || strings.Join(u["com.example.b"].Capabilities, ",") != "vision.describe" {
		t.Fatalf("B's use case must be recorded: %+v", u)
	}
	if m, _ := store.Model(text); strings.Join(m.Capabilities, ",") != "text.generate" {
		t.Fatalf("what B says changes nothing about the model: %v", m.Capabilities)
	}

	// B's image run fails with a clear error; A's text runs keep working, with
	// the text loader picked from the model's config.json.
	code, out = run(b, text, "vision.describe")
	if code != 400 || errCode(out) != "capability_unsupported" ||
		out["error"].(map[string]any)["message"] != "org/qwen-text can do text.generate; it cannot run vision.describe" {
		t.Fatalf("B's image run: %d %v", code, out)
	}
	for i := 0; i < 2; i++ {
		if code, out := run(a, text, "text.generate"); code != 200 || out["output"].(map[string]any)["kind"] != "lm" {
			t.Fatalf("A's text run %d: %d %v", i, code, out)
		}
	}

	// An exact model not yet stored is downloaded as asked, whatever the app
	// says it will use it for.
	_, job = h.do("POST", "/mhp/v1/models/download", b, mlxRequest("org/qwen-new", "vision.describe"))
	if d := waitDownload(h, b, job["id"].(string)); d["status"] != "done" {
		t.Fatalf("the exact model must be downloaded: %v", d)
	}

	// Without an exact model, the hub shortlists candidates by what each model's
	// files say it can do; the app's fit tests decide. A text-only model is not
	// shortlisted for an image need; a multimodal one serves a text need too.
	if _, out := h.do("POST", "/mhp/v1/models/resolve", b, map[string]any{"capability": "vision.describe"}); out["status"] != "missing" {
		t.Fatalf("no model on the computer takes images yet: %v", out)
	}
	_, job = h.do("POST", "/mhp/v1/models/download", b, mlxRequest("org/qwen-vl", "vision.describe"))
	if d := waitDownload(h, b, job["id"].(string)); d["status"] != "done" {
		t.Fatalf("B's multimodal download: %v", d)
	}
	if m, _ := store.Model("org--qwen-vl@main"); strings.Join(m.Capabilities, ",") != "text.generate,vision.describe,vision.ground" {
		t.Fatalf("a model with a vision_config: %v", m.Capabilities)
	}
	_, out = h.do("POST", "/mhp/v1/models/resolve", b, map[string]any{"capability": "vision.describe"})
	if cands, _ := out["candidates"].([]any); out["status"] != "candidates" || len(cands) != 1 || cands[0].(map[string]any)["id"] != "org--qwen-vl@main" {
		t.Fatalf("only the multimodal model is shortlisted for an image need: %v", out)
	}
	if _, out = h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "text.generate"}); len(out["candidates"].([]any)) != 3 {
		t.Fatalf("every model shortlisted for a text need: %v", out)
	}
	if code, out := run(a, "org--qwen-vl@main", "text.generate"); code != 200 || out["output"].(map[string]any)["kind"] != "vlm" {
		t.Fatalf("a text run on the multimodal model: %d %v", code, out)
	}

	// The exact model includes its files: within one repo, other files (another
	// quantization) are not the model the hub holds.
	other := map[string]any{"source": "huggingface", "repo": "org/qwen-text", "revision": "main", "files": []string{"model-q4.safetensors"}}
	if _, out := h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "text.generate", "preferred": other}); out["status"] == "available" {
		t.Fatalf("other files of the repo are not the stored model: %v", out)
	}
}
