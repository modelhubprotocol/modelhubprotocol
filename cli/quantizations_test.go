package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// fileProbe stands in for the GGUF engine: a run answers with the .gguf file it
// would load, so a test can tell two quantizations apart without llama-server.
type fileProbe struct{}

func (fileProbe) Format() string   { return "gguf" }
func (fileProbe) Available() error { return nil }
func (fileProbe) Capabilities(repo string, files []string, config []byte) []string {
	return []string{"text.generate"}
}
func (fileProbe) Run(m *Model, dir, capability string, input map[string]any) (map[string]any, error) {
	f := ggufFile(m, dir)
	if _, err := os.Stat(f); err != nil {
		return nil, err
	}
	return map[string]any{"file": filepath.Base(f)}, nil
}

func useFileProbe(t *testing.T) {
	real := engines["gguf"]
	registerEngine(fileProbe{})
	t.Cleanup(func() { registerEngine(real) })
}

// Spec sections 6 and 8: a model's exact name is its repo, its revision and,
// where the repo holds several quantizations, its file. Two quantizations of
// one GGUF repo, asked for by two apps, are stored side by side and both run.
func TestTwoQuantizationsOfOneRepoLiveSideBySide(t *testing.T) {
	useFileProbe(t)
	fake := &fakeHF{files: map[string][]byte{
		"org/model-GGUF/model-Q4_K_M.gguf": []byte("GGUF q4 weights"),
		"org/model-GGUF/model-Q8_0.gguf":   []byte("GGUF q8 weights, larger"),
	}}
	h, store := setupHF(t, fake)
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")
	q4 := map[string]any{"source": "huggingface", "repo": "org/model-GGUF", "revision": "main",
		"capabilities": []string{"text.generate"}, "files": []string{"model-Q4_K_M.gguf"}}
	q8 := map[string]any{"source": "huggingface", "repo": "org/model-GGUF", "revision": "main",
		"capabilities": []string{"text.generate"}, "files": []string{"model-Q8_0.gguf"}}

	_, ja := h.do("POST", "/mhp/v1/models/download", a, q4)
	_, jb := h.do("POST", "/mhp/v1/models/download", b, q8)
	da, db := waitDownload(h, a, ja["id"].(string)), waitDownload(h, b, jb["id"].(string))
	if da["status"] != "done" || db["status"] != "done" {
		t.Fatalf("downloads: %v %v", da, db)
	}
	idA, idB := da["model_id"].(string), db["model_id"].(string)
	if idA != "org--model-GGUF@main--model-Q4_K_M" || idB != "org--model-GGUF@main--model-Q8_0" {
		t.Fatalf("each quantization is stored by its full name: %q %q", idA, idB)
	}
	for id, file := range map[string]string{idA: "model-Q4_K_M.gguf", idB: "model-Q8_0.gguf"} {
		if _, err := os.Stat(filepath.Join(store.ModelDir(id), file)); err != nil {
			t.Fatalf("%s must hold %s: %v", id, file, err)
		}
	}

	// Both run, each with its own file.
	for _, c := range []struct{ tok, id, file string }{{a, idA, "model-Q4_K_M.gguf"}, {b, idB, "model-Q8_0.gguf"}} {
		code, out := h.do("POST", "/mhp/v1/models/"+c.id+"/run", c.tok, map[string]any{"capability": "text.generate", "input": map[string]any{"prompt": "hi"}})
		if code != 200 || out["output"].(map[string]any)["file"] != c.file {
			t.Fatalf("run %s: %d %v", c.id, code, out)
		}
	}

	// Each app's exact name finds its own quantization; asking again fetches nothing.
	for _, c := range []struct {
		tok  string
		file string
		id   string
	}{{a, "model-Q4_K_M.gguf", idA}, {b, "model-Q8_0.gguf", idB}} {
		pref := map[string]any{"source": "huggingface", "repo": "org/model-GGUF", "revision": "main", "files": []string{c.file}}
		_, out := h.do("POST", "/mhp/v1/models/resolve", c.tok, map[string]any{"capability": "text.generate", "preferred": pref})
		if out["status"] != "available" || out["model"].(map[string]any)["id"] != c.id {
			t.Fatalf("resolve %s: %v", c.file, out)
		}
	}
	before := fake.fetches.Load()
	for _, r := range []struct {
		tok string
		req map[string]any
		id  string
	}{{a, q4, idA}, {b, q8, idB}} {
		if _, out := h.do("POST", "/mhp/v1/models/download", r.tok, r.req); out["status"] != "done" || out["model_id"] != r.id {
			t.Fatalf("asking again: %v", out)
		}
	}
	if n := fake.fetches.Load() - before; n != 0 {
		t.Fatalf("asking again fetched %d files", n)
	}
	if ms, _ := store.Models(); len(ms) != 2 {
		t.Fatalf("two models must be stored: %v", ms)
	}
}

// Models stored before full names (id repo@revision) keep working: they are
// found by their full name and run under their id.
func TestAModelStoredUnderAnOldIDKeepsWorking(t *testing.T) {
	useFileProbe(t)
	fake := &fakeHF{files: map[string][]byte{"org/old-GGUF/old-Q8_0.gguf": []byte("GGUF old")}}
	h, store := setupHF(t, fake)
	a := acceptedAs(t, h, store, "com.example.a")
	const old = "org--old-GGUF@main"
	if err := os.MkdirAll(store.ModelDir(old), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(store.ModelDir(old), "old-Q8_0.gguf"), []byte("GGUF old"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := store.SaveModel(&Model{ID: old, Source: "huggingface", Repo: "org/old-GGUF", Revision: "main", Format: "gguf",
		Files: []string{"old-Q8_0.gguf"}, SHA256: map[string]string{"old-Q8_0.gguf": sum([]byte("GGUF old"))}, AddedAt: time.Now().UTC()}); err != nil {
		t.Fatal(err)
	}
	req := map[string]any{"source": "huggingface", "repo": "org/old-GGUF", "revision": "main",
		"capabilities": []string{"text.generate"}, "files": []string{"old-Q8_0.gguf"}}
	if _, out := h.do("POST", "/mhp/v1/models/download", a, req); out["status"] != "done" || out["model_id"] != old {
		t.Fatalf("the old model must be found by its full name: %v", out)
	}
	if fake.fetches.Load() != 0 {
		t.Fatal("nothing may be fetched for a model already stored")
	}
	pref := map[string]any{"source": "huggingface", "repo": "org/old-GGUF", "revision": "main", "files": []string{"old-Q8_0.gguf"}}
	if _, out := h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "text.generate", "preferred": pref}); out["status"] != "available" || out["model"].(map[string]any)["id"] != old {
		t.Fatalf("resolve: %v", out)
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+old+"/run", a, map[string]any{"capability": "text.generate", "input": map[string]any{}}); code != 200 || out["output"].(map[string]any)["file"] != "old-Q8_0.gguf" {
		t.Fatalf("run: %d %v", code, out)
	}
}

// Spec section 6: for GGUF the file is part of the exact name. A resolve or a
// download that names the repo without the file is not an exact match and is
// never handed a stored quantization of that repo.
func TestAGGUFRepoWithoutItsFileIsNotAnExactMatch(t *testing.T) {
	useFileProbe(t)
	fake := &fakeHF{files: map[string][]byte{
		"org/model-GGUF/model-Q4_K_M.gguf": []byte("GGUF q4 weights"),
		"org/model-GGUF/model-Q8_0.gguf":   []byte("GGUF q8 weights, larger"),
	}, gate: make(chan struct{})}
	h, store := setupHF(t, fake)
	a := acceptedAs(t, h, store, "com.example.a")
	close(fake.gate)
	_, job := h.do("POST", "/mhp/v1/models/download", a, map[string]any{"source": "huggingface", "repo": "org/model-GGUF", "revision": "main",
		"capabilities": []string{"text.generate"}, "files": []string{"model-Q4_K_M.gguf"}})
	if d := waitDownload(h, a, job["id"].(string)); d["status"] != "done" {
		t.Fatalf("Q4_K_M download: %v", d)
	}
	const q4 = "org--model-GGUF@main--model-Q4_K_M"

	// resolve with the bare repo: not the stored Q4_K_M as the exact model; it
	// can still be offered as a candidate for the need.
	bare := map[string]any{"source": "huggingface", "repo": "org/model-GGUF", "revision": "main"}
	_, out := h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "text.generate", "preferred": bare})
	if out["status"] == "available" {
		t.Fatalf("a bare GGUF repo must not be handed a stored quantization: %v", out)
	}
	if cands, _ := out["candidates"].([]any); out["status"] != "candidates" || len(cands) != 1 || cands[0].(map[string]any)["id"] != q4 {
		t.Fatalf("the stored quantization may be a candidate: %v", out)
	}
	// Naming another file of the repo is not that quantization either.
	if _, out := h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "text.generate",
		"preferred": map[string]any{"source": "huggingface", "repo": "org/model-GGUF", "revision": "main", "files": []string{"README.md"}}}); out["status"] == "available" {
		t.Fatalf("a file that is not the .gguf does not name the quantization: %v", out)
	}
	// With its file it is the exact model.
	if _, out := h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "text.generate",
		"preferred": map[string]any{"source": "huggingface", "repo": "org/model-GGUF", "revision": "main", "files": []string{"model-Q4_K_M.gguf"}}}); out["status"] != "available" || out["model"].(map[string]any)["id"] != q4 {
		t.Fatalf("with its file: %v", out)
	}

	// download with the bare repo: it is not answered with the stored Q4_K_M;
	// it downloads what the request names (every file of the repo).
	before := fake.fetches.Load()
	_, d := h.do("POST", "/mhp/v1/models/download", a, map[string]any{"source": "huggingface", "repo": "org/model-GGUF", "revision": "main",
		"capabilities": []string{"text.generate"}})
	if d["model_id"] == q4 {
		t.Fatalf("a bare GGUF repo download must not be handed the stored Q4_K_M: %v", d)
	}
	if d := waitDownload(h, a, d["id"].(string)); d["status"] != "done" || fake.fetches.Load()-before != 2 {
		t.Fatalf("the bare repo download: %v, %d files fetched", d, fake.fetches.Load()-before)
	}
	if m, err := store.Model(q4); err != nil || len(m.Files) != 1 {
		t.Fatalf("the stored Q4_K_M stays as it was: %v %v", m, err)
	}
}

// Spec section 6: an ONNX repo can hold several exports side by side, so, as
// for GGUF, the file is part of the exact name. A resolve or a download that
// names the repo without it is never handed a stored export of that repo.
func TestAnONNXRepoWithoutItsFileIsNotAnExactMatch(t *testing.T) {
	fake := &fakeHF{files: map[string][]byte{
		"org/embed/onnx/model.onnx":           []byte("onnx full"),
		"org/embed/onnx/model_quantized.onnx": []byte("onnx int8"),
		"org/embed/vocab.txt":                 []byte("[PAD]\n[UNK]\n"),
	}}
	h, store := setupHF(t, fake)
	a := acceptedAs(t, h, store, "com.example.a")
	_, job := h.do("POST", "/mhp/v1/models/download", a, map[string]any{"source": "huggingface", "repo": "org/embed", "revision": "main",
		"capabilities": []string{"text.embed"}, "files": []string{"onnx/model.onnx", "vocab.txt"}})
	if d := waitDownload(h, a, job["id"].(string)); d["status"] != "done" {
		t.Fatalf("download of one export: %v", d)
	}
	const full = "org--embed@main--onnx-model"
	if _, err := store.Model(full); err != nil {
		t.Fatalf("the export is stored by its full name: %v", err)
	}
	resolve := func(files []string) map[string]any {
		pref := map[string]any{"source": "huggingface", "repo": "org/embed", "revision": "main"}
		if files != nil {
			pref["files"] = files
		}
		_, out := h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "text.embed", "preferred": pref})
		return out
	}
	if out := resolve(nil); out["status"] == "available" {
		t.Fatalf("a bare ONNX repo must not be handed a stored export: %v", out)
	}
	if out := resolve([]string{"vocab.txt"}); out["status"] == "available" {
		t.Fatalf("a file that is not the .onnx does not name the export: %v", out)
	}
	if out := resolve([]string{"onnx/model_quantized.onnx"}); out["status"] == "available" {
		t.Fatalf("another export of the repo is not the stored one: %v", out)
	}
	if out := resolve([]string{"onnx/model.onnx"}); out["status"] != "available" || out["model"].(map[string]any)["id"] != full {
		t.Fatalf("with its file it is the exact model: %v", out)
	}

	// A bare download is not answered with the stored export; it downloads the
	// whole repo, both exports, under its own name.
	before := fake.fetches.Load()
	_, d := h.do("POST", "/mhp/v1/models/download", a, map[string]any{"source": "huggingface", "repo": "org/embed", "revision": "main",
		"capabilities": []string{"text.embed"}})
	if d["model_id"] == full {
		t.Fatalf("a bare ONNX repo download must not be handed the stored export: %v", d)
	}
	if d := waitDownload(h, a, d["id"].(string)); d["status"] != "done" || fake.fetches.Load()-before != 3 {
		t.Fatalf("the bare repo download: %v, %d files fetched", d, fake.fetches.Load()-before)
	}
	if m, err := store.Model(full); err != nil || len(m.Files) != 2 {
		t.Fatalf("the stored export stays as it was: %v %v", m, err)
	}
}
