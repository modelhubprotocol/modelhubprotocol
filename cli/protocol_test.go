package main

// Specification tests: the protocol flow, against an in-process hub and a fake
// Hugging Face source, so they run without the internet or a model runtime.

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type fakeHF struct {
	files   map[string][]byte // "repo/file" -> content
	fetches atomic.Int64      // file downloads served
	// gate, when set, holds every file download until it is closed or the
	// request is cancelled, so a test can act on a running download.
	gate chan struct{}
}

func (f *fakeHF) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	p := r.URL.Path
	if strings.HasPrefix(p, "/api/models/") {
		repo := strings.SplitN(strings.TrimPrefix(p, "/api/models/"), "/revision/", 2)[0]
		var sib []map[string]string
		for k := range f.files {
			if strings.HasPrefix(k, repo+"/") {
				sib = append(sib, map[string]string{"rfilename": strings.TrimPrefix(k, repo+"/")})
			}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"siblings": sib})
		return
	}
	// /{repo}/resolve/{rev}/{file}
	parts := strings.SplitN(strings.TrimPrefix(p, "/"), "/resolve/", 2)
	if len(parts) == 2 {
		rest := strings.SplitN(parts[1], "/", 2)
		if b, ok := f.files[parts[0]+"/"+rest[1]]; ok {
			if f.gate != nil {
				select {
				case <-f.gate:
				case <-r.Context().Done():
					return
				}
			}
			f.fetches.Add(1)
			_, _ = w.Write(b)
			return
		}
	}
	http.NotFound(w, r)
}

type hubT struct {
	t   *testing.T
	url string
	srv *Server
}

func (h hubT) do(method, path, tok string, body any) (int, map[string]any) {
	h.t.Helper()
	var rd *bytes.Reader
	if body != nil {
		b, _ := json.Marshal(body)
		rd = bytes.NewReader(b)
	} else {
		rd = bytes.NewReader(nil)
	}
	req, _ := http.NewRequest(method, h.url+path, rd)
	req.Header.Set("Content-Type", "application/json")
	if tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		h.t.Fatal(err)
	}
	defer resp.Body.Close()
	var out map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&out)
	return resp.StatusCode, out
}

func errCode(m map[string]any) string {
	e, _ := m["error"].(map[string]any)
	s, _ := e["code"].(string)
	return s
}

func setup(t *testing.T, files map[string][]byte) (hubT, *Store) {
	t.Helper()
	return setupHF(t, &fakeHF{files: files})
}

func setupHF(t *testing.T, fake *fakeHF) (hubT, *Store) {
	t.Helper()
	hf := httptest.NewServer(fake)
	t.Cleanup(hf.Close)
	t.Setenv("MHP_HF_ENDPOINT", hf.URL)
	t.Setenv("MHP_HOME", t.TempDir())
	store, err := NewStore(Home())
	if err != nil {
		t.Fatal(err)
	}
	srv := NewServer(store, "")
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return hubT{t, ts.URL, srv}, store
}

func sum(b []byte) string { s := sha256.Sum256(b); return hex.EncodeToString(s[:]) }

func waitDownload(h hubT, tok, id string) map[string]any {
	for i := 0; i < 100; i++ {
		_, d := h.do("GET", "/mhp/v1/downloads/"+id, tok, nil)
		if d["status"] != "running" {
			return d
		}
		time.Sleep(20 * time.Millisecond)
	}
	h.t.Fatal("download did not finish")
	return nil
}

func TestHubInfo(t *testing.T) {
	h, _ := setup(t, nil)
	code, out := h.do("GET", "/mhp/v1/hub", "", nil)
	if code != 200 || out["protocol"] != "mhp/0.1" {
		t.Fatalf("GET /hub: %d %v", code, out)
	}
	if _, ok := out["formats"].([]any); !ok {
		t.Fatalf("hub must list formats: %v", out)
	}
}

func TestRegistrationNeedsUserAcceptance(t *testing.T) {
	h, store := setup(t, nil)
	code, out := h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": "com.example.notes", "name": "Example Notes", "reason": "Transcribes notes."})
	if code != 202 || out["status"] != "pending" {
		t.Fatalf("register: %d %v", code, out)
	}
	tok := out["token"].(string)
	if code, out = h.do("POST", "/mhp/v1/models/resolve", tok, map[string]string{"capability": "text.generate"}); code != 403 || errCode(out) != "not_accepted" {
		t.Fatalf("pending client must be refused: %d %v", code, out)
	}
	if code, out = h.do("POST", "/mhp/v1/models/resolve", "nonsense", map[string]string{"capability": "text.generate"}); code != 401 || errCode(out) != "not_registered" {
		t.Fatalf("unknown token must be refused: %d %v", code, out)
	}
	_ = store.SetStatus("com.example.notes", "accepted")
	if _, out = h.do("GET", "/mhp/v1/clients/me", tok, nil); out["status"] != "accepted" {
		t.Fatalf("me after accept: %v", out)
	}
	if code, _ = h.do("POST", "/mhp/v1/models/resolve", tok, map[string]string{"capability": "text.generate"}); code != 200 {
		t.Fatalf("accepted client must be served: %d", code)
	}
	_ = store.SetStatus("com.example.notes", "revoked")
	if code, out = h.do("POST", "/mhp/v1/models/resolve", tok, map[string]string{"capability": "text.generate"}); code != 403 || errCode(out) != "revoked" {
		t.Fatalf("revoked client must be refused: %d %v", code, out)
	}
}

func accepted(t *testing.T, h hubT, store *Store) string {
	_, out := h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": "com.example.app", "name": "Example"})
	_ = store.SetStatus("com.example.app", "accepted")
	return out["token"].(string)
}

func TestResolveDownloadAndCandidates(t *testing.T) {
	gguf := []byte("GGUF fake weights")
	h, store := setup(t, map[string][]byte{"org/tiny-gguf/model.gguf": gguf})
	tok := accepted(t, h, store)

	if _, out := h.do("POST", "/mhp/v1/models/resolve", tok, map[string]any{"capability": "text.generate"}); out["status"] != "missing" {
		t.Fatalf("empty store must answer missing: %v", out)
	}
	if code, out := h.do("POST", "/mhp/v1/models/resolve", tok, map[string]any{"capability": "teleport"}); code != 400 || errCode(out) != "unknown_capability" {
		t.Fatalf("unknown capability: %d %v", code, out)
	}
	code, job := h.do("POST", "/mhp/v1/models/download", tok, map[string]any{
		"source": "huggingface", "repo": "org/tiny-gguf", "revision": "main",
		"capabilities": []string{"text.generate"}, "files_sha256": map[string]string{"model.gguf": sum(gguf)},
	})
	if code != 202 {
		t.Fatalf("download: %d %v", code, job)
	}
	d := waitDownload(h, tok, job["id"].(string))
	if d["status"] != "done" {
		t.Fatalf("download result: %v", d)
	}
	pref := map[string]any{"source": "huggingface", "repo": "org/tiny-gguf", "revision": "main", "files": []string{"model.gguf"}}
	if _, out := h.do("POST", "/mhp/v1/models/resolve", tok, map[string]any{"capability": "text.generate", "preferred": pref}); out["status"] != "available" {
		t.Fatalf("downloaded model must be available: %v", out)
	}
	other := map[string]any{"source": "huggingface", "repo": "org/other-model", "revision": "main"}
	_, out := h.do("POST", "/mhp/v1/models/resolve", tok, map[string]any{"capability": "text.generate", "preferred": other})
	if SupportedFormats() != nil && contains(SupportedFormats(), "gguf") {
		if out["status"] != "candidates" {
			t.Fatalf("another model with the capability must be offered: %v", out)
		}
	} else if out["status"] != "missing" {
		t.Fatalf("without a gguf runtime the model is not a candidate: %v", out)
	}
}

func TestDownloadHashMismatch(t *testing.T) {
	h, store := setup(t, map[string][]byte{"org/m/model.gguf": []byte("weights")})
	tok := accepted(t, h, store)
	_, job := h.do("POST", "/mhp/v1/models/download", tok, map[string]any{
		"source": "huggingface", "repo": "org/m", "capabilities": []string{"text.generate"},
		"files_sha256": map[string]string{"model.gguf": strings.Repeat("0", 64)},
	})
	d := waitDownload(h, tok, job["id"].(string))
	if d["status"] != "failed" || !strings.Contains(fmt.Sprint(d["error"]), "hash_mismatch") {
		t.Fatalf("a wrong hash must fail the download: %v", d)
	}
	if ms, _ := store.Models(); len(ms) != 0 {
		t.Fatalf("a failed download must leave nothing in the store: %v", ms)
	}
}

func TestDownloadRefusesCodeFiles(t *testing.T) {
	h, store := setup(t, map[string][]byte{"org/pickle/pytorch_model.bin": []byte("pickle")})
	tok := accepted(t, h, store)
	code, out := h.do("POST", "/mhp/v1/models/download", tok, map[string]any{"source": "huggingface", "repo": "org/pickle", "capabilities": []string{"text.generate"}})
	if code != 400 || errCode(out) != "code_file_refused" {
		t.Fatalf("pickle files must be refused: %d %v", code, out)
	}
	// There is no way to allow them: the former allow_code_files changes nothing.
	code, out = h.do("POST", "/mhp/v1/models/download", tok, map[string]any{"source": "huggingface", "repo": "org/pickle", "capabilities": []string{"text.generate"}, "allow_code_files": true})
	if code != 400 || errCode(out) != "code_file_refused" {
		t.Fatalf("pickle files must be refused even when asked to allow them: %d %v", code, out)
	}
	if ms, _ := store.Models(); len(ms) != 0 {
		t.Fatalf("nothing may reach the store: %v", ms)
	}
}

func TestRunUnknownModel(t *testing.T) {
	h, store := setup(t, nil)
	tok := accepted(t, h, store)
	code, out := h.do("POST", "/mhp/v1/models/nope@main/run", tok, map[string]any{"capability": "text.generate", "input": map[string]any{"prompt": "hi"}})
	if code != 404 || errCode(out) != "model_not_found" {
		t.Fatalf("run on a missing model: %d %v", code, out)
	}
}

func TestScoring(t *testing.T) {
	if sc, ok := score(Expect{Type: "text_similarity", Reference: "Buy milk and call Ana.", MinScore: 0.9}, map[string]any{"text": "buy milk and call ana"}); !ok || sc < 0.99 {
		t.Fatalf("text_similarity: %v %v", sc, ok)
	}
	box := map[string]float64{"x": 812, "y": 540, "width": 96, "height": 32}
	if _, ok := score(Expect{Type: "point_in_box", Box: box}, map[string]any{"x": 850.0, "y": 555.0}); !ok {
		t.Fatal("point inside the box must pass")
	}
	if _, ok := score(Expect{Type: "point_in_box", Box: box}, map[string]any{"x": 10.0, "y": 10.0}); ok {
		t.Fatal("point outside the box must fail")
	}
}

func TestCoreMLBundleWeightsAreNotCodeFiles(t *testing.T) {
	if isCodeFile("Encoder.mlmodelc/weights/weight.bin") || isCodeFile("Model.mlpackage/Data/weights/weight.bin") {
		t.Fatal("weights inside Core ML bundles must be allowed")
	}
	if !isCodeFile("pytorch_model.bin") || !isCodeFile("model.ckpt") {
		t.Fatal("pickle files outside Core ML bundles must be refused")
	}
}

// fakeStreamer is a test engine that streams two pieces.
type fakeStreamer struct{}

func (fakeStreamer) Format() string   { return "fake" }
func (fakeStreamer) Available() error { return nil }
func (fakeStreamer) Capabilities(repo string, files []string, config []byte) []string {
	return []string{"text.generate"}
}
func (fakeStreamer) Run(m *Model, dir, c string, in map[string]any) (map[string]any, error) {
	return map[string]any{"text": "Hello world"}, nil
}
func (fakeStreamer) RunStream(m *Model, dir, c string, in map[string]any, piece func(map[string]any)) (map[string]any, error) {
	piece(map[string]any{"text": "Hello"})
	piece(map[string]any{"text": " world"})
	return map[string]any{"text": "Hello world"}, nil
}

func TestRunStreamsServerSentEvents(t *testing.T) {
	registerEngine(fakeStreamer{})
	t.Cleanup(func() { delete(engines, "fake") })
	h, store := setup(t, nil)
	tok := accepted(t, h, store)
	m := &Model{ID: "org--fake@main", Repo: "org/fake", Revision: "main", Format: "fake", Capabilities: []string{"text.generate"}}
	_ = os.MkdirAll(store.ModelDir(m.ID), 0o700)
	if err := store.SaveModel(m); err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(map[string]any{"capability": "text.generate", "input": map[string]any{"prompt": "hi"}, "stream": true})
	req, _ := http.NewRequest("POST", h.url+"/mhp/v1/models/"+m.ID+"/run", bytes.NewReader(b))
	req.Header.Set("Authorization", "Bearer "+tok)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("content type %q", ct)
	}
	raw, _ := io.ReadAll(resp.Body)
	got := string(raw)
	want := "event: piece\ndata: {\"text\":\"Hello\"}\n\nevent: piece\ndata: {\"text\":\" world\"}\n\nevent: done\ndata: {\"output\":{\"text\":\"Hello world\"}}\n\n"
	if got != want {
		t.Fatalf("events:\n%q\nwant:\n%q", got, want)
	}
}

// Spec section 8: a model is downloaded once, whichever client asked for it.
func TestDownloadOfAStoredModelFetchesNothing(t *testing.T) {
	gguf := []byte("GGUF tiny")
	fake := &fakeHF{files: map[string][]byte{"org/tiny-gguf/model.gguf": gguf, "org/tiny-gguf/README.md": []byte("readme")}}
	h, store := setupHF(t, fake)
	tok := accepted(t, h, store)
	req := map[string]any{"source": "huggingface", "repo": "org/tiny-gguf", "revision": "main",
		"capabilities": []string{"text.generate"}, "files": []string{"model.gguf"}}
	_, job := h.do("POST", "/mhp/v1/models/download", tok, req)
	if d := waitDownload(h, tok, job["id"].(string)); d["status"] != "done" {
		t.Fatalf("first download: %v", d)
	}
	if n := fake.fetches.Load(); n != 1 {
		t.Fatalf("first download fetched %d files, want 1", n)
	}

	// The same files again, then with the right hash: nothing is fetched and the
	// answer is a download already done.
	req["files_sha256"] = map[string]string{"model.gguf": sum(gguf)}
	for _, r := range []map[string]any{{"source": "huggingface", "repo": "org/tiny-gguf", "revision": "main",
		"capabilities": []string{"text.generate"}, "files": []string{"model.gguf"}}, req} {
		code, again := h.do("POST", "/mhp/v1/models/download", tok, r)
		if code != 202 || again["status"] != "done" || again["model_id"] != "org--tiny-gguf@main--model" ||
			again["bytes_done"] != float64(len(gguf)) || again["bytes_total"] != float64(len(gguf)) {
			t.Fatalf("download of a stored model: %d %v", code, again)
		}
		if _, d := h.do("GET", "/mhp/v1/downloads/"+again["id"].(string), tok, nil); d["status"] != "done" {
			t.Fatalf("its progress report: %v", d)
		}
	}
	if n := fake.fetches.Load(); n != 1 {
		t.Fatalf("asking again fetched %d files in all, want 1", n)
	}

	// A file the store does not hold, and a hash that differs from the stored
	// file, are downloaded as before.
	req["files"] = []string{"model.gguf", "README.md"}
	delete(req, "files_sha256")
	_, job = h.do("POST", "/mhp/v1/models/download", tok, req)
	if d := waitDownload(h, tok, job["id"].(string)); d["status"] != "done" {
		t.Fatalf("download with a new file: %v", d)
	}
	if n := fake.fetches.Load(); n != 3 {
		t.Fatalf("a new file in the request must download the model: %d fetches, want 3", n)
	}
	req["files_sha256"] = map[string]string{"model.gguf": strings.Repeat("0", 64)}
	_, job = h.do("POST", "/mhp/v1/models/download", tok, req)
	if d := waitDownload(h, tok, job["id"].(string)); d["status"] != "failed" || !strings.Contains(fmt.Sprint(d["error"]), "hash_mismatch") {
		t.Fatalf("a hash that differs from the stored file must be checked by downloading: %v", d)
	}
}
