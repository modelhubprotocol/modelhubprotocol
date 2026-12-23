package main

// The settled design, point by point, against a fake Hugging Face. Here a
// test runtime stands in for llama.cpp so the hub's own rules are tested
// alone; runtimes_test.go runs the real runtimes.

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// testRuntime loads GGUF files: its check refuses a file whose metadata
// says "broken", and a loaded model answers every call with the request
// body, unchanged.
type testRuntime struct {
	mu      sync.Mutex
	checked []string // the stand-in folders the check saw, with their files
	loads   []map[string]any
}

func (*testRuntime) Name() string      { return "llama.cpp" }
func (*testRuntime) Version() string   { return "test" }
func (*testRuntime) Formats() []string { return []string{"gguf"} }
func (*testRuntime) Available() error  { return nil }

func (r *testRuntime) Check(ctx context.Context, dir string, m *Model) ([]string, error) {
	b, err := os.ReadFile(filepath.Join(dir, m.Main))
	if err != nil {
		return nil, err
	}
	r.mu.Lock()
	r.checked = append(r.checked, dir)
	r.mu.Unlock()
	if strings.Contains(string(b), "broken") {
		return nil, &runtimeError{"llama_model_load: the model's tensors do not match its architecture"}
	}
	return nil, nil
}

func (r *testRuntime) Load(m *Model, dir string, options map[string]any) (Loaded, *APIError) {
	if _, apiErr := llamaOptionArgs(options); apiErr != nil {
		return nil, apiErr
	}
	r.mu.Lock()
	r.loads = append(r.loads, options)
	r.mu.Unlock()
	return echoLoaded{}, nil
}

type echoLoaded struct{}

func (echoLoaded) Serve(w http.ResponseWriter, r *http.Request, path string) {
	if !llamaCalls[r.Method+" "+path] {
		writeErr(w, &APIError{403, "call_not_allowed", r.Method + " " + path + " is not a call that runs the model"})
		return
	}
	w.Header().Set("Content-Type", r.Header.Get("Content-Type"))
	_, _ = io.Copy(w, r.Body)
}
func (echoLoaded) Close() {}

func useTestRuntime(t *testing.T) *testRuntime {
	t.Helper()
	old := runtimes["gguf"]
	rt := &testRuntime{}
	runtimes["gguf"] = rt
	t.Cleanup(func() { runtimes["gguf"] = old })
	return rt
}

const tiny = "https://huggingface.co/org/tiny/blob/main/tiny-q4.gguf"

func tinyHF() *fakeHF {
	// Larger than the start the check reads, so its download fetches the rest.
	return newFakeHF().add("org/tiny", "tiny-q4.gguf", gguf(map[string]string{"general.architecture": "llama"}, 1<<20)).
		add("org/tiny", "README.md", []byte("tiny"))
}

// ---- Registration: id, name and tagline are required ----

func TestRegistrationRequiresATagline(t *testing.T) {
	h := setupHub(t, newFakeHF())
	for _, body := range []map[string]string{
		{"id": "com.example.notes", "name": "Notes"},
		{"id": "com.example.notes", "name": "Notes", "tagline": ""},
	} {
		if code, out := h.do("POST", "/mhp/v1/clients", "", body); code != 400 || errCode(out) != "bad_request" {
			t.Fatalf("%v: %d %v, want 400 bad_request", body, code, out)
		}
	}
	code, out := h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": "com.example.notes", "name": "Notes", "tagline": "Notes, transcribed."})
	if code != 202 || out["status"] != "pending" {
		t.Fatalf("with a tagline: %d %v", code, out)
	}
}

func TestARejectedClientThatRegistersAgainIsPending(t *testing.T) {
	h := setupHub(t, newFakeHF())
	reg := map[string]string{"id": "com.example.notes", "name": "Notes", "tagline": "Notes, transcribed."}
	_, first := h.do("POST", "/mhp/v1/clients", "", reg)
	tok := first["token"].(string)
	if err := h.store.SetStatus("com.example.notes", "rejected"); err != nil {
		t.Fatal(err)
	}
	if _, me := h.do("GET", "/mhp/v1/clients/me", tok, nil); me["status"] != "rejected" {
		t.Fatalf("after the user rejects it: %v", me)
	}
	reg["tagline"] = "Your notes, transcribed."
	code, again := h.do("POST", "/mhp/v1/clients", "", reg)
	if code != 202 || again["status"] != "pending" || again["token"] != tok {
		t.Fatalf("asking again: %d %v", code, again)
	}
	c, _ := h.store.Client("com.example.notes")
	if c.Status != "pending" || c.Tagline != "Your notes, transcribed." {
		t.Fatalf("the new ask as stored: %+v", c)
	}
	for _, status := range []string{"accepted", "revoked"} {
		if err := h.store.SetStatus("com.example.notes", status); err != nil {
			t.Fatal(err)
		}
		if _, out := h.do("POST", "/mhp/v1/clients", "", reg); out["status"] != status {
			t.Fatalf("registering again when %s: %v", status, out)
		}
	}
}

func TestAReasonFromBeforeTheTaglineIsReadAsTheTagline(t *testing.T) {
	h := setupHub(t, newFakeHF())
	old := `{"com.example.notes":{"id":"com.example.notes","name":"Notes","reason":"Transcribes notes.","status":"accepted","token":"t1","created_at":"2026-12-16T10:11:12Z"}}`
	if err := os.WriteFile(filepath.Join(Home(), "clients.json"), []byte(old), 0o600); err != nil {
		t.Fatal(err)
	}
	c, err := h.store.Client("com.example.notes")
	if err != nil || c == nil || c.Tagline != "Transcribes notes." {
		t.Fatalf("%+v %v", c, err)
	}
}

// ---- 1. A model by URL plus a capability combination, an array, never text ----

func TestModelURLForms(t *testing.T) {
	good := map[string]string{
		"https://huggingface.co/org/m":                             "https://huggingface.co/org/m",
		"https://huggingface.co/org/m/tree/v2":                     "https://huggingface.co/org/m/tree/v2",
		"https://huggingface.co/org/m/tree/main/q4":                "https://huggingface.co/org/m/tree/main/q4",
		"https://huggingface.co/org/m/blob/main/a/m.gguf":          "https://huggingface.co/org/m/blob/main/a/m.gguf",
		"https://huggingface.co/org/m/resolve/main/m.onnx":         "https://huggingface.co/org/m/blob/main/m.onnx",
		"https://huggingface.co/org/m/blob/main/name%20space.gguf": "https://huggingface.co/org/m/blob/main/name%20space.gguf",
	}
	for in, want := range good {
		u, err := ParseModelURL(in)
		if err != nil {
			t.Errorf("%s: %v", in, err)
			continue
		}
		if u.String() != want {
			t.Errorf("%s: canonical %s, want %s", in, u.String(), want)
		}
	}
	bad := map[string]string{
		"":                                                 "bad_request",
		"http://huggingface.co/org/m":                      "unsupported_source",
		"https://example.com/org/m":                        "unsupported_source",
		"https://huggingface.co/org":                       "bad_request",
		"https://huggingface.co/org/m?x=1":                 "bad_request",
		"https://huggingface.co/org/m/blob/main":           "bad_request",
		"https://huggingface.co/org/m/raw/main/f":          "bad_request",
		"https://huggingface.co/org/m/blob/main/../x.gguf": "bad_request",
	}
	for in, code := range bad {
		if _, err := ParseModelURL(in); err == nil || err.Code != code {
			t.Errorf("%q: got %v, want %s", in, err, code)
		}
	}
}

func TestCombinationIsAnArrayOfArrays(t *testing.T) {
	h := setupHub(t, tinyHF())
	tok := h.app("a")
	for _, caps := range []any{"chat and vision", []string{"chat"}, [][]string{}, [][]string{{}}, [][]string{{" "}}, nil} {
		code, out := h.do("POST", "/mhp/v1/models/resolve", tok, map[string]any{"url": tiny, "capabilities": caps})
		if code != 400 || errCode(out) != "bad_request" {
			t.Errorf("capabilities %v: %d %v, want 400 bad_request", caps, code, out)
		}
	}
	code, out := h.do("POST", "/mhp/v1/models/resolve", tok, ask(tiny, and("chat", "vision"), and("ocr")))
	if code != 200 || out["status"] != "missing" {
		t.Fatalf("a valid combination: %d %v", code, out)
	}
}

func TestCombinationOuterIsOrInnerIsAnd(t *testing.T) {
	tags := []string{"1", "2"}
	cases := []struct {
		c    [][]string
		want bool
	}{
		{[][]string{{"1", "2"}, {"3"}}, true},
		{[][]string{{"1", "3"}}, false},
		{[][]string{{"1", "3"}, {"2"}}, true},
		{[][]string{{"3"}}, false},
		{[][]string{{"2"}}, true},
	}
	for _, c := range cases {
		if got := matches(tags, c.c); got != c.want {
			t.Errorf("tags %v, combination %v: %v, want %v", tags, c.c, got, c.want)
		}
	}
	if !matches([]string{"3"}, [][]string{{"1", "2"}, {"3"}}) {
		t.Error("(1 AND 2) OR 3 must match a model tagged 3")
	}
}

// ---- 2. Capabilities come from the apps; the hub keeps no list ----

func TestTheHubKeepsNoCapabilityList(t *testing.T) {
	useTestRuntime(t)
	h := setupHub(t, tinyHF())
	tok := h.app("a")
	// Any identifier an app makes up is taken and stored on the model.
	if _, d := h.download(tok, ask(tiny, and("zz-made-up-by-the-app", "chat"))); d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	_, out := h.do("POST", "/mhp/v1/models/resolve", tok, ask(tiny, and("x")))
	caps := out["model"].(map[string]any)["capabilities"].([]any)
	if len(caps) != 2 || !containsAny(caps, "chat") || !containsAny(caps, "zz-made-up-by-the-app") {
		t.Errorf("capabilities %v, want the app's chat and zz-made-up-by-the-app", caps)
	}
	// GET /hub answers with no list of capabilities or model types.
	_, info := h.do("GET", "/mhp/v1/hub", "", nil)
	for _, k := range []string{"capabilities", "model_types", "types", "tasks"} {
		if _, ok := info[k]; ok {
			t.Errorf("GET /hub has a %q list", k)
		}
	}
}

func TestAModelWithNoTagsAnswersAnEmptyCapabilitiesArray(t *testing.T) {
	useTestRuntime(t)
	h := setupHub(t, tinyHF())
	a, b := h.app("a"), h.app("b")
	_, d := h.download(a, ask(tiny, and("chat")))
	if d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	id := d["model_id"].(string)
	// Only a client that gave no identifiers has used the model.
	if err := h.store.saveUsage(usageMap{}); err != nil {
		t.Fatal(err)
	}
	if err := h.store.RecordLoad(id, "b"); err != nil {
		t.Fatal(err)
	}
	code, raw := h.raw("POST", "/mhp/v1/models/resolve", b, []byte(mustJSON(ask(tiny, and("x")))))
	if code != 200 || !strings.Contains(string(raw), `"capabilities":[]`) {
		t.Errorf("resolve: %d %s, want capabilities []", code, raw)
	}
}

// ---- 3. Candidates: has it or not, and stored models whose tags match ----

func TestResolveAnswersAvailableOrMissingWithCandidates(t *testing.T) {
	useTestRuntime(t)
	hf := tinyHF().
		add("org/other", "other-q8.gguf", gguf(map[string]string{"general.architecture": "llama"}, 4096)).
		add("org/third", "third.gguf", gguf(map[string]string{"general.architecture": "llama"}, 4096))
	h := setupHub(t, hf)
	a, b := h.app("a"), h.app("b")
	other := "https://huggingface.co/org/other/blob/main/other-q8.gguf"
	third := "https://huggingface.co/org/third/blob/main/third.gguf"
	h.download(a, ask(other, and("chat", "tools")))
	h.download(b, ask(third, and("embed")))

	code, out := h.do("POST", "/mhp/v1/models/resolve", a, ask(other, and("anything")))
	if code != 200 || out["status"] != "available" || out["model"].(map[string]any)["url"] != other {
		t.Fatalf("a stored model: %d %v", code, out)
	}
	_, out = h.do("POST", "/mhp/v1/models/resolve", a, ask(tiny, and("chat", "tools"), and("embed")))
	if out["status"] != "missing" {
		t.Fatalf("status %v", out["status"])
	}
	var urls []string
	for _, c := range out["candidates"].([]any) {
		urls = append(urls, c.(map[string]any)["url"].(string))
	}
	if strings.Join(urls, " ") != other+" "+third {
		t.Errorf("candidates %v, want both stored models: (chat AND tools) OR embed", urls)
	}
	_, out = h.do("POST", "/mhp/v1/models/resolve", a, ask(tiny, and("chat", "embed")))
	if n := len(out["candidates"].([]any)); n != 0 {
		t.Errorf("chat AND embed: %d candidates, want none", n)
	}
	// No candidates by Hugging Face task label: the answer carries no other lists.
	for k := range out {
		if k != "status" && k != "candidates" {
			t.Errorf("resolve answers with %q", k)
		}
	}
}

// ---- 4. No match: the URL and combination are recorded; download tags ----

func TestNeedsRecordTheURLAndTheCombination(t *testing.T) {
	h := setupHub(t, tinyHF())
	tok := h.app("a")
	h.do("POST", "/mhp/v1/models/resolve", tok, ask(tiny, and("chat", "vision"), and("ocr")))
	h.do("POST", "/mhp/v1/models/resolve", tok, ask(tiny, and("chat", "vision"), and("ocr")))
	needs, err := h.store.Needs()
	if err != nil || len(needs) != 1 {
		t.Fatalf("needs %v %v", needs, err)
	}
	n := needs[0]
	if n.ClientID != "a" || n.URL != tiny || n.Count != 2 || len(n.Capabilities) != 2 ||
		strings.Join(n.Capabilities[0], ",") != "chat,vision" || n.Capabilities[1][0] != "ocr" {
		t.Errorf("need %+v", n)
	}
}

func TestDownloadStoresTheAppsCapabilitiesOnNewAndStoredModels(t *testing.T) {
	useTestRuntime(t)
	h := setupHub(t, tinyHF())
	a, b := h.app("a"), h.app("b")
	if _, d := h.download(a, ask(tiny, and("chat"))); d["status"] != "done" {
		t.Fatalf("first download %v", d)
	}
	sent := h.hf.bytesSent("org/tiny")
	// A second app asks for the stored model: nothing is fetched, its tags are added.
	if _, d := h.download(b, ask(tiny, and("summarize", "chat"))); d["status"] != "done" {
		t.Fatalf("second download %v", d)
	}
	if h.hf.bytesSent("org/tiny") != sent {
		t.Error("a download of a stored model fetched files")
	}
	id := StoredModelID(mustURL(t, tiny), nil)
	if got := strings.Join(sortedStrings(h.store.Tags(id)), ","); got != "chat,summarize" {
		t.Errorf("tags %s, want chat,summarize", got)
	}
	uses, _ := h.store.Usage(id)
	if strings.Join(uses["a"].Capabilities, ",") != "chat" || strings.Join(sortedStrings(uses["b"].Capabilities), ",") != "chat,summarize" {
		t.Errorf("per app: a %v, b %v", uses["a"].Capabilities, uses["b"].Capabilities)
	}
}

func mustURL(t *testing.T, s string) *ModelURL {
	u, err := ParseModelURL(s)
	if err != nil {
		t.Fatal(err)
	}
	return u
}

// ---- 5. The hub only serves models: calls pass unchanged, file calls do not pass ----

func TestCallsPassUnchanged(t *testing.T) {
	useTestRuntime(t)
	h := setupHub(t, tinyHF())
	tok := h.app("a")
	_, d := h.download(tok, ask(tiny, and("chat")))
	id := d["model_id"].(string)
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/completion", tok, map[string]any{"prompt": "x"}); code != 409 || errCode(out) != "not_loaded" {
		t.Errorf("a call before load: %d %v, want 409 not_loaded", code, out)
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, nil); code != 200 || !strings.HasSuffix(out["api"].(string), "/models/"+id+"/api") {
		t.Fatalf("load: %d %v", code, out)
	}
	body := []byte(`{"prompt":"Describe this.\u0000","n_predict":7,"x-unknown":[1,{"a":null}]}`)
	code, got := h.raw("POST", "/mhp/v1/models/"+id+"/api/completion", tok, body)
	if code != 200 || string(got) != string(body) {
		t.Errorf("the call reached the runtime as %q (%d), want it unchanged", got, code)
	}
	for _, call := range []string{"POST /slots/0", "GET /slots", "POST /lora-adapters", "POST /props", "GET /models", "POST /tools", "GET /cors-proxy"} {
		m, p, _ := strings.Cut(call, " ")
		if code, out := h.do(m, "/mhp/v1/models/"+id+"/api"+p, tok, map[string]any{"filename": "/etc/passwd"}); code != 403 || errCode(out) != "call_not_allowed" {
			t.Errorf("%s: %d %v, want 403 call_not_allowed", call, code, out)
		}
	}
	uses, _ := h.store.Usage(id)
	if uses["a"].Runs["POST /completion"] == nil || uses["a"].Runs["POST /completion"].Count != 1 || uses["a"].Failures == nil {
		t.Errorf("runs %v, failures %v", uses["a"].Runs, uses["a"].Failures)
	}
}

func TestNoPromptsOrAnswerReadingInTheHub(t *testing.T) {
	// The hub's sources and the mlx helper hold no prompt text and no reading of answers.
	for _, f := range []string{"mlx-helper/Sources/mhp-mlx/main.swift", "mlx.go", "llama.go", "server.go", "onnx.go", "coreml.go"} {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		s := strings.ToLower(string(b))
		for _, w := range []string{"ui-venus", "venus", "you are a", "click(", "bounding box", "parseanswer", "extractjson"} {
			if strings.Contains(s, w) {
				t.Errorf("%s holds %q", f, w)
			}
		}
	}
}

func TestLoadOptionsThatShapeTheModelPass(t *testing.T) {
	rt := useTestRuntime(t)
	h := setupHub(t, tinyHF())
	tok := h.app("a")
	_, d := h.download(tok, ask(tiny, and("chat")))
	id := d["model_id"].(string)
	ok := map[string]any{"ctx-size": 8192.0, "n-gpu-layers": 99.0, "flash-attn": "on", "jinja": true, "override-kv": []any{"a=int:1", "b=int:2"}}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": ok}); code != 200 {
		t.Fatalf("shaping options: %d %v", code, out)
	}
	args, _ := llamaOptionArgs(ok)
	if strings.Join(args, " ") != "--ctx-size 8192 --flash-attn on --jinja --n-gpu-layers 99 --override-kv a=int:1 --override-kv b=int:2" {
		t.Errorf("arguments %v", args)
	}
	for _, o := range []string{"model", "mmproj", "lora", "host", "port", "api-key", "hf-repo", "model-url", "slot-save-path",
		"chat-template-file", "grammar-file", "json-schema-file", "log-file", "path", "webui", "tools", "rpc", "models-dir", "control-vector"} {
		code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": map[string]any{o: "x"}})
		if code != 400 || errCode(out) != "option_not_allowed" {
			t.Errorf("--%s: %d %v, want 400 option_not_allowed", o, code, out)
		}
	}
	if len(rt.loads) != 1 {
		t.Errorf("%d loads reached the runtime, want only the allowed one", len(rt.loads))
	}
}

// ---- 6. Before download, the runtime's own load runs on a stand-in ----

func TestCheckBeforeDownloadRefusesWithTheReason(t *testing.T) {
	rt := useTestRuntime(t)
	hf := newFakeHF().add("org/bad", "bad.gguf", gguf(map[string]string{"general.architecture": "broken"}, 1<<20))
	h := setupHub(t, hf)
	tok := h.app("a")
	code, out := h.do("POST", "/mhp/v1/models/download", tok, ask("https://huggingface.co/org/bad/blob/main/bad.gguf", and("chat")))
	if code != 422 || errCode(out) != "load_failed" || !strings.Contains(errMessage(out), "tensors do not match") {
		t.Fatalf("%d %v, want 422 load_failed with the runtime's reason", code, out)
	}
	if n := hf.wholeDownloads("org/bad"); n != 0 {
		t.Errorf("%d whole files downloaded for a refused model", n)
	}
	if len(rt.checked) != 1 {
		t.Fatalf("the runtime checked %d times", len(rt.checked))
	}
	if _, err := os.Stat(rt.checked[0]); !os.IsNotExist(err) {
		t.Errorf("the stand-in %s is still there after the check", rt.checked[0])
	}
	if l := leftovers(t, h.store); len(l) != 0 {
		t.Errorf("left behind: %v", l)
	}
	if ms, _ := h.store.Models(); len(ms) != 0 {
		t.Errorf("a refused model was stored")
	}
}

func TestStandInIsTheRealHeaderAndAnEmptyRestAtTheRealSize(t *testing.T) {
	real := gguf(map[string]string{"general.architecture": "llama", "general.name": "spy"}, 64<<20)
	for i := 1 << 20; i < len(real); i++ {
		real[i] = 0xEE
	}
	hf := newFakeHF().add("org/spy", "spy.gguf", real)
	rt := &standInSpy{hf: hf}
	old := runtimes["gguf"]
	runtimes["gguf"] = rt
	t.Cleanup(func() { runtimes["gguf"] = old })
	h := setupHub(t, hf)
	tok := h.app("a")
	h.download(tok, ask("https://huggingface.co/org/spy/blob/main/spy.gguf", and("chat")))
	if rt.size != int64(len(real)) {
		t.Errorf("stand-in size %d, want the real %d", rt.size, len(real))
	}
	if !rt.headerMatches || rt.nonZeroTail {
		t.Errorf("stand-in header matches %v, rest has data %v; want the real header and zeros", rt.headerMatches, rt.nonZeroTail)
	}
	// APFS leaves a hole for a run of zeros of 16 MB and more, so the rest
	// takes no disk space.
	if rt.blocks >= int64(len(real))/2 {
		t.Errorf("the stand-in took %d bytes on disk", rt.blocks)
	}
	if rt.wholeAtCheck != 0 || rt.rangedAtCheck == 0 || rt.rangedAtCheck > 4 {
		t.Errorf("at the check: %d whole downloads, %d ranges; want only a few ranges", rt.wholeAtCheck, rt.rangedAtCheck)
	}
	// A runtime may read the folder's name: mlx-swift-lm takes a Qwen3 model
	// as a reranker only when its name says so.
	if want := StoredModelID(mustURL(t, "https://huggingface.co/org/spy/blob/main/spy.gguf"), nil); rt.folder != want {
		t.Errorf("the stand-in's folder is named %q, want the stored model's %q", rt.folder, want)
	}
}

type standInSpy struct {
	testRuntime
	hf                          *fakeHF
	wholeAtCheck, rangedAtCheck int
	size                        int64
	headerMatches, nonZeroTail  bool
	blocks                      int64
	folder                      string
}

func (s *standInSpy) Check(ctx context.Context, dir string, m *Model) ([]string, error) {
	s.folder = filepath.Base(dir)
	p := filepath.Join(dir, m.Main)
	b, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	s.size = int64(len(b))
	s.headerMatches = strings.HasPrefix(string(b), "GGUF") && strings.Contains(string(b[:4096]), "spy")
	for _, c := range b[1<<20:] {
		if c != 0 {
			s.nonZeroTail = true
			break
		}
	}
	s.blocks = diskUsage(p)
	s.wholeAtCheck = s.hf.wholeDownloads("org/spy")
	s.hf.mu.Lock()
	s.rangedAtCheck = s.hf.ranges["org/spy/spy.gguf"]
	s.hf.mu.Unlock()
	return nil, nil
}

// ---- 7. After download, each file's checksum against Hugging Face's ----

// Point 6 with the data plan: the check's bytes are kept and the download
// takes them from there, so no byte of any file is downloaded twice, and
// every byte is downloaded.
func TestNoByteIsDownloadedTwice(t *testing.T) {
	t.Run("a model the hub reads", func(t *testing.T) {
		useTestRuntime(t)
		old := runtimes["mlx"]
		runtimes["mlx"] = &passRuntime{"mlx"}
		t.Cleanup(func() { runtimes["mlx"] = old })
		files := map[string][]byte{
			"config.json":       []byte(`{"model_type":"llama"}`),
			"tokenizer.json":    bytes.Repeat([]byte("t"), 300<<10),
			"model.safetensors": safetensors(2 << 20),
		}
		hf := newFakeHF()
		for p, b := range files {
			hf.add("o/m", p, b)
		}
		h := setupHub(t, hf)
		_, d := h.download(h.app("a"), ask("https://huggingface.co/o/m", and("chat")))
		if d["status"] != "done" {
			t.Fatalf("download: %v", d)
		}
		twice, never := hf.sent("o/m")
		if len(twice) != 0 || len(never) != 0 {
			t.Errorf("sent twice %v, never %v", twice, never)
		}
		dir := h.store.ModelDir(d["model_id"].(string))
		for p, b := range files {
			if got, _ := os.ReadFile(filepath.Join(dir, p)); !bytes.Equal(got, b) {
				t.Errorf("%s is not the file", p)
			}
		}
		if l := leftovers(t, h.store); len(l) != 0 {
			t.Errorf("left behind: %v", l)
		}
	})
	t.Run("a Core ML model FluidAudio fetches", func(t *testing.T) {
		useBuiltHelpers(t)
		needRuntime(t, "coreml")
		hf := storedSilero(t)
		h := setupHub(t, hf)
		tok := h.app("a")
		_, d := h.download(tok, ask(sileroCoreML, and("vad")))
		if d["status"] != "done" {
			t.Fatalf("download: %v", d)
		}
		sentOnce(t, h, hf, tok, d)
	})
	// A connection cut halfway through a file: FluidAudio fetches the file
	// again through the hub, which serves what it kept and fetches only the
	// rest.
	t.Run("a Core ML model FluidAudio fetches, its connection cut", func(t *testing.T) {
		useBuiltHelpers(t)
		needRuntime(t, "coreml")
		hf := storedSilero(t)
		hf.stall, hf.stalled = make(chan struct{}), make(chan struct{})
		h := setupHub(t, hf)
		tok := h.app("a")
		_, d := h.do("POST", "/mhp/v1/models/download", tok, ask(sileroCoreML, and("vad")))
		id, _ := d["id"].(string)
		<-hf.stalled
		close(hf.stall)
		waitFor(t, "the download", func() bool {
			_, d = h.do("GET", "/mhp/v1/downloads/"+id, tok, nil)
			return d["status"] != "running"
		})
		if d["status"] != "done" {
			t.Fatalf("download: %v", d)
		}
		hf.mu.Lock()
		ranges := hf.ranges["FluidInference/silero-vad-coreml/silero-vad-unified-256ms-v6.2.1.mlmodelc/weights/weight.bin"]
		hf.mu.Unlock()
		if ranges < 2 {
			t.Fatalf("the weights were fetched by %d range requests: the connection was not cut", ranges)
		}
		sentOnce(t, h, hf, tok, d)
	})
}

// When the hub stops while FluidAudio fetches a Core ML model through it,
// every byte that arrived is kept, and the retry after a restart fetches
// nothing twice.
func TestAHubStoppingDuringACoreMLDownloadKeepsEveryByte(t *testing.T) {
	useBuiltHelpers(t)
	needRuntime(t, "coreml")
	hf := storedSilero(t)
	hf.stall, hf.stalled = make(chan struct{}), make(chan struct{})
	h := setupHub(t, hf)
	tok := h.app("a")
	_, d := h.do("POST", "/mhp/v1/models/download", tok, ask(sileroCoreML, and("vad")))
	id, _ := d["id"].(string)
	<-hf.stalled
	h.srv.dl.Stop()
	if _, d = h.do("GET", "/mhp/v1/downloads/"+id, tok, nil); d["status"] != "failed" {
		t.Fatalf("after the stop: %v", d)
	}
	h.srv.dl = NewDownloader(h.store)
	if _, apiErr := h.srv.dl.Retry(id); apiErr != nil {
		t.Fatal(apiErr)
	}
	waitFor(t, "the retried download", func() bool {
		_, d = h.do("GET", "/mhp/v1/downloads/"+id, tok, nil)
		return d["status"] != "running"
	})
	if d["status"] != "done" {
		t.Fatalf("the retry: %v", d)
	}
	sentOnce(t, h, hf, tok, d)
}

// storedSilero is a fake Hugging Face serving the stored Silero VAD's files
// as its repository.
func storedSilero(t *testing.T) *fakeHF {
	t.Helper()
	home, _ := os.UserHomeDir()
	stored := filepath.Join(home, ".modelhub", "models", "FluidInference--silero-vad-coreml@main")
	b, err := os.ReadFile(filepath.Join(stored, "model.json"))
	if err != nil {
		t.Skip("the stored Silero VAD is not in ~/.modelhub/models")
	}
	var m Model
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	hf := newFakeHF()
	for _, k := range m.Files {
		p := strings.TrimPrefix(k, "FluidInference/silero-vad-coreml/")
		data, err := os.ReadFile(filepath.Join(stored, "home", "Library", "Application Support", "FluidAudio", "Models", "silero-vad", p))
		if err != nil {
			t.Fatal(err)
		}
		hf.add("FluidInference/silero-vad-coreml", p, data)
	}
	return hf
}

// sentOnce checks a downloaded Silero VAD: every byte was sent once, it
// loads and processes, and nothing is left behind.
func sentOnce(t *testing.T, h hubT, hf *fakeHF, tok string, d map[string]any) {
	t.Helper()
	twice, never := hf.sent("FluidInference/silero-vad-coreml")
	if len(twice) != 0 || len(never) != 0 {
		t.Errorf("sent twice %v, never %v", twice, never)
	}
	id := d["model_id"].(string)
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, nil); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	if code, body := h.raw("POST", "/mhp/v1/models/"+id+"/api/process", tok, []byte(`{"samples":"`+f32(16000, 0)+`"}`)); code != 200 {
		t.Errorf("process: %d %s", code, body)
	}
	if l := leftovers(t, h.store); len(l) != 0 {
		t.Errorf("left behind: %v", l)
	}
}

// A listing that names a file by an absolute name, or one that leaves the
// model's folder, is refused with the name: nothing is fetched or written,
// for a model the hub reads and one FluidAudio fetches.
func TestFileNamesThatLeaveTheModelsFolderAreRefused(t *testing.T) {
	useTestRuntime(t)
	old := runtimes["mlx"]
	runtimes["mlx"] = &passRuntime{"mlx"}
	t.Cleanup(func() { runtimes["mlx"] = old })
	for _, name := range []string{"../escape.json", "/abs.json", "a/../../b.json", "a//b.json", "./c.json", "a\\..\\d.json"} {
		hf := newFakeHF().add("o/m", "config.json", []byte(`{"model_type":"llama"}`)).
			add("o/m", "model.safetensors", safetensors(4)).add("o/m", name, []byte("{}"))
		h := setupHub(t, hf)
		code, out := h.do("POST", "/mhp/v1/models/download", h.app("a"), ask("https://huggingface.co/o/m", and("chat")))
		if code != 422 || errCode(out) != "unsupported_model" || !strings.Contains(errMessage(out), fmt.Sprintf("%q", name)) {
			t.Errorf("%s: %d %v", name, code, out)
		}
		if hf.served.Load() != 0 {
			t.Errorf("%s: %d files were read", name, hf.served.Load())
		}
		if _, err := os.Stat(filepath.Join(filepath.Dir(h.store.models), "escape.json")); err == nil {
			t.Errorf("%s: a file was written outside", name)
		}
	}
	for _, ok := range []string{"config.json", "a/b.json", "a.b/c..d.json", "..config"} {
		if !safeFileName(ok) {
			t.Errorf("%s is a name in the model's folder", ok)
		}
	}

	t.Run("a Core ML model FluidAudio fetches", func(t *testing.T) {
		useBuiltHelpers(t)
		needRuntime(t, "coreml")
		home, _ := os.UserHomeDir()
		stored := filepath.Join(home, ".modelhub", "models", "FluidInference--silero-vad-coreml@main")
		b, err := os.ReadFile(filepath.Join(stored, "model.json"))
		if err != nil {
			t.Skip("the stored Silero VAD is not in ~/.modelhub/models")
		}
		var m Model
		if err := json.Unmarshal(b, &m); err != nil {
			t.Fatal(err)
		}
		hf := newFakeHF()
		for _, k := range m.Files {
			p := strings.TrimPrefix(k, "FluidInference/silero-vad-coreml/")
			data, err := os.ReadFile(filepath.Join(stored, "home", "Library", "Application Support", "FluidAudio", "Models", "silero-vad", p))
			if err != nil {
				t.Fatal(err)
			}
			hf.add("FluidInference/silero-vad-coreml", p, data)
		}
		hf.add("FluidInference/silero-vad-coreml", "../../escape.json", []byte("{}"))
		h := setupHub(t, hf)
		code, out := h.do("POST", "/mhp/v1/models/download", h.app("a"), ask(sileroCoreML, and("vad")))
		if code != 422 || errCode(out) != "unsupported_model" || !strings.Contains(errMessage(out), `"../../escape.json"`) {
			t.Errorf("%d %v", code, out)
		}
		if hf.served.Load() != 0 {
			t.Errorf("%d files were read", hf.served.Load())
		}
	})
}

func TestDownloadChecksEveryFilesChecksum(t *testing.T) {
	useTestRuntime(t)
	hf := tinyHF()
	hf.wrongSum["org/tiny/tiny-q4.gguf"] = true
	h := setupHub(t, hf)
	tok := h.app("a")
	_, d := h.download(tok, ask(tiny, and("chat")))
	if d["status"] != "failed" || !strings.HasPrefix(d["error"].(string), "hash_mismatch") {
		t.Errorf("a file whose checksum is not Hugging Face's: %v", d)
	}
	if ms, _ := h.store.Models(); len(ms) != 0 {
		t.Error("the model was stored")
	}
	// A good download stores each file's checksum as Hugging Face publishes it.
	hf2 := tinyHF()
	h2 := setupHub(t, hf2)
	tok2 := h2.app("a")
	_, d = h2.download(tok2, ask(tiny, and("chat")))
	m, _ := h2.store.Model(d["model_id"].(string))
	if !strings.HasPrefix(m.Checksums["tiny-q4.gguf"], "sha256:") {
		t.Errorf("checksums %v", m.Checksums)
	}
}

// ---- 8. The hub fetches everything a model needs, from other repositories too ----

// A projector is one of a model's parts: named by its URL in parts, next to
// the model's URL.
func TestAProjectorNamedByItsURLComesFromItsRepository(t *testing.T) {
	useTestRuntime(t)
	g := func() []byte { return gguf(map[string]string{"general.architecture": "llama"}, 4096) }
	hf := newFakeHF().add("org/vl", "vl-q4.gguf", g()).add("org/vl", "mmproj-a.gguf", g()).add("org/vl", "mmproj-b.gguf", g()).
		add("org/proj", "mmproj-f16.gguf", g())
	h := setupHub(t, hf)
	tok := h.app("a")
	model := "https://huggingface.co/org/vl/blob/main/vl-q4.gguf"
	code, out := h.do("POST", "/mhp/v1/models/download", tok, ask(model, and("vision")))
	if code != 400 || errCode(out) != "file_required" || !strings.Contains(errMessage(out), "mmproj-a.gguf, mmproj-b.gguf") {
		t.Fatalf("several projectors, none named: %d %v", code, out)
	}
	proj := "https://huggingface.co/org/proj/blob/main/mmproj-f16.gguf"
	_, d := h.download(tok, map[string]any{"url": model, "parts": []string{proj}, "capabilities": [][]string{{"vision"}}})
	if d["status"] != "done" {
		t.Fatalf("with a projector from another repository: %v", d)
	}
	m, _ := h.store.Model(d["model_id"].(string))
	if m.Projector != "org--proj/mmproj-f16.gguf" || fmt.Sprint(m.Parts) != "["+proj+"]" {
		t.Errorf("projector %q from %v", m.Projector, m.Parts)
	}
	if _, err := os.Stat(filepath.Join(h.store.ModelDir(m.ID), "org--proj", "mmproj-f16.gguf")); err != nil {
		t.Error(err)
	}
	// Each projector is its own stored model; the resolve answers by the URL and its parts.
	_, out = h.do("POST", "/mhp/v1/models/resolve", tok, map[string]any{"url": model, "parts": []string{proj}, "capabilities": [][]string{{"x"}}})
	if out["status"] != "available" || fmt.Sprint(out["model"].(map[string]any)["parts"]) != "["+proj+"]" {
		t.Errorf("resolve with the projector: %v", out)
	}
	_, out = h.do("POST", "/mhp/v1/models/resolve", tok, ask(model, and("x")))
	if out["status"] != "missing" {
		t.Errorf("resolve without the projector: %v", out["status"])
	}
	// A GGUF model's one part is its projector, a GGUF file.
	for _, parts := range [][]string{
		{"https://huggingface.co/org/proj"},
		{proj, "https://huggingface.co/org/vl/blob/main/mmproj-a.gguf"},
	} {
		code, out = h.do("POST", "/mhp/v1/models/download", tok, map[string]any{"url": model, "parts": parts, "capabilities": [][]string{{"x"}}})
		if code != 400 || errCode(out) != "bad_request" {
			t.Errorf("parts %v: %d %v", parts, code, out)
		}
	}
	// A part is named once.
	code, out = h.do("POST", "/mhp/v1/models/resolve", tok, map[string]any{"url": model, "parts": []string{proj, proj}, "capabilities": [][]string{{"x"}}})
	if code != 400 || errCode(out) != "bad_request" {
		t.Errorf("a part named twice: %d %v", code, out)
	}
}

func TestASplitModelFetchesEveryPart(t *testing.T) {
	useTestRuntime(t)
	g := func() []byte { return gguf(map[string]string{"general.architecture": "llama"}, 4096) }
	hf := newFakeHF().add("org/big", "q4/big-00001-of-00003.gguf", g()).add("org/big", "q4/big-00002-of-00003.gguf", g()).
		add("org/big", "q4/big-00003-of-00003.gguf", g())
	h := setupHub(t, hf)
	tok := h.app("a")
	code, out := h.do("POST", "/mhp/v1/models/download", tok, ask("https://huggingface.co/org/big/blob/main/q4/big-00002-of-00003.gguf", and("chat")))
	if code != 400 || errCode(out) != "file_required" {
		t.Errorf("the second part named: %d %v", code, out)
	}
	_, d := h.download(tok, ask("https://huggingface.co/org/big/tree/main/q4", and("chat")))
	m, _ := h.store.Model(d["model_id"].(string))
	if d["status"] != "done" || len(m.Files) != 3 {
		t.Errorf("%v, files %v", d, m)
	}
}

// A variant or precision is named by its own URL: the folder it has of its
// own, or the bundle that sets it apart, under its FluidAudio repository.
func TestFluidAudioVariantsAreNamedByTheirURL(t *testing.T) {
	useBuiltHelpers(t)
	needRuntime(t, "coreml")
	rt := runtimes["coreml"].(*coremlRuntime)
	for _, c := range []struct {
		url, base, variant, managers string
	}{
		{"https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml/tree/main/EncoderInt4.mlmodelc",
			"FluidInference/parakeet-tdt-0.6b-v3-coreml", "EncoderInt4.mlmodelc", "AsrManager,SlidingWindowAsrManager"},
		{"https://huggingface.co/FluidInference/ls-eend-coreml/tree/main/optimized/ami/200ms",
			"FluidInference/ls-eend-coreml/optimized/ami", "200ms", "LSEENDDiarizer"},
		{"https://huggingface.co/FluidInference/luxtts-coreml/tree/main/ane",
			"FluidInference/luxtts-coreml", "ane", "LuxTtsManager"},
		{"https://huggingface.co/FluidInference/diar-streaming-sortformer-coreml/tree/main/v3/palettized/SortformerOffline_v2.1.mlmodelc",
			"FluidInference/diar-streaming-sortformer-coreml", "v3/palettized/SortformerOffline_v2.1.mlmodelc", "OfflineSortformerDiarizer"},
		{"https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/main/ANE",
			"FluidInference/kokoro-82m-coreml/ANE", "", ""},
	} {
		u, apiErr := ParseModelURL(c.url)
		if apiErr != nil {
			t.Fatal(apiErr)
		}
		name, r := rt.Repo(u)
		base, _ := rt.base(name)
		if r == nil || base != c.base {
			t.Errorf("%s: in %q, want %q", c.url, base, c.base)
			continue
		}
		if want := c.base + "/" + c.variant; c.variant != "" && name != want {
			t.Errorf("%s: named %q, want %q", c.url, name, want)
		}
		if c.variant != "" && strings.Join(r.Variants[c.variant], ",") != c.managers {
			t.Errorf("%s: loaded by %v, want %s", c.url, r.Variants[c.variant], c.managers)
		}
	}
}

// A variant several bundles, a folder or another repository set apart is
// named by its parts, each by its own URL next to the model's, and the parts
// are part of the model's name.
func TestFluidAudioVariantsAreNamedByTheirParts(t *testing.T) {
	useBuiltHelpers(t)
	needRuntime(t, "coreml")
	rt := runtimes["coreml"].(*coremlRuntime)
	hf := "https://huggingface.co/"
	for _, c := range []struct {
		url     string
		parts   []string
		manager string
	}{
		{"FluidInference/canary-1b-v2-coreml", []string{"FluidInference/canary-1b-v2-coreml/tree/main/EncoderInt8.mlmodelc", "FluidInference/canary-1b-v2-coreml/tree/main/DecoderInt8.mlmodelc"}, "CanaryManager"},
		{"FluidInference/chatterbox-nano-coreml", []string{"FluidInference/chatterbox-nano-coreml/tree/main/FlowMean-N1000-fp16.mlmodelc", "FluidInference/chatterbox-nano-coreml/tree/main/HiFT-T2000-fp16.mlmodelc"}, "ChatterboxNanoManager"},
		{"FluidInference/supertonic-3-coreml", []string{
			"FluidInference/supertonic-3-coreml/tree/main/VectorEstimatorVariants/VectorEstimator_v2_L128_int4.mlmodelc",
			"FluidInference/supertonic-3-coreml/tree/main/VectorEstimatorVariants/VectorEstimator_v2_L256_int4.mlmodelc",
			"FluidInference/supertonic-3-coreml/tree/main/VectorEstimatorVariants/VectorEstimator_v2_L512_int4.mlmodelc"}, "Supertonic3Manager"},
		{"FluidInference/Nemotron-3.5-ASR-Streaming-Multilingual-0.6b-CoreML/tree/main/latin/560ms", []string{"FluidInference/Nemotron-3.5-ASR-Streaming-Multilingual-0.6b-CoreML/tree/main/encoder-split/2240ms"}, "StreamingNemotronMultilingualAsrManager"},
		{"FluidInference/kokoro-82m-coreml/tree/main/ANE", []string{"FluidInference/kokoro-82m-coreml/tree/main/ANE-v3"}, "KokoroAneManager"},
		{"FluidInference/parakeet-redux-coreml", []string{"FluidInference/parakeet-ctc-0.6b-coreml"}, "AsrManager"},
	} {
		u := mustURL(t, hf+c.url)
		var parts []*ModelURL
		var names []string
		for _, p := range c.parts {
			pu := mustURL(t, hf+p)
			name, apiErr := rt.Part(pu)
			if apiErr != nil {
				t.Fatalf("%s: %v", p, apiErr)
			}
			parts, names = append(parts, pu), append(names, name)
		}
		_, r := rt.Repo(u)
		if r == nil {
			t.Fatalf("%s: not a FluidAudio repository", c.url)
		}
		found := false
		for _, v := range r.PartVariants {
			if strings.Join(sortedStrings(v.Parts), " ") == strings.Join(sortedStrings(names), " ") && containsString(v.Managers, c.manager) {
				found = true
			}
		}
		if !found {
			t.Errorf("%s: no variant of %s with the parts %v", c.manager, c.url, names)
		}
		if id := StoredModelID(u, parts); id == StoredModelID(u, nil) {
			t.Errorf("%s: the parts are not part of the name %s", c.url, id)
		}
	}
	// A part is a bundle, folder or repository, at main or the revision FluidAudio loads.
	if _, apiErr := rt.Part(mustURL(t, hf+"FluidInference/canary-1b-v2-coreml/blob/main/vocab.json")); apiErr == nil || apiErr.Code != "bad_request" {
		t.Errorf("a file as a part: %v", apiErr)
	}
	if _, apiErr := rt.Part(mustURL(t, hf+"FluidInference/kokoro-82m-coreml/tree/abc123/ANE-v3")); apiErr == nil || apiErr.Code != "unsupported_model" {
		t.Errorf("a part at another revision: %v", apiErr)
	}
}

func containsString(xs []string, x string) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

// An ONNX or MLX model has no parts to name.
// Point 8 with parts: a part the request names is one FluidAudio must load
// files from. When its load fetched no file of that part, the check refuses
// with load_failed and the part's name, and nothing is downloaded; when it
// fetched one, the model downloads. FluidAudio's own loads are stood in for
// by a script answering mhp-coreml's check, which fetches through the hub's
// source as FluidAudio does, so nothing is downloaded from Hugging Face.
func TestANamedPartFluidAudioFetchedNothingFromIsRefused(t *testing.T) {
	const repo = "FluidInference/silero-vad-coreml"
	repos := `{"` + repo + `":{"revision":"main","managers":["VadManager"],"functions":{"VadManager":["process"]},"variants":{},"part_variants":[]}}`
	for _, c := range []struct {
		name, fetches string
		refused       bool
	}{
		{"fetches only the model's own file", "config.json", true},
		{"fetches a file of the part", "part/a.json", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			script := filepath.Join(t.TempDir(), "mhp-coreml")
			body := "#!/bin/sh\ncase \"$1\" in\n" +
				"version) echo 0.18.8 ;;\n" +
				"repos) echo '" + repos + "' ;;\n" +
				"check) /usr/bin/curl -sf -o /dev/null \"$MHP_REGISTRY_URL/" + repo + "/resolve/main/" + c.fetches + "\" || exit 1\n" +
				"  echo '{\"loaded\":[\"VadManager\"],\"errors\":{}}' ;;\n" +
				"*) exit 2 ;;\nesac\n"
			if err := os.WriteFile(script, []byte(body), 0o700); err != nil {
				t.Fatal(err)
			}
			t.Setenv("MHP_COREML_HELPER", script)
			old := runtimes["coreml"]
			runtimes["coreml"] = &coremlRuntime{}
			t.Cleanup(func() { runtimes["coreml"] = old })
			hf := newFakeHF().add(repo, "config.json", []byte(`{}`)).add(repo, "part/a.json", []byte(`{"a":1}`))
			h := setupHub(t, hf)
			req := ask("https://huggingface.co/"+repo, and("vad"))
			req["parts"] = []string{"https://huggingface.co/" + repo + "/tree/main/part"}
			code, out := h.do("POST", "/mhp/v1/models/download", h.app("a"), req)
			if c.refused {
				want := "FluidAudio loaded no file of the part " + repo + "/part the request names"
				if code != 422 || errCode(out) != "load_failed" || errMessage(out) != want {
					t.Errorf("%d %v, want 422 load_failed: %s", code, out, want)
				}
				if ms, _ := h.store.Models(); len(ms) != 0 {
					t.Errorf("a refused model is stored: %v", ms)
				}
				return
			}
			if code != 202 {
				t.Fatalf("%d %v", code, out)
			}
			waitFor(t, "the download", func() bool {
				_, d := h.do("GET", "/mhp/v1/downloads/"+out["id"].(string), h.app("a"), nil)
				return d["status"] == "done"
			})
		})
	}
}

func TestAModelWithNoPartsToNameRefusesParts(t *testing.T) {
	useTestRuntime(t)
	h := setupHub(t, newFakeHF().add("org/o", "model.onnx", []byte("onnx")))
	tok := h.app("a")
	code, out := h.do("POST", "/mhp/v1/models/download", tok, map[string]any{
		"url": "https://huggingface.co/org/o/blob/main/model.onnx", "parts": []string{"https://huggingface.co/org/x"}, "capabilities": [][]string{{"x"}}})
	if code != 400 || errCode(out) != "bad_request" || !strings.Contains(errMessage(out), "no parts to name") {
		t.Errorf("%d %v", code, out)
	}
}

// mhpCoreML runs the helper offline, on an empty home: what it answers
// without fetching anything.
func mhpCoreML(t *testing.T, args ...string) string {
	t.Helper()
	cmd := exec.Command(coremlHelper(), args...)
	cmd.Env = append(os.Environ(), "MHP_OFFLINE=1", "CFFIXED_USER_HOME="+t.TempDir())
	out, _ := cmd.Output()
	var answer struct {
		Error  string            `json:"error"`
		Errors map[string]string `json:"errors"`
	}
	if err := json.Unmarshal(lastLine(out), &answer); err != nil {
		t.Fatalf("%v: %s", args, out)
	}
	return answer.Error + answer.Errors["*"]
}

// Point 5 with variants: a load option that picks a variant or precision is
// refused, with the reason; the variant comes only from the URL. Serving
// needs only the files the check fetched, and is refused, with the reason,
// when it would need others.
func TestAVariantPickedByALoadOptionIsRefused(t *testing.T) {
	useBuiltHelpers(t)
	needRuntime(t, "coreml")
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"serve", "FluidInference/parakeet-tdt-0.6b-v3-coreml", "AsrManager", `{"encoder_precision":"int4"}`},
			"encoder_precision comes from the model's URL"},
		{[]string{"serve", "FluidInference/parakeet-tdt-0.6b-v3-coreml/EncoderInt4.mlmodelc", "AsrManager", `{"encoder_precision":"int8"}`},
			"encoder_precision comes from the model's URL"},
		{[]string{"serve", "FluidInference/diar-streaming-sortformer-coreml", "SortformerDiarizer", `{"config":{"precision":"palettized"}}`},
			"config.precision comes from the model's URL"},
		{[]string{"serve", "FluidInference/canary-1b-v2-coreml", "CanaryManager", `{"precision":"int8"}`},
			"precision comes from the model's URLs"},
		{[]string{"serve", "FluidInference/parakeet-redux-coreml", "AsrManager", `{"ctc_variant":"ctc06b"}`, "FluidInference/parakeet-ctc-0.6b-coreml"},
			"ctc_variant comes from the model's URLs"},
		{[]string{"serve", "FluidInference/parakeet-redux-coreml", "AsrManager", `{}`, "FluidInference/silero-vad-coreml"},
			"does not load FluidInference/parakeet-redux-coreml with FluidInference/silero-vad-coreml"},
		{[]string{"check", "FluidInference/canary-1b-v2-coreml", "FluidInference/canary-1b-v2-coreml/EncoderInt8.mlmodelc"},
			"FluidAudio has no variant of FluidInference/canary-1b-v2-coreml with the parts FluidInference/canary-1b-v2-coreml/EncoderInt8.mlmodelc"},
		{[]string{"serve", "FluidInference/silero-vad-coreml/nope", "VadManager", `{}`},
			"does not load FluidInference/silero-vad-coreml/nope"},
		{[]string{"serve", "FluidInference/silero-vad-coreml", "VadManager", `{}`},
			"the model's check before download did not fetch"},
		{[]string{"check", "FluidInference/silero-vad-coreml/nope"},
			"FluidAudio has no variant nope of FluidInference/silero-vad-coreml"},
	} {
		if got := mhpCoreML(t, c.args...); !strings.Contains(got, c.want) {
			t.Errorf("%v: %s, want %q", c.args, got, c.want)
		}
	}
}

// ---- 9. Refused, with the reason: code files and repositories behind a license ----

func TestCodeFilesAreRefusedForEveryRuntime(t *testing.T) {
	useTestRuntime(t)
	cfg := []byte(`{"model_type":"llama"}`)
	pickle := append([]byte{0x80, 0x04, 0x95}, make([]byte, 64)...)
	zipped := append([]byte("PK\x03\x04"), make([]byte, 64)...)
	// Protocols 0 and 1, as Python's pickle writes them, and a protocol 1
	// pickle whose start is longer than the first read.
	pickle0 := []byte("(dp0\nVweight\np1\n(lp2\nF1.5\naI2\naVx\np3\nasVn\np4\nNsVt\np5\n(I1\nI2\ntp6\ns.")
	pickle1 := []byte("}q\x00(X\x06\x00\x00\x00weightq\x01]q\x02(G?\xf8\x00\x00\x00\x00\x00\x00K\x02X\x01\x00\x00\x00xq\x03eX\x01\x00\x00\x00nq\x04NX\x01\x00\x00\x00tq\x05(K\x01K\x02tq\x06u.")
	long1 := []byte("ccollections\nOrderedDict\nq\x00)Rq\x01(X\x01\x00\x00\x00wq\x02X\x20\x4e\x00\x00")
	long1 = append(long1, bytes.Repeat([]byte("a"), 20000)...)
	long1 = append(long1, []byte("q\x03X\x01\x00\x00\x00bq\x04]q\x05(K\x01K\x02eu.")...)
	cases := map[string]*fakeHF{
		"pt":                      newFakeHF().add("o/m", "config.json", cfg).add("o/m", "model.safetensors", safetensors(4)).add("o/m", "extra.pt", []byte("x")),
		"ckpt":                    newFakeHF().add("o/m", "config.json", cfg).add("o/m", "model.safetensors", safetensors(4)).add("o/m", "a.ckpt", []byte("x")),
		"pth":                     newFakeHF().add("o/m", "config.json", cfg).add("o/m", "model.safetensors", safetensors(4)).add("o/m", "a.pth", []byte("x")),
		"pickle":                  newFakeHF().add("o/m", "config.json", cfg).add("o/m", "model.safetensors", safetensors(4)).add("o/m", "pytorch_model.bin", pickle),
		"zip":                     newFakeHF().add("o/m", "config.json", cfg).add("o/m", "model.safetensors", safetensors(4)).add("o/m", "pytorch_model.bin", zipped),
		"pickle protocol 0":       newFakeHF().add("o/m", "config.json", cfg).add("o/m", "model.safetensors", safetensors(4)).add("o/m", "pytorch_model.bin", pickle0),
		"pickle protocol 1":       newFakeHF().add("o/m", "config.json", cfg).add("o/m", "model.safetensors", safetensors(4)).add("o/m", "pytorch_model.bin", pickle1),
		"a long protocol 1 start": newFakeHF().add("o/m", "config.json", cfg).add("o/m", "model.safetensors", safetensors(4)).add("o/m", "pytorch_model.bin", long1),
	}
	old := runtimes["mlx"]
	runtimes["mlx"] = &passRuntime{"mlx"}
	t.Cleanup(func() { runtimes["mlx"] = old })
	for name, hf := range cases {
		h := setupHub(t, hf)
		tok := h.app("a")
		code, out := h.do("POST", "/mhp/v1/models/download", tok, ask("https://huggingface.co/o/m", and("chat")))
		if code != 400 || errCode(out) != "code_file_refused" {
			t.Errorf("%s: %d %v, want 400 code_file_refused", name, code, out)
		}
		if hf.wholeDownloads("o/m") != 0 {
			t.Errorf("%s: files were downloaded", name)
		}
	}
	// A .bin that is not a pickle is data; files inside Core ML bundles are data.
	if codeFileKind("x.mlmodelc/weights/weight.bin") != codeNone || codeFileKind("a.mlpackage/Data/x.pt") != codeNone {
		t.Error("files inside Core ML bundles are data")
	}
	// Data that is not a pickle: text, float32 values (a voice, say), a
	// pickle's start with no STOP, and a start a pickle's stack cannot hold.
	floats := make([]byte, 0, 40000)
	for i := 0; i < 10000; i++ {
		floats = binary.LittleEndian.AppendUint32(floats, math.Float32bits(float32(math.Sin(float64(i)))))
	}
	for name, data := range map[string][]byte{
		"text":           []byte("plain data"),
		"floats":         floats,
		"no STOP":        pickle0[:len(pickle0)-1],
		"stack underrun": []byte("(Rq\x00."),
	} {
		h := setupHub(t, newFakeHF().add("o/m", "config.json", cfg).add("o/m", "model.safetensors", safetensors(4)).add("o/m", "tokenizer.bin", data))
		if _, d := h.download(h.app("a"), ask("https://huggingface.co/o/m", and("chat"))); d["status"] != "done" {
			t.Errorf("a .bin that is not a pickle (%s): %v", name, d)
		}
	}
}

type passRuntime struct{ format string }

func (p *passRuntime) Name() string      { return p.format }
func (p *passRuntime) Version() string   { return "test" }
func (p *passRuntime) Formats() []string { return []string{p.format} }
func (p *passRuntime) Available() error  { return nil }
func (p *passRuntime) Check(context.Context, string, *Model) ([]string, error) {
	return []string{"MLXLLM"}, nil
}
func (p *passRuntime) Load(*Model, string, map[string]any) (Loaded, *APIError) {
	return echoLoaded{}, nil
}

func TestRepositoriesBehindALicenseAreRefused(t *testing.T) {
	useTestRuntime(t)
	hf := tinyHF()
	hf.gated["org/tiny"] = true
	h := setupHub(t, hf)
	code, out := h.do("POST", "/mhp/v1/models/download", h.app("a"), ask(tiny, and("chat")))
	if code != 403 || errCode(out) != "license_required" || !strings.Contains(errMessage(out), "license") {
		t.Errorf("%d %v, want 403 license_required", code, out)
	}
	if hf.served.Load() != 0 {
		t.Errorf("%d files were read from a gated repository", hf.served.Load())
	}
}

func TestTheModelsFileMustBeNamedWhenTheRepositoryHoldsSeveral(t *testing.T) {
	useTestRuntime(t)
	g := func() []byte { return gguf(map[string]string{"general.architecture": "llama"}, 4096) }
	h := setupHub(t, newFakeHF().add("o/q", "m-q4.gguf", g()).add("o/q", "m-q8.gguf", g()))
	code, out := h.do("POST", "/mhp/v1/models/download", h.app("a"), ask("https://huggingface.co/o/q", and("chat")))
	if code != 400 || errCode(out) != "file_required" || !strings.Contains(errMessage(out), "m-q4.gguf, m-q8.gguf") {
		t.Errorf("%d %v", code, out)
	}
	// Two quantizations of one repository are two models.
	a := StoredModelID(mustURL(t, "https://huggingface.co/o/q/blob/main/m-q4.gguf"), nil)
	b := StoredModelID(mustURL(t, "https://huggingface.co/o/q/blob/main/m-q8.gguf"), nil)
	if a == b {
		t.Error("two files of one repository share an id")
	}
}

func TestUnknownRepositoryIsModelNotFound(t *testing.T) {
	h := setupHub(t, tinyHF())
	code, out := h.do("POST", "/mhp/v1/models/download", h.app("a"), ask("https://huggingface.co/org/none", and("chat")))
	if code != 404 || errCode(out) != "model_not_found" {
		t.Errorf("%d %v", code, out)
	}
}

func TestACoreMLModelFluidAudioDoesNotKnowIsRefused(t *testing.T) {
	hf := newFakeHF().add("o/cm", "M.mlmodelc/model.mil", []byte("program")).add("o/cm", "M.mlmodelc/weights/weight.bin", []byte{1})
	h := setupHub(t, hf)
	code, out := h.do("POST", "/mhp/v1/models/download", h.app("a"), ask("https://huggingface.co/o/cm", and("asr")))
	if code != 422 || errCode(out) != "unsupported_model" || !strings.Contains(errMessage(out), "FluidAudio does not know") {
		t.Errorf("%d %v", code, out)
	}
}

// ---- 10. Stable releases of every runtime ----

func TestHelpersAreBuiltOnTheirPinnedReleases(t *testing.T) {
	pins := map[string]struct{ pkg, dep, helper string }{
		"mlx-swift-lm": {"mlx-helper/Package.swift", "mlx-swift-lm", "mlx-helper/.build/release/mhp-mlx"},
		"FluidAudio":   {"coreml-helper/Package.swift", "FluidAudio", "coreml-helper/.build/release/mhp-coreml"},
	}
	for name, p := range pins {
		b, err := os.ReadFile(p.pkg)
		if err != nil {
			t.Fatal(err)
		}
		pin := ""
		for _, line := range strings.Split(string(b), "\n") {
			if strings.Contains(line, p.dep) && strings.Contains(line, "exact:") {
				pin = strings.Trim(strings.TrimSpace(strings.SplitN(line, "exact:", 2)[1]), `")`+" ,")
			}
		}
		if pin == "" || strings.ContainsAny(pin, "-+") {
			t.Errorf("%s: pinned %q, want an exact stable release", name, pin)
			continue
		}
		if _, err := os.Stat(p.helper); err != nil {
			t.Errorf("%s: helper not built: %v", name, err)
			continue
		}
		if v := helperVersion(p.helper); v != pin {
			t.Errorf("%s: the helper reports %q, the package pins %q", name, v, pin)
		}
	}
	// ONNX Runtime: the hub calls the C API of the release whose header it
	// carries, and the library it opens is that release.
	h, err := os.ReadFile("onnxruntime/onnxruntime_c_api.h")
	if err != nil {
		t.Fatal(err)
	}
	api := ""
	for _, line := range strings.Split(string(h), "\n") {
		if f := strings.Fields(line); len(f) == 3 && f[0] == "#define" && f[1] == "ORT_API_VERSION" {
			api = f[2]
		}
	}
	if api == "" {
		t.Fatal("the ONNX Runtime header has no ORT_API_VERSION")
	}
	if runtimes["onnx"].Available() == nil {
		if v := runtimes["onnx"].Version(); !strings.HasPrefix(v, "1."+api+".") || strings.ContainsAny(v, "-+") {
			t.Errorf("ONNX Runtime %s is not the stable release of C API %s", v, api)
		}
	}
}

func containsAny(xs []any, x string) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

func TestCoreMLWeightOffsetsInBothForms(t *testing.T) {
	mil := []byte(`a = const()[val = tensor<fp16, [4]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(64)))];
b = const()[val = tensor<fp16, [4]>(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(192)))];
c = const()[val = tensor<fp16, [4]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/other.bin"), offset = tensor<uint64, []>(64)))];`)
	got := coremlWeightOffsets(mil)
	if len(got["weights/weight.bin"]) != 2 || got["weights/weight.bin"][1].Offset != 192 || len(got["weights/other.bin"]) != 1 {
		t.Errorf("offsets %v", got)
	}
}

// coremlBlob is a weight in Core ML's weight file: its 64-byte header, then
// its data, padded to 64 bytes.
func coremlBlob(file *[]byte, data []byte) int64 {
	off := int64(len(*file))
	h := make([]byte, coremlWeightHeader)
	binary.LittleEndian.PutUint32(h[0:], coremlBlobSentinel)
	binary.LittleEndian.PutUint32(h[4:], 3)
	binary.LittleEndian.PutUint64(h[8:], uint64(len(data)))
	binary.LittleEndian.PutUint64(h[16:], uint64(off+coremlWeightHeader))
	*file = append(*file, h...)
	*file = append(*file, data...)
	for len(*file)%64 != 0 {
		*file = append(*file, 0)
	}
	return off
}

// Point 6 for sparse weights: the stand-in holds what Core ML's load reads,
// the weight headers and every sparse weight's bit mask, inline (iOS 17) or
// named (iOS 18), and nothing else of the weights.
func TestCoreMLStandInHoldsSparseWeightsMasks(t *testing.T) {
	fill := func(n int, v byte) []byte { return bytes.Repeat([]byte{v}, n) }
	file := make([]byte, coremlWeightHeader)
	file[0] = 2
	dense := coremlBlob(&file, fill(300<<10, 0x11))
	nz17 := coremlBlob(&file, fill(200<<10, 0x22))
	mask17 := coremlBlob(&file, fill(70<<10, 0x33))
	nz18 := coremlBlob(&file, fill(100<<10, 0x44))
	mask18 := coremlBlob(&file, fill(10<<10, 0x55))
	blob := func(off int64) string {
		return fmt.Sprintf(`BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(%d))`, off)
	}
	mil := fmt.Sprintf(`            tensor<fp16, [8]> d = const()[name = tensor<string, []>("d"), val = tensor<fp16, [8]>(%s)];
            tensor<fp16, [512, 2560, 1, 1]> w17 = constexpr_sparse_to_dense()[mask = tensor<uint8, [71680]>(%s), name = tensor<string, []>("w17"), nonzero_data = tensor<fp16, [24230]>(%s), shape = tensor<uint32, [4]>([512, 2560, 1, 1])];
            tensor<uint1, [80, 1024]> w18_mask = const()[name = string("w18_mask"), val = tensor<uint1, [80, 1024]>(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(%d)))];
            tensor<fp16, [50]> w18_nz = const()[name = string("w18_nz"), val = tensor<fp16, [50]>(%s)];
            tensor<fp16, [80, 1024]> w18 = constexpr_sparse_to_dense(mask = w18_mask, nonzero_data = w18_nz)[name = string("w18")];
            tensor<fp16, [1, 8]> a = scaled_dot_product_attention(attn_mask = d, key = d, query = d, value = d)[name = string("a")];
`, blob(dense), blob(mask17), blob(nz17), mask18, blob(nz18))
	ws := coremlWeightOffsets([]byte(mil))["weights/weight.bin"]
	want := []coremlWeight{{dense, false}, {nz17, false}, {mask17, true}, {nz18, false}, {mask18, true}}
	if fmt.Sprint(ws) != fmt.Sprint(want) {
		t.Fatalf("weights %v, want %v", ws, want)
	}

	hf := newFakeHF().add("org/sparse", "m.mlmodelc/weights/weight.bin", file)
	srv := httptest.NewServer(hf)
	defer srv.Close()
	t.Setenv("MHP_HF_ENDPOINT", srv.URL)
	h := NewHF()
	repo, err := h.Repo(context.Background(), "org/sparse", "main")
	if err != nil {
		t.Fatal(err)
	}
	rr := h.Range(context.Background(), "org/sparse", "main", repo.File("m.mlmodelc/weights/weight.bin"))
	if err := readCoreMLWeights(rr, ws); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(t.TempDir(), "weight.bin")
	if err := rr.WriteStandIn(dst); err != nil {
		t.Fatal(err)
	}
	got, _ := os.ReadFile(dst)
	if len(got) != len(file) {
		t.Fatalf("stand-in is %d bytes, want the real %d", len(got), len(file))
	}
	kept := func(off, n int64) bool { return bytes.Equal(got[off:off+n], file[off:off+n]) }
	empty := func(off, n int64) bool { return bytes.Count(got[off:off+n], []byte{0}) == int(n) }
	H := int64(coremlWeightHeader)
	if !kept(0, H) || !kept(dense, H) || !kept(nz17, H) || !kept(nz18, H) {
		t.Error("a weight header is missing from the stand-in")
	}
	if !kept(mask17, H+70<<10) || !kept(mask18, H+10<<10) {
		t.Error("a sparse weight's mask is missing from the stand-in")
	}
	if !empty(dense+H, 300<<10) || !empty(nz17+H, 200<<10) || !empty(nz18+H, 100<<10) {
		t.Error("the stand-in holds weight data beyond the headers and masks")
	}
	if k := rr.Kept(); k != 6*H+70<<10+10<<10 { // the file's header and five weights'
		t.Errorf("the stand-in keeps %d bytes, want the headers and masks only", k)
	}
	// What FluidAudio is served for it: the same bytes.
	served, _ := io.ReadAll(&standInReader{r: rr})
	if !bytes.Equal(served, got) {
		t.Error("the stand-in served differs from the one written")
	}
}

// The check reads a Core ML weight file's headers and masks together: spans
// less than 64 KB apart in one ranged request, the requests in parallel. The
// stand-in is byte for byte the one written when each span is read with a
// request of its own, one after another.
func TestCoreMLStandInFetchesItsSpansTogether(t *testing.T) {
	fill := func(n int, v byte) []byte { return bytes.Repeat([]byte{v}, n) }
	file := make([]byte, coremlWeightHeader)
	file[0] = 2
	blob := func(off int64) string {
		return fmt.Sprintf(`BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(%d))`, off)
	}
	var mil strings.Builder
	var spans [][2]int64 // what the stand-in must hold
	H := int64(coremlWeightHeader)
	spans = append(spans, [2]int64{0, H})
	const groups = 4
	for g := 0; g < groups; g++ {
		// Small weights close together, every fifth one sparse, then one large
		// weight whose data puts the next group far away.
		for i := 0; i < 60; i++ {
			name := fmt.Sprintf("g%dw%d", g, i)
			if i%5 == 0 {
				mask := coremlBlob(&file, fill(512, byte(i+1)))
				nz := coremlBlob(&file, fill(1024, 0x7f))
				fmt.Fprintf(&mil, "            tensor<uint1, [64, 64]> %s_mask = const()[name = string(\"%s_mask\"), val = tensor<uint1, [64, 64]>(%s)];\n", name, name, blob(mask))
				fmt.Fprintf(&mil, "            tensor<fp16, [512]> %s_nz = const()[name = string(\"%s_nz\"), val = tensor<fp16, [512]>(%s)];\n", name, name, blob(nz))
				fmt.Fprintf(&mil, "            tensor<fp16, [64, 64]> %s = constexpr_sparse_to_dense(mask = %s_mask, nonzero_data = %s_nz)[name = string(\"%s\")];\n", name, name, name, name)
				spans = append(spans, [2]int64{mask, mask + H + 512}, [2]int64{nz, nz + H})
				continue
			}
			w := coremlBlob(&file, fill(1024, 0x11))
			fmt.Fprintf(&mil, "            tensor<fp16, [512]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [512]>(%s)];\n", name, name, blob(w))
			spans = append(spans, [2]int64{w, w + H})
		}
		big := coremlBlob(&file, fill(300<<10, 0x22))
		fmt.Fprintf(&mil, "            tensor<fp16, [153600]> g%dbig = const()[name = string(\"g%dbig\"), val = tensor<fp16, [153600]>(%s)];\n", g, g, blob(big))
		spans = append(spans, [2]int64{big, big + H})
	}
	ws := coremlWeightOffsets([]byte(mil.String()))["weights/weight.bin"]
	if len(ws) != len(spans)-1 {
		t.Fatalf("%d weights found, want %d", len(ws), len(spans)-1)
	}
	want := make([]byte, len(file))
	for _, s := range spans {
		copy(want[s[0]:s[1]], file[s[0]:s[1]])
	}

	hf := newFakeHF().add("org/many", "m.mlmodelc/weights/weight.bin", file)
	srv := httptest.NewServer(hf)
	defer srv.Close()
	t.Setenv("MHP_HF_ENDPOINT", srv.URL)
	h := NewHF()
	repo, err := h.Repo(context.Background(), "org/many", "main")
	if err != nil {
		t.Fatal(err)
	}
	f := repo.File("m.mlmodelc/weights/weight.bin")
	standIn := func(rr *RangeReader) []byte {
		t.Helper()
		dst := filepath.Join(t.TempDir(), "weight.bin")
		if err := rr.WriteStandIn(dst); err != nil {
			t.Fatal(err)
		}
		b, _ := os.ReadFile(dst)
		return b
	}
	requests := func() int {
		hf.mu.Lock()
		defer hf.mu.Unlock()
		return hf.ranges["org/many/m.mlmodelc/weights/weight.bin"]
	}

	// Each span with a request of its own, one after another.
	one := h.Range(context.Background(), "org/many", "main", f)
	for _, s := range spans {
		got := make([]byte, s[1]-s[0])
		if err := one.Prefetch([][2]int64{s}); err != nil {
			t.Fatal(err)
		}
		if _, err := one.ReadAt(got, s[0]); err != nil {
			t.Fatal(err)
		}
	}
	serial := requests()
	if serial != len(spans) {
		t.Fatalf("%d requests for %d spans read one by one", serial, len(spans))
	}

	rr := h.Range(context.Background(), "org/many", "main", f)
	if err := readCoreMLWeights(rr, ws); err != nil {
		t.Fatal(err)
	}
	together := requests() - serial
	got := standIn(rr)
	if !bytes.Equal(got, want) {
		t.Error("the stand-in is not the file's headers and masks with zeros elsewhere")
	}
	if !bytes.Equal(got, standIn(one)) {
		t.Error("the stand-in differs from the one read span by span")
	}
	var kept int64
	for _, s := range spans {
		kept += s[1] - s[0]
	}
	if rr.Kept() != kept {
		t.Errorf("the stand-in keeps %d bytes, want %d", rr.Kept(), kept)
	}
	// One request a group: its headers and masks are less than 64 KB apart,
	// and the groups are 300 KB apart.
	if together != groups {
		t.Errorf("%d requests for %d spans in %d groups, want %d", together, len(spans), groups, groups)
	}
	if rr.Fetched() > int64(len(file))/4 {
		t.Errorf("%d bytes fetched of a %d byte file", rr.Fetched(), len(file))
	}
}
