package main

import (
	"errors"
	"os"
	"testing"
	"time"
)

// timedEngine runs models of the test-only format "fake-timed": each run takes
// about 20 ms; an input with "fail" set makes the run fail with that message.
type timedEngine struct{}

func (timedEngine) Format() string   { return "fake-timed" }
func (timedEngine) Available() error { return nil }
func (timedEngine) Capabilities(repo string, files []string, config []byte) []string {
	return []string{"text.generate", "vision.describe"}
}
func (timedEngine) Run(m *Model, dir, capability string, input map[string]any) (map[string]any, error) {
	time.Sleep(20 * time.Millisecond)
	if msg, ok := input["fail"].(string); ok {
		return nil, errors.New(msg)
	}
	return map[string]any{"text": "ok"}, nil
}

// storeTimedModel puts a model of the format "fake-timed" in the store, with
// weights of the given size, and registers that test engine for the test.
func storeTimedModel(t *testing.T, store *Store, id string, size int) {
	t.Helper()
	registerEngine(timedEngine{})
	t.Cleanup(func() { delete(engines, "fake-timed") })
	if err := os.MkdirAll(store.ModelDir(id), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(store.ModelDir(id)+"/weights", make([]byte, size), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := store.SaveModel(&Model{ID: id, Source: "huggingface", Repo: "org/" + id, Revision: "main", Format: "fake-timed",
		Files: []string{"weights"}, AddedAt: time.Now().UTC()}); err != nil {
		t.Fatal(err)
	}
}

func runFake(h hubT, tok, id, capability string, input map[string]any, stream bool) (int, map[string]any) {
	if input == nil {
		input = map[string]any{}
	}
	return h.do("POST", "/mhp/v1/models/"+id+"/run", tok, map[string]any{"capability": capability, "input": input, "stream": stream})
}

func TestUsageCountsRunsAndTheirTime(t *testing.T) {
	h, store := setupHF(t, &fakeHF{})
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")
	storeTimedModel(t, store, "timed", 10)

	for i := 0; i < 3; i++ {
		runFake(h, a, "timed", "text.generate", nil, i == 2) // the third one streamed
	}
	runFake(h, a, "timed", "vision.describe", nil, false)
	runFake(h, b, "timed", "text.generate", nil, false)
	runFake(h, a, "timed", "text.generate", map[string]any{"fail": "boom"}, false) // a failed run is not counted

	u, _ := store.Usage("timed")
	ra, rb := u["com.example.a"].Runs, u["com.example.b"].Runs
	if ra["text.generate"] == nil || ra["text.generate"].Count != 3 || ra["text.generate"].TotalMillis < 60 {
		t.Fatalf("A's text runs: %+v", ra["text.generate"])
	}
	if ra["vision.describe"] == nil || ra["vision.describe"].Count != 1 || ra["vision.describe"].TotalMillis < 20 {
		t.Fatalf("A's image runs: %+v", ra["vision.describe"])
	}
	if rb["text.generate"] == nil || rb["text.generate"].Count != 1 || len(rb) != 1 {
		t.Fatalf("B's runs: %+v", rb)
	}
}

// A streaming test engine that fails, for the streamed path.
type failingStreamer struct{ timedEngine }

func (failingStreamer) Format() string { return "fake-failstream" }
func (failingStreamer) RunStream(m *Model, dir, c string, in map[string]any, piece func(map[string]any)) (map[string]any, error) {
	piece(map[string]any{"text": "half"})
	return nil, errors.New("stream broke")
}

func TestUsageRecordsFailedRunsAndTheirErrors(t *testing.T) {
	h, store := setupHF(t, &fakeHF{})
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")
	storeTimedModel(t, store, "timed", 10)

	runFake(h, a, "timed", "text.generate", map[string]any{"fail": "out of memory"}, false)
	runFake(h, a, "timed", "speech.transcribe", nil, false) // the model cannot do it
	runFake(h, a, "timed", "text.generate", nil, false)     // a success is not a failure
	runFake(h, b, "timed", "text.generate", nil, false)

	u, _ := store.Usage("timed")
	fa := u["com.example.a"].Failures
	if fa == nil || fa.Count != 2 || len(fa.Errors) != 2 {
		t.Fatalf("A's failures: %+v", fa)
	}
	if e := fa.Errors[0]; e.Capability != "text.generate" || e.Code != "run_failed" || e.Message != "out of memory" || e.At.IsZero() {
		t.Fatalf("the engine's error: %+v", e)
	}
	if e := fa.Errors[1]; e.Capability != "speech.transcribe" || e.Code != "capability_unsupported" {
		t.Fatalf("the refused run: %+v", e)
	}
	if u["com.example.b"].Failures != nil {
		t.Fatalf("B had no failure: %+v", u["com.example.b"].Failures)
	}

	// Only the last errors are kept; the count keeps going.
	for i := 0; i < maxRunErrors+5; i++ {
		runFake(h, b, "timed", "text.generate", map[string]any{"fail": "again"}, false)
	}
	u, _ = store.Usage("timed")
	if fb := u["com.example.b"].Failures; fb.Count != maxRunErrors+5 || len(fb.Errors) != maxRunErrors {
		t.Fatalf("B's failures: count %d, %d errors kept", fb.Count, len(fb.Errors))
	}

	// A streamed run that fails is recorded too.
	registerEngine(failingStreamer{})
	t.Cleanup(func() { delete(engines, "fake-failstream") })
	m, _ := store.Model("timed")
	m.ID, m.Format = "streamfail", "fake-failstream"
	_ = os.MkdirAll(store.ModelDir("streamfail"), 0o700)
	if err := store.SaveModel(m); err != nil {
		t.Fatal(err)
	}
	runFake(h, a, "streamfail", "text.generate", nil, true)
	u, _ = store.Usage("streamfail")
	if f := u["com.example.a"].Failures; f == nil || f.Count != 1 || f.Errors[0].Message != "stream broke" {
		t.Fatalf("a failed streamed run: %+v", u["com.example.a"])
	}
}

// Spec section 7: the hub remembers results per client, suite and model, so
// the same test is not run twice.
func TestFitTestResultsAreRemembered(t *testing.T) {
	h, store := setupHF(t, &fakeHF{})
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")
	storeTimedModel(t, store, "timed", 10)
	storeTimedModel(t, store, "timed2", 10)
	suite := func(ratio float64) map[string]any {
		return map[string]any{"suite": map[string]any{"name": "says-ok-v1", "capability": "text.generate", "pass_ratio": ratio,
			"cases": []any{map[string]any{"input": map[string]any{"prompt": "hi"}, "expect": map[string]any{"type": "contains", "reference": "ok"}}}}}
	}
	runs := func(model, client string) int {
		u, _ := store.Usage(model)
		if u[client] == nil || u[client].Runs["text.generate"] == nil {
			return 0
		}
		return u[client].Runs["text.generate"].Count
	}
	test := func(tok, model string, body map[string]any) map[string]any {
		code, out := h.do("POST", "/mhp/v1/models/"+model+"/test", tok, body)
		if code != 200 {
			t.Fatalf("test: %d %v", code, out)
		}
		return out
	}

	first := test(a, "timed", suite(1))
	if first["passed"] != true || first["cached"] != false || first["tested_at"] == nil || runs("timed", "com.example.a") != 1 {
		t.Fatalf("first test: %v, runs %d", first, runs("timed", "com.example.a"))
	}
	again := test(a, "timed", suite(1))
	if again["cached"] != true || again["tested_at"] != first["tested_at"] || again["passed"] != true || again["pass_ratio"] != first["pass_ratio"] ||
		len(again["cases"].([]any)) != 1 || runs("timed", "com.example.a") != 1 {
		t.Fatalf("the same test must be answered from what the hub remembers: %v, runs %d", again, runs("timed", "com.example.a"))
	}
	// Another suite (any change to its content), another client or another model runs.
	if out := test(a, "timed", suite(0.5)); out["cached"] != false || runs("timed", "com.example.a") != 2 {
		t.Fatalf("a changed suite must run: %v", out)
	}
	if out := test(b, "timed", suite(1)); out["cached"] != false || runs("timed", "com.example.b") != 1 {
		t.Fatalf("another client's test must run: %v", out)
	}
	if out := test(a, "timed2", suite(1)); out["cached"] != false || runs("timed2", "com.example.a") != 1 {
		t.Fatalf("a test on another model must run: %v", out)
	}
	u, _ := store.Usage("timed")
	if fts := u["com.example.a"].FitTests; len(fts) != 2 {
		t.Fatalf("A's remembered fit tests on the model: %v", fts)
	}

	// A case that could not run says nothing about the fit: it is not remembered.
	broken := suite(1)
	broken["suite"].(map[string]any)["cases"] = []any{map[string]any{"input": map[string]any{"fail": "engine crashed"}, "expect": map[string]any{"type": "contains", "reference": "ok"}}}
	test(b, "timed", broken)
	if out := test(b, "timed", broken); out["cached"] != false {
		t.Fatalf("a test whose case could not run must run again: %v", out)
	}
}

func TestNeedsNothingCouldServeAreRecorded(t *testing.T) {
	useFileProbe(t)
	h, store, c, _ := setupControl(t, &fakeHF{files: map[string][]byte{"org/tiny-gguf/model.gguf": []byte("GGUF tiny")}})
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")
	_, job := h.do("POST", "/mhp/v1/models/download", a, ggufRequest("text.generate"))
	waitDownload(h, a, job["id"].(string))

	pref := map[string]any{"source": "huggingface", "repo": "org/whisper", "revision": "main", "files": []string{"model.gguf"}}
	for i := 0; i < 3; i++ {
		h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "speech.transcribe", "preferred": pref})
	}
	h.do("POST", "/mhp/v1/models/resolve", b, map[string]any{"capability": "speech.transcribe", "constraints": map[string]any{"formats": []string{"coreml"}}})
	// Served needs are not recorded: a candidate, and an exact model held.
	if _, out := h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "text.generate"}); out["status"] != "candidates" {
		t.Fatalf("a need the stored model serves: %v", out)
	}
	if _, out := h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "speech.diarize",
		"preferred": map[string]any{"source": "huggingface", "repo": "org/tiny-gguf", "revision": "main", "files": []string{"model.gguf"}}}); out["status"] != "available" {
		t.Fatalf("the exact model held: %v", out)
	}

	_, out := c.do("GET", "/control/v1/needs", nil)
	needs := out["needs"].([]any)
	if len(needs) != 2 {
		t.Fatalf("two needs, one per client and need: %v", needs)
	}
	na, nb := needs[0].(map[string]any), needs[1].(map[string]any)
	if na["client_id"] != "com.example.a" || na["client_name"] != "com.example.a" || na["capability"] != "speech.transcribe" || na["count"] != float64(3) ||
		na["preferred"].(map[string]any)["repo"] != "org/whisper" || na["first_at"] == nil || na["last_at"] == nil {
		t.Fatalf("A's need: %v", na)
	}
	if nb["client_id"] != "com.example.b" || nb["count"] != float64(1) || nb["preferred"] != nil || nb["formats"].([]any)[0] != "coreml" {
		t.Fatalf("B's need: %v", nb)
	}
	// Clients never see the needs.
	if code, _ := h.do("GET", "/control/v1/needs", a, nil); code != 404 {
		t.Fatalf("needs on the loopback port: %d", code)
	}
}

func TestDiskSpaceAttributableToEachApp(t *testing.T) {
	h, store, c, _ := setupControl(t, &fakeHF{})
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")
	acceptedAs(t, h, store, "com.example.c") // uses nothing
	storeTimedModel(t, store, "only-a", 1000)
	storeTimedModel(t, store, "only-b", 300)
	storeTimedModel(t, store, "shared", 5000)
	storeTimedModel(t, store, "nobody", 70)
	runFake(h, a, "only-a", "text.generate", nil, false)
	runFake(h, b, "only-b", "text.generate", nil, false)
	runFake(h, a, "shared", "text.generate", nil, false)
	runFake(h, b, "shared", "text.generate", nil, false)
	size := func(id string) float64 { return float64(sizeOnDisk(store.ModelDir(id))) }

	_, out := c.do("GET", "/control/v1/disk", nil)
	apps := out["apps"].([]any)
	if len(apps) != 3 {
		t.Fatalf("every client is listed: %v", apps)
	}
	want := []struct {
		id     string
		bytes  float64
		models []string
	}{{"com.example.a", size("only-a"), []string{"only-a"}}, {"com.example.b", size("only-b"), []string{"only-b"}}, {"com.example.c", 0, nil}}
	for i, w := range want {
		g := apps[i].(map[string]any)
		ms := g["models"].([]any)
		if g["client_id"] != w.id || g["bytes"] != w.bytes || len(ms) != len(w.models) {
			t.Fatalf("app %d: %v, want %s %v bytes %v", i, g, w.id, w.bytes, w.models)
		}
		for j, m := range w.models {
			if ms[j].(map[string]any)["id"] != m {
				t.Fatalf("app %s models: %v", w.id, ms)
			}
		}
	}
	unused := out["unused"].(map[string]any)
	if unused["bytes"] != size("nobody") || len(unused["models"].([]any)) != 1 {
		t.Fatalf("the models no app uses: %v", unused)
	}
	// A shared model is attributed to no single app.
	for _, ap := range apps {
		for _, m := range ap.(map[string]any)["models"].([]any) {
			if m.(map[string]any)["id"] == "shared" {
				t.Fatalf("a model two apps use is not one app's: %v", ap)
			}
		}
	}
}
