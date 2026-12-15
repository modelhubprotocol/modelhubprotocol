package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"
)

// usageEngine runs models of the test-only format "fake-usage".
type usageEngine struct{}

func (usageEngine) Format() string   { return "fake-usage" }
func (usageEngine) Available() error { return nil }
func (usageEngine) Capabilities(repo string, files []string, config []byte) []string {
	return []string{"text.generate", "vision.describe"}
}
func (usageEngine) Run(m *Model, dir, capability string, input map[string]any) (map[string]any, error) {
	return map[string]any{"text": "ok"}, nil
}

// storeFakeModel puts a model of the format "fake-usage" in the store, and
// registers that test engine for the test.
func storeFakeModel(t *testing.T, store *Store, id string, caps ...string) {
	t.Helper()
	registerEngine(usageEngine{})
	t.Cleanup(func() { delete(engines, "fake-usage") })
	if err := os.MkdirAll(store.ModelDir(id), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(store.ModelDir(id)+"/weights", []byte("0123456789"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := store.SaveModel(&Model{ID: id, Source: "huggingface", Repo: "org/fake", Revision: "main", Format: "fake-usage",
		Capabilities: caps, Files: []string{"weights"}, AddedAt: time.Now().UTC()}); err != nil {
		t.Fatal(err)
	}
}

func TestUsageRecordsEveryRequestAndRun(t *testing.T) {
	fake := &fakeHF{files: map[string][]byte{"org/tiny-gguf/model.gguf": []byte("GGUF tiny")}}
	h, store := setupHF(t, fake)
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")
	const id = "org--tiny-gguf@main--model"

	_, job := h.do("POST", "/mhp/v1/models/download", a, ggufRequest("text.generate"))
	waitDownload(h, a, job["id"].(string))
	u, _ := store.Usage(id)
	if u["com.example.a"] == nil || strings.Join(u["com.example.a"].Capabilities, ",") != "text.generate" || u["com.example.a"].FirstAsked == nil {
		t.Fatalf("the first request must be recorded: %+v", u)
	}
	firstAsked := *u["com.example.a"].FirstAsked

	// Another client asks for the stored model: nothing is fetched, and its use
	// case is recorded for it.
	if _, out := h.do("POST", "/mhp/v1/models/download", b, ggufRequest("text.generate")); out["status"] != "done" {
		t.Fatalf("stored model: %v", out)
	}
	time.Sleep(10 * time.Millisecond)
	// The first client asks again.
	h.do("POST", "/mhp/v1/models/download", a, ggufRequest("text.generate"))
	u, _ = store.Usage(id)
	ua, ub := u["com.example.a"], u["com.example.b"]
	if strings.Join(ua.Capabilities, ",") != "text.generate" || !ua.FirstAsked.Equal(firstAsked) || !ua.LastAsked.After(firstAsked) {
		t.Fatalf("every request moves last_asked: %+v", ua)
	}
	if ub == nil || strings.Join(ub.Capabilities, ",") != "text.generate" || ub.FirstUsed != nil {
		t.Fatalf("the second client's record: %+v", ub)
	}
	// What an app says it will use the model for is info only: recorded, and it
	// changes nothing about the model.
	if code, out := h.do("POST", "/mhp/v1/models/download", b, ggufRequest("text.embed")); code != 202 || out["status"] != "done" {
		t.Fatalf("the exact model asked for with another use case: %d %v", code, out)
	}
	if u, _ = store.Usage(id); strings.Join(u["com.example.b"].Capabilities, ",") != "text.generate,text.embed" {
		t.Fatalf("the use case must be recorded: %+v", u["com.example.b"])
	}
	if m, _ := store.Model(id); strings.Join(m.Capabilities, ",") != "text.generate" {
		t.Fatalf("what the model can do comes from its files: %v", m.Capabilities)
	}
	if fake.fetches.Load() != 1 {
		t.Fatalf("the model was fetched %d times, want once", fake.fetches.Load())
	}

	// Running a model records the use and when.
	storeFakeModel(t, store, "org--fake@main", "text.generate", "vision.describe")
	for _, stream := range []bool{false, true} {
		h.do("POST", "/mhp/v1/models/org--fake@main/run", a, map[string]any{"capability": "text.generate", "input": map[string]any{}, "stream": stream})
	}
	h.do("POST", "/mhp/v1/models/org--fake@main/run", a, map[string]any{"capability": "vision.describe", "input": map[string]any{}})
	u, _ = store.Usage("org--fake@main")
	if use := u["com.example.a"]; use == nil || strings.Join(use.UsedCapabilities, ",") != "text.generate,vision.describe" ||
		use.FirstUsed == nil || use.LastUsed.Before(*use.FirstUsed) {
		t.Fatalf("runs must be recorded: %+v", u)
	}
	// A failed run is not a use; it is recorded as a failure.
	h.do("POST", "/mhp/v1/models/org--fake@main/run", b, map[string]any{"capability": "speech.transcribe", "input": map[string]any{}})
	u, _ = store.Usage("org--fake@main")
	if ub := u["com.example.b"]; ub == nil || ub.FirstUsed != nil || len(ub.UsedCapabilities) != 0 || ub.Failures == nil || ub.Failures.Count != 1 {
		t.Fatalf("a refused run must be a failure, not a use: %+v", ub)
	}
}

func TestClientsNeverSeeOtherClientsUsage(t *testing.T) {
	fake := &fakeHF{files: map[string][]byte{"org/tiny-gguf/model.gguf": []byte("GGUF tiny")}}
	h, store := setupHF(t, fake)
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")
	_, job := h.do("POST", "/mhp/v1/models/download", a, ggufRequest("text.generate"))
	d := waitDownload(h, a, job["id"].(string))
	pref := map[string]any{"source": "huggingface", "repo": "org/tiny-gguf", "revision": "main"}
	_, res := h.do("POST", "/mhp/v1/models/resolve", b, map[string]any{"capability": "text.generate", "preferred": pref})
	_, prog := h.do("GET", "/mhp/v1/downloads/"+job["id"].(string), b, nil)
	for what, v := range map[string]any{"resolve": res, "progress": prog, "first progress": d} {
		raw, _ := json.Marshal(v)
		if strings.Contains(string(raw), "com.example.a") || strings.Contains(string(raw), "requested_by") || strings.Contains(string(raw), "asked") {
			t.Fatalf("%s shows another client's use: %s", what, raw)
		}
	}
}
