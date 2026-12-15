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
	const id = "org--tiny-gguf@main"

	_, job := h.do("POST", "/mhp/v1/models/download", a, ggufRequest("text.generate"))
	waitDownload(h, a, job["id"].(string))
	u, _ := store.Usage(id)
	if u["com.example.a"] == nil || strings.Join(u["com.example.a"].Capabilities, ",") != "text.generate" || u["com.example.a"].FirstAsked == nil {
		t.Fatalf("the first request must be recorded: %+v", u)
	}
	firstAsked := *u["com.example.a"].FirstAsked

	// Another client asks for the stored model with another use case: nothing is
	// fetched, and its use case is recorded for it and added to the model.
	if _, out := h.do("POST", "/mhp/v1/models/download", b, ggufRequest("text.embed")); out["status"] != "done" {
		t.Fatalf("stored model: %v", out)
	}
	m, _ := store.Model(id)
	if !contains(m.Capabilities, "text.generate") || !contains(m.Capabilities, "text.embed") {
		t.Fatalf("the stored model must carry every use case asked for: %v", m.Capabilities)
	}
	time.Sleep(10 * time.Millisecond)
	// The first client asks again with one more use case.
	h.do("POST", "/mhp/v1/models/download", a, ggufRequest("text.generate", "vision.describe"))
	u, _ = store.Usage(id)
	ua, ub := u["com.example.a"], u["com.example.b"]
	if strings.Join(ua.Capabilities, ",") != "text.generate,vision.describe" || !ua.FirstAsked.Equal(firstAsked) || !ua.LastAsked.After(firstAsked) {
		t.Fatalf("every request adds to the record and moves last_asked: %+v", ua)
	}
	if ub == nil || strings.Join(ub.Capabilities, ",") != "text.embed" || ub.FirstUsed != nil {
		t.Fatalf("the second client's record: %+v", ub)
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
	// A failed run is not a use.
	h.do("POST", "/mhp/v1/models/org--fake@main/run", b, map[string]any{"capability": "speech.transcribe", "input": map[string]any{}})
	if u, _ = store.Usage("org--fake@main"); u["com.example.b"] != nil {
		t.Fatalf("a refused run must not be recorded: %+v", u["com.example.b"])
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
