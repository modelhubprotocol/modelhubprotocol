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
