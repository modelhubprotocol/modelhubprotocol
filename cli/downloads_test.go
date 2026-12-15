package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// acceptedAs registers and accepts a client with this id, and returns its token.
func acceptedAs(t *testing.T, h hubT, store *Store, id string) string {
	t.Helper()
	_, out := h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": id, "name": id})
	if err := store.SetStatus(id, "accepted"); err != nil {
		t.Fatal(err)
	}
	return out["token"].(string)
}

// waitFor polls cond until it holds, or fails after two seconds.
func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for i := 0; i < 200; i++ {
		if cond() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func ggufRequest(caps ...string) map[string]any {
	return map[string]any{"source": "huggingface", "repo": "org/tiny-gguf", "revision": "main",
		"capabilities": caps, "files": []string{"model.gguf"}}
}

func partials(t *testing.T, store *Store) []string {
	t.Helper()
	m, _ := filepath.Glob(filepath.Join(store.home, "models", "*.partial-*"))
	return m
}

// Spec section 8: a request for a model the hub is downloading gets that download.
func TestDownloadJoinsTheRunningDownload(t *testing.T) {
	fake := &fakeHF{files: map[string][]byte{"org/tiny-gguf/model.gguf": []byte("GGUF tiny")}, gate: make(chan struct{})}
	h, store, c, _ := setupControl(t, fake)
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")

	_, first := h.do("POST", "/mhp/v1/models/download", a, ggufRequest("text.generate"))
	code, second := h.do("POST", "/mhp/v1/models/download", b, ggufRequest("text.generate"))
	if code != 202 || second["id"] != first["id"] || second["status"] != "running" {
		t.Fatalf("a second request must join the running download %v: %d %v", first["id"], code, second)
	}
	_, list := c.do("GET", "/control/v1/downloads", nil)
	if n := len(list["downloads"].([]any)); n != 1 {
		t.Fatalf("one download must be listed, got %d", n)
	}
	by := list["downloads"].([]any)[0].(map[string]any)["requested_by"].([]any)
	if len(by) != 2 || by[0].(map[string]any)["client_id"] != "com.example.a" || by[1].(map[string]any)["client_id"] != "com.example.b" ||
		by[0].(map[string]any)["at"] == nil {
		t.Fatalf("both clients must be recorded as asking, with when: %v", by)
	}
	close(fake.gate)
	if d := waitDownload(h, a, first["id"].(string)); d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	if n := fake.fetches.Load(); n != 1 {
		t.Fatalf("the model was fetched %d times, want once", n)
	}
	if m, err := store.Model("org--tiny-gguf@main--model"); err != nil || strings.Join(m.Capabilities, ",") != "text.generate" {
		t.Fatalf("what the model can do comes from its files: %v %v", m, err)
	}
	if u, _ := store.Usage("org--tiny-gguf@main--model"); u["com.example.a"] == nil || u["com.example.b"] == nil {
		t.Fatalf("both clients' use cases must be recorded: %v", u)
	}
}

func TestControlCancelRetryClear(t *testing.T) {
	fake := &fakeHF{files: map[string][]byte{"org/tiny-gguf/model.gguf": []byte("GGUF tiny"), "org/other/model.gguf": []byte("GGUF other")}, gate: make(chan struct{})}
	h, store, c, _ := setupControl(t, fake)
	tok := acceptedAs(t, h, store, "com.example.a")

	_, job := h.do("POST", "/mhp/v1/models/download", tok, ggufRequest("text.generate"))
	id := job["id"].(string)
	waitFor(t, "the partial folder", func() bool { return len(partials(t, store)) == 1 })
	code, out := c.do("POST", "/control/v1/downloads/"+id+"/cancel", nil)
	if code != 200 || out["status"] != "cancelled" || out["ended_at"] == nil {
		t.Fatalf("cancel: %d %v", code, out)
	}
	if _, d := h.do("GET", "/mhp/v1/downloads/"+id, tok, nil); d["status"] != "cancelled" {
		t.Fatalf("the client must see the download cancelled: %v", d)
	}
	waitFor(t, "the partial folder to go", func() bool { return len(partials(t, store)) == 0 })
	if ms, _ := store.Models(); len(ms) != 0 {
		t.Fatalf("a cancelled download must leave nothing in the store: %v", ms)
	}
	if code, _ := c.do("POST", "/control/v1/downloads/"+id+"/cancel", nil); code != 409 {
		t.Fatalf("cancelling a cancelled download: %d, want 409", code)
	}

	close(fake.gate)
	code, out = c.do("POST", "/control/v1/downloads/"+id+"/retry", nil)
	if code != 200 || out["id"] != id || out["status"] != "running" {
		t.Fatalf("retry: %d %v", code, out)
	}
	if d := waitDownload(h, tok, id); d["status"] != "done" {
		t.Fatalf("retried download: %v", d)
	}
	if code, _ := c.do("POST", "/control/v1/downloads/"+id+"/retry", nil); code != 409 {
		t.Fatalf("retrying a finished download: %d, want 409", code)
	}

	// A failed download, then one left running: clear removes all but the running one.
	_, bad := h.do("POST", "/mhp/v1/models/download", tok, map[string]any{"source": "huggingface", "repo": "org/missing",
		"capabilities": []string{"text.generate"}, "files": []string{"model.gguf"}})
	if d := waitDownload(h, tok, bad["id"].(string)); d["status"] != "failed" {
		t.Fatalf("missing file: %v", d)
	}
	fake.gate = make(chan struct{})
	_, run := h.do("POST", "/mhp/v1/models/download", tok, map[string]any{"source": "huggingface", "repo": "org/other",
		"capabilities": []string{"text.generate"}, "files": []string{"model.gguf"}})
	if code, out := c.do("POST", "/control/v1/downloads/clear", nil); code != 200 || out["cleared"] != float64(2) {
		t.Fatalf("clear: %d %v", code, out)
	}
	_, list := c.do("GET", "/control/v1/downloads", nil)
	left := list["downloads"].([]any)
	if len(left) != 1 || left[0].(map[string]any)["id"] != run["id"] {
		t.Fatalf("only the running download may stay: %v", left)
	}
	close(fake.gate)
	waitDownload(h, tok, run["id"].(string))
}

func TestDownloadsAreKeptUntilCleared(t *testing.T) {
	fake := &fakeHF{files: map[string][]byte{"org/tiny-gguf/model.gguf": []byte("GGUF tiny")}}
	h, store := setupHF(t, fake)
	tok := acceptedAs(t, h, store, "com.example.a")
	_, job := h.do("POST", "/mhp/v1/models/download", tok, ggufRequest("text.generate"))
	waitDownload(h, tok, job["id"].(string))

	// A download still running when the hub stopped, as downloads.json would hold it.
	b, _ := os.ReadFile(filepath.Join(store.home, "downloads.json"))
	stale := strings.Replace(string(b), `"status": "done"`, `"status": "running"`, 1)
	restarted := filepath.Join(t.TempDir(), "home")
	if err := os.MkdirAll(filepath.Join(restarted, "models"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(restarted, "downloads.json"), []byte(stale), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, home := range []string{store.home, restarted} {
		s2, err := NewStore(home)
		if err != nil {
			t.Fatal(err)
		}
		jobs := NewDownloader(s2).List()
		if len(jobs) != 1 || jobs[0].ID != job["id"] || jobs[0].RequestedBy[0].ClientID != "com.example.a" {
			t.Fatalf("after a restart the download must still be listed: %+v", jobs)
		}
		if home == store.home && jobs[0].Status != "done" {
			t.Fatalf("a finished download stays done: %+v", jobs[0])
		}
		if home == restarted && (jobs[0].Status != "failed" || jobs[0].Error == "") {
			t.Fatalf("a download running when the hub stopped is failed: %+v", jobs[0])
		}
	}
}
