package main

import (
	"os"
	"sync"
	"testing"
)

func TestControlModelsShowSizeAndUsers(t *testing.T) {
	gguf := []byte("GGUF tiny weights")
	fake := &fakeHF{files: map[string][]byte{"org/tiny-gguf/model.gguf": gguf}}
	h, store, c, _ := setupControl(t, fake)
	a := acceptedAs(t, h, store, "com.example.a")
	_, job := h.do("POST", "/mhp/v1/models/download", a, ggufRequest("text.generate"))
	waitDownload(h, a, job["id"].(string))
	storeFakeModel(t, store, "org--fake@main", "text.generate") // no client has asked for it

	_, out := c.do("GET", "/control/v1/models", nil)
	byID := map[string]map[string]any{}
	for _, m := range out["models"].([]any) {
		byID[m.(map[string]any)["id"].(string)] = m.(map[string]any)
	}
	g := byID["org--tiny-gguf@main--model"]
	info, _ := os.Stat(store.ModelDir("org--tiny-gguf@main--model") + "/model.json")
	if want := float64(int64(len(gguf)) + info.Size()); g == nil || g["size_bytes"] != want || g["format"] != "gguf" {
		t.Fatalf("model with its size on disk (%v): %v", want, g)
	}
	users := g["used_by"].([]any)
	if len(users) != 1 {
		t.Fatalf("used_by: %v", users)
	}
	u := users[0].(map[string]any)
	if u["client_id"] != "com.example.a" || u["client_name"] != "com.example.a" || u["client_status"] != "accepted" ||
		u["first_asked"] == nil || len(u["capabilities"].([]any)) != 1 {
		t.Fatalf("a client that asked for the model: %v", u)
	}
	if unused := byID["org--fake@main"]; unused == nil || len(unused["used_by"].([]any)) != 0 {
		t.Fatalf("a model no client uses must list nobody: %v", unused)
	}
}

func TestControlDeleteModel(t *testing.T) {
	fake := &fakeHF{files: map[string][]byte{"org/tiny-gguf/model.gguf": []byte("GGUF tiny"), "org/other/model.gguf": []byte("GGUF other")}}
	h, store, c, _ := setupControl(t, fake)
	a := acceptedAs(t, h, store, "com.example.a")
	_, job := h.do("POST", "/mhp/v1/models/download", a, ggufRequest("text.generate"))
	waitDownload(h, a, job["id"].(string))

	// A model an app uses cannot be deleted, by anything.
	code, out := c.do("DELETE", "/control/v1/models/org--tiny-gguf@main--model", nil)
	if code != 409 || errCode(out) != "model_in_use" ||
		out["error"].(map[string]any)["message"] != "org/tiny-gguf is used by com.example.a; only a model no app uses can be deleted" {
		t.Fatalf("delete of a model an app uses: %d %v", code, out)
	}
	if _, err := store.Model("org--tiny-gguf@main--model"); err != nil {
		t.Fatalf("the refused model must stay: %v", err)
	}
	// Once no app uses it (its only app removed), it can be deleted.
	c.do("DELETE", "/control/v1/clients/com.example.a", nil)
	a = acceptedAs(t, h, store, "com.example.a")
	if code, out := c.do("DELETE", "/control/v1/models/org--tiny-gguf@main--model", nil); code != 200 || out["deleted"] != "org--tiny-gguf@main--model" {
		t.Fatalf("delete: %d %v", code, out)
	}
	if _, err := os.Stat(store.ModelDir("org--tiny-gguf@main--model")); !os.IsNotExist(err) {
		t.Fatalf("the model's folder must be gone: %v", err)
	}
	if u, _ := store.Usage("org--tiny-gguf@main--model"); len(u) != 0 {
		t.Fatalf("its usage records must be gone: %v", u)
	}
	pref := map[string]any{"source": "huggingface", "repo": "org/tiny-gguf", "revision": "main"}
	if _, out := h.do("POST", "/mhp/v1/models/resolve", a, map[string]any{"capability": "text.generate", "preferred": pref}); out["status"] == "available" {
		t.Fatalf("a deleted model must not be offered: %v", out)
	}
	if code, _ := c.do("DELETE", "/control/v1/models/org--tiny-gguf@main--model", nil); code != 404 {
		t.Fatalf("deleting it again: %d, want 404", code)
	}

	// A model whose download is running is not deleted.
	storeFakeModel(t, store, "org--other@main--model", "text.generate")
	gate := make(chan struct{})
	fake.gate = gate
	var once sync.Once
	t.Cleanup(func() { once.Do(func() { close(gate) }) }) // never leave the download held
	_, run := h.do("POST", "/mhp/v1/models/download", a, map[string]any{"source": "huggingface", "repo": "org/other",
		"capabilities": []string{"text.generate"}, "files": []string{"model.gguf"}})
	if code, out := c.do("DELETE", "/control/v1/models/org--other@main--model", nil); code != 409 || errCode(out) != "download_running" {
		t.Fatalf("delete during its download: %d %v", code, out)
	}
	once.Do(func() { close(gate) })
	waitDownload(h, a, run["id"].(string))
}

// A model several apps use names them all, and a model only run (never asked
// for) counts as used too.
func TestControlDeleteRefusesEveryUsedModel(t *testing.T) {
	h, store, c, _ := setupControl(t, &fakeHF{})
	a := acceptedAs(t, h, store, "com.example.a")
	b := acceptedAs(t, h, store, "com.example.b")
	storeTimedModel(t, store, "ran", 10)
	runFake(h, a, "ran", "text.generate", nil, false)
	runFake(h, b, "ran", "text.generate", nil, false)
	code, out := c.do("DELETE", "/control/v1/models/ran", nil)
	if code != 409 || errCode(out) != "model_in_use" ||
		out["error"].(map[string]any)["message"] != "org/ran is used by com.example.a, com.example.b; only a model no app uses can be deleted" {
		t.Fatalf("a model two apps ran: %d %v", code, out)
	}
	storeTimedModel(t, store, "unused", 10)
	if code, out := c.do("DELETE", "/control/v1/models/unused", nil); code != 200 || out["deleted"] != "unused" {
		t.Fatalf("a model no app uses: %d %v", code, out)
	}
}
