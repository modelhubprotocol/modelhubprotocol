package main

import (
	"testing"
	"time"
)

func TestControlRemoveApp(t *testing.T) {
	h, store, c, _ := setupControl(t, &fakeHF{})
	events := openEvents(t, c)
	time.Sleep(50 * time.Millisecond)
	_, reg := h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": "com.example.gone", "name": "Gone", "reason": "Will be removed."})
	oldToken := reg["token"].(string)
	if _, _, ok := readEvent(t, events, 2*time.Second); !ok {
		t.Fatal("no event for the first registration")
	}
	c.do("POST", "/control/v1/clients/com.example.gone/accept", nil)
	other := acceptedAs(t, h, store, "com.example.stays")
	readEvent(t, events, 2*time.Second)
	storeTimedModel(t, store, "timed", 10)
	runFake(h, oldToken, "timed", "text.generate", nil, false)
	runFake(h, other, "timed", "text.generate", nil, false)
	h.do("POST", "/mhp/v1/models/resolve", oldToken, map[string]any{"capability": "speech.diarize"})
	h.do("POST", "/mhp/v1/models/resolve", other, map[string]any{"capability": "speech.diarize"})
	h.do("POST", "/mhp/v1/models/timed/test", oldToken, map[string]any{"suite": map[string]any{"name": "s", "capability": "text.generate",
		"cases": []any{map[string]any{"input": map[string]any{}, "expect": map[string]any{"type": "contains", "reference": "ok"}}}}})

	code, out := c.do("DELETE", "/control/v1/clients/com.example.gone", nil)
	if code != 200 || out["removed"] != "com.example.gone" {
		t.Fatalf("remove: %d %v", code, out)
	}
	// Its registration and token are gone.
	_, list := c.do("GET", "/control/v1/clients", nil)
	for _, cl := range list["clients"].([]any) {
		if cl.(map[string]any)["id"] == "com.example.gone" {
			t.Fatalf("a removed app must not be listed: %v", list)
		}
	}
	if code, out := h.do("GET", "/mhp/v1/clients/me", oldToken, nil); code != 401 || errCode(out) != "not_registered" {
		t.Fatalf("the removed app's token: %d %v", code, out)
	}
	// Its usage records are gone; the model and the other app's records stay.
	u, _ := store.Usage("timed")
	if u["com.example.gone"] != nil || u["com.example.stays"] == nil || u["com.example.stays"].Runs["text.generate"].Count != 1 {
		t.Fatalf("usage after the removal: %+v", u)
	}
	if _, err := store.Model("timed"); err != nil {
		t.Fatalf("the model it used must stay: %v", err)
	}
	needs, _ := store.Needs()
	if len(needs) != 1 || needs[0].ClientID != "com.example.stays" {
		t.Fatalf("only the other app's need may stay: %+v", needs)
	}

	// It comes back: a new registration, a new token, waiting for acceptance.
	_, back := h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": "com.example.gone", "name": "Gone"})
	if back["status"] != "pending" || back["token"] == oldToken {
		t.Fatalf("a removed app that comes back registers as new: %v", back)
	}
	name, v, ok := readEvent(t, events, 2*time.Second)
	// Skip the change events and earlier registrations still queued.
	for ok && (name == "changed" || (name == "client_registered" && v["id"] != "com.example.gone")) {
		name, v, ok = readEvent(t, events, 2*time.Second)
	}
	if !ok || name != "client_registered" || v["id"] != "com.example.gone" {
		t.Fatalf("its return is a new registration event: %q %v %v", name, v, ok)
	}
	if code, out := h.do("POST", "/mhp/v1/models/resolve", back["token"].(string), map[string]any{"capability": "text.generate"}); code != 403 || errCode(out) != "not_accepted" {
		t.Fatalf("it must wait for acceptance: %d %v", code, out)
	}
	if ft, _ := store.FitTestResult("timed", "com.example.gone", "any"); ft != nil {
		t.Fatalf("its fit tests are gone: %+v", ft)
	}
	if u, _ := store.Usage("timed"); u["com.example.gone"] != nil {
		t.Fatalf("the returning app starts with no records: %+v", u["com.example.gone"])
	}

	if code, _ := c.do("DELETE", "/control/v1/clients/nobody", nil); code != 404 {
		t.Fatalf("removing an unknown app: %d", code)
	}
	if code, _ := h.do("DELETE", "/control/v1/clients/com.example.gone", "", nil); code != 404 && code != 405 {
		t.Fatalf("remove on the loopback port answered %d", code)
	}
}
