package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// controlT talks HTTP to a hub's control socket.
type controlT struct {
	t *testing.T
	c *http.Client
}

// setupControl runs a hub (as setupHF does) and its control interface on a
// unix socket made by listenControl.
func setupControl(t *testing.T, fake *fakeHF) (hubT, *Store, controlT, *Server) {
	t.Helper()
	h, store := setupHF(t, fake)
	srv := h.srv
	// A short path: unix socket paths are limited to about 100 bytes.
	dir, err := os.MkdirTemp("", "mhpc")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })
	sock := filepath.Join(dir, "control.sock")
	ln, err := listenControl(sock)
	if err != nil {
		t.Fatal(err)
	}
	cs := &http.Server{Handler: srv.ControlHandler()}
	go func() { _ = cs.Serve(ln) }()
	t.Cleanup(func() { cs.Close() })
	c := &http.Client{Transport: &http.Transport{DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
		return (&net.Dialer{}).DialContext(ctx, "unix", sock)
	}}}
	return h, store, controlT{t, c}, srv
}

func (c controlT) do(method, path string, body any) (int, map[string]any) {
	c.t.Helper()
	var b []byte
	if body != nil {
		b, _ = json.Marshal(body)
	}
	req, _ := http.NewRequest(method, "http://control"+path, bytes.NewReader(b))
	resp, err := c.c.Do(req)
	if err != nil {
		c.t.Fatal(err)
	}
	defer resp.Body.Close()
	var out map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&out)
	return resp.StatusCode, out
}

func TestControlSocketIsPrivate(t *testing.T) {
	dir, err := os.MkdirTemp("", "mhpc")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	sock := filepath.Join(dir, "sub", "control.sock")
	ln, err := listenControl(sock)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	fi, err := os.Stat(sock)
	if err != nil || fi.Mode()&os.ModeSocket == 0 || fi.Mode().Perm() != 0o600 {
		t.Fatalf("control socket: %v %v, want a socket with mode 0600", fi.Mode(), err)
	}
	if di, _ := os.Stat(filepath.Dir(sock)); di.Mode().Perm() != 0o700 {
		t.Fatalf("its directory has mode %v, want 0700", di.Mode().Perm())
	}
}

func TestControlIsNotOnTheLoopbackPort(t *testing.T) {
	h, _ := setup(t, nil)
	for _, p := range []string{"/control/v1/clients", "/control/v1/events"} {
		if code, _ := h.do("GET", p, "", nil); code != 404 {
			t.Fatalf("%s on the loopback port answered %d, want 404", p, code)
		}
	}
	if code, _ := h.do("POST", "/control/v1/clients/x/accept", "", nil); code != 404 {
		t.Fatalf("accept on the loopback port answered %d, want 404", code)
	}
}

func TestControlAcceptReject(t *testing.T) {
	h, _, c, _ := setupControl(t, &fakeHF{})
	_, reg := h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": "com.example.notes", "name": "Notes", "reason": "Transcribes notes."})
	tok := reg["token"].(string)

	_, list := c.do("GET", "/control/v1/clients", nil)
	cs := list["clients"].([]any)
	if len(cs) != 1 {
		t.Fatalf("clients: %v", list)
	}
	got := cs[0].(map[string]any)
	if got["id"] != "com.example.notes" || got["status"] != "pending" || got["reason"] != "Transcribes notes." || got["created_at"] == nil {
		t.Fatalf("client as listed: %v", got)
	}
	if _, ok := got["token"]; ok {
		t.Fatalf("the control interface must never show a token: %v", got)
	}
	if _, ok := got["accepted_at"]; ok {
		t.Fatalf("a pending client has no accepted_at: %v", got)
	}

	for _, step := range []struct{ action, status string }{
		{"accept", "accepted"}, {"reject", "rejected"}, {"accept", "accepted"},
	} {
		code, out := c.do("POST", "/control/v1/clients/com.example.notes/"+step.action, nil)
		if code != 200 || out["status"] != step.status {
			t.Fatalf("%s: %d %v", step.action, code, out)
		}
		if _, me := h.do("GET", "/mhp/v1/clients/me", tok, nil); me["status"] != step.status {
			t.Fatalf("after %s the client sees %v", step.action, me)
		}
		if step.action == "accept" && out["accepted_at"] == nil {
			t.Fatalf("an accepted client shows when it was accepted: %v", out)
		}
	}
	if code, _ := c.do("POST", "/control/v1/clients/nobody/accept", nil); code != 404 {
		t.Fatalf("unknown client: %d", code)
	}
	if code, _ := c.do("POST", "/control/v1/clients/com.example.notes/revoke", nil); code != 404 {
		t.Fatalf("revoke is not a control action: %d", code)
	}
	if code, _ := c.do("POST", "/control/v1/clients/com.example.notes/delete", nil); code != 404 {
		t.Fatalf("unknown action: %d", code)
	}
}

// readEvent reads the next server-sent event, or fails after the timeout.
func readEvent(t *testing.T, events <-chan [2]string, timeout time.Duration) (string, map[string]any, bool) {
	t.Helper()
	select {
	case e := <-events:
		var v map[string]any
		_ = json.Unmarshal([]byte(e[1]), &v)
		return e[0], v, true
	case <-time.After(timeout):
		return "", nil, false
	}
}

// openEvents opens the control event stream and delivers its events.
func openEvents(t *testing.T, c controlT) <-chan [2]string {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	req, _ := http.NewRequestWithContext(ctx, "GET", "http://control/control/v1/events", nil)
	resp, err := c.c.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("events content type %q", resp.Header.Get("Content-Type"))
	}
	out := make(chan [2]string, 16)
	go func() {
		defer resp.Body.Close()
		sc := bufio.NewScanner(resp.Body)
		var name string
		for sc.Scan() {
			line := sc.Text()
			switch {
			case strings.HasPrefix(line, "event: "):
				name = strings.TrimPrefix(line, "event: ")
			case strings.HasPrefix(line, "data: "):
				out <- [2]string{name, strings.TrimPrefix(line, "data: ")}
			}
		}
	}()
	return out
}

func TestControlEventWhenAClientRegisters(t *testing.T) {
	h, _, c, _ := setupControl(t, &fakeHF{})
	events := openEvents(t, c)
	time.Sleep(50 * time.Millisecond) // the stream is subscribed once its headers arrive
	h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": "com.example.notes", "name": "Notes", "reason": "Transcribes notes."})
	name, v, ok := readEvent(t, events, 2*time.Second)
	for ok && name == "changed" { // the client list changed too
		name, v, ok = readEvent(t, events, 2*time.Second)
	}
	if !ok || name != "client_registered" || v["id"] != "com.example.notes" || v["name"] != "Notes" || v["status"] != "pending" {
		t.Fatalf("event: %q %v %v", name, v, ok)
	}
	if _, has := v["token"]; has {
		t.Fatalf("an event must never carry a token: %v", v)
	}
	// Registering again returns the same client; it is not a new registration.
	h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": "com.example.notes", "name": "Notes"})
	if name, v, ok := readEvent(t, events, 300*time.Millisecond); ok {
		t.Fatalf("a repeated registration sent %q %v", name, v)
	}
}

// A hub UI updates on events, never on a timer: every change to the clients,
// the models or the downloads is a "changed" event naming what changed.
func TestControlEventOnEveryChange(t *testing.T) {
	h, store, c, _ := setupControl(t, &fakeHF{})
	events := openEvents(t, c)
	time.Sleep(50 * time.Millisecond)
	expect := func(what string) {
		t.Helper()
		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			name, v, ok := readEvent(t, events, time.Until(deadline))
			if ok && name == "changed" && v["what"] == what {
				return
			}
		}
		t.Fatalf("no changed event for %s", what)
	}
	h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": "com.example.notes", "name": "Notes"})
	expect("clients")
	c.do("POST", "/control/v1/clients/com.example.notes/accept", nil)
	expect("clients")
	tok := acceptedAs(t, h, store, "com.example.downloader")
	h.do("POST", "/mhp/v1/models/download", tok, map[string]any{"source": "huggingface", "repo": "org/missing",
		"capabilities": []string{"text.generate"}, "files": []string{"model.gguf"}})
	expect("downloads")
	c.do("DELETE", "/control/v1/clients/com.example.notes", nil)
	expect("clients")
}
