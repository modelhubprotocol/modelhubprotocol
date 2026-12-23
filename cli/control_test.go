package main

// The control interface ModelDock uses: a unix socket only it opens, with the
// clients, downloads, models (their tags, runs and failures per app), needs,
// disk use and events.

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

type controlT struct {
	t *testing.T
	c *http.Client
}

func setupControl(t *testing.T, hf *fakeHF) (hubT, controlT) {
	t.Helper()
	h := setupHub(t, hf)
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
	cs := &http.Server{Handler: h.srv.ControlHandler()}
	go func() { _ = cs.Serve(ln) }()
	t.Cleanup(func() { cs.Close() })
	c := &http.Client{Transport: &http.Transport{DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
		return (&net.Dialer{}).DialContext(ctx, "unix", sock)
	}}}
	return h, controlT{t, c}
}

func (c controlT) do(method, p string, body any) (int, map[string]any) {
	c.t.Helper()
	var b []byte
	if body != nil {
		b, _ = json.Marshal(body)
	}
	req, _ := http.NewRequest(method, "http://control"+p, bytes.NewReader(b))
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
	h := setupHub(t, newFakeHF())
	for _, p := range []string{"/control/v1/clients", "/control/v1/events", "/control/v1/needs", "/control/v1/models"} {
		if code, _ := h.do("GET", p, "", nil); code != 404 {
			t.Errorf("%s on the loopback port answered %d, want 404", p, code)
		}
	}
}

func TestControlAcceptReject(t *testing.T) {
	h, c := setupControl(t, newFakeHF())
	_, reg := h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": "com.example.notes", "name": "Notes", "tagline": "Notes, transcribed."})
	tok := reg["token"].(string)
	_, list := c.do("GET", "/control/v1/clients", nil)
	got := list["clients"].([]any)[0].(map[string]any)
	if got["id"] != "com.example.notes" || got["status"] != "pending" || got["tagline"] != "Notes, transcribed." {
		t.Fatalf("client as listed: %v", got)
	}
	if _, ok := got["token"]; ok {
		t.Fatalf("the control interface shows a token: %v", got)
	}
	for _, step := range []struct{ action, status string }{{"accept", "accepted"}, {"reject", "rejected"}, {"accept", "accepted"}} {
		code, out := c.do("POST", "/control/v1/clients/com.example.notes/"+step.action, nil)
		if code != 200 || out["status"] != step.status {
			t.Fatalf("%s: %d %v", step.action, code, out)
		}
		if _, me := h.do("GET", "/mhp/v1/clients/me", tok, nil); me["status"] != step.status {
			t.Fatalf("after %s the client sees %v", step.action, me)
		}
	}
	if code, _ := c.do("POST", "/control/v1/clients/nobody/accept", nil); code != 404 {
		t.Errorf("unknown client: %d", code)
	}
}

func readEvent(events <-chan [2]string, timeout time.Duration) (string, map[string]any, bool) {
	select {
	case e := <-events:
		var v map[string]any
		_ = json.Unmarshal([]byte(e[1]), &v)
		return e[0], v, true
	case <-time.After(timeout):
		return "", nil, false
	}
}

func openEvents(t *testing.T, c controlT) <-chan [2]string {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	req, _ := http.NewRequestWithContext(ctx, "GET", "http://control/control/v1/events", nil)
	resp, err := c.c.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	out := make(chan [2]string, 64)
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
	time.Sleep(50 * time.Millisecond) // subscribed once its headers arrive
	return out
}

func expectChanged(t *testing.T, events <-chan [2]string, what string) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		name, v, ok := readEvent(events, time.Until(deadline))
		if ok && name == "changed" && v["what"] == what {
			return
		}
	}
	t.Fatalf("no changed event for %s", what)
}

func TestControlEventOnEveryChange(t *testing.T) {
	useTestRuntime(t)
	h, c := setupControl(t, tinyHF())
	events := openEvents(t, c)
	h.do("POST", "/mhp/v1/clients", "", map[string]string{"id": "com.example.notes", "name": "Notes", "tagline": "Notes, transcribed."})
	expectChanged(t, events, "clients")
	c.do("POST", "/control/v1/clients/com.example.notes/accept", nil)
	expectChanged(t, events, "clients")
	tok := h.app("com.example.dl")
	h.do("POST", "/mhp/v1/models/resolve", tok, ask("https://huggingface.co/org/none", and("x")))
	expectChanged(t, events, "needs")
	h.download(tok, ask(tiny, and("chat")))
	expectChanged(t, events, "downloads")
	c.do("DELETE", "/control/v1/clients/com.example.notes", nil)
	expectChanged(t, events, "clients")
}

func TestDownloadJoinsTheRunningDownload(t *testing.T) {
	useTestRuntime(t)
	hf := tinyHF()
	hf.gate = make(chan struct{})
	h, c := setupControl(t, hf)
	a, b := h.app("com.example.a"), h.app("com.example.b")
	_, first := h.do("POST", "/mhp/v1/models/download", a, ask(tiny, and("chat")))
	code, second := h.do("POST", "/mhp/v1/models/download", b, ask(tiny, and("summarize")))
	if code != 202 || second["id"] != first["id"] {
		t.Fatalf("a second request joins the running download: %d %v", code, second)
	}
	_, list := c.do("GET", "/control/v1/downloads", nil)
	by := list["downloads"].([]any)[0].(map[string]any)["requested_by"].([]any)
	if len(by) != 2 {
		t.Fatalf("requested_by %v", by)
	}
	close(hf.gate)
	waitFor(t, "the download", func() bool {
		_, d := h.do("GET", "/mhp/v1/downloads/"+first["id"].(string), a, nil)
		return d["status"] == "done"
	})
	if twice, never := hf.sent("org/tiny"); len(twice) != 0 || len(never) != 1 || never[0] != "README.md" {
		t.Errorf("sent twice %v, never %v; want the model once", twice, never)
	}
	id := first["model_id"].(string)
	if got := strings.Join(sortedStrings(h.store.Tags(id)), ","); got != "chat,summarize" {
		t.Errorf("tags %s", got)
	}
}

// After a failed attempt, a retry, after a restart of the hub too, or a new
// request for the model downloads only what the attempt did not fetch: no
// byte is downloaded twice. The attempt fetches the file's first half and
// loses its connection there; nothing of it is in the store, its fetched
// bytes are kept; what comes next fetches the rest, and the kept bytes go
// when it is done.
func TestAfterAFailureOnlyWhatIsMissingIsDownloaded(t *testing.T) {
	for _, how := range []string{"retried", "retried after a restart of the hub", "asked for again", "asked for again at another commit"} {
		t.Run(how, func(t *testing.T) {
			useTestRuntime(t)
			hf := tinyHF()
			hf.stall, hf.stalled = make(chan struct{}), make(chan struct{})
			h, c := setupControl(t, hf)
			tok := h.app("a")
			_, job := h.do("POST", "/mhp/v1/models/download", tok, ask(tiny, and("chat")))
			id := job["id"].(string)
			<-hf.stalled
			close(hf.stall)
			waitFor(t, "the attempt to fail", func() bool {
				_, d := h.do("GET", "/mhp/v1/downloads/"+id, tok, nil)
				return d["status"] == "failed"
			})
			if ms, _ := h.store.Models(); len(ms) != 0 {
				t.Fatalf("a failed download left %v in the store", ms)
			}
			if got := leftovers(t, h.store); len(got) != 1 || got[0] != keptDir(h.store, id) {
				t.Fatalf("left %v, want only the download's kept bytes", got)
			}
			if _, never := hf.sent("org/tiny"); len(never) != 2 {
				t.Fatalf("the attempt sent all of the model")
			}
			next := id
			switch how {
			case "retried after a restart of the hub":
				// The hub's downloads as a restarted hub reads them, from disk.
				h.srv.dl = NewDownloader(h.store)
				fallthrough
			case "retried":
				if code, out := c.do("POST", "/control/v1/downloads/"+id+"/retry", nil); code != 200 || out["status"] != "running" {
					t.Fatalf("retry: %d %v", code, out)
				}
			case "asked for again at another commit":
				// The repository moved on: the failed download's bytes may be
				// another file's, and stay with it.
				h.srv.dl.mu.Lock()
				h.srv.dl.jobs[id].Model.Commit = strings.Repeat("cd", 20)
				h.srv.dl.mu.Unlock()
				code, out := h.do("POST", "/mhp/v1/models/download", h.app("b"), ask(tiny, and("chat")))
				if code != 202 {
					t.Fatalf("the new request: %d %v", code, out)
				}
				waitFor(t, "the download", func() bool {
					_, d := h.do("GET", "/mhp/v1/downloads/"+out["id"].(string), tok, nil)
					return d["status"] == "done"
				})
				if got := leftovers(t, h.store); len(got) != 1 || got[0] != keptDir(h.store, id) {
					t.Errorf("left %v, want the failed download's kept bytes", got)
				}
				return
			case "asked for again":
				code, out := h.do("POST", "/mhp/v1/models/download", h.app("b"), ask(tiny, and("chat")))
				if code != 202 {
					t.Fatalf("the new request: %d %v", code, out)
				}
				next = out["id"].(string)
			}
			waitFor(t, "the download", func() bool {
				_, d := h.do("GET", "/mhp/v1/downloads/"+next, tok, nil)
				return d["status"] == "done"
			})
			if twice, never := hf.sent("org/tiny"); len(twice) != 0 || len(never) != 1 || never[0] != "README.md" {
				t.Errorf("sent twice %v, never %v; want the model once", twice, never)
			}
			if got := leftovers(t, h.store); len(got) != 0 {
				t.Errorf("left %v", got)
			}
			ms, _ := h.store.Models()
			if len(ms) != 1 {
				t.Fatalf("stored %v", ms)
			}
			b, _ := os.ReadFile(filepath.Join(h.store.ModelDir(ms[0].ID), "tiny-q4.gguf"))
			if !bytes.Equal(b, hf.content("org/tiny", "tiny-q4.gguf")) {
				t.Error("the stored file is not the model's")
			}
		})
	}
}

// A cancelled download goes, its kept bytes with it: bytes still arriving
// write nothing, and nothing of it is left. It cannot be retried; a new
// request for the model fetches the model again.
func TestACancelledDownloadKeepsNothing(t *testing.T) {
	useTestRuntime(t)
	hf := tinyHF()
	hf.stall, hf.stalled = make(chan struct{}), make(chan struct{})
	h, c := setupControl(t, hf)
	tok := h.app("a")
	_, job := h.do("POST", "/mhp/v1/models/download", tok, ask(tiny, and("chat")))
	id := job["id"].(string)
	<-hf.stalled
	if code, out := c.do("POST", "/control/v1/downloads/"+id+"/cancel", nil); code != 200 || out["status"] != "cancelled" {
		t.Fatalf("cancel: %d %v", code, out)
	}
	if _, err := os.Stat(keptDir(h.store, id)); err == nil {
		t.Error("the cancelled download's kept bytes are still there")
	}
	close(hf.stall)
	waitFor(t, "nothing to be left", func() bool { return len(leftovers(t, h.store)) == 0 })
	if ms, _ := h.store.Models(); len(ms) != 0 {
		t.Fatalf("a cancelled download left %v", ms)
	}
	if code, out := c.do("POST", "/control/v1/downloads/"+id+"/retry", nil); code != 409 || errCode(out) != "not_retryable" {
		t.Errorf("retrying a cancelled download: %d %v, want 409 not_retryable", code, out)
	}
	_, out := h.do("POST", "/mhp/v1/models/download", tok, ask(tiny, and("chat")))
	waitFor(t, "the new download", func() bool {
		_, d := h.do("GET", "/mhp/v1/downloads/"+out["id"].(string), tok, nil)
		return d["status"] == "done"
	})
	if got := leftovers(t, h.store); len(got) != 0 {
		t.Errorf("left %v", got)
	}
	if code, _ := c.do("POST", "/control/v1/downloads/"+out["id"].(string)+"/retry", nil); code != 409 {
		t.Errorf("retrying a finished download: %d, want 409", code)
	}
}

func TestDownloadsAreKeptAcrossARestart(t *testing.T) {
	useTestRuntime(t)
	h := setupHub(t, tinyHF())
	tok := h.app("a")
	_, d := h.download(tok, ask(tiny, and("chat")))
	b, _ := os.ReadFile(filepath.Join(h.store.home, "downloads.json"))
	stale := strings.Replace(string(b), `"status": "done"`, `"status": "running"`, 1)
	restarted := filepath.Join(t.TempDir(), "home")
	shared := filepath.Join(t.TempDir(), "models")
	own := filepath.Join(restarted, "partial", "org--tiny@main.partial-abcd1234")
	other := filepath.Join(shared, "org--other@main.partial-ef567890") // another hub's, in the shared models folder
	_ = os.MkdirAll(own, 0o700)
	_ = os.MkdirAll(other, 0o700)
	_ = os.WriteFile(filepath.Join(restarted, "downloads.json"), []byte(stale), 0o600)
	s2, _ := NewStoreWithModels(restarted, shared)
	jobs := NewDownloader(s2).List()
	if len(jobs) != 1 || jobs[0].ID != d["id"] || jobs[0].Status != "failed" || jobs[0].Error == "" {
		t.Errorf("a download running when the hub stopped: %+v", jobs)
	}
	if _, err := os.Stat(own); !os.IsNotExist(err) {
		t.Errorf("this hub's unfinished download stays: %v", err)
	}
	if _, err := os.Stat(other); err != nil {
		t.Errorf("another hub's unfinished download in the shared models folder was removed: %v", err)
	}
}

// Hubs that share a models folder: a model is written there only once its
// download is finished, and each hub keeps its apps, usage, needs and
// downloads in its own home.
// Two hubs on one models folder: while one downloads a model, the other's
// request for it waits for that download and takes the model it put in place,
// with no second download.
func TestHubsSharingAModelsFolderNeverDownloadAModelTwice(t *testing.T) {
	useTestRuntime(t)
	hf := tinyHF()
	hf.gate = make(chan struct{})
	shared := filepath.Join(t.TempDir(), "models")
	first := setupHubIn(t, hf, shared)
	second := setupHubIn(t, hf, shared)
	a, b := first.app("a"), second.app("b")
	code, job := first.do("POST", "/mhp/v1/models/download", a, ask(tiny, and("chat")))
	if code != 202 {
		t.Fatalf("download: %d %v", code, job)
	}
	type answer struct {
		code int
		body map[string]any
	}
	later := make(chan answer, 1)
	go func() {
		code, body := second.do("POST", "/mhp/v1/models/download", b, ask(tiny, and("summarize")))
		later <- answer{code, body}
	}()
	select {
	case got := <-later:
		t.Fatalf("the other hub answered while the download runs: %d %v", got.code, got.body)
	case <-time.After(500 * time.Millisecond):
	}
	close(hf.gate)
	got := <-later
	if got.code != 202 || got.body["status"] != "done" || got.body["model_id"] != job["model_id"] {
		t.Errorf("the waiting request: %d %v, want the model the first download put in place", got.code, got.body)
	}
	if twice, never := hf.sent("org/tiny"); len(twice) != 0 || len(never) != 1 || never[0] != "README.md" {
		t.Errorf("sent twice %v, never %v; want the model once", twice, never)
	}
}

func TestASharedModelsFolderHoldsOnlyFinishedModels(t *testing.T) {
	useTestRuntime(t)
	hf := tinyHF()
	hf.gate = make(chan struct{})
	shared := filepath.Join(t.TempDir(), "models")
	h := setupHubIn(t, hf, shared)
	s := h.store
	tok := h.app("a")
	_, job := h.do("POST", "/mhp/v1/models/download", tok, ask(tiny, and("chat")))
	waitFor(t, "the attempt folder", func() bool {
		m, _ := filepath.Glob(filepath.Join(s.home, "partial", "*.partial-????????"))
		return len(m) == 1
	})
	if ents, _ := os.ReadDir(shared); len(ents) != 0 {
		t.Errorf("the shared folder holds %d entries while the download runs", len(ents))
	}
	close(hf.gate)
	waitFor(t, "the download", func() bool {
		_, d := h.do("GET", "/mhp/v1/downloads/"+job["id"].(string), tok, nil)
		return d["status"] == "done"
	})
	ents, _ := os.ReadDir(shared)
	if len(ents) != 1 || ents[0].Name() != job["model_id"] {
		t.Errorf("the shared folder holds %v, want the model alone", ents)
	}
	for _, f := range []string{"clients.json", "usage.json", "downloads.json"} {
		if _, err := os.Stat(filepath.Join(shared, f)); err == nil {
			t.Errorf("%s is in the shared models folder", f)
		}
	}
}

func TestControlModelsShowTagsRunsAndFailuresPerApp(t *testing.T) {
	useTestRuntime(t)
	h, c := setupControl(t, tinyHF())
	a, b := h.app("com.example.a"), h.app("com.example.b")
	_, d := h.download(a, ask(tiny, and("chat", "tools")))
	id := d["model_id"].(string)
	h.download(b, ask(tiny, and("summarize")))
	h.do("POST", "/mhp/v1/models/"+id+"/load", a, nil)
	h.raw("POST", "/mhp/v1/models/"+id+"/api/completion", a, []byte(`{}`))
	h.raw("POST", "/mhp/v1/models/"+id+"/api/completion", a, []byte(`{}`))
	h.raw("GET", "/mhp/v1/models/"+id+"/api/slots", b, nil)

	_, out := c.do("GET", "/control/v1/models", nil)
	m := out["models"].([]any)[0].(map[string]any)
	if got := len(m["capabilities"].([]any)); got != 3 {
		t.Errorf("capabilities %v", m["capabilities"])
	}
	if m["size_bytes"].(float64) <= 0 {
		t.Errorf("size %v", m["size_bytes"])
	}
	used := m["used_by"].([]any)
	if len(used) != 2 {
		t.Fatalf("used_by %v", used)
	}
	ua, ub := used[0].(map[string]any), used[1].(map[string]any)
	if ua["client_name"] != "App com.example.a" || len(ua["capabilities"].([]any)) != 2 ||
		ua["runs"].(map[string]any)["POST /completion"].(map[string]any)["count"] != 2.0 {
		t.Errorf("app a: %v", ua)
	}
	f := ub["failures"].(map[string]any)
	if f["count"] != 1.0 || f["errors"].([]any)[0].(map[string]any)["code"] != "call_not_allowed" {
		t.Errorf("app b's failures: %v", f)
	}
}

func TestControlNeedsAreTheURLAndCombinationNothingServed(t *testing.T) {
	h, c := setupControl(t, tinyHF())
	a := h.app("com.example.a")
	for i := 0; i < 3; i++ {
		h.do("POST", "/mhp/v1/models/resolve", a, ask(tiny, and("chat", "vision"), and("ocr")))
	}
	_, out := c.do("GET", "/control/v1/needs", nil)
	n := out["needs"].([]any)[0].(map[string]any)
	caps, _ := json.Marshal(n["capabilities"])
	if n["client_name"] != "App com.example.a" || n["url"] != tiny || string(caps) != `[["chat","vision"],["ocr"]]` || n["count"] != 3.0 {
		t.Errorf("need %v", n)
	}
}

func TestControlDeleteModel(t *testing.T) {
	useTestRuntime(t)
	hf := tinyHF()
	h, c := setupControl(t, hf)
	a := h.app("a")
	_, d := h.download(a, ask(tiny, and("chat")))
	id := d["model_id"].(string)
	h.do("POST", "/mhp/v1/models/"+id+"/load", a, nil)
	if code, out := c.do("DELETE", "/control/v1/models/"+id, nil); code != 200 || out["deleted"] != id {
		t.Fatalf("delete: %d %v", code, out)
	}
	if _, err := os.Stat(h.store.ModelDir(id)); !os.IsNotExist(err) {
		t.Errorf("the model's folder stays: %v", err)
	}
	if u, _ := h.store.Usage(id); len(u) != 0 {
		t.Errorf("its usage stays: %v", u)
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/completion", a, map[string]any{}); code != 404 || errCode(out) != "model_not_found" {
		t.Errorf("a call to the deleted model: %d %v", code, out)
	}
	// A model whose download is running is not deleted: the error says the
	// download is in progress and can be cancelled.
	gate := make(chan struct{})
	hf.gate = gate
	var once sync.Once
	t.Cleanup(func() { once.Do(func() { close(gate) }) })
	_, run := h.do("POST", "/mhp/v1/models/download", a, ask(tiny, and("chat")))
	code, out := c.do("DELETE", "/control/v1/models/"+run["model_id"].(string), nil)
	if msg, _ := out["error"].(map[string]any)["message"].(string); code != 409 || errCode(out) != "download_running" ||
		!strings.Contains(msg, "in progress") || !strings.Contains(msg, "cancel") {
		t.Errorf("delete during its download: %d %v", code, out)
	}
	once.Do(func() { close(gate) })
	waitFor(t, "the download", func() bool {
		_, d := h.do("GET", "/mhp/v1/downloads/"+run["id"].(string), a, nil)
		return d["status"] == "done"
	})
}

// A request for a stored model is answered with a download already done,
// which the hub keeps no record of: however often apps ask, downloads.json
// and the downloads list do not grow, and the answer's id still reports it.
func TestRequestsForAStoredModelKeepNoRecords(t *testing.T) {
	useTestRuntime(t)
	h, c := setupControl(t, tinyHF())
	a := h.app("a")
	_, d := h.download(a, ask(tiny, and("chat")))
	if d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	before, _ := os.ReadFile(filepath.Join(h.store.home, "downloads.json"))
	_, list := c.do("GET", "/control/v1/downloads", nil)
	for i := 0; i < 50; i++ {
		code, out := h.do("POST", "/mhp/v1/models/download", a, ask(tiny, and("chat")))
		if out["status"] != "done" || out["model_id"] != d["model_id"] {
			t.Fatalf("request %d: %d %v", i, code, out)
		}
		if i == 0 {
			code, got := h.do("GET", "/mhp/v1/downloads/"+out["id"].(string), a, nil)
			if code != 200 || got["status"] != "done" || got["model_id"] != d["model_id"] || got["bytes_total"] != out["bytes_total"] {
				t.Errorf("the answer's id: %d %v", code, got)
			}
		}
	}
	after, _ := os.ReadFile(filepath.Join(h.store.home, "downloads.json"))
	if !bytes.Equal(before, after) {
		t.Errorf("downloads.json grew from %d to %d bytes", len(before), len(after))
	}
	if _, again := c.do("GET", "/control/v1/downloads", nil); fmt.Sprint(again) != fmt.Sprint(list) {
		t.Errorf("the downloads list changed: %v, then %v", list, again)
	}
	if code, _ := h.do("GET", "/mhp/v1/downloads/done-..%2Fvictim", a, nil); code != 404 {
		t.Errorf("a done- id that names no stored model: %d", code)
	}
}

// An id that is not a stored model's own name names no model: a path out of
// the models folder, a link, or a folder whose model.json gives another id is
// refused by delete, load and api, and nothing outside is touched.
func TestModelIdsAreOnlyStoredModelsNames(t *testing.T) {
	useTestRuntime(t)
	h, c := setupControl(t, tinyHF())
	a := h.app("a")
	_, d := h.download(a, ask(tiny, and("chat")))
	real := d["model_id"].(string)
	// A folder beside the models folder that looks like a model, a link to
	// a stored model, and a copy of one under another name.
	outside := filepath.Join(filepath.Dir(h.store.models), "victim")
	if err := os.MkdirAll(outside, 0o700); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(filepath.Join(h.store.ModelDir(real), "model.json"))
	for _, dir := range []string{outside, filepath.Join(h.store.models, "renamed")} {
		_ = os.MkdirAll(dir, 0o700)
		if err := os.WriteFile(filepath.Join(dir, "model.json"), b, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink(h.store.ModelDir(real), filepath.Join(h.store.models, "linked")); err != nil {
		t.Fatal(err)
	}
	// A bare .. never reaches the hub's handlers (the router cleans the
	// path), so the store is asked directly too.
	for _, id := range []string{"..", ".", "", "../victim", "a/b", "linked", "renamed"} {
		if _, err := h.store.Model(id); err == nil {
			t.Errorf("the store took %q as a model's name", id)
		}
	}
	ids := []string{"..%2Fvictim", "%2E%2E", "renamed", "linked", real + "%2F..", "a%5Cb"}
	for _, id := range ids {
		if code, out := c.do("DELETE", "/control/v1/models/"+id, nil); code != 404 || errCode(out) != "model_not_found" {
			t.Errorf("delete %s: %d %v", id, code, out)
		}
		if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", a, nil); code != 404 || errCode(out) != "model_not_found" {
			t.Errorf("load %s: %d %v", id, code, out)
		}
		if code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/completion", a, map[string]any{}); code != 404 || errCode(out) != "model_not_found" {
			t.Errorf("api %s: %d %v", id, code, out)
		}
	}
	for _, p := range []string{outside, h.store.ModelDir(real), filepath.Join(h.store.models, "renamed")} {
		if _, err := os.Stat(filepath.Join(p, "model.json")); err != nil {
			t.Errorf("%s was touched: %v", p, err)
		}
	}
	if code, _ := h.do("POST", "/mhp/v1/models/"+real+"/load", a, nil); code != 200 {
		t.Errorf("the stored model by its own name: %d", code)
	}
}

func TestControlRemoveApp(t *testing.T) {
	useTestRuntime(t)
	h, c := setupControl(t, tinyHF())
	gone, stays := h.app("com.example.gone"), h.app("com.example.stays")
	_, d := h.download(gone, ask(tiny, and("chat")))
	h.download(stays, ask(tiny, and("summarize")))
	h.do("POST", "/mhp/v1/models/resolve", gone, ask("https://huggingface.co/org/none", and("x")))
	h.do("POST", "/mhp/v1/models/resolve", stays, ask("https://huggingface.co/org/none", and("x")))
	if code, out := c.do("DELETE", "/control/v1/clients/com.example.gone", nil); code != 200 || out["removed"] != "com.example.gone" {
		t.Fatalf("remove: %d %v", code, out)
	}
	if code, out := h.do("GET", "/mhp/v1/clients/me", gone, nil); code != 401 || errCode(out) != "not_registered" {
		t.Errorf("the removed app's token: %d %v", code, out)
	}
	id := d["model_id"].(string)
	u, _ := h.store.Usage(id)
	if u["com.example.gone"] != nil || u["com.example.stays"] == nil {
		t.Errorf("usage after the removal: %+v", u)
	}
	if got := strings.Join(h.store.Tags(id), ","); got != "summarize" {
		t.Errorf("tags after the removal: %s, want only the remaining app's", got)
	}
	needs, _ := h.store.Needs()
	if len(needs) != 1 || needs[0].ClientID != "com.example.stays" {
		t.Errorf("needs %+v", needs)
	}
}

func TestClientsNeverSeeOtherClientsUse(t *testing.T) {
	useTestRuntime(t)
	h := setupHub(t, tinyHF())
	a, b := h.app("com.example.a"), h.app("com.example.b")
	_, d := h.download(a, ask(tiny, and("chat")))
	_, res := h.do("POST", "/mhp/v1/models/resolve", b, ask(tiny, and("x")))
	_, prog := h.do("GET", "/mhp/v1/downloads/"+d["id"].(string), b, nil)
	for what, v := range map[string]any{"resolve": res, "progress": prog} {
		raw, _ := json.Marshal(v)
		if strings.Contains(string(raw), "com.example.a") || strings.Contains(string(raw), "requested_by") {
			t.Errorf("%s shows another client's use: %s", what, raw)
		}
	}
}

func TestOnnxTelemetryIsOff(t *testing.T) {
	t.Setenv("ORT_DISABLE_TELEMETRY", "0")
	t.Setenv("MHP_ONNXRUNTIME_LIB", "/nonexistent/libonnxruntime.dylib")
	_ = (&onnxRuntime{}).init()
	if got := os.Getenv("ORT_DISABLE_TELEMETRY"); got != "1" {
		t.Errorf("ORT_DISABLE_TELEMETRY = %q after init, want 1", got)
	}
}

// recheckRuntime is the test runtime with the ways its check finds to load
// a model set by the test, or a check that fails.
type recheckRuntime struct {
	testRuntime
	loaders []string
	fail    bool
	dirs    []string
}

func (r *recheckRuntime) Check(ctx context.Context, dir string, m *Model) ([]string, error) {
	if _, err := r.testRuntime.Check(ctx, dir, m); err != nil {
		return nil, err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.dirs = append(r.dirs, dir)
	if r.fail {
		return nil, &runtimeError{"the runtime does not load the model"}
	}
	return r.loaders, nil
}

// The hub runs its check again on a stored model's own files, in the
// model's folder, downloading nothing, and stores the ways the runtime
// loads it now; a check that fails changes nothing; an id that is not a
// stored model's name is refused.
func TestARecheckRunsOnAStoredModelsOwnFiles(t *testing.T) {
	rt := &recheckRuntime{loaders: []string{"A"}}
	old := runtimes["gguf"]
	runtimes["gguf"] = rt
	t.Cleanup(func() { runtimes["gguf"] = old })
	hf := tinyHF()
	h, c := setupControl(t, hf)
	_, d := h.download(h.app("a"), ask(tiny, and("chat")))
	id := d["model_id"].(string)
	sent := hf.bytesSent("org/tiny")
	requests := hf.served.Load()

	rt.mu.Lock()
	rt.loaders, rt.dirs = []string{"A", "B"}, nil
	rt.mu.Unlock()
	code, out := c.do("POST", "/control/v1/models/"+id+"/check", nil)
	if code != 200 || fmt.Sprint(out["loaders"]) != "[A B]" {
		t.Fatalf("recheck: %d %v", code, out)
	}
	if m, _ := h.store.Model(id); m == nil || strings.Join(m.Loaders, ",") != "A,B" {
		t.Errorf("stored loaders %v, want A,B", m)
	}
	if len(rt.dirs) != 1 || rt.dirs[0] != h.store.ModelDir(id) {
		t.Errorf("checked %v, want the model's folder", rt.dirs)
	}
	if hf.bytesSent("org/tiny") != sent || hf.served.Load() != requests {
		t.Error("a recheck asked Hugging Face for something")
	}

	rt.mu.Lock()
	rt.fail = true
	rt.mu.Unlock()
	if code, out := c.do("POST", "/control/v1/models/"+id+"/check", nil); code != 422 || errCode(out) != "load_failed" {
		t.Errorf("a failing recheck: %d %v", code, out)
	}
	if m, _ := h.store.Model(id); m == nil || strings.Join(m.Loaders, ",") != "A,B" {
		t.Errorf("a failing recheck changed the record: %v", m)
	}
	for _, bad := range []string{"org--none@main", "..%2Fvictim", "%2E%2E"} {
		if code, out := c.do("POST", "/control/v1/models/"+bad+"/check", nil); code != 404 || errCode(out) != "model_not_found" {
			t.Errorf("recheck of %s: %d %v", bad, code, out)
		}
	}
}

// When the hub stops mid-download, every byte that arrived is kept, the
// ones on their way included: the download fails, with the reason, and
// after a restart its retry fetches nothing twice. The stop comes as the
// fake Hugging Face sends the file's first half, before the hub has read it.
func TestAHubStoppingKeepsEveryByteThatArrived(t *testing.T) {
	for i := 0; i < 10; i++ {
		t.Run(fmt.Sprint(i), func(t *testing.T) {
			useTestRuntime(t)
			hf := tinyHF()
			hf.stall, hf.stalled = make(chan struct{}), make(chan struct{})
			h, c := setupControl(t, hf)
			tok := h.app("a")
			_, job := h.do("POST", "/mhp/v1/models/download", tok, ask(tiny, and("chat")))
			id := job["id"].(string)
			<-hf.stalled
			h.srv.dl.Stop()
			_, d := h.do("GET", "/mhp/v1/downloads/"+id, tok, nil)
			if d["status"] != "failed" || d["error"] != "the hub stopped during the download" {
				t.Fatalf("after the stop: %v", d)
			}
			// The hub restarts: it reads its downloads and kept bytes from disk.
			h.srv.dl = NewDownloader(h.store)
			if code, out := c.do("POST", "/control/v1/downloads/"+id+"/retry", nil); code != 200 {
				t.Fatalf("retry: %d %v", code, out)
			}
			waitFor(t, "the retried download", func() bool {
				_, d := h.do("GET", "/mhp/v1/downloads/"+id, tok, nil)
				return d["status"] == "done"
			})
			if twice, never := hf.sent("org/tiny"); len(twice) != 0 || len(never) != 1 || never[0] != "README.md" {
				t.Errorf("sent twice %v, never %v; want the model once", twice, never)
			}
			if got := leftovers(t, h.store); len(got) != 0 {
				t.Errorf("left %v", got)
			}
		})
	}
}
