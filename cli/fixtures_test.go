package main

// Test fixtures: a fake Hugging Face (files built in memory by the tests), an
// in-process hub on it or on Hugging Face itself, and helpers to talk to the
// hub as an app.

import (
	"bytes"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

// fakeHF serves Hugging Face's listing, tree and file calls for repositories
// at their revision "main" (and any revision named in revisions).
type fakeHF struct {
	mu    sync.Mutex
	files map[string][]byte // "org/name/path" -> content
	// gated repositories ask for a license.
	gated map[string]bool
	// wrongSum lists files whose published checksum is not their content's.
	wrongSum map[string]bool
	// full counts whole-file downloads, ranges ranged ones, by "org/name/path".
	full, ranges map[string]int
	// times counts how often each byte of each file was sent, by
	// "org/name/path".
	times map[string][]int
	// gate, when set, holds every request that reaches past a file's first
	// gateFrom bytes until it is closed: the download's requests, never the
	// check's, which reads a file's start.
	gate chan struct{}
	// stall, when set, makes the first range request that reaches past a
	// file's stallAt bytes send those bytes, then wait until stall is closed
	// or the request ends, and end with the rest unsent: an attempt that
	// fetched part of the file and was cancelled or failed. stalled is
	// closed when the first part is sent.
	stall, stalled chan struct{}
	stallOnce      sync.Once
	served         atomic.Int64
}

const stallAt = 512 << 10

func newFakeHF() *fakeHF {
	return &fakeHF{files: map[string][]byte{}, gated: map[string]bool{},
		wrongSum: map[string]bool{}, full: map[string]int{}, ranges: map[string]int{}, times: map[string][]int{}}
}

func (f *fakeHF) add(repo, p string, b []byte) *fakeHF {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.files[repo+"/"+p] = b
	return f
}

type fakeFile struct {
	path string
	size int64
	open func() (io.ReadSeekCloser, error)
}

type nopCloser struct{ io.ReadSeeker }

func (nopCloser) Close() error { return nil }

// list is the repository's files, sorted.
func (f *fakeHF) list(repo string) []fakeFile {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []fakeFile
	for k, b := range f.files {
		if strings.HasPrefix(k, repo+"/") {
			b := b
			out = append(out, fakeFile{strings.TrimPrefix(k, repo+"/"), int64(len(b)),
				func() (io.ReadSeekCloser, error) { return nopCloser{bytes.NewReader(b)}, nil }})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].path < out[j].path })
	return out
}

func (f *fakeHF) has(repo string) bool { return len(f.list(repo)) > 0 }

// isLFS is how the fake splits files between Git LFS (SHA-256) and Git (blob SHA-1).
func isLFS(p string, size int64) bool {
	switch strings.ToLower(path.Ext(p)) {
	case ".gguf", ".onnx", ".safetensors", ".bin", ".mlmodel", ".pt", ".ckpt", ".pth":
		return true
	}
	return size >= 1<<20
}

// sums are the file's SHA-256 and Git blob SHA-1.
func sums(ff fakeFile) (string, string) {
	r, err := ff.open()
	if err != nil {
		return "", ""
	}
	defer r.Close()
	h256, h1 := sha256.New(), sha1.New()
	fmt.Fprintf(h1, "blob %d\x00", ff.size)
	_, _ = io.Copy(io.MultiWriter(h256, h1), r)
	return hex.EncodeToString(h256.Sum(nil)), hex.EncodeToString(h1.Sum(nil))
}

func (f *fakeHF) entry(repo string, ff fakeFile) map[string]any {
	s256, s1 := sums(ff)
	f.mu.Lock()
	wrong := f.wrongSum[repo+"/"+ff.path]
	f.mu.Unlock()
	if wrong {
		s256, s1 = strings.Repeat("0", 64), strings.Repeat("0", 40)
	}
	e := map[string]any{"rfilename": ff.path, "path": ff.path, "type": "file", "size": ff.size, "blobId": s1, "oid": s1}
	if isLFS(ff.path, ff.size) {
		e["lfs"] = map[string]any{"sha256": s256, "oid": s256, "size": ff.size}
	}
	return e
}

func (f *fakeHF) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	p := r.URL.Path
	if rest, ok := strings.CutPrefix(p, "/api/models/"); ok {
		seg := strings.SplitN(rest, "/", 5) // org, name, revision|tree, rev, path
		if len(seg) < 4 {
			http.NotFound(w, r)
			return
		}
		repo := seg[0] + "/" + seg[1]
		if !f.has(repo) {
			http.Error(w, `{"error":"Repository not found"}`, 404)
			return
		}
		f.mu.Lock()
		gated := f.gated[repo]
		f.mu.Unlock()
		switch seg[2] {
		case "revision":
			var sib []map[string]any
			for _, ff := range f.list(repo) {
				sib = append(sib, f.entry(repo, ff))
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"sha": strings.Repeat("ab", 20), "gated": gated, "siblings": sib})
		case "tree":
			dir := ""
			if len(seg) == 5 {
				dir = strings.Trim(seg[4], "/")
			}
			items := []map[string]any{}
			seen := map[string]bool{}
			for _, ff := range f.list(repo) {
				rel := ff.path
				if dir != "" {
					if !strings.HasPrefix(rel, dir+"/") {
						continue
					}
					rel = strings.TrimPrefix(rel, dir+"/")
				}
				if i := strings.Index(rel, "/"); i >= 0 {
					sub := path.Join(dir, rel[:i])
					if !seen[sub] {
						seen[sub] = true
						items = append(items, map[string]any{"type": "directory", "path": sub, "oid": "0", "size": 0})
					}
					continue
				}
				items = append(items, f.entry(repo, ff))
			}
			_ = json.NewEncoder(w).Encode(items)
		default:
			http.NotFound(w, r)
		}
		return
	}
	// /{org}/{name}/resolve/{rev}/{path}
	seg := strings.SplitN(strings.TrimPrefix(p, "/"), "/", 5)
	if len(seg) < 5 || seg[2] != "resolve" {
		http.NotFound(w, r)
		return
	}
	repo, fp := seg[0]+"/"+seg[1], seg[4]
	var ff *fakeFile
	for _, x := range f.list(repo) {
		if x.path == fp {
			x := x
			ff = &x
		}
	}
	if ff == nil {
		http.NotFound(w, r)
		return
	}
	rd, err := ff.open()
	if err != nil {
		http.Error(w, err.Error(), 500)
		return
	}
	defer rd.Close()
	f.served.Add(1)
	end := ff.size
	if rg := r.Header.Get("Range"); rg != "" {
		var a, b int64
		if _, err := fmt.Sscanf(rg, "bytes=%d-%d", &a, &b); err == nil {
			end = b + 1
		}
	}
	if f.gate != nil && end > gateFrom {
		select {
		case <-f.gate:
		case <-r.Context().Done():
			return
		}
	}
	if rg := r.Header.Get("Range"); rg != "" {
		f.mu.Lock()
		f.ranges[repo+"/"+fp]++
		f.mu.Unlock()
		var a, b int64
		if _, err := fmt.Sscanf(rg, "bytes=%d-%d", &a, &b); err != nil || a > b || b >= ff.size {
			http.Error(w, "bad range", 416)
			return
		}
		_, _ = rd.Seek(a, io.SeekStart)
		w.Header().Set("Content-Length", strconv.FormatInt(b-a+1, 10))
		w.WriteHeader(206)
		stall := false
		if f.stall != nil && a < stallAt && b >= stallAt {
			f.stallOnce.Do(func() { stall = true })
		}
		if stall {
			_, _ = io.CopyN(&sentCounter{f, repo + "/" + fp, ff.size, a, w}, rd, stallAt-a)
			w.(http.Flusher).Flush()
			close(f.stalled)
			select {
			case <-f.stall:
			case <-r.Context().Done():
			}
			return
		}
		_, _ = io.CopyN(&sentCounter{f, repo + "/" + fp, ff.size, a, w}, rd, b-a+1)
		return
	}
	f.mu.Lock()
	f.full[repo+"/"+fp]++
	f.mu.Unlock()
	w.Header().Set("Content-Length", strconv.FormatInt(ff.size, 10))
	_, _ = io.Copy(&sentCounter{f, repo + "/" + fp, ff.size, 0, w}, rd)
}

// content is a file's bytes.
func (f *fakeHF) content(repo, p string) []byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.files[repo+"/"+p]
}

// gateFrom is how much of a file's start the gate lets through.
const gateFrom = 128 << 10

// bytesSent is how many bytes of the repository's files were sent.
func (f *fakeHF) bytesSent(repo string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	n := 0
	for k, t := range f.times {
		if strings.HasPrefix(k, repo+"/") {
			for _, c := range t {
				n += c
			}
		}
	}
	return n
}

// sentCounter writes a file's bytes from off on, counting each as sent.
type sentCounter struct {
	f    *fakeHF
	key  string
	size int64
	off  int64
	w    io.Writer
}

func (c *sentCounter) Write(b []byte) (int, error) {
	n, err := c.w.Write(b)
	c.f.mu.Lock()
	t := c.f.times[c.key]
	if t == nil {
		t = make([]int, c.size)
		c.f.times[c.key] = t
	}
	for i := 0; i < n; i++ {
		t[c.off+int64(i)]++
	}
	c.f.mu.Unlock()
	c.off += int64(n)
	return n, err
}

// sent lists the repository's files of which some byte was sent more than
// once (twice), and those of which some byte was never sent (never).
func (f *fakeHF) sent(repo string) (twice, never []string) {
	files := f.list(repo)
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, x := range files {
		key := repo + "/" + x.path
		t := f.times[key]
		if t == nil {
			never = append(never, x.path)
			continue
		}
		for _, n := range t {
			if n > 1 {
				twice = append(twice, x.path)
				break
			}
		}
		for _, n := range t {
			if n == 0 {
				never = append(never, x.path)
				break
			}
		}
	}
	sort.Strings(twice)
	sort.Strings(never)
	return twice, never
}

// wholeDownloads is how many whole files of the repository were downloaded.
func (f *fakeHF) wholeDownloads(repo string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	n := 0
	for k, v := range f.full {
		if strings.HasPrefix(k, repo+"/") {
			n += v
		}
	}
	return n
}

// ---- the hub ----

type hubT struct {
	t     *testing.T
	url   string
	srv   *Server
	store *Store
	hf    *fakeHF
}

func setupHub(t *testing.T, hf *fakeHF) hubT { return setupHubIn(t, hf, "") }

// setupRealHub is a hub on Hugging Face itself that keeps its models in the
// hub's store, ~/.modelhub/models, the one place local models live, and its
// clients, usage, needs and downloads in a home of the test's own. A test on
// it deletes no model.
func setupRealHub(t *testing.T) hubT {
	t.Helper()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	return setupHubIn(t, nil, filepath.Join(home, ".modelhub", "models"))
}

// setupHubIn is a hub with a home of its own for the test, its models in
// models ("" for a folder in that home), and its source hf (nil for Hugging
// Face itself).
func setupHubIn(t *testing.T, hf *fakeHF, models string) hubT {
	t.Helper()
	if hf != nil {
		ts := httptest.NewServer(hf)
		t.Cleanup(ts.Close)
		t.Setenv("MHP_HF_ENDPOINT", ts.URL)
	} else {
		t.Setenv("MHP_HF_ENDPOINT", "")
	}
	t.Setenv("MHP_HOME", t.TempDir())
	if models == "" {
		models = filepath.Join(Home(), "models")
	}
	store, err := NewStoreWithModels(Home(), models)
	if err != nil {
		t.Fatal(err)
	}
	srv := NewServer(store, "")
	hs := httptest.NewServer(srv.Handler())
	t.Cleanup(hs.Close)
	srv.url = hs.URL + "/mhp/v1"
	t.Cleanup(srv.StopAll)
	return hubT{t, hs.URL, srv, store, hf}
}

func (h hubT) raw(method, p, tok string, body []byte) (int, []byte) {
	h.t.Helper()
	req, _ := http.NewRequest(method, h.url+p, bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	if tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		h.t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, b
}

func (h hubT) do(method, p, tok string, body any) (int, map[string]any) {
	h.t.Helper()
	var b []byte
	if body != nil {
		b, _ = json.Marshal(body)
	}
	code, out := h.raw(method, p, tok, b)
	var m map[string]any
	_ = json.Unmarshal(out, &m)
	return code, m
}

func errCode(m map[string]any) string {
	e, _ := m["error"].(map[string]any)
	s, _ := e["code"].(string)
	return s
}

func errMessage(m map[string]any) string {
	e, _ := m["error"].(map[string]any)
	s, _ := e["message"].(string)
	return s
}

// app registers a client and accepts it, as the user would, and gives its token.
func (h hubT) app(id string) string {
	h.t.Helper()
	code, out := h.do("POST", "/mhp/v1/clients", "", map[string]any{"id": id, "name": "App " + id, "tagline": "App " + id + "."})
	if code != 202 {
		h.t.Fatalf("register %s: %d %v", id, code, out)
	}
	if err := h.store.SetStatus(id, "accepted"); err != nil {
		h.t.Fatal(err)
	}
	return out["token"].(string)
}

func ask(url string, combination ...[]string) map[string]any {
	return map[string]any{"url": url, "capabilities": combination}
}

func and(ids ...string) []string { return ids }

// download asks for a model and waits for the download to end.
func (h hubT) download(tok string, body map[string]any) (int, map[string]any) {
	h.t.Helper()
	code, d := h.do("POST", "/mhp/v1/models/download", tok, body)
	if code != 202 {
		return code, d
	}
	id := d["id"].(string)
	deadline := time.Now().Add(30 * time.Minute) // the slowest model in the tests, parakeet-redux, takes over 20
	for time.Now().Before(deadline) {
		_, d = h.do("GET", "/mhp/v1/downloads/"+id, tok, nil)
		if d["status"] != "running" {
			return code, d
		}
		time.Sleep(20 * time.Millisecond)
	}
	h.t.Fatal("the download did not end")
	return 0, nil
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for i := 0; i < 500; i++ {
		if cond() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

// leftovers lists check and partial folders left in the hub's home.
func leftovers(t *testing.T, s *Store) []string {
	t.Helper()
	var out []string
	for _, g := range []string{filepath.Join(s.home, "check-*"), filepath.Join(s.home, "partial", "*"), filepath.Join(s.models, "*.partial-*")} {
		m, _ := filepath.Glob(g)
		out = append(out, m...)
	}
	return out
}

// ---- small model files ----

// gguf is a GGUF file's header: version 3, no tensors, the given string
// metadata, then padding to size.
func gguf(meta map[string]string, size int) []byte {
	var b bytes.Buffer
	b.WriteString("GGUF")
	le := func(v any) { _ = binaryWrite(&b, v) }
	le(uint32(3))
	le(uint64(0))
	le(uint64(len(meta)))
	keys := make([]string, 0, len(meta))
	for k := range meta {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		le(uint64(len(k)))
		b.WriteString(k)
		le(uint32(8)) // string
		le(uint64(len(meta[k])))
		b.WriteString(meta[k])
	}
	for b.Len() < size {
		b.WriteByte(0)
	}
	return b.Bytes()
}

// safetensors is a safetensors file with one F32 tensor of n values.
func safetensors(n int) []byte {
	hdr := fmt.Sprintf(`{"w":{"dtype":"F32","shape":[%d],"data_offsets":[0,%d]}}`, n, 4*n)
	var b bytes.Buffer
	_ = binaryWrite(&b, uint64(len(hdr)))
	b.WriteString(hdr)
	b.Write(make([]byte, 4*n))
	return b.Bytes()
}

func binaryWrite(w io.Writer, v any) error { return binary.Write(w, binary.LittleEndian, v) }

// diskUsage is the bytes a file takes on disk (a sparse file takes less than its size).
func diskUsage(p string) int64 {
	var st syscall.Stat_t
	if syscall.Stat(p, &st) != nil {
		return -1
	}
	return st.Blocks * 512
}
