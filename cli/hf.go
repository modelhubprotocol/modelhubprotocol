package main

import (
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// HF is the Hugging Face source. MHP_HF_ENDPOINT overrides its address.
type HF struct {
	base   string
	client *http.Client
	mu     sync.Mutex
	conns  map[net.Conn]bool
	// stopped is set when the hub stops: no request starts, and open ones
	// read only what arrives within stopGrace.
	stopped bool
}

// stopGrace is how long, once the hub stops, an open request goes on
// reading: the bytes on their way arrive and are kept.
const stopGrace = time.Second

var errHubStopping = errors.New("the hub is stopping")

func NewHF() *HF {
	base := "https://huggingface.co"
	if e := os.Getenv("MHP_HF_ENDPOINT"); e != "" {
		base = strings.TrimRight(e, "/")
	}
	return newHFAt(base)
}

// newHFAt is a client of a source at base that serves Hugging Face's API.
func newHFAt(base string) *HF {
	h := &HF{base: base, conns: map[net.Conn]bool{}}
	t := http.DefaultTransport.(*http.Transport).Clone()
	dial := (&net.Dialer{Timeout: 30 * time.Second, KeepAlive: 30 * time.Second}).DialContext
	t.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		c, err := dial(ctx, network, addr)
		if err != nil {
			return nil, err
		}
		h.mu.Lock()
		defer h.mu.Unlock()
		if h.stopped {
			c.Close()
			return nil, errHubStopping
		}
		tc := &trackedConn{Conn: c, h: h}
		h.conns[tc] = true
		return tc, nil
	}
	h.client = &http.Client{Transport: t}
	return h
}

// trackedConn is a connection to the source, known to the HF that opened it.
type trackedConn struct {
	net.Conn
	h    *HF
	once sync.Once
}

func (c *trackedConn) Close() error {
	c.once.Do(func() {
		c.h.mu.Lock()
		delete(c.h.conns, c)
		c.h.mu.Unlock()
	})
	return c.Conn.Close()
}

// do sends a request, unless the hub is stopping.
func (h *HF) do(req *http.Request) (*http.Response, error) {
	h.mu.Lock()
	stopped := h.stopped
	h.mu.Unlock()
	if stopped {
		return nil, errHubStopping
	}
	return h.client.Do(req)
}

// stop starts no request more, and lets the open ones read for stopGrace:
// what is on its way arrives, then their reads end.
func (h *HF) stop() {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.stopped = true
	end := time.Now().Add(stopGrace)
	for c := range h.conns {
		_ = c.SetReadDeadline(end)
	}
}

// HFFile is one file of a repository with the checksum Hugging Face publishes:
// SHA-256 for a file kept with Git LFS, else the Git blob hash (SHA-1).
type HFFile struct {
	// Repo and Revision name the repository the file comes from when it is
	// not the model's own, such as a part kept in another repository.
	Repo     string `json:"repo,omitempty"`
	Revision string `json:"revision,omitempty"`
	Path     string `json:"path"`
	Size     int64  `json:"size"`
	SHA256   string `json:"sha256,omitempty"`
	BlobID   string `json:"blob_id,omitempty"`
}

// HFRepo is a repository at a revision.
type HFRepo struct {
	Repo     string
	Revision string
	Commit   string
	// Gated is set when the repository asks for a license to be accepted.
	Gated bool
	Files []HFFile
}

func (r *HFRepo) File(p string) *HFFile {
	for i := range r.Files {
		if r.Files[i].Path == p {
			return &r.Files[i]
		}
	}
	return nil
}

func escPath(p string) string {
	var out []string
	for _, s := range strings.Split(p, "/") {
		out = append(out, url.PathEscape(s))
	}
	return strings.Join(out, "/")
}

// Repo lists a repository's files at a revision, with their sizes and checksums.
func (h *HF) Repo(ctx context.Context, repo, rev string) (*HFRepo, error) {
	u := fmt.Sprintf("%s/api/models/%s/revision/%s?blobs=true", h.base, repo, url.PathEscape(rev))
	req, err := http.NewRequestWithContext(ctx, "GET", u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := h.do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return nil, &hfStatusError{what: "listing " + repo + " at " + rev, code: resp.StatusCode}
	}
	var info struct {
		SHA      string          `json:"sha"`
		Gated    json.RawMessage `json:"gated"`
		Siblings []struct {
			Rfilename string `json:"rfilename"`
			BlobID    string `json:"blobId"`
			Size      int64  `json:"size"`
			LFS       *struct {
				SHA256 string `json:"sha256"`
				Size   int64  `json:"size"`
			} `json:"lfs"`
		} `json:"siblings"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&info); err != nil {
		return nil, err
	}
	out := &HFRepo{Repo: repo, Revision: rev, Commit: info.SHA}
	// "gated" is false, or the kind of gate ("auto", "manual").
	if g := strings.TrimSpace(string(info.Gated)); g != "" && g != "false" && g != "null" {
		out.Gated = true
	}
	for _, s := range info.Siblings {
		if !safeFileName(s.Rfilename) {
			return nil, &unsafeNameError{repo: repo, name: s.Rfilename}
		}
		f := HFFile{Path: s.Rfilename, Size: s.Size, BlobID: s.BlobID}
		if s.LFS != nil {
			f.SHA256, f.Size = s.LFS.SHA256, s.LFS.Size
		}
		out.Files = append(out.Files, f)
	}
	sort.Slice(out.Files, func(i, j int) bool { return out.Files[i].Path < out.Files[j].Path })
	return out, nil
}

// safeFileName is a listed file name that stays in the model's folder: not
// absolute, and no empty, . or .. part, no backslash and no NUL.
func safeFileName(p string) bool {
	if p == "" || strings.HasPrefix(p, "/") || strings.ContainsAny(p, "\\\x00") {
		return false
	}
	for _, part := range strings.Split(p, "/") {
		if part == "" || part == "." || part == ".." {
			return false
		}
	}
	return true
}

// unsafeNameError is a listing that names a file by a name that is absolute
// or leaves the model's folder: the hub downloads nothing from it.
type unsafeNameError struct{ repo, name string }

func (e *unsafeNameError) Error() string {
	return fmt.Sprintf("%s lists a file named %q, which is absolute or leaves the model's folder; the hub downloads nothing from such a repository", e.repo, e.name)
}

type hfStatusError struct {
	what string
	code int
}

func (e *hfStatusError) Error() string { return fmt.Sprintf("%s: HTTP %d", e.what, e.code) }

func (h *HF) fileURL(repo, rev, p string) string {
	return fmt.Sprintf("%s/%s/resolve/%s/%s", h.base, repo, url.PathEscape(rev), escPath(p))
}

// Fetch streams a file from the source. With n > 0 it fetches n bytes from off.
func (h *HF) Fetch(ctx context.Context, repo, rev, p string, off, n int64) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, "GET", h.fileURL(repo, rev, p), nil)
	if err != nil {
		return nil, err
	}
	if n > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", off, off+n-1))
	}
	resp, err := h.do(req)
	if err != nil {
		return nil, err
	}
	want := 200
	if n > 0 {
		want = 206
	}
	if resp.StatusCode != want {
		resp.Body.Close()
		return nil, &hfStatusError{what: "fetching " + p, code: resp.StatusCode}
	}
	return resp, nil
}

// Checker computes a file's checksum the way Hugging Face publishes it.
type Checker struct {
	f    *HFFile
	h    hash.Hash
	want string
}

func NewChecker(f *HFFile) *Checker {
	if f.SHA256 != "" {
		return &Checker{f: f, h: sha256.New(), want: strings.ToLower(f.SHA256)}
	}
	h := sha1.New()
	fmt.Fprintf(h, "blob %d\x00", f.Size)
	return &Checker{f: f, h: h, want: strings.ToLower(f.BlobID)}
}

func (c *Checker) Write(p []byte) (int, error) { return c.h.Write(p) }

// Check reports a mismatch with the published checksum.
func (c *Checker) Check() error {
	got := hex.EncodeToString(c.h.Sum(nil))
	if c.want == "" || got != c.want {
		return fmt.Errorf("hash_mismatch: %s: Hugging Face publishes %q, the file has %s", c.f.Path, c.want, got)
	}
	return nil
}

// SHA256 is the file's SHA-256 when that is its published checksum.
func (c *Checker) SHA256() string {
	if c.f.SHA256 != "" {
		return strings.ToLower(c.f.SHA256)
	}
	return ""
}

// ---- partial reads, for stand-ins ----

// blockSize is how far a read reads ahead, for parsers that read a file in
// order in small pieces, and the gap below which Prefetch fetches two spans
// in one request: a request costs more than that many bytes.
const blockSize = 64 << 10

// prefetchRequests is how many requests Prefetch has in flight at once.
const prefetchRequests = 8

// RangeReader reads a remote file by ranged requests and remembers the bytes
// read, so a stand-in can be written with exactly the bytes a parser looked at.
type RangeReader struct {
	ctx             context.Context
	h               *HF
	repo, rev, path string
	size            int64
	mu              sync.Mutex
	// held are the bytes downloaded, sorted by offset, none overlapping.
	held    []rangePiece
	fetched int64
	// spans are the byte ranges read, [start, end), sorted and merged: the
	// stand-in holds these and zeros elsewhere.
	spans [][2]int64
}

type rangePiece struct {
	off int64
	b   []byte
}

func (h *HF) Range(ctx context.Context, repo, rev string, f *HFFile) *RangeReader {
	return &RangeReader{ctx: ctx, h: h, repo: repo, rev: rev, path: f.Path, size: f.Size}
}

func (r *RangeReader) Size() int64 { return r.size }

// missing is the parts of [start, end) not held, in order.
func (r *RangeReader) missing(start, end int64) [][2]int64 {
	var out [][2]int64
	i := sort.Search(len(r.held), func(k int) bool { return r.held[k].off+int64(len(r.held[k].b)) > start })
	for pos := start; pos < end; {
		if i < len(r.held) && r.held[i].off <= pos {
			pos = r.held[i].off + int64(len(r.held[i].b))
			i++
			continue
		}
		next := end
		if i < len(r.held) && r.held[i].off < end {
			next = r.held[i].off
		}
		out = append(out, [2]int64{pos, next})
		pos = next
	}
	return out
}

// fetch downloads [start, end) in one request.
func (r *RangeReader) fetch(start, end int64) ([]byte, error) {
	resp, err := r.h.Fetch(r.ctx, r.repo, r.rev, r.path, start, end-start)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, end-start))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) != end-start {
		return nil, fmt.Errorf("%s: short read at %d", r.path, start)
	}
	return b, nil
}

// hold keeps downloaded bytes; they never overlap bytes held already.
func (r *RangeReader) hold(off int64, b []byte) {
	i := sort.Search(len(r.held), func(k int) bool { return r.held[k].off > off })
	r.held = append(r.held, rangePiece{})
	copy(r.held[i+1:], r.held[i:])
	r.held[i] = rangePiece{off, b}
	r.fetched += int64(len(b))
}

// Prefetch downloads the given ranges, [start, end), that are not held yet,
// before they are read: ranges less than blockSize apart in one request, the
// requests in parallel. It records nothing as read: the stand-in holds only
// what ReadAt reads.
func (r *RangeReader) Prefetch(ranges [][2]int64) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	rs := append([][2]int64(nil), ranges...)
	sort.Slice(rs, func(a, b int) bool { return rs[a][0] < rs[b][0] })
	var merged [][2]int64
	for _, s := range rs {
		if s[0] < 0 || s[1] > r.size || s[0] > s[1] {
			return fmt.Errorf("%s: range [%d, %d) is outside the file (%d bytes)", r.path, s[0], s[1], r.size)
		}
		if s[0] == s[1] {
			continue
		}
		if n := len(merged); n > 0 && s[0]-merged[n-1][1] < blockSize {
			merged[n-1][1] = max(merged[n-1][1], s[1])
			continue
		}
		merged = append(merged, s)
	}
	var want [][2]int64
	for _, m := range merged {
		want = append(want, r.missing(m[0], m[1])...)
	}
	got := make([][]byte, len(want))
	errs := make([]error, len(want))
	next := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < min(prefetchRequests, len(want)); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for k := range next {
				got[k], errs[k] = r.fetch(want[k][0], want[k][1])
			}
		}()
	}
	for k := range want {
		next <- k
	}
	close(next)
	wg.Wait()
	for k := range want {
		if errs[k] != nil {
			return errs[k]
		}
		r.hold(want[k][0], got[k])
	}
	return nil
}

// copyAt copies held bytes at off into p.
func (r *RangeReader) copyAt(p []byte, off int64) {
	i := sort.Search(len(r.held), func(k int) bool { return r.held[k].off+int64(len(r.held[k].b)) > off })
	for done := 0; done < len(p); i++ {
		pos := off + int64(done)
		done += copy(p[done:], r.held[i].b[pos-r.held[i].off:])
	}
}

func (r *RangeReader) addSpan(start, end int64) {
	spans := append(r.spans, [2]int64{start, end})
	sort.Slice(spans, func(a, b int) bool { return spans[a][0] < spans[b][0] })
	merged := spans[:0]
	for _, s := range spans {
		if n := len(merged); n > 0 && s[0] <= merged[n-1][1] {
			if s[1] > merged[n-1][1] {
				merged[n-1][1] = s[1]
			}
			continue
		}
		merged = append(merged, s)
	}
	r.spans = merged
}

// ReadAt reads len(p) bytes at off; reading past the end is an error.
func (r *RangeReader) ReadAt(p []byte, off int64) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if off < 0 || off+int64(len(p)) > r.size {
		return 0, fmt.Errorf("%s: read of %d bytes at %d is beyond the end of the file (%d bytes)", r.path, len(p), off, r.size)
	}
	if len(p) == 0 {
		return 0, nil
	}
	// What is not held is read with blockSize read ahead, for the next read
	// of a parser that reads in order.
	for _, m := range r.missing(off, off+int64(len(p))) {
		end := min(max(m[1], m[0]+blockSize), r.size)
		for _, g := range r.missing(m[0], end) {
			b, err := r.fetch(g[0], g[1])
			if err != nil {
				return 0, err
			}
			r.hold(g[0], b)
		}
	}
	r.copyAt(p, off)
	r.addSpan(off, off+int64(len(p)))
	return len(p), nil
}

// Fetched is how many bytes were downloaded.
func (r *RangeReader) Fetched() int64 {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.fetched
}

// Kept is how many bytes the stand-in holds: the bytes read.
func (r *RangeReader) Kept() int64 {
	r.mu.Lock()
	defer r.mu.Unlock()
	var n int64
	for _, s := range r.spans {
		n += s[1] - s[0]
	}
	return n
}

// WriteStandIn writes the file at its real size, holding only the bytes read;
// the rest is a hole that reads as zeros and takes no disk space.
func (r *RangeReader) WriteStandIn(dst string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	f, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := f.Truncate(r.size); err != nil {
		return err
	}
	for _, s := range r.spans {
		b := make([]byte, s[1]-s[0])
		r.copyAt(b, s[0])
		if _, err := f.WriteAt(b, s[0]); err != nil {
			return err
		}
	}
	return nil
}

// cursor reads a RangeReader in order, for parsers.
type cursor struct {
	r   *RangeReader
	off int64
	err error
}

func (c *cursor) bytes(n int64) []byte {
	if c.err != nil {
		return nil
	}
	if n < 0 || n > 1<<30 {
		c.err = fmt.Errorf("%s: bad length %d at %d", c.r.path, n, c.off)
		return nil
	}
	b := make([]byte, n)
	if _, err := c.r.ReadAt(b, c.off); err != nil {
		c.err = err
		return nil
	}
	c.off += n
	return b
}

func (c *cursor) skip(n int64) {
	if c.err == nil {
		if n < 0 || c.off+n > c.r.size {
			c.err = fmt.Errorf("%s: skip of %d at %d is beyond the end of the file", c.r.path, n, c.off)
			return
		}
		c.off += n
	}
}

func atoi64(s string) int64 { v, _ := strconv.ParseInt(s, 10, 64); return v }
