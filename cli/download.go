package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// DownloadRequest is the body of POST /mhp/v1/models/download.
type DownloadRequest struct {
	Source       string            `json:"source"`
	Repo         string            `json:"repo"`
	Revision     string            `json:"revision"`
	Capabilities []string          `json:"capabilities"`
	Files        []string          `json:"files"`
	FilesSHA256  map[string]string `json:"files_sha256"`
}

// Download is a download's progress report, as clients see it.
type Download struct {
	ID      string `json:"id"`
	ModelID string `json:"model_id"`
	Status  string `json:"status"` // running, done, failed, cancelled
	Done    int64  `json:"bytes_done"`
	Total   int64  `json:"bytes_total"`
	Error   string `json:"error,omitempty"`
}

// Requester is a client that asked for a download, and when.
type Requester struct {
	ClientID string    `json:"client_id"`
	At       time.Time `json:"at"`
}

// Job is a download as the hub keeps it, in downloads.json until the user
// clears it, and as the control interface shows it.
type Job struct {
	Download
	Request     DownloadRequest `json:"request"`
	Files       []string        `json:"files"`
	RequestedBy []Requester     `json:"requested_by"`
	StartedAt   time.Time       `json:"started_at"`
	EndedAt     *time.Time      `json:"ended_at,omitempty"`

	cancel context.CancelFunc
}

// File types that can run code when loaded (pickle based); never downloaded.
var codeRunningExt = map[string]bool{".bin": true, ".pt": true, ".pth": true, ".pkl": true, ".pickle": true, ".ckpt": true}

// isCodeFile reports pickle-style files that can run code when loaded. A .bin
// inside a Core ML bundle (.mlmodelc, .mlpackage) holds plain weights and is allowed.
func isCodeFile(f string) bool {
	if !codeRunningExt[strings.ToLower(filepath.Ext(f))] {
		return false
	}
	return !(strings.Contains(f, ".mlmodelc/") || strings.Contains(f, ".mlpackage/"))
}

type Downloader struct {
	store *Store
	hf    string // Hugging Face base URL; MHP_HF_ENDPOINT overrides it for tests
	mu    sync.Mutex
	jobs  map[string]*Job
	// changed, when set, is called after every change to the downloads, and
	// at most twice a second while one makes progress.
	changed    func()
	lastNotify time.Time
}

// NewDownloader loads the downloads kept in the store. A download that was
// running when the hub stopped is reported as failed.
func NewDownloader(s *Store) *Downloader {
	base := os.Getenv("MHP_HF_ENDPOINT")
	if base == "" {
		base = "https://huggingface.co"
	}
	d := &Downloader{store: s, hf: strings.TrimRight(base, "/"), jobs: map[string]*Job{}}
	// No download runs before the hub starts, so any attempt folder left in
	// the store is from a hub that stopped mid-download: remove it.
	if leftovers, err := filepath.Glob(filepath.Join(s.home, "models", "*.partial-*")); err == nil {
		for _, p := range leftovers {
			_ = os.RemoveAll(p)
		}
	}
	if b, err := os.ReadFile(d.path()); err == nil {
		var jobs []*Job
		if json.Unmarshal(b, &jobs) == nil {
			changed := false
			for _, j := range jobs {
				if j.Status == "running" {
					now := time.Now().UTC()
					j.Status, j.Error, j.EndedAt = "failed", "the hub stopped during the download", &now
					changed = true
				}
				d.jobs[j.ID] = j
			}
			if changed {
				d.saveLocked()
			}
		}
	}
	return d
}

func (d *Downloader) path() string { return filepath.Join(d.store.home, "downloads.json") }

// saveLocked writes every download to downloads.json; d.mu must be held.
func (d *Downloader) saveLocked() {
	b, _ := json.MarshalIndent(d.listLocked(), "", "  ")
	tmp := d.path() + ".tmp"
	if os.WriteFile(tmp, b, 0o600) == nil {
		_ = os.Rename(tmp, d.path())
	}
	if d.changed != nil {
		go d.changed()
	}
}

func (d *Downloader) listLocked() []Job {
	out := make([]Job, 0, len(d.jobs))
	for _, j := range d.jobs {
		c := *j
		c.cancel = nil
		out = append(out, c)
	}
	sort.Slice(out, func(a, b int) bool {
		if !out[a].StartedAt.Equal(out[b].StartedAt) {
			return out[a].StartedAt.Before(out[b].StartedAt)
		}
		return out[a].ID < out[b].ID
	})
	return out
}

// Get is a download's progress report.
func (d *Downloader) Get(id string) (*Download, bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	j, ok := d.jobs[id]
	if !ok {
		return nil, false
	}
	c := j.Download
	return &c, true
}

// List is every download kept, oldest first.
func (d *Downloader) List() []Job {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.listLocked()
}

// Running reports whether a download of the model is running.
func (d *Downloader) Running(modelID string) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.runningLocked(modelID) != nil
}

func (d *Downloader) runningLocked(modelID string) *Job {
	for _, j := range d.jobs {
		if j.ModelID == modelID && j.Status == "running" {
			return j
		}
	}
	return nil
}

// Start checks a client's request. A model already being downloaded gives that
// download, with the client added to those who asked for it; a model already in
// the store gives a download already done; otherwise the download starts in the
// background.
func (d *Downloader) Start(r DownloadRequest, clientID string) (*Download, *APIError) {
	if r.Source != "huggingface" {
		return nil, &APIError{400, "unsupported_source", "only source \"huggingface\" is supported"}
	}
	if r.Repo == "" {
		return nil, &APIError{400, "bad_request", "repo is required"}
	}
	if r.Revision == "" {
		r.Revision = "main"
	}
	if len(r.Capabilities) == 0 {
		return nil, &APIError{400, "bad_request", "capabilities is required"}
	}
	for _, c := range r.Capabilities {
		if !knownCapability(c) {
			return nil, &APIError{400, "unknown_capability", c}
		}
	}
	asked := Requester{ClientID: clientID, At: time.Now().UTC()}
	files := r.Files
	if len(files) == 0 {
		var err error
		if files, err = d.listFiles(r.Repo, r.Revision); err != nil {
			return nil, &APIError{502, "source_error", err.Error()}
		}
	}
	for _, f := range files {
		if isCodeFile(f) {
			return nil, &APIError{400, "code_file_refused", f + " can run code when loaded; the hub does not download such files"}
		}
		if strings.Contains(f, "..") || strings.HasPrefix(f, "/") {
			return nil, &APIError{400, "bad_request", "bad file name " + f}
		}
	}
	if detectFormat("", files) == "" {
		return nil, &APIError{400, "unsupported_format", "no gguf, onnx, mlx or coreml files in the request"}
	}
	id := StoredModelID(r.Repo, r.Revision, files)

	d.mu.Lock()
	defer d.mu.Unlock()
	// A model already being downloaded under its full name: join that download.
	if j := d.runningLocked(id); j != nil {
		j.RequestedBy = append(j.RequestedBy, asked)
		d.saveLocked()
		c := j.Download
		return &c, nil
	}
	j := &Job{Download: Download{ID: newToken()[:16], ModelID: id}, Request: r, Files: files,
		RequestedBy: []Requester{asked}, StartedAt: asked.At}
	// A model is downloaded once: when the store already holds this repo at this
	// revision with every file asked for, nothing is fetched and the answer is a
	// download that is already done.
	if m, total, ok := d.stored(r, files); ok {
		j.ModelID = m.ID
		j.Status, j.Done, j.Total, j.EndedAt = "done", total, total, &asked.At
		d.jobs[j.ID] = j
		d.saveLocked()
		c := j.Download
		return &c, nil
	}
	d.startLocked(j)
	d.saveLocked()
	c := j.Download
	return &c, nil
}

// startLocked runs the job's download in the background; d.mu must be held.
func (d *Downloader) startLocked(j *Job) {
	ctx, cancel := context.WithCancel(context.Background())
	j.Status, j.Done, j.Total, j.Error, j.EndedAt, j.cancel = "running", 0, 0, "", nil, cancel
	d.jobs[j.ID] = j
	go d.run(ctx, j)
}

// Cancel stops a running download; nothing of it stays in the store.
func (d *Downloader) Cancel(id string) (*Job, *APIError) {
	d.mu.Lock()
	defer d.mu.Unlock()
	j, ok := d.jobs[id]
	if !ok {
		return nil, &APIError{404, "not_found", "no download with that id"}
	}
	if j.Status != "running" {
		return nil, &APIError{409, "not_running", "only a running download can be cancelled"}
	}
	now := time.Now().UTC()
	j.Status, j.EndedAt = "cancelled", &now
	if j.cancel != nil {
		j.cancel()
	}
	d.saveLocked()
	c := *j
	c.cancel = nil
	return &c, nil
}

// Retry starts a failed or cancelled download again, under the same id.
func (d *Downloader) Retry(id string) (*Job, *APIError) {
	d.mu.Lock()
	defer d.mu.Unlock()
	j, ok := d.jobs[id]
	if !ok {
		return nil, &APIError{404, "not_found", "no download with that id"}
	}
	if j.Status != "failed" && j.Status != "cancelled" {
		return nil, &APIError{409, "not_retryable", "only a failed or cancelled download can be retried"}
	}
	if d.runningLocked(j.ModelID) != nil {
		return nil, &APIError{409, "download_running", "this model is already being downloaded"}
	}
	d.startLocked(j)
	d.saveLocked()
	c := *j
	c.cancel = nil
	return &c, nil
}

func (d *Downloader) listFiles(repo, rev string) ([]string, error) {
	u := fmt.Sprintf("%s/api/models/%s/revision/%s", d.hf, repo, url.PathEscape(rev))
	resp, err := http.Get(u)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return nil, fmt.Errorf("listing %s: HTTP %d", repo, resp.StatusCode)
	}
	var info struct {
		Siblings []struct {
			Rfilename string `json:"rfilename"`
		} `json:"siblings"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&info); err != nil {
		return nil, err
	}
	var out []string
	for _, s := range info.Siblings {
		out = append(out, s.Rfilename)
	}
	return out, nil
}

// finish ends a running job with status and err; a job the user cancelled keeps
// its status.
func (d *Downloader) finish(j *Job, status string, err error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if j.Status != "running" {
		return
	}
	now := time.Now().UTC()
	j.Status, j.EndedAt = status, &now
	if err != nil {
		j.Error = err.Error()
	}
	j.cancel = nil
	d.saveLocked()
}

// stored finds the stored model with the request's full name (r.Repo at
// r.Revision with every file in files), its files on disk and matching the
// hashes the request gives, and the files' total size.
func (d *Downloader) stored(r DownloadRequest, files []string) (*Model, int64, bool) {
	m := d.store.FindModel(r.Repo, r.Revision, files)
	if m == nil {
		return nil, 0, false
	}
	have := map[string]bool{}
	for _, f := range m.Files {
		have[f] = true
	}
	dir := d.store.ModelDir(m.ID)
	var total int64
	for _, f := range files {
		if !have[f] {
			return nil, 0, false
		}
		st, err := os.Stat(filepath.Join(dir, f))
		if err != nil || st.IsDir() {
			return nil, 0, false
		}
		if want, ok := r.FilesSHA256[f]; ok && !strings.EqualFold(want, m.SHA256[f]) {
			return nil, 0, false
		}
		total += st.Size()
	}
	return m, total, true
}

func (d *Downloader) run(ctx context.Context, j *Job) {
	d.mu.Lock()
	r, files := j.Request, j.Files
	d.mu.Unlock()
	dir := d.store.ModelDir(j.ModelID)
	// Each attempt writes to its own folder, so a cancelled attempt still
	// cleaning up cannot meet the next one.
	tmp := dir + ".partial-" + newToken()[:8]
	defer os.RemoveAll(tmp)
	sums := map[string]string{}
	for _, f := range files {
		u := fmt.Sprintf("%s/%s/resolve/%s/%s", d.hf, r.Repo, url.PathEscape(r.Revision), f)
		dst := filepath.Join(tmp, f)
		if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
			d.finish(j, "failed", err)
			return
		}
		sum, err := d.fetch(ctx, j, u, dst)
		if err != nil {
			d.finish(j, "failed", fmt.Errorf("%s: %w", f, err))
			return
		}
		if want, ok := r.FilesSHA256[f]; ok && !strings.EqualFold(want, sum) {
			d.finish(j, "failed", fmt.Errorf("hash_mismatch: %s", f))
			return
		}
		sums[f] = sum
	}
	format := detectFormat(tmp, files)
	if format == "" {
		d.finish(j, "failed", fmt.Errorf("unsupported_format: no gguf, onnx, mlx or coreml files found"))
		return
	}
	d.mu.Lock()
	if j.Status != "running" {
		d.mu.Unlock()
		return
	}
	d.mu.Unlock()
	// What the model can do, from the files as downloaded.
	config, _ := os.ReadFile(filepath.Join(tmp, "config.json"))
	m := &Model{ID: j.ModelID, Source: r.Source, Repo: r.Repo, Revision: r.Revision, Format: format,
		Capabilities: modelCapabilities(format, r.Repo, files, config), Files: files, SHA256: sums, AddedAt: time.Now().UTC()}
	_ = os.RemoveAll(dir)
	if err := os.Rename(tmp, dir); err != nil {
		d.finish(j, "failed", err)
		return
	}
	if err := d.store.SaveModel(m); err != nil {
		d.finish(j, "failed", err)
		return
	}
	d.finish(j, "done", nil)
}

func (d *Downloader) fetch(ctx context.Context, j *Job, u, dst string) (string, error) {
	req, err := http.NewRequestWithContext(ctx, "GET", u, nil)
	if err != nil {
		return "", err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return "", fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	if resp.ContentLength > 0 {
		d.mu.Lock()
		j.Total += resp.ContentLength
		d.mu.Unlock()
	}
	f, err := os.Create(dst)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	buf := make([]byte, 1<<20)
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, err := f.Write(buf[:n]); err != nil {
				return "", err
			}
			h.Write(buf[:n])
			d.mu.Lock()
			j.Done += int64(n)
			notify := d.changed != nil && time.Since(d.lastNotify) >= 500*time.Millisecond
			if notify {
				d.lastNotify = time.Now()
			}
			d.mu.Unlock()
			if notify {
				d.changed() // outside the lock: listeners may read the downloads
			}
		}
		if errors.Is(rerr, io.EOF) {
			break
		}
		if rerr != nil {
			return "", rerr
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// union is a followed by the items of b not already in a.
func union(a, b []string) []string {
	out := append([]string(nil), a...)
	for _, x := range b {
		if !contains(out, x) {
			out = append(out, x)
		}
	}
	return out
}

// detectFormat names the engine a downloaded model needs.
func detectFormat(dir string, files []string) string {
	for _, f := range files {
		switch {
		case strings.HasSuffix(f, ".gguf"):
			return "gguf"
		case strings.HasSuffix(f, ".onnx"):
			return "onnx"
		case strings.Contains(f, ".mlpackage/") || strings.Contains(f, ".mlmodelc/") || strings.HasSuffix(f, ".mlmodel"):
			return "coreml"
		}
	}
	// Safetensors weights are run by the MLX engine, the only engine here that loads them.
	for _, f := range files {
		if strings.HasSuffix(f, ".safetensors") {
			return "mlx"
		}
	}
	return ""
}
