package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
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
	AllowCode    bool              `json:"allow_code_files"`
}

// Download tracks one download's progress.
type Download struct {
	ID      string `json:"id"`
	ModelID string `json:"model_id"`
	Status  string `json:"status"` // running, done, failed
	Done    int64  `json:"bytes_done"`
	Total   int64  `json:"bytes_total"`
	Error   string `json:"error,omitempty"`
}

// File types that can run code when loaded (pickle based); refused unless allowed.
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
	jobs  map[string]*Download
}

func NewDownloader(s *Store) *Downloader {
	base := os.Getenv("MHP_HF_ENDPOINT")
	if base == "" {
		base = "https://huggingface.co"
	}
	return &Downloader{store: s, hf: strings.TrimRight(base, "/"), jobs: map[string]*Download{}}
}

func (d *Downloader) Get(id string) (*Download, bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	j, ok := d.jobs[id]
	if !ok {
		return nil, false
	}
	c := *j
	return &c, true
}

// Start checks the request and downloads in the background.
func (d *Downloader) Start(r DownloadRequest) (*Download, *APIError) {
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
	files := r.Files
	if len(files) == 0 {
		var err error
		if files, err = d.listFiles(r.Repo, r.Revision); err != nil {
			return nil, &APIError{502, "source_error", err.Error()}
		}
	}
	for _, f := range files {
		if isCodeFile(f) && !r.AllowCode {
			return nil, &APIError{400, "code_file_refused", f + " can run code when loaded; resend with allow_code_files after the user allows it"}
		}
		if strings.Contains(f, "..") || strings.HasPrefix(f, "/") {
			return nil, &APIError{400, "bad_request", "bad file name " + f}
		}
	}
	id := ModelID(r.Repo, r.Revision)
	// A model is downloaded once: when the store already holds this repo at this
	// revision with every file asked for, nothing is fetched and the answer is a
	// download that is already done.
	if total, ok := d.stored(r, files); ok {
		job := &Download{ID: newToken()[:16], ModelID: id, Status: "done", Done: total, Total: total}
		d.mu.Lock()
		d.jobs[job.ID] = job
		d.mu.Unlock()
		c := *job
		return &c, nil
	}
	job := &Download{ID: newToken()[:16], ModelID: id, Status: "running"}
	d.mu.Lock()
	d.jobs[job.ID] = job
	d.mu.Unlock()
	go d.run(job, r, files)
	c := *job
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

func (d *Downloader) fail(job *Download, err error) {
	d.mu.Lock()
	job.Status, job.Error = "failed", err.Error()
	d.mu.Unlock()
}

// stored reports whether the store holds r.Repo at r.Revision with every file in
// files on disk, each matching the hash the request gives for it, and the files'
// total size.
func (d *Downloader) stored(r DownloadRequest, files []string) (int64, bool) {
	m, err := d.store.Model(ModelID(r.Repo, r.Revision))
	if err != nil || m.Repo != r.Repo || m.Revision != r.Revision {
		return 0, false
	}
	have := map[string]bool{}
	for _, f := range m.Files {
		have[f] = true
	}
	dir := d.store.ModelDir(m.ID)
	var total int64
	for _, f := range files {
		if !have[f] {
			return 0, false
		}
		st, err := os.Stat(filepath.Join(dir, f))
		if err != nil || st.IsDir() {
			return 0, false
		}
		if want, ok := r.FilesSHA256[f]; ok && !strings.EqualFold(want, m.SHA256[f]) {
			return 0, false
		}
		total += st.Size()
	}
	return total, true
}

func (d *Downloader) run(job *Download, r DownloadRequest, files []string) {
	dir := d.store.ModelDir(job.ModelID)
	tmp := dir + ".partial"
	_ = os.RemoveAll(tmp)
	sums := map[string]string{}
	for _, f := range files {
		u := fmt.Sprintf("%s/%s/resolve/%s/%s", d.hf, r.Repo, url.PathEscape(r.Revision), f)
		dst := filepath.Join(tmp, f)
		if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
			d.fail(job, err)
			return
		}
		sum, err := d.fetch(job, u, dst)
		if err != nil {
			d.fail(job, fmt.Errorf("%s: %w", f, err))
			return
		}
		if want, ok := r.FilesSHA256[f]; ok && !strings.EqualFold(want, sum) {
			_ = os.RemoveAll(tmp)
			d.fail(job, fmt.Errorf("hash_mismatch: %s", f))
			return
		}
		sums[f] = sum
	}
	m := &Model{ID: job.ModelID, Source: r.Source, Repo: r.Repo, Revision: r.Revision, Capabilities: r.Capabilities, Files: files, SHA256: sums, AddedAt: time.Now().UTC()}
	m.Format = detectFormat(tmp, files)
	if m.Format == "" {
		_ = os.RemoveAll(tmp)
		d.fail(job, fmt.Errorf("unsupported_format: no gguf, onnx, mlx or coreml files found"))
		return
	}
	_ = os.RemoveAll(dir)
	if err := os.Rename(tmp, dir); err != nil {
		d.fail(job, err)
		return
	}
	if err := d.store.SaveModel(m); err != nil {
		d.fail(job, err)
		return
	}
	d.mu.Lock()
	job.Status = "done"
	d.mu.Unlock()
}

func (d *Downloader) fetch(job *Download, u, dst string) (string, error) {
	resp, err := http.Get(u)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return "", fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	if resp.ContentLength > 0 {
		d.mu.Lock()
		job.Total += resp.ContentLength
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
			job.Done += int64(n)
			d.mu.Unlock()
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return "", rerr
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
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
