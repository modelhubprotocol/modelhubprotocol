package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

// DownloadRequest is the body of POST /mhp/v1/models/download and of
// POST /mhp/v1/models/resolve.
type DownloadRequest struct {
	URL string `json:"url"`
	// Parts are the URLs of the model's parts the request names, next to its
	// URL: a GGUF model's projector file, and the bundles, folders or
	// repositories that set a FluidAudio model's variant apart. They are part
	// of the model's name.
	Parts        []string   `json:"parts,omitempty"`
	Capabilities [][]string `json:"capabilities"`
}

// parse reads the request's URLs, its parts in the order of their URLs, and
// checks its combination.
func (r *DownloadRequest) parse() (u *ModelURL, parts []*ModelURL, apiErr *APIError) {
	if u, apiErr = ParseModelURL(r.URL); apiErr != nil {
		return nil, nil, apiErr
	}
	seen := map[string]bool{u.String(): true}
	for i, p := range r.Parts {
		pu, apiErr := ParseModelURL(p)
		if apiErr != nil {
			apiErr.Message = fmt.Sprintf("parts[%d]: %s", i, apiErr.Message)
			return nil, nil, apiErr
		}
		if seen[pu.String()] {
			return nil, nil, &APIError{400, "bad_request", "parts names each of the model's parts once, apart from its url: " + pu.String()}
		}
		seen[pu.String()] = true
		parts = append(parts, pu)
	}
	sort.Slice(parts, func(i, j int) bool { return parts[i].String() < parts[j].String() })
	if apiErr = validCombination(r.Capabilities); apiErr != nil {
		return nil, nil, apiErr
	}
	return u, parts, nil
}

// partURLs are the parts' URLs.
func partURLs(parts []*ModelURL) []string {
	var out []string
	for _, p := range parts {
		out = append(out, p.String())
	}
	return out
}

// takesNoParts refuses parts for a model whose runtime has none to name.
func takesNoParts(parts []*ModelURL, format string) *APIError {
	if len(parts) == 0 {
		return nil
	}
	return &APIError{400, "bad_request", "an " + format + " model has no parts to name: the hub fetches everything it needs"}
}

// validCombination checks a capability combination: an array of arrays of
// identifiers, none empty.
func validCombination(c [][]string) *APIError {
	bad := &APIError{400, "bad_request", "capabilities is an array of arrays of identifiers, for example [[\"a\", \"b\"], [\"c\"]]"}
	if len(c) == 0 {
		return bad
	}
	for _, and := range c {
		if len(and) == 0 {
			return bad
		}
		for _, id := range and {
			if strings.TrimSpace(id) == "" {
				return bad
			}
		}
	}
	return nil
}

// Download is a download's progress report, as clients see it.
type Download struct {
	ID      string `json:"id"`
	ModelID string `json:"model_id"`
	URL     string `json:"url"`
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

// Job is a download as the hub keeps it, in downloads.json, and as the
// control interface shows it.
type Job struct {
	Download
	// Model is the model as the check before download found it; Fetch are
	// the files to fetch (none for FluidAudio, which fetches its own).
	Model       *Model      `json:"model"`
	Fetch       []HFFile    `json:"fetch,omitempty"`
	RequestedBy []Requester `json:"requested_by"`
	StartedAt   time.Time   `json:"started_at"`
	EndedAt     *time.Time  `json:"ended_at,omitempty"`

	cancel context.CancelFunc
	// lock is the models folder's lock on the model while the job holds it.
	lock *ModelLock
	// kept are the bytes the check and every attempt fetched, for the next
	// attempt, or a new request for the model, to use; after a restart of
	// the hub, they are read from disk.
	kept *keptBytes
}

type Downloader struct {
	store *Store
	hf    *HF
	mu    sync.Mutex
	jobs  map[string]*Job
	// checking holds the models whose check before download is running, so
	// two requests for one model run one check.
	checking map[string]chan struct{}
	// changed, when set, is called after every change to the downloads, and
	// at most twice a second while one makes progress.
	changed    func()
	lastNotify time.Time
}

// NewDownloader loads the downloads kept in the store. A download that was
// running when the hub stopped is reported as failed.
func NewDownloader(s *Store) *Downloader {
	d := &Downloader{store: s, hf: NewHF(), jobs: map[string]*Job{}, checking: map[string]chan struct{}{}}
	// No download runs before the hub starts, so any attempt folder left in
	// the store is from a hub that stopped mid-download: remove it.
	if leftovers, err := filepath.Glob(filepath.Join(s.home, "partial", "*.partial-*")); err == nil {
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
	// Kept bytes stay for a failed download; any other's go.
	if kept, err := filepath.Glob(keptDir(s, "*")); err == nil {
		for _, p := range kept {
			j := d.jobs[strings.TrimSuffix(filepath.Base(p), ".kept")]
			if j == nil || j.Status != "failed" {
				_ = os.RemoveAll(p)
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
		if m, err := d.store.Model(strings.TrimPrefix(id, storedPrefix)); err == nil && strings.HasPrefix(id, storedPrefix) {
			c := d.stored(m)
			return &c, true
		}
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

// Start answers a client's download request. A model already being downloaded
// gives that download, with the client added to those who asked for it; a
// model already in the store gives a download already done. Otherwise the hub
// confirms the model will load, on a stand-in, and refuses it with the reason
// if not; then the download starts in the background.
func (d *Downloader) Start(r DownloadRequest, clientID string) (*Download, *APIError) {
	u, parts, apiErr := r.parse()
	if apiErr != nil {
		return nil, apiErr
	}
	asked := Requester{ClientID: clientID, At: time.Now().UTC()}
	id := StoredModelID(u, parts)
	for {
		d.mu.Lock()
		if j := d.runningLocked(id); j != nil {
			j.RequestedBy = append(j.RequestedBy, asked)
			d.saveLocked()
			c := j.Download
			d.mu.Unlock()
			return &c, nil
		}
		if m := d.store.FindModel(u, parts); m != nil {
			d.mu.Unlock()
			c := d.stored(m)
			return &c, nil
		}
		wait, busy := d.checking[id]
		if !busy {
			break
		}
		d.mu.Unlock()
		<-wait
	}
	done := make(chan struct{})
	d.checking[id] = done
	d.mu.Unlock()
	defer func() {
		d.mu.Lock()
		delete(d.checking, id)
		d.mu.Unlock()
		close(done)
	}()

	// Another hub sharing the models folder may be downloading the model: the
	// request waits for that download, and takes the model it put in place.
	lock, err := d.store.LockModel(context.Background(), id)
	if err != nil {
		return nil, &APIError{500, "internal", err.Error()}
	}
	if m := d.store.FindModel(u, parts); m != nil {
		lock.Release()
		c := d.stored(m)
		return &c, nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	jobID := newToken()[:16]
	m, fetch, apiErr := d.plan(ctx, u, parts)
	if apiErr != nil {
		lock.Release()
		return nil, apiErr
	}
	kept, err := d.keptFor(m, jobID)
	if err != nil {
		lock.Release()
		return nil, &APIError{500, "internal", err.Error()}
	}
	if fetch, apiErr = d.check(ctx, m, fetch, kept); apiErr != nil {
		kept.remove()
		lock.Release()
		return nil, apiErr
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	j := &Job{Download: Download{ID: jobID, ModelID: m.ID, URL: m.URL}, Model: m, Fetch: fetch,
		RequestedBy: []Requester{asked}, StartedAt: asked.At, lock: lock, kept: kept}
	d.startLocked(j)
	d.saveLocked()
	c := j.Download
	return &c, nil
}

// keptFor is the kept bytes a new download of m starts with: those of a
// failed download of the model at the same commit, which it takes, or none.
func (d *Downloader) keptFor(m *Model, jobID string) (*keptBytes, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, j := range d.jobs {
		if j.Status != "failed" || j.ModelID != m.ID || j.Model == nil || j.Model.Commit != m.Commit {
			continue
		}
		if _, err := os.Stat(keptDir(d.store, j.ID)); err != nil {
			continue
		}
		k := j.kept
		if k == nil {
			var err error
			if k, err = openKeptBytes(d.store, j.ID); err != nil {
				return nil, err
			}
		}
		if err := k.moveTo(keptDir(d.store, jobID)); err != nil {
			return nil, err
		}
		j.kept = nil
		return k, nil
	}
	return openKeptBytes(d.store, jobID)
}

// storedPrefix starts the id of a download that was already done when it
// was asked for: the model was in the store. No record is kept of it; its id
// names the model, and Get answers it from the store.
const storedPrefix = "done-"

// stored is the download of a model already in the store.
func (d *Downloader) stored(m *Model) Download {
	size := sizeOnDisk(d.store.ModelDir(m.ID))
	return Download{ID: storedPrefix + m.ID, ModelID: m.ID, URL: m.URL, Status: "done", Done: size, Total: size}
}

func refusal(code, msg string) *APIError {
	status := map[string]int{"unsupported_model": 422, "load_failed": 422, "code_file_refused": 400,
		"license_required": 403, "file_required": 400, "model_not_found": 404}[code]
	if status == 0 {
		status = 400
	}
	return &APIError{status, code, msg}
}

var ggufSplit = regexp.MustCompile(`-(\d{5})-of-(\d{5})\.gguf$`)

func isProjector(p string) bool {
	return strings.Contains(strings.ToLower(path.Base(p)), "mmproj") && strings.HasSuffix(strings.ToLower(p), ".gguf")
}

// plan reads the repository and works out which runtime runs the model the
// URL names and which files it needs.
func (d *Downloader) plan(ctx context.Context, u *ModelURL, parts []*ModelURL) (*Model, []HFFile, *APIError) {
	repo, apiErr := d.repo(ctx, u)
	if apiErr != nil {
		return nil, nil, apiErr
	}
	m := &Model{ID: StoredModelID(u, parts), URL: u.String(), Parts: partURLs(parts), Source: "huggingface", Repo: u.Repo, Revision: u.Revision, Path: u.Path, Commit: repo.Commit}
	if name, fr := runtimes["coreml"].(*coremlRuntime).Repo(u); fr != nil {
		if u.Revision != "main" && u.Revision != fr.Revision {
			return nil, nil, refusal("unsupported_model", fmt.Sprintf("FluidAudio loads %s at revision %s, not %s", name, fr.Revision, u.Revision))
		}
		m.Format, m.Runtime, m.FluidRepo = "coreml", "FluidAudio", name
		for _, p := range parts {
			part, apiErr := runtimes["coreml"].(*coremlRuntime).Part(p)
			if apiErr != nil {
				return nil, nil, apiErr
			}
			m.FluidParts = append(m.FluidParts, part)
		}
		return m, nil, nil
	}
	if u.IsFile {
		f := repo.File(u.Path)
		if f == nil {
			return nil, nil, refusal("model_not_found", u.Repo+" has no file "+u.Path+" at revision "+u.Revision)
		}
		switch strings.ToLower(path.Ext(f.Path)) {
		case ".gguf":
			return d.planGGUF(ctx, m, repo, f, parts)
		case ".onnx":
			if apiErr := takesNoParts(parts, "ONNX"); apiErr != nil {
				return nil, nil, apiErr
			}
			m.Format, m.Runtime, m.Main = "onnx", "ONNX Runtime", f.Path
			return m, []HFFile{*f}, nil
		}
		return nil, nil, refusal("unsupported_model", "a URL to one file names a GGUF or ONNX model; "+f.Path+" is neither")
	}
	var scope []HFFile
	prefix := ""
	if u.Path != "" {
		prefix = u.Path + "/"
	}
	for _, f := range repo.Files {
		if strings.HasPrefix(f.Path, prefix) {
			scope = append(scope, f)
		}
	}
	if len(scope) == 0 {
		return nil, nil, refusal("model_not_found", u.Repo+" has no folder "+u.Path+" at revision "+u.Revision)
	}
	var ggufs, onnxs []HFFile
	hasConfig, hasSafetensors, hasCoreML := false, false, false
	for _, f := range scope {
		rel := strings.TrimPrefix(f.Path, prefix)
		switch {
		case strings.Contains(f.Path, ".mlmodelc/") || strings.Contains(f.Path, ".mlpackage/"):
			hasCoreML = true
		case rel == "config.json":
			hasConfig = true
		case !strings.Contains(rel, "/") && strings.HasSuffix(rel, ".safetensors"):
			hasSafetensors = true
		case strings.HasSuffix(strings.ToLower(f.Path), ".gguf") && !isProjector(f.Path):
			if m := ggufSplit.FindStringSubmatch(f.Path); m == nil || m[1] == "00001" {
				ggufs = append(ggufs, f)
			}
		case strings.HasSuffix(strings.ToLower(f.Path), ".onnx"):
			onnxs = append(onnxs, f)
		}
	}
	names := func(fs []HFFile) string {
		var out []string
		for _, f := range fs {
			out = append(out, f.Path)
		}
		return strings.Join(out, ", ")
	}
	switch {
	case hasConfig && hasSafetensors:
		if apiErr := takesNoParts(parts, "MLX"); apiErr != nil {
			return nil, nil, apiErr
		}
		m.Format, m.Runtime = "mlx", "mlx-swift-lm"
		return m, scope, nil
	case hasCoreML:
		// A Core ML model FluidAudio does not know is argmax-oss-swift's
		// when one of its kits loads it: its check says.
		if err := argmax.Available(); err != nil {
			return nil, nil, refusal("unsupported_model", "a Core ML model FluidAudio does not know, and argmax-oss-swift cannot run here: "+err.Error())
		}
		m.Format, m.Runtime, m.KitModel = "coreml", argmax.Name(), u.Repo
		if u.Path != "" {
			m.KitModel += "/" + u.Path
		}
		for _, p := range parts {
			part, apiErr := argmax.Part(u, p)
			if apiErr != nil {
				return nil, nil, apiErr
			}
			m.KitParts = append(m.KitParts, part)
		}
		return m, nil, nil
	case len(ggufs) == 1:
		return d.planGGUF(ctx, m, repo, &ggufs[0], parts)
	case len(ggufs) > 1:
		return nil, nil, refusal("file_required", "this repository holds several GGUF models; name one in the URL: "+names(ggufs))
	case len(onnxs) == 1:
		if apiErr := takesNoParts(parts, "ONNX"); apiErr != nil {
			return nil, nil, apiErr
		}
		m.Format, m.Runtime, m.Main = "onnx", "ONNX Runtime", onnxs[0].Path
		return m, onnxs[:1], nil
	case len(onnxs) > 1:
		return nil, nil, refusal("file_required", "this repository holds several ONNX models; name one in the URL: "+names(onnxs))
	}
	return nil, nil, refusal("unsupported_model", "no GGUF, ONNX, MLX (config.json with safetensors) or Core ML model at this URL")
}

// repo reads a repository the hub fetches from, refusing one behind a license.
func (d *Downloader) repo(ctx context.Context, u *ModelURL) (*HFRepo, *APIError) {
	repo, err := d.hf.Repo(ctx, u.Repo, u.Revision)
	if err != nil {
		var ue *unsafeNameError
		if errors.As(err, &ue) {
			return nil, refusal("unsupported_model", ue.Error())
		}
		var se *hfStatusError
		if errors.As(err, &se) && (se.code == 404 || se.code == 401) {
			return nil, refusal("model_not_found", "Hugging Face has no public repository "+u.Repo+" at revision "+u.Revision)
		}
		return nil, &APIError{502, "source_error", err.Error()}
	}
	if repo.Gated {
		return nil, refusal("license_required", u.Repo+" asks for a license to be accepted on Hugging Face before download; the hub does not sign in")
	}
	return repo, nil
}

// planGGUF is a GGUF model: its file, the other parts of a split file, and
// its projector, for a model that takes images or audio: the one the request
// names in parts, else the one in the model's folder.
func (d *Downloader) planGGUF(ctx context.Context, m *Model, repo *HFRepo, f *HFFile, parts []*ModelURL) (*Model, []HFFile, *APIError) {
	var proj *ModelURL
	switch len(parts) {
	case 0:
	case 1:
		proj = parts[0]
		if !proj.IsFile || !strings.EqualFold(path.Ext(proj.Path), ".gguf") {
			return nil, nil, &APIError{400, "bad_request", "a GGUF model's part is its projector, named by the URL of a GGUF file"}
		}
	default:
		return nil, nil, &APIError{400, "bad_request", "a GGUF model has one part to name, its projector file"}
	}
	if isProjector(f.Path) {
		return nil, nil, refusal("unsupported_model", f.Path+" is a projector file, a part of a model; name the model's file")
	}
	m.Format, m.Runtime, m.Main = "gguf", "llama.cpp", f.Path
	files := []HFFile{*f}
	if sm := ggufSplit.FindStringSubmatch(f.Path); sm != nil {
		if sm[1] != "00001" {
			return nil, nil, refusal("file_required", f.Path+" is one part of a split model; name its first part, -00001-of-"+sm[2]+".gguf")
		}
		stem := strings.TrimSuffix(f.Path, sm[0])
		for i := 2; i <= int(atoi64(sm[2])); i++ {
			part := repo.File(fmt.Sprintf("%s-%05d-of-%s.gguf", stem, i, sm[2]))
			if part == nil {
				return nil, nil, refusal("unsupported_model", fmt.Sprintf("%s: part %d of %s is missing", f.Path, i, sm[2]))
			}
			files = append(files, *part)
		}
	}
	if proj != nil {
		prepo := repo
		if proj.Repo != m.Repo || proj.Revision != m.Revision {
			var apiErr *APIError
			if prepo, apiErr = d.repo(ctx, proj); apiErr != nil {
				return nil, nil, apiErr
			}
		}
		pf := prepo.File(proj.Path)
		if pf == nil {
			return nil, nil, refusal("model_not_found", proj.Repo+" has no file "+proj.Path+" at revision "+proj.Revision)
		}
		x := *pf
		if prepo != repo {
			x.Repo, x.Revision = proj.Repo, proj.Revision
		}
		m.Projector = x.Path
		return m, append(files, x), nil
	}
	var projectors []HFFile
	for _, x := range repo.Files {
		if isProjector(x.Path) && path.Dir(x.Path) == path.Dir(f.Path) {
			projectors = append(projectors, x)
		}
	}
	switch len(projectors) {
	case 0:
	case 1:
		m.Projector = projectors[0].Path
		files = append(files, projectors[0])
	default:
		var names []string
		for _, p := range projectors {
			names = append(names, p.Path)
		}
		return nil, nil, refusal("file_required", "the model's folder holds several projector files and the request names none in parts: "+strings.Join(names, ", "))
	}
	return m, files, nil
}

// standInSmall is the size up to which a file the runtime reads whole (a
// configuration, a tokenizer) is fetched whole for the stand-in.
const standInSmall = 64 << 20

// check refuses files that can run code, builds the stand-in, and runs the
// runtime's own load on it. It returns the files to fetch, with any the
// model's own files name (ONNX external data). What it fetches it keeps in
// kept, for the download.
func (d *Downloader) check(ctx context.Context, m *Model, fetch []HFFile, kept *keptBytes) ([]HFFile, *APIError) {
	rt, ok := runtimeFor(m)
	if !ok || rt.Available() != nil {
		why := "not installed"
		if ok {
			why = rt.Available().Error()
		}
		return nil, refusal("unsupported_model", m.Format+" models need "+m.Runtime+", which this hub cannot run: "+why)
	}
	checkDir, err := os.MkdirTemp(d.store.home, "check-")
	if err != nil {
		return nil, &APIError{500, "internal", err.Error()}
	}
	defer os.RemoveAll(checkDir)
	// The stand-in is in a folder named as the stored model will be: a
	// runtime may read the folder's name (mlx-swift-lm takes a Qwen3 model
	// as a reranker when its name says so).
	dir := filepath.Join(checkDir, m.ID)
	if err := os.Mkdir(dir, 0o700); err != nil {
		return nil, &APIError{500, "internal", err.Error()}
	}
	if m.Format == "coreml" {
		src := newFluidSource(ctx, d.hf, true)
		src.kept = kept
		var loaders []string
		var err error
		if m.Runtime == argmax.Name() {
			loaders, err = argmax.prepare(ctx, m, fluidHome(dir), src)
		} else {
			loaders, err = rt.(*coremlRuntime).prepare(ctx, m.FluidRepo, m.FluidParts, fluidHome(dir), src)
		}
		if err != nil {
			var ae *APIError
			if errors.As(err, &ae) {
				return nil, ae
			}
			return nil, refusal("load_failed", m.Runtime+" did not load the stand-in: "+err.Error())
		}
		m.Loaders = loaders
		return nil, nil
	}
	write := func(rr *RangeReader, f HFFile) *APIError {
		dst := filepath.Join(dir, d.localPath(m, f))
		if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
			return &APIError{500, "internal", err.Error()}
		}
		if err := rr.WriteStandIn(dst); err != nil {
			return &APIError{500, "internal", err.Error()}
		}
		return nil
	}
	for i := 0; i < len(fetch); i++ {
		f := fetch[i]
		repo, rev := source(m, f)
		rr := d.hf.Range(ctx, repo, rev, &f)
		if err := kept.seed(rr); err != nil {
			return nil, &APIError{500, "internal", err.Error()}
		}
		switch codeFileKind(f.Path) {
		case codeAlways:
			return nil, refusal("code_file_refused", f.Path+" can run code when loaded; the hub does not download such files")
		case codeIfPickled:
			pickled, err := isPickled(rr)
			if err != nil {
				return nil, &APIError{502, "source_error", err.Error()}
			}
			if pickled {
				return nil, refusal("code_file_refused", f.Path+" is a pickle, which can run code when loaded; the hub does not download such files")
			}
		}
		var rerr error
		lower := strings.ToLower(f.Path)
		switch {
		case m.Format == "gguf":
			_, rerr = readGGUFHeader(rr)
		case m.Format == "onnx" && f.Path == m.Main:
			var external []string
			external, rerr = readONNX(rr)
			for _, e := range external {
				// External data is a file next to the model: a path that leaves
				// the model's folder would make ONNX Runtime read files on
				// this computer.
				if e == "" || path.IsAbs(e) || strings.HasPrefix(path.Clean(e), "..") {
					return nil, refusal("unsupported_model", m.Main+" names external data outside its folder: "+e)
				}
				p := path.Join(path.Dir(m.Main), e)
				listed := false
				for _, have := range fetch {
					listed = listed || have.Path == p
				}
				if listed {
					continue
				}
				repo, apiErr := d.repo(ctx, &ModelURL{Repo: m.Repo, Revision: m.Revision})
				if apiErr != nil {
					return nil, apiErr
				}
				x := repo.File(p)
				if x == nil {
					return nil, refusal("unsupported_model", m.Main+" names external data "+e+", which the repository does not have")
				}
				fetch = append(fetch, *x)
			}
		case strings.HasSuffix(lower, ".safetensors"):
			rerr = readSafetensorsHeader(rr)
		case f.Size <= standInSmall && f.Size > 0:
			_, rerr = rr.ReadAt(make([]byte, f.Size), 0)
		}
		if rerr != nil {
			return nil, refusal("load_failed", "the hub could not read the model's structure: "+rerr.Error())
		}
		if apiErr := write(rr, f); apiErr != nil {
			return nil, apiErr
		}
		if err := kept.keepRange(rr); err != nil {
			return nil, &APIError{500, "internal", err.Error()}
		}
	}
	loaders, err := rt.(fileRuntime).Check(ctx, dir, m)
	if err != nil {
		return nil, refusal("load_failed", m.Runtime+" did not load the model: "+err.Error())
	}
	m.Loaders = loaders
	return fetch, nil
}

// localPath is where a repository file goes in the model's folder. An MLX
// model is a folder: its files go in relative to the folder the URL names. A
// GGUF or ONNX model keeps the repository's paths, which its own files
// refer to (ONNX external data).
// A file from another repository goes under that repository's name.
func (d *Downloader) localPath(m *Model, f HFFile) string {
	if f.Repo != "" {
		return strings.ReplaceAll(f.Repo, "/", "--") + "/" + f.Path
	}
	if m.Format == "mlx" && m.Path != "" {
		return strings.TrimPrefix(f.Path, m.Path+"/")
	}
	return f.Path
}

// source is the repository and revision a file comes from.
func source(m *Model, f HFFile) (string, string) {
	if f.Repo != "" {
		return f.Repo, f.Revision
	}
	return m.Repo, m.Revision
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
	// A cancelled download goes: its kept bytes with it.
	j.kept.remove()
	j.kept = nil
	d.saveLocked()
	c := *j
	c.cancel = nil
	return &c, nil
}

// Retry starts a failed download again, under the same id. A cancelled
// download is gone: a new request for the model starts it again.
func (d *Downloader) Retry(id string) (*Job, *APIError) {
	d.mu.Lock()
	defer d.mu.Unlock()
	j, ok := d.jobs[id]
	if !ok {
		return nil, &APIError{404, "not_found", "no download with that id"}
	}
	if j.Status != "failed" {
		why := "only a failed download can be retried"
		if j.Status == "cancelled" {
			why = "a cancelled download is gone; a new request for the model starts it again"
		}
		return nil, &APIError{409, "not_retryable", why}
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

func (d *Downloader) run(ctx context.Context, j *Job) {
	d.mu.Lock()
	m := *j.Model
	fetch := append([]HFFile(nil), j.Fetch...)
	lock := j.lock
	j.lock = nil
	kept := j.kept
	d.mu.Unlock()
	if kept == nil {
		var err error
		if kept, err = openKeptBytes(d.store, j.ID); err != nil {
			d.finish(j, "failed", err)
			return
		}
		d.mu.Lock()
		j.kept = kept
		d.mu.Unlock()
	}
	// A retried download takes the lock here; the first attempt took it with
	// its check.
	if lock == nil {
		var err error
		if lock, err = d.store.LockModel(ctx, j.ModelID); err != nil {
			d.finish(j, "failed", err)
			return
		}
	}
	defer lock.Release()
	if stored, err := d.store.Model(j.ModelID); err == nil {
		d.mu.Lock()
		j.Model = stored
		d.mu.Unlock()
		d.done(j)
		return
	}
	dir := d.store.ModelDir(j.ModelID)
	// Each attempt writes to its own folder, so a cancelled attempt still
	// cleaning up cannot meet the next one.
	tmp := d.store.partialDir(j.ModelID)
	defer os.RemoveAll(tmp)
	if err := os.MkdirAll(tmp, 0o700); err != nil {
		d.finish(j, "failed", err)
		return
	}
	m.Checksums = map[string]string{}
	m.Files = nil
	if m.Format == "coreml" {
		src := newFluidSource(ctx, d.hf, false)
		src.kept = kept
		src.started = func(size int64) { d.progress(j, 0, size) }
		src.moved = func(n int64) { d.progress(j, n, 0) }
		var loaders []string
		var err error
		if m.Runtime == argmax.Name() {
			loaders, err = argmax.prepare(ctx, &m, fluidHome(tmp), src)
		} else {
			loaders, err = runtimes["coreml"].(*coremlRuntime).prepare(ctx, m.FluidRepo, m.FluidParts, fluidHome(tmp), src)
		}
		if err != nil {
			d.finish(j, "failed", err)
			return
		}
		m.Loaders = loaders
		for k, f := range src.Fetched() {
			m.Files = append(m.Files, k)
			m.Checksums[k] = checksumOf(f)
		}
	} else {
		var total int64
		for _, f := range fetch {
			total += f.Size
		}
		d.progress(j, 0, total)
		for _, f := range fetch {
			if err := d.fetch(ctx, j, &m, f, kept); err != nil {
				d.finish(j, "failed", err)
				return
			}
		}
		// Every file is whole and checked: each moves from the kept bytes
		// into the attempt's folder.
		for _, f := range fetch {
			rel := d.localPath(&m, f)
			repo, rev := source(&m, f)
			if err := kept.take(repo, rev, &f, filepath.Join(tmp, rel)); err != nil {
				d.finish(j, "failed", err)
				return
			}
			m.Files = append(m.Files, rel)
			m.Checksums[rel] = checksumOf(f)
		}
		for _, f := range fetch {
			switch f.Path {
			case m.Main:
				m.Main = d.localPath(&m, f)
			case m.Projector:
				m.Projector = d.localPath(&m, f)
			}
		}
	}
	sort.Strings(m.Files)
	d.mu.Lock()
	if j.Status != "running" {
		d.mu.Unlock()
		return
	}
	d.mu.Unlock()
	m.AddedAt = time.Now().UTC()
	_ = os.RemoveAll(dir)
	if err := os.Rename(tmp, dir); err != nil {
		d.finish(j, "failed", err)
		return
	}
	if err := d.store.SaveModel(&m); err != nil {
		d.finish(j, "failed", err)
		return
	}
	d.done(j)
}

// done ends a job whose model is in the store; its kept bytes go.
func (d *Downloader) done(j *Job) {
	d.mu.Lock()
	kept := j.kept
	if j.Status == "running" {
		j.kept = nil
	}
	d.mu.Unlock()
	d.finish(j, "done", nil)
	d.mu.Lock()
	defer d.mu.Unlock()
	if j.Status == "done" {
		kept.remove()
	}
}

func checksumOf(f HFFile) string {
	if f.SHA256 != "" {
		return "sha256:" + strings.ToLower(f.SHA256)
	}
	return "git-sha1:" + strings.ToLower(f.BlobID)
}

// progress adds to a job's bytes done and total, and tells listeners at most
// twice a second.
func (d *Downloader) progress(j *Job, done, total int64) {
	d.mu.Lock()
	j.Done += done
	j.Total += total
	notify := d.changed != nil && time.Since(d.lastNotify) >= 500*time.Millisecond
	if notify {
		d.lastNotify = time.Now()
	}
	d.mu.Unlock()
	if notify {
		d.changed() // outside the lock: listeners may read the downloads
	}
}

// fetch completes one file in the kept bytes, fetching only what they do not
// hold, and checks it against the checksum Hugging Face publishes.
func (d *Downloader) fetch(ctx context.Context, j *Job, m *Model, f HFFile, kept *keptBytes) error {
	repo, rev := source(m, f)
	body, err := kept.open(ctx, d.hf, repo, rev, &f)
	if err != nil {
		return err
	}
	check := NewChecker(&f)
	buf := make([]byte, 1<<20)
	for {
		n, rerr := body.Read(buf)
		if n > 0 {
			check.Write(buf[:n])
			d.progress(j, int64(n), 0)
		}
		if errors.Is(rerr, io.EOF) {
			break
		}
		if rerr != nil {
			body.Close()
			return fmt.Errorf("%s: %w", f.Path, rerr)
		}
	}
	if err := body.Close(); err != nil {
		return err
	}
	if err := check.Check(); err != nil {
		// Bytes that do not match the file's checksum are not kept.
		return errors.Join(err, kept.drop(repo, rev, f.Path))
	}
	return nil
}

// union is a followed by the items of b not already in a.
func union(a, b []string) []string {
	// Never nil: tags and capabilities are arrays in every answer, empty when
	// there are none (spec section 5).
	out := append([]string{}, a...)
	for _, x := range b {
		if !contains(out, x) {
			out = append(out, x)
		}
	}
	return out
}

// Recheck runs the runtime's own check on a stored model's files, in its
// folder, and stores the ways the runtime loads it. Nothing is downloaded:
// FluidAudio and argmax-oss-swift run offline on the model's own home.
func (s *Server) Recheck(ctx context.Context, id string) (*Model, *APIError) {
	if s.dl.Running(id) {
		return nil, &APIError{409, "download_running", "the model's download is in progress"}
	}
	if _, err := s.store.Model(id); err != nil {
		return nil, &APIError{404, "model_not_found", id}
	}
	lock, err := s.store.LockModel(ctx, id)
	if err != nil {
		return nil, &APIError{500, "internal", err.Error()}
	}
	defer lock.Release()
	m, err := s.store.Model(id)
	if err != nil {
		return nil, &APIError{404, "model_not_found", id}
	}
	dir := s.store.ModelDir(id)
	rt, ok := runtimeFor(m)
	if !ok || rt.Available() != nil {
		why := "not installed"
		if ok {
			why = rt.Available().Error()
		}
		return nil, refusal("unsupported_model", m.Format+" models need "+m.Runtime+", which this hub cannot run: "+why)
	}
	var loaders []string
	switch r := rt.(type) {
	case *argmaxRuntime:
		ctx, cancel := context.WithTimeout(ctx, 30*time.Minute)
		defer cancel()
		var refused *APIError
		loaders, refused, err = kitCheck(ctx, []string{"CFFIXED_USER_HOME=" + fluidHome(dir), "MHP_OFFLINE=1"}, m)
		if refused != nil {
			err = refused
		}
	case *coremlRuntime:
		ctx, cancel := context.WithTimeout(ctx, 30*time.Minute)
		defer cancel()
		loaders, err = helperCheck(ctx, []string{"CFFIXED_USER_HOME=" + fluidHome(dir), "MHP_OFFLINE=1"}, coremlHelper(), append([]string{m.FluidRepo}, m.FluidParts...)...)
	case fileRuntime:
		loaders, err = r.Check(ctx, dir, m)
	default:
		return nil, &APIError{422, "unsupported_model", m.Format + " has no check"}
	}
	if err != nil {
		return nil, refusal("load_failed", err.Error())
	}
	m.Loaders = loaders
	if err := s.store.SaveModel(m); err != nil {
		return nil, &APIError{500, "internal", err.Error()}
	}
	return m, nil
}

// Stop ends the running downloads when the hub stops. They keep every byte
// that arrived: no request starts, the open ones read on for stopGrace,
// writing what arrives to their kept bytes, and their index is saved. Then
// each is failed, with "the hub stopped during the download", for a retry
// or a new request to go on from.
func (d *Downloader) Stop() {
	d.hf.stop()
	d.mu.Lock()
	var running []*Job
	for _, j := range d.jobs {
		if j.Status == "running" {
			running = append(running, j)
		}
	}
	d.mu.Unlock()
	for _, j := range running {
		d.mu.Lock()
		k := j.kept
		d.mu.Unlock()
		if k != nil {
			k.pumps.Wait()
		}
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, j := range running {
		if j.Status != "running" {
			continue
		}
		now := time.Now().UTC()
		j.Status, j.Error, j.EndedAt = "failed", "the hub stopped during the download", &now
		if j.cancel != nil {
			j.cancel()
		}
		j.cancel = nil
	}
	d.saveLocked()
}
