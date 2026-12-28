package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
)

// ---- FluidAudio, through the Swift helper mhp-coreml ----
//
// FluidAudio knows its models by repository (its Repo list, ModelNames.swift)
// and downloads what each of its managers needs itself, from other
// repositories too. The hub is that download's source: mhp-coreml points
// FluidAudio's ModelRegistry.baseURL at a source the hub serves for one
// download (fluidSource), which applies the hub's rules to every file, and runs
// with CFFIXED_USER_HOME set to a folder of the hub, so FluidAudio's caches
// are that folder. Before download the same source serves stand-ins.
//
//   mhp-coreml version                   FluidAudio's version
//   mhp-coreml repos                     {"<Repo>": {"revision": ..., "managers": [...]}}
//   mhp-coreml check <Repo>              loads the model with each manager that
//                                        loads that Repo (downloading through the
//                                        source); {"loaded": [...], "errors": {...}}
//   mhp-coreml serve <Repo> <manager>    loads it offline and serves the line protocol

type coremlRuntime struct {
	once    sync.Once
	version string
	repos   map[string]fluidRepo
	err     error
}

type fluidRepo struct {
	Revision  string              `json:"revision"`
	Managers  []string            `json:"managers"`
	Functions map[string][]string `json:"functions"`
	// Variants are the variants and precisions named by a path under the
	// repository, with the managers that load each.
	Variants map[string][]string `json:"variants"`
	// PartVariants are the variants named by parts, with the managers that
	// load each.
	PartVariants []struct {
		Parts    []string `json:"parts"`
		Managers []string `json:"managers"`
	} `json:"part_variants"`
	// PartFunctions are the functions a manager has only with a part, by
	// manager, with the parts any one of which gives them (vocabulary
	// boosting runs on a CTC model, asked for as a part).
	PartFunctions map[string]map[string][]string `json:"part_functions"`
}

func init() { registerRuntime(&coremlRuntime{}) }

func (*coremlRuntime) Name() string      { return "FluidAudio" }
func (*coremlRuntime) Formats() []string { return []string{"coreml"} }

func coremlHelper() string { return helperPath("MHP_COREML_HELPER", "coreml-helper", "mhp-coreml") }

func (c *coremlRuntime) Available() error {
	if coremlHelper() == "" {
		return fmt.Errorf("mhp-coreml not found (build coreml-helper or set MHP_COREML_HELPER)")
	}
	c.load()
	return c.err
}

func (c *coremlRuntime) load() {
	c.once.Do(func() {
		c.version = helperVersion(coremlHelper())
		out, err := exec.Command(coremlHelper(), "repos").Output()
		if err != nil {
			c.err = fmt.Errorf("mhp-coreml repos: %w", err)
			return
		}
		c.err = json.Unmarshal(out, &c.repos)
	})
}

func (c *coremlRuntime) Version() string {
	c.load()
	return c.version
}

// Repo is the model's name for mhp-coreml, the URL's repository and path, and
// FluidAudio's entry for the repository it is in: the longest of FluidAudio's
// repository names it starts with. The rest of the path names a variant or
// precision, which mhp-coreml's check loads, or refuses with the reason.
func (c *coremlRuntime) Repo(u *ModelURL) (string, *fluidRepo) {
	if c.Available() != nil || u.IsFile {
		return "", nil
	}
	name := u.Repo
	if u.Path != "" {
		name += "/" + u.Path
	}
	if _, r := c.base(name); r != nil {
		return name, r
	}
	return "", nil
}

// Part is mhp-coreml's name for a part of a model: the repository and the
// folder or bundle its tree URL names, at main or at the revision FluidAudio
// loads its repository at. Whether a manager takes the part is the check's.
func (c *coremlRuntime) Part(p *ModelURL) (string, *APIError) {
	if p.IsFile {
		return "", &APIError{400, "bad_request", "a FluidAudio model's parts are bundles, folders or repositories, named by their tree or repository URL: " + p.String()}
	}
	name := p.Repo
	if p.Path != "" {
		name += "/" + p.Path
	}
	if p.Revision != "main" {
		if _, r := c.base(name); r == nil || r.Revision != p.Revision {
			return "", refusal("unsupported_model", fmt.Sprintf("FluidAudio loads %s at its own revision, not %s; name it at main", name, p.Revision))
		}
	}
	return name, nil
}

// base is the FluidAudio repository a model's name is in, and its entry.
func (c *coremlRuntime) base(name string) (string, *fluidRepo) {
	best := ""
	for r := range c.repos {
		if (name == r || strings.HasPrefix(name, r+"/")) && len(r) > len(best) {
			best = r
		}
	}
	if best == "" {
		return "", nil
	}
	r := c.repos[best]
	return best, &r
}

// fluidHome is the folder FluidAudio takes as its home in a model's folder.
func fluidHome(dir string) string { return filepath.Join(dir, "home") }

// prepare runs `mhp-coreml check` against a source the hub serves, in home.
func (c *coremlRuntime) prepare(ctx context.Context, repo string, parts []string, home string, src *fluidSource) ([]string, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	srv := &http.Server{Handler: src}
	go func() { _ = srv.Serve(ln) }()
	defer srv.Close()
	src.base = "http://" + ln.Addr().String()
	loaded, err := helperCheck(ctx, []string{"CFFIXED_USER_HOME=" + home, "MHP_REGISTRY_URL=" + src.base}, coremlHelper(), append([]string{repo}, parts...)...)
	if refused := src.Refusal(); refused != nil {
		return nil, refused
	}
	if err != nil {
		return nil, err
	}
	// Each part the request names is one FluidAudio loaded files from.
	fetched := src.Fetched()
	for _, part := range parts {
		found := false
		for k := range fetched {
			if strings.HasPrefix(k, part+"/") {
				found = true
				break
			}
		}
		if !found {
			return nil, refusal("load_failed", "FluidAudio loaded no file of the part "+part+" the request names")
		}
	}
	return loaded, nil
}

func (c *coremlRuntime) Load(m *Model, dir string, options map[string]any) (Loaded, *APIError) {
	mgr, apiErr := loaderOption(m, "manager", options)
	if apiErr != nil {
		return nil, apiErr
	}
	config, _ := options["config"].(map[string]any)
	for k := range options {
		if k != "manager" && k != "config" {
			return nil, &APIError{400, "bad_request", "FluidAudio's load options are manager and config"}
		}
	}
	cfg, _ := json.Marshal(config)
	if config == nil {
		cfg = []byte("{}")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	p, err := startHelper(ctx, []string{"CFFIXED_USER_HOME=" + fluidHome(dir), "MHP_OFFLINE=1"}, coremlHelper(), append([]string{"serve", m.FluidRepo, mgr, string(cfg)}, m.FluidParts...)...)
	if err != nil {
		return nil, &APIError{422, "runtime_error", err.Error()}
	}
	c.load()
	_, r := c.base(m.FluidRepo)
	if r == nil {
		p.Close()
		return nil, &APIError{422, "runtime_error", "FluidAudio has no repository for " + m.FluidRepo}
	}
	return &helperLoaded{p: p, functions: r.Functions[mgr], refused: partRefusals(r.PartFunctions[mgr], m.FluidParts)}, nil
}

// partRefusals are the functions that need a part the model was not asked
// with, with the reason: the hub loads only what the app asks for and what
// the model needs to run, so such a part is fetched only when named.
func partRefusals(needs map[string][]string, parts []string) map[string]string {
	refused := map[string]string{}
	for function, alternatives := range needs {
		have := false
		var urls []string
		for _, a := range alternatives {
			have = have || contains(parts, a)
			urls = append(urls, "https://huggingface.co/"+a)
		}
		if !have {
			refused[function] = function + " runs on a model this model was not asked with: ask for the model with one of " +
				strings.Join(urls, ", ") + " in parts next to its url"
		}
	}
	return refused
}

// ---- the source FluidAudio downloads from ----

// fluidSource serves Hugging Face's API and files to FluidAudio for one
// download, with the hub's rules: no file that can run code, no repository
// behind a license, and every file's checksum checked against the one Hugging
// Face publishes. With standIn set it serves stand-ins of compiled Core ML
// weight files: the file's header and each weight's header, from its
// model.mil, and zeros elsewhere, at the real size.
type fluidSource struct {
	hf      *HF
	ctx     context.Context
	standIn bool
	base    string
	// progress, when set, is told of each file's size when it starts and of
	// the bytes as they pass.
	started func(size int64)
	moved   func(n int64)

	// kept are the bytes the check fetched: the check adds to them, the
	// download takes what it can from them.
	kept *keptBytes

	mu      sync.Mutex
	repos   map[string]*HFRepo
	fetched map[string]HFFile // "org/name/path" -> file
	refusal *APIError
}

func newFluidSource(ctx context.Context, hf *HF, standIn bool) *fluidSource {
	return &fluidSource{hf: hf, ctx: ctx, standIn: standIn, repos: map[string]*HFRepo{}, fetched: map[string]HFFile{}}
}

func (s *fluidSource) refuse(e *APIError) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.refusal == nil {
		s.refusal = e
	}
}

// Refusal is the first rule the download broke, or nil.
func (s *fluidSource) Refusal() *APIError {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.refusal
}

// Fetched lists the files served, by "org/name/path", with their checksums.
func (s *fluidSource) Fetched() map[string]HFFile {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := map[string]HFFile{}
	for k, v := range s.fetched {
		out[k] = v
	}
	return out
}

func (s *fluidSource) repo(name, rev string) (*HFRepo, error) {
	key := name + "@" + rev
	s.mu.Lock()
	r, ok := s.repos[key]
	s.mu.Unlock()
	if ok {
		return r, nil
	}
	r, err := s.hf.Repo(s.ctx, name, rev)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	s.repos[key] = r
	s.mu.Unlock()
	return r, nil
}

var (
	fluidTreePath    = regexp.MustCompile(`^/api/models/([^/]+/[^/]+)/(tree|revision)/([^/]+)(/.*)?$`)
	fluidResolvePath = regexp.MustCompile(`^/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$`)
)

func (s *fluidSource) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != "GET" && r.Method != "HEAD" {
		http.Error(w, "the hub's source serves GET and HEAD", 405)
		return
	}
	p := r.URL.EscapedPath()
	if m := fluidTreePath.FindStringSubmatch(p); m != nil {
		s.serveAPI(w, r, m[1], m[3])
		return
	}
	if m := fluidResolvePath.FindStringSubmatch(p); m != nil {
		s.serveFile(w, r, m[1], unescape(m[2]), unescape(m[3]))
		return
	}
	http.Error(w, "the hub's source serves only model listings and files", 404)
}

func unescape(p string) string {
	var out []string
	for _, s := range strings.Split(p, "/") {
		d, err := pathUnescape(s)
		if err != nil {
			d = s
		}
		out = append(out, d)
	}
	return strings.Join(out, "/")
}

// gate refuses repositories behind a license.
func (s *fluidSource) gate(w http.ResponseWriter, name, rev string) (*HFRepo, bool) {
	repo, err := s.repo(name, rev)
	if err != nil {
		var ue *unsafeNameError
		if errors.As(err, &ue) {
			s.refuse(refusal("unsupported_model", ue.Error()))
		}
		http.Error(w, err.Error(), 502)
		return nil, false
	}
	if repo.Gated {
		s.refuse(&APIError{403, "license_required", name + " asks for a license to be accepted on Hugging Face before download; the hub does not sign in"})
		http.Error(w, "license_required", 403)
		return nil, false
	}
	return repo, true
}

// serveAPI passes Hugging Face's listing through, with its next-page links
// pointed at this source.
func (s *fluidSource) serveAPI(w http.ResponseWriter, r *http.Request, name, rev string) {
	if _, ok := s.gate(w, name, unescape(rev)); !ok {
		return
	}
	req, _ := http.NewRequestWithContext(s.ctx, "GET", s.hf.base+r.URL.RequestURI(), nil)
	resp, err := s.hf.do(req)
	if err != nil {
		http.Error(w, err.Error(), 502)
		return
	}
	defer resp.Body.Close()
	for _, h := range []string{"Content-Type", "Link"} {
		if v := resp.Header.Get(h); v != "" {
			w.Header().Set(h, strings.ReplaceAll(v, s.hf.base, s.base))
		}
	}
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}

func (s *fluidSource) serveFile(w http.ResponseWriter, r *http.Request, name, rev, path string) {
	repo, ok := s.gate(w, name, rev)
	if !ok {
		return
	}
	f := repo.File(path)
	if f == nil {
		http.Error(w, "no such file", 404)
		return
	}
	if why := s.codeFile(repo, f); why != "" {
		s.refuse(&APIError{400, "code_file_refused", why})
		http.Error(w, "code_file_refused", 403)
		return
	}
	var body io.Reader
	standIn := s.standIn && isMLModelcWeights(path)
	if standIn {
		rr, err := s.weightsStandIn(repo, f)
		if err != nil {
			s.refuse(&APIError{400, "load_failed", err.Error()})
			http.Error(w, err.Error(), 502)
			return
		}
		body = &standInReader{r: rr}
	} else if r.Method == "GET" {
		rc, err := s.kept.open(s.ctx, s.hf, repo.Repo, repo.Revision, f)
		if err != nil {
			http.Error(w, err.Error(), 502)
			return
		}
		defer rc.Close()
		body = rc
	}
	w.Header().Set("Content-Length", fmt.Sprint(f.Size))
	w.Header().Set("Content-Type", "application/octet-stream")
	if f.SHA256 != "" {
		w.Header().Set("X-Linked-Etag", `"`+f.SHA256+`"`)
	}
	w.Header().Set("ETag", `"`+f.BlobID+`"`)
	// argmax-oss-swift's Hub client takes a file only with its commit.
	w.Header().Set("X-Repo-Commit", repo.Commit)
	if r.Method == "HEAD" {
		return
	}
	if s.started != nil {
		s.started(f.Size)
	}
	check := NewChecker(f)
	buf := make([]byte, 1<<20)
	for {
		n, err := body.Read(buf)
		if n > 0 {
			if !standIn {
				check.Write(buf[:n])
			}
			if _, werr := w.Write(buf[:n]); werr != nil {
				return
			}
			if s.moved != nil {
				s.moved(int64(n))
			}
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			panic(http.ErrAbortHandler)
		}
	}
	if !standIn {
		if err := check.Check(); err != nil {
			s.refuse(&APIError{502, "hash_mismatch", err.Error()})
			panic(http.ErrAbortHandler) // the client sees a broken transfer
		}
	}
	s.mu.Lock()
	s.fetched[name+"/"+path] = *f
	s.mu.Unlock()
}

// codeFile says why a file is refused as one that can run code, or "".
func (s *fluidSource) codeFile(repo *HFRepo, f *HFFile) string {
	switch codeFileKind(f.Path) {
	case codeAlways:
		return f.Path + " can run code when loaded; the hub does not download such files"
	case codeIfPickled:
		rr := s.hf.Range(s.ctx, repo.Repo, repo.Revision, f)
		pickled, err := isPickled(rr)
		if err != nil {
			return f.Path + ": " + err.Error()
		}
		if pickled {
			return f.Path + " is a pickle, which can run code when loaded; the hub does not download such files"
		}
	}
	return ""
}

// weightsStandIn reads a compiled Core ML weight file's headers, at the
// offsets its model.mil names.
func (s *fluidSource) weightsStandIn(repo *HFRepo, f *HFFile) (*RangeReader, error) {
	i := strings.Index(f.Path, ".mlmodelc/")
	bundle := f.Path[:i+len(".mlmodelc/")]
	milFile := repo.File(bundle + "model.mil")
	if milFile == nil {
		return nil, fmt.Errorf("%s has no model.mil", strings.TrimSuffix(bundle, "/"))
	}
	rc, err := s.kept.open(s.ctx, s.hf, repo.Repo, repo.Revision, milFile)
	if err != nil {
		return nil, err
	}
	mil, err := io.ReadAll(rc)
	rc.Close()
	if err != nil {
		return nil, err
	}
	weights := coremlWeightOffsets(mil)[strings.TrimPrefix(f.Path, bundle)]
	rr := s.hf.Range(s.ctx, repo.Repo, repo.Revision, f)
	if err := s.kept.seed(rr); err != nil {
		return nil, err
	}
	if err := readCoreMLWeights(rr, weights); err != nil {
		return nil, err
	}
	if err := s.kept.keepRange(rr); err != nil {
		return nil, err
	}
	return rr, nil
}
