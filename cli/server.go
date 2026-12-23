package main

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const protocolVersion = "mhp/0.2"

// APIError is the protocol's error body.
type APIError struct {
	Status  int
	Code    string
	Message string
}

func (e *APIError) Error() string { return e.Code + ": " + e.Message }

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, e *APIError) {
	writeJSON(w, e.Status, map[string]any{"error": map[string]string{"code": e.Code, "message": e.Message}})
}

type Server struct {
	store  *Store
	dl     *Downloader
	url    string
	events events // for the control interface

	mu     sync.Mutex
	loaded map[string]Loaded      // by model id
	using  map[string]*sync.Mutex // one load at a time per model
}

func NewServer(s *Store, url string) *Server {
	srv := &Server{store: s, dl: NewDownloader(s), url: url, loaded: map[string]Loaded{}, using: map[string]*sync.Mutex{}}
	// Every change is an event on the control interface ("changed", with what
	// changed), so a hub's own UI updates when something changes, never on a timer.
	s.changed = func(what string) { srv.events.publish("changed", map[string]string{"what": what}) }
	srv.dl.changed = func() { srv.events.publish("changed", map[string]string{"what": "downloads"}) }
	return srv
}

// WriteDiscovery writes ~/.modelhub/hub.json so clients can find the hub.
func (s *Server) WriteDiscovery() error {
	b, _ := json.MarshalIndent(map[string]any{
		"protocol": protocolVersion,
		"url":      s.url,
		"hub":      map[string]string{"name": "mhp reference hub", "version": Version},
	}, "", "  ")
	return os.WriteFile(filepath.Join(s.store.home, "hub.json"), b, 0o600)
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /mhp/v1/hub", s.hub)
	mux.HandleFunc("POST /mhp/v1/clients", s.register)
	mux.HandleFunc("GET /mhp/v1/clients/me", s.auth(false, s.me))
	mux.HandleFunc("POST /mhp/v1/models/resolve", s.auth(true, s.resolve))
	mux.HandleFunc("POST /mhp/v1/models/download", s.auth(true, s.download))
	mux.HandleFunc("GET /mhp/v1/downloads/{id}", s.auth(true, s.downloadStatus))
	mux.HandleFunc("POST /mhp/v1/models/{id}/load", s.auth(true, s.load))
	mux.HandleFunc("POST /mhp/v1/models/{id}/unload", s.auth(true, s.unload))
	mux.HandleFunc("/mhp/v1/models/{id}/api/{path...}", s.auth(true, s.api))
	return localOnly(mux)
}

// localOnly refuses anything not coming from the loopback interface.
func localOnly(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		host := r.RemoteAddr
		if i := strings.LastIndex(host, ":"); i >= 0 {
			host = host[:i]
		}
		host = strings.Trim(host, "[]")
		if host != "127.0.0.1" && host != "::1" {
			writeErr(w, &APIError{403, "forbidden", "the hub only serves this computer"})
			return
		}
		h.ServeHTTP(w, r)
	})
}

// auth checks the bearer token; accepted requires the user to have accepted the client.
func (s *Server) auth(accepted bool, next func(http.ResponseWriter, *http.Request, *Client)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		tok := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		c, err := s.store.ByToken(tok)
		if err != nil {
			writeErr(w, &APIError{500, "internal", err.Error()})
			return
		}
		if c == nil {
			writeErr(w, &APIError{401, "not_registered", "register first at POST /mhp/v1/clients"})
			return
		}
		if accepted {
			switch c.Status {
			case "pending", "rejected":
				writeErr(w, &APIError{403, "not_accepted", "the user has not accepted this client"})
				return
			case "revoked":
				writeErr(w, &APIError{403, "revoked", "the user revoked this client"})
				return
			}
		}
		next(w, r, c)
	}
}

func (s *Server) hub(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, 200, map[string]any{
		"protocol": protocolVersion,
		"hub":      map[string]string{"name": "mhp reference hub", "version": Version},
		"runtimes": AvailableRuntimes(),
	})
}

func (s *Server) register(w http.ResponseWriter, r *http.Request) {
	var in struct{ ID, Name, Tagline string }
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil || in.ID == "" || in.Name == "" || in.Tagline == "" {
		writeErr(w, &APIError{400, "bad_request", "id, name and tagline are required"})
		return
	}
	c, created, err := s.store.Register(in.ID, in.Name, in.Tagline)
	if err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	if created {
		s.events.publish("client_registered", viewClient(c))
	}
	writeJSON(w, 202, map[string]string{"status": c.Status, "token": c.Token})
}

func (s *Server) me(w http.ResponseWriter, r *http.Request, c *Client) {
	writeJSON(w, 200, map[string]string{"id": c.ID, "name": c.Name, "status": c.Status})
}

// ModelInfo is a model as clients see it.
type ModelInfo struct {
	ID           string            `json:"id"`
	URL          string            `json:"url"`
	Parts        []string          `json:"parts,omitempty"`
	Repo         string            `json:"repo"`
	Revision     string            `json:"revision"`
	Files        []string          `json:"files"`
	Format       string            `json:"format"`
	Runtime      map[string]string `json:"runtime"`
	Capabilities []string          `json:"capabilities"`
	SizeBytes    int64             `json:"size_bytes"`
	// Loaders are the ways the runtime loads the model (load options).
	Loaders []string `json:"loaders,omitempty"`
}

func (s *Server) info(m *Model) ModelInfo {
	version := ""
	if rt, ok := runtimeFor(m); ok {
		version = rt.Version()
	}
	files := m.Files
	if files == nil {
		files = []string{}
	}
	return ModelInfo{ID: m.ID, URL: m.URL, Parts: m.Parts, Repo: m.Repo, Revision: m.Revision, Files: files, Format: m.Format,
		Runtime: map[string]string{"name": m.Runtime, "version": version}, Capabilities: s.store.Tags(m.ID),
		SizeBytes: sizeOnDisk(s.store.ModelDir(m.ID)), Loaders: m.Loaders}
}

// resolve answers whether the model a URL names is here; if not, it lists the
// stored models whose tags match the combination, and records the ask.
func (s *Server) resolve(w http.ResponseWriter, r *http.Request, c *Client) {
	var in DownloadRequest
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
		writeErr(w, &APIError{400, "bad_request", err.Error()})
		return
	}
	u, parts, apiErr := in.parse()
	if apiErr != nil {
		writeErr(w, apiErr)
		return
	}
	if m := s.store.FindModel(u, parts); m != nil {
		writeJSON(w, 200, map[string]any{"status": "available", "model": s.info(m)})
		return
	}
	models, err := s.store.Models()
	if err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	sort.Slice(models, func(i, j int) bool { return models[i].ID < models[j].ID })
	candidates := []ModelInfo{}
	for _, m := range models {
		if matches(s.store.Tags(m.ID), in.Capabilities) {
			candidates = append(candidates, s.info(m))
		}
	}
	if err := s.store.RecordNeed(Need{ClientID: c.ID, URL: u.String(), Parts: partURLs(parts), Capabilities: in.Capabilities}); err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	writeJSON(w, 200, map[string]any{"status": "missing", "candidates": candidates})
}

func (s *Server) download(w http.ResponseWriter, r *http.Request, c *Client) {
	var in DownloadRequest
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
		writeErr(w, &APIError{400, "bad_request", err.Error()})
		return
	}
	d, apiErr := s.dl.Start(in, c.ID)
	if apiErr != nil {
		writeErr(w, apiErr)
		return
	}
	if err := s.store.RecordAsk(d.ModelID, c.ID, in.Capabilities); err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	writeJSON(w, 202, d)
}

func (s *Server) downloadStatus(w http.ResponseWriter, r *http.Request, c *Client) {
	d, ok := s.dl.Get(r.PathValue("id"))
	if !ok {
		writeErr(w, &APIError{404, "not_found", "no download with that id"})
		return
	}
	writeJSON(w, 200, d)
}

func (s *Server) modelLock(id string) *sync.Mutex {
	s.mu.Lock()
	defer s.mu.Unlock()
	l, ok := s.using[id]
	if !ok {
		l = &sync.Mutex{}
		s.using[id] = l
	}
	return l
}

// load loads a model in its runtime and answers with the address of the
// runtime's API for it. A model already loaded with the same options is
// served as it is; with other options it is loaded again.
func (s *Server) load(w http.ResponseWriter, r *http.Request, c *Client) {
	id := r.PathValue("id")
	var in struct {
		Options map[string]any `json:"options"`
	}
	if r.ContentLength != 0 {
		if err := json.NewDecoder(r.Body).Decode(&in); err != nil && !errors.Is(err, io.EOF) {
			writeErr(w, &APIError{400, "bad_request", err.Error()})
			return
		}
	}
	m, err := s.store.Model(id)
	if err != nil {
		writeErr(w, &APIError{404, "model_not_found", "no model " + id + " on this computer"})
		return
	}
	mrt, _ := runtimeFor(m)
	rt, ok := mrt.(interface {
		Load(*Model, string, map[string]any) (Loaded, *APIError)
	})
	if !ok {
		writeErr(w, &APIError{500, "internal", "no runtime for " + m.Format})
		return
	}
	lock := s.modelLock(id)
	lock.Lock()
	defer lock.Unlock()
	key, _ := json.Marshal(in.Options)
	s.mu.Lock()
	cur := s.loaded[id]
	s.mu.Unlock()
	if cur != nil {
		if lk, ok := cur.(*keyedLoaded); ok && lk.key == string(key) {
			s.answerLoad(w, m, c)
			return
		}
		s.dropLoaded(id)
	}
	l, apiErr := rt.Load(m, s.store.ModelDir(id), in.Options)
	if apiErr != nil {
		_ = s.store.RecordFailure(id, c.ID, "load", apiErr)
		writeErr(w, apiErr)
		return
	}
	s.mu.Lock()
	s.loaded[id] = &keyedLoaded{Loaded: l, key: string(key)}
	s.mu.Unlock()
	s.answerLoad(w, m, c)
}

func (s *Server) answerLoad(w http.ResponseWriter, m *Model, c *Client) {
	_ = s.store.RecordLoad(m.ID, c.ID)
	info := s.info(m)
	writeJSON(w, 200, map[string]any{"model": info, "runtime": info.Runtime, "api": s.url + "/models/" + m.ID + "/api"})
}

// keyedLoaded is a loaded model with the options it was loaded with.
type keyedLoaded struct {
	Loaded
	key string
}

func (s *Server) dropLoaded(id string) {
	s.mu.Lock()
	l := s.loaded[id]
	delete(s.loaded, id)
	s.mu.Unlock()
	if l != nil {
		l.Close()
	}
}

func (s *Server) unload(w http.ResponseWriter, r *http.Request, c *Client) {
	id := r.PathValue("id")
	s.mu.Lock()
	_, ok := s.loaded[id]
	s.mu.Unlock()
	if !ok {
		writeErr(w, &APIError{409, "not_loaded", "the model is not loaded"})
		return
	}
	s.dropLoaded(id)
	writeJSON(w, 200, map[string]string{"unloaded": id})
}

// api passes a call to the model's runtime, if it is one that runs the model.
func (s *Server) api(w http.ResponseWriter, r *http.Request, c *Client) {
	id := r.PathValue("id")
	s.mu.Lock()
	l := s.loaded[id]
	s.mu.Unlock()
	if l == nil {
		if _, err := s.store.Model(id); err != nil {
			writeErr(w, &APIError{404, "model_not_found", "no model " + id + " on this computer"})
			return
		}
		writeErr(w, &APIError{409, "not_loaded", "load the model first: POST /mhp/v1/models/" + id + "/load"})
		return
	}
	call := r.Method + " /" + r.PathValue("path")
	rec := &statusRecorder{ResponseWriter: w, status: 200}
	start := time.Now()
	l.Serve(rec, r, "/"+r.PathValue("path"))
	if rec.status < 400 {
		_ = s.store.RecordRun(id, c.ID, call, time.Since(start))
		return
	}
	code := "runtime_error"
	if rec.code != "" {
		code = rec.code
	}
	_ = s.store.RecordFailure(id, c.ID, call, &APIError{rec.status, code, rec.message})
}

// statusRecorder keeps the status of an answer, and the hub's own error code
// and message when the answer is the hub's error.
type statusRecorder struct {
	http.ResponseWriter
	status        int
	wrote         bool
	code, message string
	errBody       []byte
}

func (r *statusRecorder) WriteHeader(code int) {
	if !r.wrote {
		r.status, r.wrote = code, true
	}
	r.ResponseWriter.WriteHeader(code)
}

func (r *statusRecorder) Write(b []byte) (int, error) {
	if !r.wrote {
		r.WriteHeader(200)
	}
	if r.status >= 400 && len(r.errBody) < 4096 {
		r.errBody = append(r.errBody, b...)
		var e struct {
			Error struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if json.Unmarshal(r.errBody, &e) == nil {
			r.code, r.message = e.Error.Code, e.Error.Message
		} else {
			r.message = strings.TrimSpace(string(r.errBody))
		}
	}
	return r.ResponseWriter.Write(b)
}

func (r *statusRecorder) Flush() {
	if f, ok := r.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// Unload unloads a model, when the user deletes it.
func (s *Server) Unload(id string) { s.dropLoaded(id) }

// StopAll unloads every model, when the hub stops.
func (s *Server) StopAll() {
	s.mu.Lock()
	ids := make([]string, 0, len(s.loaded))
	for id := range s.loaded {
		ids = append(ids, id)
	}
	s.mu.Unlock()
	for _, id := range ids {
		s.dropLoaded(id)
	}
}

// subset reports whether every item of a is in b.
func subset(a, b []string) bool {
	for _, x := range a {
		if !contains(b, x) {
			return false
		}
	}
	return true
}

func contains(xs []string, x string) bool {
	for _, y := range xs {
		if y == x {
			return true
		}
	}
	return false
}

// sortedStrings is xs sorted.
func sortedStrings(xs []string) []string {
	out := append([]string(nil), xs...)
	sort.Strings(out)
	return out
}
