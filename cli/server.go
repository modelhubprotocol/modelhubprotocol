package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const protocolVersion = "mhp/0.1"

// Capabilities defined by the specification.
var capabilities = []string{"text.generate", "text.embed", "speech.transcribe", "speech.diarize", "speech.synthesize", "speech.clone", "vision.describe", "vision.ground"}

func knownCapability(c string) bool {
	for _, k := range capabilities {
		if k == c {
			return true
		}
	}
	return false
}

// APIError is the protocol's error body.
type APIError struct {
	Status  int
	Code    string
	Message string
}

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
}

func NewServer(s *Store, url string) *Server {
	srv := &Server{store: s, dl: NewDownloader(s), url: url}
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
	mux.HandleFunc("POST /mhp/v1/models/{id}/test", s.auth(true, s.test))
	mux.HandleFunc("POST /mhp/v1/models/{id}/run", s.auth(true, s.run))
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
		"protocol":     protocolVersion,
		"hub":          map[string]string{"name": "mhp reference hub", "version": Version},
		"formats":      SupportedFormats(),
		"capabilities": capabilities,
	})
}

func (s *Server) register(w http.ResponseWriter, r *http.Request) {
	var in struct{ ID, Name, Reason string }
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil || in.ID == "" || in.Name == "" {
		writeErr(w, &APIError{400, "bad_request", "id and name are required"})
		return
	}
	c, created, err := s.store.Register(in.ID, in.Name, in.Reason)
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

// modelRef names an exact model: repo and revision and, optionally, the files
// that make it (within a GGUF repo, the files are what tell one quantization
// from another).
type modelRef struct {
	Source   string   `json:"source"`
	Repo     string   `json:"repo"`
	Revision string   `json:"revision"`
	Files    []string `json:"files"`
}

func (s *Server) resolve(w http.ResponseWriter, r *http.Request, c *Client) {
	var in struct {
		Capability  string    `json:"capability"`
		Preferred   *modelRef `json:"preferred"`
		Constraints struct {
			Formats []string `json:"formats"`
		} `json:"constraints"`
	}
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
		writeErr(w, &APIError{400, "bad_request", err.Error()})
		return
	}
	if !knownCapability(in.Capability) {
		writeErr(w, &APIError{400, "unknown_capability", in.Capability})
		return
	}
	models, err := s.store.Models()
	if err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	if in.Preferred != nil && in.Preferred.Repo != "" {
		// The exact model asked for, by its full name, is handed over, whatever
		// the client says it will use it for.
		if m := s.store.FindModel(in.Preferred.Repo, in.Preferred.Revision, in.Preferred.Files); m != nil {
			writeJSON(w, 200, map[string]any{"status": "available", "model": m})
			return
		}
	}
	supported := SupportedFormats()
	var cands []*Model
	for _, m := range models {
		if !contains(m.Capabilities, in.Capability) || !contains(supported, m.Format) {
			continue
		}
		if len(in.Constraints.Formats) > 0 && !contains(in.Constraints.Formats, m.Format) {
			continue
		}
		cands = append(cands, m)
	}
	if len(cands) > 0 {
		writeJSON(w, 200, map[string]any{"status": "candidates", "candidates": cands})
		return
	}
	// A need nothing on this computer could serve is recorded, for the user.
	need := Need{ClientID: c.ID, Capability: in.Capability, Formats: in.Constraints.Formats}
	if in.Preferred != nil && in.Preferred.Repo != "" {
		need.Preferred = in.Preferred
	}
	_ = s.store.RecordNeed(need)
	writeJSON(w, 200, map[string]any{"status": "missing"})
}

func (s *Server) download(w http.ResponseWriter, r *http.Request, c *Client) {
	var in DownloadRequest
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
		writeErr(w, &APIError{400, "bad_request", err.Error()})
		return
	}
	job, apiErr := s.dl.Start(in, c.ID)
	if apiErr != nil {
		writeErr(w, apiErr)
		return
	}
	// Every request records the client's use case for the model, in the usage
	// records only: it never changes what the model is said to do.
	if err := s.store.RecordAsk(job.ModelID, c.ID, in.Capabilities); err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	writeJSON(w, 202, job)
}

func (s *Server) downloadStatus(w http.ResponseWriter, r *http.Request, c *Client) {
	j, ok := s.dl.Get(r.PathValue("id"))
	if !ok {
		writeErr(w, &APIError{404, "not_found", "no download with that id"})
		return
	}
	writeJSON(w, 200, j)
}

// runModel loads the model's engine, runs one capability for client c, and
// records the use.
func (s *Server) runModel(c *Client, id, capability string, input map[string]any) (map[string]any, *APIError) {
	m, err := s.store.Model(id)
	if err != nil {
		return nil, &APIError{404, "model_not_found", id}
	}
	failed := func(e *APIError) (map[string]any, *APIError) {
		_ = s.store.RecordFailure(id, c.ID, capability, e)
		return nil, e
	}
	if apiErr := cannotRun(m, capability); apiErr != nil {
		return failed(apiErr)
	}
	e, ok := engines[m.Format]
	if !ok || e.Available() != nil {
		return failed(&APIError{400, "unsupported_format", m.Format})
	}
	t0 := time.Now()
	out, err := e.Run(m, s.store.ModelDir(id), capability, input)
	if err != nil {
		return failed(&APIError{500, "run_failed", err.Error()})
	}
	_ = s.store.RecordRun(id, c.ID, capability, time.Since(t0))
	return out, nil
}

func (s *Server) run(w http.ResponseWriter, r *http.Request, c *Client) {
	var in struct {
		Capability string         `json:"capability"`
		Input      map[string]any `json:"input"`
		Stream     bool           `json:"stream"`
	}
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
		writeErr(w, &APIError{400, "bad_request", err.Error()})
		return
	}
	if in.Stream {
		s.runStream(w, c, r.PathValue("id"), in.Capability, in.Input)
		return
	}
	out, apiErr := s.runModel(c, r.PathValue("id"), in.Capability, in.Input)
	if apiErr != nil {
		writeErr(w, apiErr)
		return
	}
	writeJSON(w, 200, map[string]any{"output": out})
}

// runStream answers with server-sent events: one "piece" event per piece of
// output, then one "done" event with the whole output, or one "error" event.
// Engines that cannot stream send a single "done" event.
func (s *Server) runStream(w http.ResponseWriter, c *Client, id, capability string, input map[string]any) {
	m, err := s.store.Model(id)
	if err != nil {
		writeErr(w, &APIError{404, "model_not_found", id})
		return
	}
	if apiErr := cannotRun(m, capability); apiErr != nil {
		_ = s.store.RecordFailure(id, c.ID, capability, apiErr)
		writeErr(w, apiErr)
		return
	}
	e, ok := engines[m.Format]
	if !ok || e.Available() != nil {
		apiErr := &APIError{400, "unsupported_format", m.Format}
		_ = s.store.RecordFailure(id, c.ID, capability, apiErr)
		writeErr(w, apiErr)
		return
	}
	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(200)
	send := func(event string, v any) {
		b, _ := json.Marshal(v)
		_, _ = w.Write([]byte("event: " + event + "\ndata: " + string(b) + "\n\n"))
		if flusher != nil {
			flusher.Flush()
		}
	}
	var out map[string]any
	t0 := time.Now()
	if st, ok := e.(Streamer); ok {
		out, err = st.RunStream(m, s.store.ModelDir(id), capability, input, func(p map[string]any) { send("piece", p) })
	} else {
		out, err = e.Run(m, s.store.ModelDir(id), capability, input)
	}
	if err != nil {
		_ = s.store.RecordFailure(id, c.ID, capability, &APIError{500, "run_failed", err.Error()})
		send("error", map[string]any{"error": map[string]string{"code": "run_failed", "message": err.Error()}})
		return
	}
	_ = s.store.RecordRun(id, c.ID, capability, time.Since(t0))
	send("done", map[string]any{"output": out})
}

// Suite is a client's fit test.
type Suite struct {
	Name       string  `json:"name"`
	Capability string  `json:"capability"`
	Cases      []Case  `json:"cases"`
	PassRatio  float64 `json:"pass_ratio"`
}

type Case struct {
	Input  map[string]any `json:"input"`
	Expect Expect         `json:"expect"`
}

type Expect struct {
	Type      string             `json:"type"` // text_similarity, contains, point_in_box
	Reference string             `json:"reference"`
	MinScore  float64            `json:"min_score"`
	Box       map[string]float64 `json:"box"`
}

func (s *Server) test(w http.ResponseWriter, r *http.Request, c *Client) {
	var in struct {
		Suite Suite `json:"suite"`
	}
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil || len(in.Suite.Cases) == 0 {
		writeErr(w, &APIError{400, "bad_request", "a suite with cases is required"})
		return
	}
	// The hub remembers results per client, suite (its whole content) and model,
	// so the same test is not run twice.
	id := r.PathValue("id")
	suiteJSON, _ := json.Marshal(in.Suite)
	sum := sha256.Sum256(suiteJSON)
	suiteSHA := hex.EncodeToString(sum[:])
	_, modelErr := s.store.Model(id)
	if modelErr == nil {
		if ft, err := s.store.FitTestResult(id, c.ID, suiteSHA); err == nil && ft != nil {
			out := map[string]any{}
			for k, v := range ft.Result {
				out[k] = v
			}
			out["cached"], out["tested_at"] = true, ft.TestedAt
			writeJSON(w, 200, out)
			return
		}
	}
	type result struct {
		Index  int     `json:"index"`
		Score  float64 `json:"score"`
		Passed bool    `json:"passed"`
		Millis int64   `json:"millis"`
		Error  string  `json:"error,omitempty"`
	}
	var results []result
	passed, ranAll := 0, true
	for i, tc := range in.Suite.Cases {
		t0 := time.Now()
		out, apiErr := s.runModel(c, r.PathValue("id"), in.Suite.Capability, tc.Input)
		res := result{Index: i, Millis: time.Since(t0).Milliseconds()}
		if apiErr != nil {
			res.Error = apiErr.Code + ": " + apiErr.Message
			ranAll = false
		} else {
			res.Score, res.Passed = score(tc.Expect, out)
		}
		if res.Passed {
			passed++
		}
		results = append(results, res)
	}
	ratio := float64(passed) / float64(len(in.Suite.Cases))
	need := in.Suite.PassRatio
	if need == 0 {
		need = 1
	}
	out := map[string]any{"suite": in.Suite.Name, "passed": ratio >= need, "pass_ratio": ratio, "cases": results}
	testedAt := time.Now().UTC()
	// A result is remembered only when every case ran: a case that could not run
	// says nothing about the model's fit, so the client can test again.
	if modelErr == nil && ranAll {
		// Kept as JSON values, so a remembered result reads back as it was sent.
		var kept map[string]any
		b, _ := json.Marshal(out)
		_ = json.Unmarshal(b, &kept)
		_ = s.store.RecordFitTest(id, c.ID, suiteSHA, &FitTest{Suite: in.Suite.Name, Passed: ratio >= need, PassRatio: ratio, TestedAt: testedAt, Result: kept})
	}
	out["cached"], out["tested_at"] = false, testedAt
	writeJSON(w, 200, out)
}

// score applies one expectation to a model's output.
func score(e Expect, out map[string]any) (float64, bool) {
	switch e.Type {
	case "contains":
		t, _ := out["text"].(string)
		if strings.Contains(strings.ToLower(t), strings.ToLower(e.Reference)) {
			return 1, true
		}
		return 0, false
	case "text_similarity":
		t, _ := out["text"].(string)
		sc := similarity(normalize(t), normalize(e.Reference))
		return sc, sc >= e.MinScore
	case "point_in_box":
		x, ok1 := out["x"].(float64)
		y, ok2 := out["y"].(float64)
		if !ok1 || !ok2 {
			return 0, false
		}
		b := e.Box
		in := x >= b["x"] && x <= b["x"]+b["width"] && y >= b["y"] && y <= b["y"]+b["height"]
		if in {
			return 1, true
		}
		return 0, false
	}
	return 0, false
}

func normalize(s string) string {
	s = strings.ToLower(s)
	var b strings.Builder
	for _, r := range s {
		if r == ' ' || (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r > 127 {
			b.WriteRune(r)
		}
	}
	return strings.Join(strings.Fields(b.String()), " ")
}

// similarity is 1 minus the normalized edit distance between two strings.
func similarity(a, b string) float64 {
	ra, rb := []rune(a), []rune(b)
	if len(ra) == 0 && len(rb) == 0 {
		return 1
	}
	prev := make([]int, len(rb)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(ra); i++ {
		cur := make([]int, len(rb)+1)
		cur[0] = i
		for j := 1; j <= len(rb); j++ {
			cost := 1
			if ra[i-1] == rb[j-1] {
				cost = 0
			}
			cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+cost)
		}
		prev = cur
	}
	d := float64(prev[len(rb)])
	return math.Max(0, 1-d/float64(max(len(ra), len(rb))))
}

// cannotRun refuses a run with a capability the model cannot do, by what its
// own files say it can do.
func cannotRun(m *Model, capability string) *APIError {
	if !knownCapability(capability) {
		return &APIError{400, "unknown_capability", capability}
	}
	if contains(m.Capabilities, capability) {
		return nil
	}
	what := "nothing the hub can run"
	if len(m.Capabilities) > 0 {
		what = strings.Join(m.Capabilities, ", ")
	}
	return &APIError{400, "capability_unsupported", fmt.Sprintf("%s can do %s; it cannot run %s", m.Repo, what, capability)}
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
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}
