package main

// The control interface: what the user does in a hub's own UI (an app that runs
// the hub, such as ModelDock). It is served only on a unix socket that the hub
// creates with mode 0600 (mhp serve --control-socket <path>), never on the
// loopback port clients use, so a client cannot accept itself.
//
//   GET  /control/v1/clients                     every client, with its status
//   POST /control/v1/clients/{id}/accept|reject
//   DELETE /control/v1/clients/{id}              remove a client: its registration, token and
//                                                usage records; the models it used stay
//   GET  /control/v1/events                      server-sent events; "client_registered"
//                                                when a new client registers
//   GET  /control/v1/downloads                   every download kept, oldest first
//   POST /control/v1/downloads/{id}/cancel|retry
//   GET  /control/v1/models                      every model, its tags, its size on disk and
//                                                the clients that asked for it or used it
//   DELETE /control/v1/models/{id}               delete a model and its usage records
//   GET  /control/v1/needs                       asks for models this computer does not have
//   GET  /control/v1/disk                        disk space of the models only each client
//                                                uses, and of the models no client uses

import (
	"encoding/json"
	"io/fs"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"syscall"
	"time"
)

// ClientView is a client as the control interface shows it: never its token.
type ClientView struct {
	ID        string    `json:"id"`
	Name      string    `json:"name"`
	Reason    string    `json:"reason,omitempty"`
	Status    string    `json:"status"`
	CreatedAt time.Time `json:"created_at"`
	// AcceptedAt is when the user last accepted the client, if ever.
	AcceptedAt *time.Time `json:"accepted_at,omitempty"`
}

func viewClient(c *Client) ClientView {
	return ClientView{ID: c.ID, Name: c.Name, Reason: c.Reason, Status: c.Status, CreatedAt: c.CreatedAt, AcceptedAt: c.AcceptedAt}
}

// events fans server-sent events out to every open /control/v1/events stream.
type events struct {
	mu   sync.Mutex
	subs map[chan []byte]struct{}
}

func (e *events) subscribe() chan []byte {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.subs == nil {
		e.subs = map[chan []byte]struct{}{}
	}
	ch := make(chan []byte, 64)
	e.subs[ch] = struct{}{}
	return ch
}

func (e *events) unsubscribe(ch chan []byte) {
	e.mu.Lock()
	defer e.mu.Unlock()
	delete(e.subs, ch)
}

// publish sends one event to every stream; a stream too slow to take it misses it.
func (e *events) publish(name string, v any) {
	b, _ := json.Marshal(v)
	msg := []byte("event: " + name + "\ndata: " + string(b) + "\n\n")
	e.mu.Lock()
	defer e.mu.Unlock()
	for ch := range e.subs {
		select {
		case ch <- msg:
		default:
		}
	}
}

func (s *Server) ControlHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /control/v1/clients", s.controlClients)
	mux.HandleFunc("POST /control/v1/clients/{id}/{action}", s.controlClientAction)
	mux.HandleFunc("DELETE /control/v1/clients/{id}", s.controlRemoveClient)
	mux.HandleFunc("GET /control/v1/events", s.controlEvents)
	mux.HandleFunc("GET /control/v1/downloads", s.controlDownloads)
	mux.HandleFunc("POST /control/v1/downloads/{id}/{action}", s.controlDownloadAction)
	mux.HandleFunc("GET /control/v1/models", s.controlModels)
	mux.HandleFunc("DELETE /control/v1/models/{id}", s.controlDeleteModel)
	mux.HandleFunc("POST /control/v1/models/{id}/check", s.controlCheckModel)
	mux.HandleFunc("GET /control/v1/needs", s.controlNeeds)
	mux.HandleFunc("GET /control/v1/disk", s.controlDisk)
	return mux
}

// DiskModel is one model in a disk report.
type DiskModel struct {
	ID        string `json:"id"`
	Repo      string `json:"repo"`
	SizeBytes int64  `json:"size_bytes"`
}

// DiskShare is the disk space attributable to one client: the models only it
// uses (asked for or ran).
type DiskShare struct {
	ClientID   string      `json:"client_id"`
	ClientName string      `json:"client_name,omitempty"`
	Bytes      int64       `json:"bytes"`
	Models     []DiskModel `json:"models"`
}

func (s *Server) controlDisk(w http.ResponseWriter, r *http.Request) {
	models, err := s.store.Models()
	if err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	clients, err := s.store.Clients()
	if err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	shares := map[string]*DiskShare{}
	for _, c := range clients {
		shares[c.ID] = &DiskShare{ClientID: c.ID, ClientName: c.Name, Models: []DiskModel{}}
	}
	unused := DiskShare{Models: []DiskModel{}}
	for _, m := range models {
		uses, err := s.store.Usage(m.ID)
		if err != nil {
			writeErr(w, &APIError{500, "internal", err.Error()})
			return
		}
		dm := DiskModel{ID: m.ID, Repo: m.Repo, SizeBytes: sizeOnDisk(s.store.ModelDir(m.ID))}
		switch len(uses) {
		case 0:
			unused.Bytes += dm.SizeBytes
			unused.Models = append(unused.Models, dm)
		case 1:
			for id := range uses {
				sh := shares[id]
				if sh == nil {
					sh = &DiskShare{ClientID: id, Models: []DiskModel{}}
					shares[id] = sh
				}
				sh.Bytes += dm.SizeBytes
				sh.Models = append(sh.Models, dm)
			}
		}
	}
	apps := make([]*DiskShare, 0, len(shares))
	for _, sh := range shares {
		apps = append(apps, sh)
	}
	sort.Slice(apps, func(i, j int) bool {
		if apps[i].Bytes != apps[j].Bytes {
			return apps[i].Bytes > apps[j].Bytes
		}
		return apps[i].ClientID < apps[j].ClientID
	})
	writeJSON(w, 200, map[string]any{"apps": apps, "unused": map[string]any{"bytes": unused.Bytes, "models": unused.Models}})
}

// NeedView is a need as the control interface shows it, with the client's name.
type NeedView struct {
	*Need
	ClientName string `json:"client_name,omitempty"`
}

func (s *Server) controlNeeds(w http.ResponseWriter, r *http.Request) {
	needs, err := s.store.Needs()
	if err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	out := make([]NeedView, 0, len(needs))
	for _, n := range needs {
		v := NeedView{Need: n}
		if c, _ := s.store.Client(n.ClientID); c != nil {
			v.ClientName = c.Name
		}
		out = append(out, v)
	}
	writeJSON(w, 200, map[string]any{"needs": out})
}

// ModelView is a model as the control interface shows it.
type ModelView struct {
	*Model
	// Capabilities are the model's tags: the identifiers the apps reported.
	Capabilities []string  `json:"capabilities"`
	SizeBytes    int64     `json:"size_bytes"`
	UsedBy       []UseView `json:"used_by"` // empty when no client asked for or ran it
}

// UseView is one client's use of a model.
type UseView struct {
	ClientID     string `json:"client_id"`
	ClientName   string `json:"client_name,omitempty"`
	ClientStatus string `json:"client_status,omitempty"`
	*Use
}

// sizeOnDisk is the total size of the regular files under dir.
func sizeOnDisk(dir string) int64 {
	var n int64
	_ = filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() {
			if fi, err := d.Info(); err == nil {
				n += fi.Size()
			}
		}
		return nil
	})
	return n
}

func (s *Server) controlModels(w http.ResponseWriter, r *http.Request) {
	models, err := s.store.Models()
	if err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	out := make([]ModelView, 0, len(models))
	for _, m := range models {
		uses, err := s.store.Usage(m.ID)
		if err != nil {
			writeErr(w, &APIError{500, "internal", err.Error()})
			return
		}
		v := ModelView{Model: m, Capabilities: s.store.Tags(m.ID), SizeBytes: sizeOnDisk(s.store.ModelDir(m.ID)), UsedBy: []UseView{}}
		for id, use := range uses {
			uv := UseView{ClientID: id, Use: use}
			if c, _ := s.store.Client(id); c != nil {
				uv.ClientName, uv.ClientStatus = c.Name, c.Status
			}
			v.UsedBy = append(v.UsedBy, uv)
		}
		sort.Slice(v.UsedBy, func(a, b int) bool { return v.UsedBy[a].ClientID < v.UsedBy[b].ClientID })
		out = append(out, v)
	}
	writeJSON(w, 200, map[string]any{"models": out})
}

func (s *Server) controlDeleteModel(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	// A model still downloading is not stored yet: its download is what the
	// user can stop.
	if s.dl.Running(id) {
		writeErr(w, &APIError{409, "download_running", "the model's download is in progress; cancel the download to stop it"})
		return
	}
	if _, err := s.store.Model(id); err != nil {
		writeErr(w, &APIError{404, "model_not_found", id})
		return
	}
	// The user can delete any model, one apps use included; its usage
	// records go with it, and an app that needs it again asks for it again.
	s.Unload(id)
	if err := os.RemoveAll(s.store.ModelDir(id)); err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	if err := s.store.DeleteUsage(id); err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	s.store.notify("models")
	writeJSON(w, 200, map[string]string{"deleted": id})
}

func (s *Server) controlDownloads(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, 200, map[string]any{"downloads": s.dl.List()})
}

func (s *Server) controlDownloadAction(w http.ResponseWriter, r *http.Request) {
	var j *Job
	var apiErr *APIError
	switch r.PathValue("action") {
	case "cancel":
		j, apiErr = s.dl.Cancel(r.PathValue("id"))
	case "retry":
		j, apiErr = s.dl.Retry(r.PathValue("id"))
	default:
		apiErr = &APIError{404, "not_found", "the actions are cancel and retry"}
	}
	if apiErr != nil {
		writeErr(w, apiErr)
		return
	}
	writeJSON(w, 200, j)
}

func (s *Server) controlClients(w http.ResponseWriter, r *http.Request) {
	cs, err := s.store.Clients()
	if err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	out := make([]ClientView, 0, len(cs))
	for _, c := range cs {
		out = append(out, viewClient(c))
	}
	writeJSON(w, 200, map[string]any{"clients": out})
}

func (s *Server) controlClientAction(w http.ResponseWriter, r *http.Request) {
	status, ok := map[string]string{"accept": "accepted", "reject": "rejected"}[r.PathValue("action")]
	if !ok {
		writeErr(w, &APIError{404, "not_found", "the actions are accept and reject"})
		return
	}
	id := r.PathValue("id")
	if err := s.store.SetStatus(id, status); err != nil {
		writeErr(w, &APIError{404, "not_found", err.Error()})
		return
	}
	c, err := s.store.Client(id)
	if err != nil || c == nil {
		writeErr(w, &APIError{500, "internal", "client vanished"})
		return
	}
	writeJSON(w, 200, viewClient(c))
}

func (s *Server) controlRemoveClient(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if c, err := s.store.Client(id); err != nil || c == nil {
		writeErr(w, &APIError{404, "not_found", "no client with id " + id})
		return
	}
	if err := s.store.RemoveClient(id); err != nil {
		writeErr(w, &APIError{500, "internal", err.Error()})
		return
	}
	writeJSON(w, 200, map[string]string{"removed": id})
}

func (s *Server) controlEvents(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeErr(w, &APIError{500, "internal", "streaming unsupported"})
		return
	}
	ch := s.events.subscribe()
	defer s.events.unsubscribe(ch)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(200)
	flusher.Flush()
	for {
		select {
		case <-r.Context().Done():
			return
		case msg := <-ch:
			if _, err := w.Write(msg); err != nil {
				return
			}
			flusher.Flush()
		}
	}
}

// listenControl creates the control socket at path with mode 0600, in a
// directory it creates with mode 0700 when missing. A stale socket file left by
// a hub that did not stop cleanly is replaced.
func listenControl(path string) (net.Listener, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	if fi, err := os.Lstat(path); err == nil && fi.Mode()&os.ModeSocket != 0 {
		_ = os.Remove(path)
	}
	old := syscall.Umask(0o177)
	ln, err := net.Listen("unix", path)
	syscall.Umask(old)
	if err != nil {
		return nil, err
	}
	if err := os.Chmod(path, 0o600); err != nil {
		ln.Close()
		return nil, err
	}
	return ln, nil
}

// controlCheckModel runs the runtime's check again on a stored model's own
// files, downloading nothing, and records the ways it loads the model now.
// A check that fails changes nothing.
func (s *Server) controlCheckModel(w http.ResponseWriter, r *http.Request) {
	m, apiErr := s.Recheck(r.Context(), r.PathValue("id"))
	if apiErr != nil {
		writeErr(w, apiErr)
		return
	}
	writeJSON(w, 200, map[string]any{"model_id": m.ID, "loaders": m.Loaders})
}
