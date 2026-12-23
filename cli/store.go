package main

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
)

// Home is the hub's data directory: discovery file, clients, models.
// MHP_HOME overrides the default ~/.modelhub.
func Home() string {
	if h := os.Getenv("MHP_HOME"); h != "" {
		return h
	}
	d, _ := os.UserHomeDir()
	return filepath.Join(d, ".modelhub")
}

// Client is a registered app or agent.
type Client struct {
	ID        string    `json:"id"`
	Name      string    `json:"name"`
	Tagline   string    `json:"tagline"`
	Status    string    `json:"status"` // pending, accepted, rejected, revoked
	Token     string    `json:"token"`
	CreatedAt time.Time `json:"created_at"`
	// AcceptedAt is when the user last accepted the client; nil until then.
	AcceptedAt *time.Time `json:"accepted_at,omitempty"`
}

// UnmarshalJSON reads a record from before mhp/0.2's tagline: its reason is
// read as the tagline.
func (c *Client) UnmarshalJSON(b []byte) error {
	type plain Client
	var r struct {
		plain
		Reason string `json:"reason"`
	}
	if err := json.Unmarshal(b, &r); err != nil {
		return err
	}
	*c = Client(r.plain)
	if c.Tagline == "" {
		c.Tagline = r.Reason
	}
	return nil
}

// Model is a model in the hub's store.
type Model struct {
	ID string `json:"id"`
	// URL is the model as clients name it.
	URL      string `json:"url"`
	Source   string `json:"source"`
	Repo     string `json:"repo"`
	Revision string `json:"revision"`
	// Path is the file or folder the URL names, empty for a repository.
	Path    string `json:"path,omitempty"`
	Commit  string `json:"commit,omitempty"`
	Format  string `json:"format"`
	Runtime string `json:"runtime"`
	// Files are the files fetched, by their path in the model's folder.
	Files []string `json:"files"`
	// Checksums are the ones Hugging Face publishes, by file.
	Checksums map[string]string `json:"checksums,omitempty"`
	// Main is the file the runtime loads (GGUF, ONNX); Projector is a GGUF
	// model's projector file.
	Main      string `json:"main,omitempty"`
	Projector string `json:"projector,omitempty"`
	// Parts are the URLs of the parts the request names next to the model's
	// URL, in their order.
	Parts []string `json:"parts,omitempty"`
	// FluidRepo is FluidAudio's name for a Core ML model, and FluidParts its
	// names for the model's parts.
	FluidRepo  string   `json:"fluid_repo,omitempty"`
	FluidParts []string `json:"fluid_parts,omitempty"`
	// KitModel is argmax-oss-swift's name for a Core ML model, its repository
	// and the folder its URL names, and KitParts its names for the parts.
	KitModel string   `json:"kit_model,omitempty"`
	KitParts []string `json:"kit_parts,omitempty"`
	// Loaders are the ways the runtime loaded the model in the check before
	// download: mlx-swift-lm's libraries, FluidAudio's managers,
	// argmax-oss-swift's kits.
	Loaders []string  `json:"loaders,omitempty"`
	AddedAt time.Time `json:"added_at"`
}

// Store keeps clients, usage, needs and downloads under its home, and models
// in its models folder: home/models, or a folder of models other hubs share.
type Store struct {
	mu     sync.Mutex
	home   string
	models string
	// changed, when set, is told what changed ("clients", "models" or "needs") after
	// every save, so a hub UI can update on events instead of polling.
	changed func(what string)
}

func (s *Store) notify(what string) {
	if s.changed != nil {
		s.changed(what)
	}
}

func NewStore(home string) (*Store, error) {
	return NewStoreWithModels(home, filepath.Join(home, "models"))
}

// NewStoreWithModels is a store whose models are in a folder of their own,
// apart from its home. Only finished models are put there: downloads in
// progress and stand-ins stay in the home, so hubs sharing the folder never
// meet each other's unfinished work.
func NewStoreWithModels(home, models string) (*Store, error) {
	for _, d := range []string{home, models, filepath.Join(home, "partial")} {
		if err := os.MkdirAll(d, 0o700); err != nil {
			return nil, err
		}
	}
	return &Store{home: home, models: models}, nil
}

// partialDir is where a download's attempt is written before it is moved into
// the models folder.
func (s *Store) partialDir(id string) string {
	return filepath.Join(s.home, "partial", id+".partial-"+newToken()[:8])
}

func (s *Store) clientsPath() string { return filepath.Join(s.home, "clients.json") }

func (s *Store) loadClients() (map[string]*Client, error) {
	m := map[string]*Client{}
	b, err := os.ReadFile(s.clientsPath())
	if errors.Is(err, os.ErrNotExist) {
		return m, nil
	}
	if err != nil {
		return nil, err
	}
	return m, json.Unmarshal(b, &m)
}

func (s *Store) saveClients(m map[string]*Client) error {
	b, _ := json.MarshalIndent(m, "", "  ")
	tmp := s.clientsPath() + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmp, s.clientsPath()); err != nil {
		return err
	}
	s.notify("clients")
	return nil
}

// Register adds a client as pending, or returns the existing record; created
// reports whether the registration is a new ask. A rejection is for one ask
// only: a rejected client that registers again asks again, and is pending,
// with the name and tagline it gives.
func (s *Store) Register(id, name, tagline string) (c *Client, created bool, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, err := s.loadClients()
	if err != nil {
		return nil, false, err
	}
	if c, ok := m[id]; ok {
		if c.Status != "rejected" {
			return c, false, nil
		}
		c.Name, c.Tagline, c.Status, c.CreatedAt = name, tagline, "pending", time.Now().UTC()
		return c, true, s.saveClients(m)
	}
	c = &Client{ID: id, Name: name, Tagline: tagline, Status: "pending", Token: newToken(), CreatedAt: time.Now().UTC()}
	m[id] = c
	return c, true, s.saveClients(m)
}

// Client returns the client with this id, or nil.
func (s *Store) Client(id string) (*Client, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, err := s.loadClients()
	if err != nil {
		return nil, err
	}
	return m[id], nil
}

// ByToken finds the client a bearer token belongs to.
func (s *Store) ByToken(tok string) (*Client, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, err := s.loadClients()
	if err != nil {
		return nil, err
	}
	for _, c := range m {
		if tok != "" && c.Token == tok {
			return c, nil
		}
	}
	return nil, nil
}

// SetStatus is what the user does: accept, reject or revoke a client.
func (s *Store) SetStatus(id, status string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, err := s.loadClients()
	if err != nil {
		return err
	}
	c, ok := m[id]
	if !ok {
		return errors.New("no client with id " + id)
	}
	c.Status = status
	if status == "accepted" {
		now := time.Now().UTC()
		c.AcceptedAt = &now
	}
	return s.saveClients(m)
}

func (s *Store) Clients() ([]*Client, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, err := s.loadClients()
	if err != nil {
		return nil, err
	}
	out := make([]*Client, 0, len(m))
	for _, c := range m {
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out, nil
}

var unsafeID = regexp.MustCompile(`[^a-zA-Z0-9._-]+`)

// StoredModelID is the store's name for a model by its URL: the repository,
// the revision and the file or folder it names, so two variants of one
// repository are stored apart.
// The parts the request names are part of the name.
func StoredModelID(u *ModelURL, parts []*ModelURL) string {
	id := ModelID(u.Repo, u.Revision)
	part := func(p string) string {
		return unsafeID.ReplaceAllString(strings.ReplaceAll(strings.TrimSuffix(p, filepath.Ext(p)), "/", "-"), "_")
	}
	if u.Path != "" {
		id += "--" + part(u.Path)
	}
	for _, p := range parts {
		if p.Repo != u.Repo || p.Revision != u.Revision {
			id += "--" + ModelID(p.Repo, p.Revision)
		}
		if p.Path != "" {
			id += "--" + part(p.Path)
		}
	}
	return id
}

// FindModel is the stored model a URL and the parts it names name, or nil.
// A GGUF model stored with the one projector of its folder is the model a
// request naming that projector names.
func (s *Store) FindModel(u *ModelURL, parts []*ModelURL) *Model {
	if m, err := s.Model(StoredModelID(u, parts)); err == nil && m.URL == u.String() &&
		strings.Join(m.Parts, "\n") == strings.Join(partURLs(parts), "\n") {
		return m
	}
	if len(parts) == 1 && parts[0].Repo == u.Repo && parts[0].Revision == u.Revision {
		if m, err := s.Model(StoredModelID(u, nil)); err == nil && m.URL == u.String() && len(m.Parts) == 0 &&
			m.Format == "gguf" && m.Projector == parts[0].Path {
			return m
		}
	}
	return nil
}

// ModelID is the store's name for a repo at a revision.
func ModelID(repo, revision string) string {
	if revision == "" {
		revision = "main"
	}
	return unsafeID.ReplaceAllString(strings.ReplaceAll(repo, "/", "--"), "_") + "@" + unsafeID.ReplaceAllString(revision, "_")
}

func (s *Store) ModelDir(id string) string { return filepath.Join(s.models, id) }

func (s *Store) SaveModel(m *Model) error {
	b, _ := json.MarshalIndent(m, "", "  ")
	if err := os.WriteFile(filepath.Join(s.ModelDir(m.ID), "model.json"), b, 0o600); err != nil {
		return err
	}
	s.notify("models")
	return nil
}

// Model reads a stored model. The id must be a stored model's own name: a
// folder of the models folder, not a path (no separator, not . or ..) and
// not a link, whose model.json gives that id. Any other id names no model,
// so an id from a request never becomes a path outside the models folder.
func (s *Store) Model(id string) (*Model, error) {
	if id == "" || id == "." || id == ".." || strings.ContainsAny(id, `/\`) || filepath.Base(id) != id {
		return nil, fmt.Errorf("%q is not a model's name: %w", id, os.ErrNotExist)
	}
	if fi, err := os.Lstat(s.ModelDir(id)); err != nil || !fi.IsDir() {
		return nil, fmt.Errorf("no stored model %q: %w", id, os.ErrNotExist)
	}
	b, err := os.ReadFile(filepath.Join(s.ModelDir(id), "model.json"))
	if err != nil {
		return nil, err
	}
	var m Model
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	if m.ID != id {
		return nil, fmt.Errorf("the folder %q holds the model %q: %w", id, m.ID, os.ErrNotExist)
	}
	return &m, nil
}

func (s *Store) Models() ([]*Model, error) {
	ents, err := os.ReadDir(s.models)
	if err != nil {
		return nil, err
	}
	var out []*Model
	for _, e := range ents {
		if m, err := s.Model(e.Name()); err == nil {
			out = append(out, m)
		}
	}
	return out, nil
}

func newToken() string {
	b := make([]byte, 24)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// ModelLock is held by the one hub downloading a model into a models folder,
// from its check before download until the model is in place or the download
// ends: hubs that share a models folder never download the same model twice
// at once. The lock files are in the user's temporary folder, by the models
// folder's path, so the models folder holds only finished models.
type ModelLock struct {
	f    *os.File
	path string
}

// LockModel waits until no other download of the model into this store's
// models folder is running, then holds the lock for it.
func (s *Store) LockModel(ctx context.Context, id string) (*ModelLock, error) {
	abs, err := filepath.Abs(s.models)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256([]byte(abs))
	dir := filepath.Join(os.TempDir(), "mhp-locks", hex.EncodeToString(sum[:8]))
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	p := filepath.Join(dir, id+".lock")
	for {
		f, err := os.OpenFile(p, os.O_CREATE|os.O_RDWR, 0o600)
		if err != nil {
			return nil, err
		}
		if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err == nil {
			// The holder before removes the file as it lets go: the lock is
			// only good on the file still at the path.
			held, err1 := f.Stat()
			now, err2 := os.Stat(p)
			if err1 == nil && err2 == nil && os.SameFile(held, now) {
				return &ModelLock{f: f, path: p}, nil
			}
		} else if !errors.Is(err, syscall.EWOULDBLOCK) {
			f.Close()
			return nil, err
		}
		f.Close()
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(200 * time.Millisecond):
		}
	}
}

// Release lets go of the lock.
func (l *ModelLock) Release() {
	_ = os.Remove(l.path)
	_ = l.f.Close()
}
