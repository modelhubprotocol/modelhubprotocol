package main

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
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
	Reason    string    `json:"reason,omitempty"`
	Status    string    `json:"status"` // pending, accepted, rejected, revoked
	Token     string    `json:"token"`
	CreatedAt time.Time `json:"created_at"`
	// AcceptedAt is when the user last accepted the client; nil until then.
	AcceptedAt *time.Time `json:"accepted_at,omitempty"`
}

// Model is a model in the hub's store.
type Model struct {
	ID           string            `json:"id"`
	Source       string            `json:"source"`
	Repo         string            `json:"repo"`
	Revision     string            `json:"revision"`
	Format       string            `json:"format"`
	Capabilities []string          `json:"capabilities"`
	Files        []string          `json:"files"`
	SHA256       map[string]string `json:"sha256,omitempty"`
	AddedAt      time.Time         `json:"added_at"`
}

// Store keeps clients and models on disk under Home().
type Store struct {
	mu   sync.Mutex
	home string
	// changed, when set, is told what changed ("clients" or "models") after
	// every save, so a hub UI can update on events instead of polling.
	changed func(what string)
}

func (s *Store) notify(what string) {
	if s.changed != nil {
		s.changed(what)
	}
}

func NewStore(home string) (*Store, error) {
	for _, d := range []string{home, filepath.Join(home, "models")} {
		if err := os.MkdirAll(d, 0o700); err != nil {
			return nil, err
		}
	}
	return &Store{home: home}, nil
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
// reports whether the client is new.
func (s *Store) Register(id, name, reason string) (c *Client, created bool, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, err := s.loadClients()
	if err != nil {
		return nil, false, err
	}
	if c, ok := m[id]; ok {
		return c, false, nil
	}
	c = &Client{ID: id, Name: name, Reason: reason, Status: "pending", Token: newToken(), CreatedAt: time.Now().UTC()}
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

// StoredModelID is the store's name for a model by its full name: the repo, the
// revision and, for formats whose repos hold several variants side by side
// (GGUF quantizations, ONNX exports), the weights files that pick the variant.
// So two quantizations of one repo are stored apart. A model stored under an
// id from before this rule keeps it: models are found by their full name
// (FindModel), not by id.
func StoredModelID(repo, revision string, files []string) string {
	var variant []string
	for _, f := range files {
		if isVariantFile(f) {
			variant = append(variant, strings.ReplaceAll(strings.TrimSuffix(f, filepath.Ext(f)), "/", "-"))
		}
	}
	id := ModelID(repo, revision)
	if len(variant) == 0 {
		return id
	}
	sort.Strings(variant)
	return id + "--" + unsafeID.ReplaceAllString(strings.Join(variant, "_"), "_")
}

// FindModel is the stored model with this full name: the repo, the revision and
// every file in files (none given matches any stored files of that repo and
// revision), except for formats whose repos hold several variants side by
// side, GGUF quantizations and ONNX exports: the variant is in the file, so such
// a model matches only when files names its weights file (.gguf, .onnx), and a
// request for the bare repo is never handed one of its stored variants. With
// several matches, the first by id.
func (s *Store) FindModel(repo, revision string, files []string) *Model {
	if revision == "" {
		revision = "main"
	}
	models, err := s.Models()
	if err != nil {
		return nil
	}
	sort.Slice(models, func(i, j int) bool { return models[i].ID < models[j].ID })
	for _, m := range models {
		if m.Repo == repo && m.Revision == revision && subset(files, m.Files) && namesVariant(m.Format, files) {
			return m
		}
	}
	return nil
}

// variantExt is, for each format whose repos hold several variants side by
// side, the extension of the weights file that names the variant.
var variantExt = map[string]string{"gguf": ".gguf", "onnx": ".onnx"}

// isVariantFile reports whether f is a weights file that names a variant.
func isVariantFile(f string) bool {
	ext := strings.ToLower(filepath.Ext(f))
	for _, v := range variantExt {
		if ext == v {
			return true
		}
	}
	return false
}

// namesVariant reports whether files names a variant's weights file, for a
// format that needs one; formats without variants always do.
func namesVariant(format string, files []string) bool {
	ext, ok := variantExt[format]
	if !ok {
		return true
	}
	for _, f := range files {
		if strings.EqualFold(filepath.Ext(f), ext) {
			return true
		}
	}
	return false
}

// ModelID is the store's name for a repo at a revision.
func ModelID(repo, revision string) string {
	if revision == "" {
		revision = "main"
	}
	return unsafeID.ReplaceAllString(strings.ReplaceAll(repo, "/", "--"), "_") + "@" + unsafeID.ReplaceAllString(revision, "_")
}

func (s *Store) ModelDir(id string) string { return filepath.Join(s.home, "models", id) }

func (s *Store) SaveModel(m *Model) error {
	b, _ := json.MarshalIndent(m, "", "  ")
	if err := os.WriteFile(filepath.Join(s.ModelDir(m.ID), "model.json"), b, 0o600); err != nil {
		return err
	}
	s.notify("models")
	return nil
}

// Model reads a stored model. Its capabilities are worked out again from its
// files each time, by its format's engine, so what it can do never depends on
// what clients declared.
func (s *Store) Model(id string) (*Model, error) {
	b, err := os.ReadFile(filepath.Join(s.ModelDir(id), "model.json"))
	if err != nil {
		return nil, err
	}
	var m Model
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	config, _ := os.ReadFile(filepath.Join(s.ModelDir(id), "config.json"))
	m.Capabilities = modelCapabilities(m.Format, m.Repo, m.Files, config)
	if m.Capabilities == nil {
		m.Capabilities = []string{}
	}
	return &m, nil
}

func (s *Store) Models() ([]*Model, error) {
	ents, err := os.ReadDir(filepath.Join(s.home, "models"))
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
