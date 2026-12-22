package main

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sort"
	"time"
)

// Use is what the hub records about one client and one model, kept on this
// computer in usage.json and shown only through the control interface, never to
// clients.
type Use struct {
	// Capabilities are the identifiers the client reported for the model,
	// from the combinations in its download requests: the model's tags.
	Capabilities []string   `json:"capabilities"`
	FirstAsked   *time.Time `json:"first_asked,omitempty"`
	LastAsked    *time.Time `json:"last_asked,omitempty"`
	FirstUsed    *time.Time `json:"first_used,omitempty"`
	LastUsed     *time.Time `json:"last_used,omitempty"`
	// Loads is how many times the client loaded the model.
	Loads int `json:"loads"`
	// Runs are the client's calls to the model's runtime that succeeded, by
	// call: how many and the time they took.
	Runs map[string]*RunStats `json:"runs"`
	// Failures are its loads and calls that failed: how many, and the last errors.
	Failures *Failures `json:"failures,omitempty"`
}

// Failures counts a client's failed loads and calls of a model and keeps the
// last errors.
type Failures struct {
	Count  int        `json:"count"`
	Errors []RunError `json:"errors"` // the last maxRunErrors, oldest first
}

// RunError is one failed load or call.
type RunError struct {
	Call    string    `json:"call"`
	Code    string    `json:"code"`
	Message string    `json:"message"`
	At      time.Time `json:"at"`
}

const maxRunErrors = 20

// RunStats counts a client's successful calls of one kind.
type RunStats struct {
	Count       int   `json:"count"`
	TotalMillis int64 `json:"total_millis"`
}

// usageMap is model id -> client id -> use.
type usageMap map[string]map[string]*Use

func (s *Store) usagePath() string { return filepath.Join(s.home, "usage.json") }

func (s *Store) loadUsage() (usageMap, error) {
	u := usageMap{}
	b, err := os.ReadFile(s.usagePath())
	if errors.Is(err, os.ErrNotExist) {
		return u, nil
	}
	if err != nil {
		return nil, err
	}
	return u, json.Unmarshal(b, &u)
}

func (s *Store) saveUsage(u usageMap) error {
	b, _ := json.MarshalIndent(u, "", "  ")
	tmp := s.usagePath() + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmp, s.usagePath()); err != nil {
		return err
	}
	s.notify("models") // usage is shown with the models (used by)
	return nil
}

func (s *Store) updateUse(modelID, clientID string, f func(*Use, time.Time)) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	u, err := s.loadUsage()
	if err != nil {
		return err
	}
	if u[modelID] == nil {
		u[modelID] = map[string]*Use{}
	}
	use := u[modelID][clientID]
	if use == nil {
		use = &Use{Capabilities: []string{}, Runs: map[string]*RunStats{}}
		u[modelID][clientID] = use
	}
	f(use, time.Now().UTC())
	return s.saveUsage(u)
}

// identifiers are the identifiers in a combination, in order, once each.
func identifiers(combination [][]string) []string {
	var out []string
	for _, and := range combination {
		out = union(out, and)
	}
	return out
}

// RecordAsk records a client's download request for a model and tags the model
// with every identifier in its combination.
func (s *Store) RecordAsk(modelID, clientID string, combination [][]string) error {
	return s.updateUse(modelID, clientID, func(use *Use, now time.Time) {
		use.Capabilities = union(use.Capabilities, identifiers(combination))
		if use.FirstAsked == nil {
			use.FirstAsked = &now
		}
		use.LastAsked = &now
	})
}

// RecordLoad records that a client loaded a model.
func (s *Store) RecordLoad(modelID, clientID string) error {
	return s.updateUse(modelID, clientID, func(use *Use, now time.Time) {
		use.Loads++
		if use.FirstUsed == nil {
			use.FirstUsed = &now
		}
		use.LastUsed = &now
	})
}

// RecordRun records a client's call to a model's runtime that succeeded, and
// how long it took.
func (s *Store) RecordRun(modelID, clientID, call string, took time.Duration) error {
	return s.updateUse(modelID, clientID, func(use *Use, now time.Time) {
		if use.Runs == nil {
			use.Runs = map[string]*RunStats{}
		}
		st := use.Runs[call]
		if st == nil {
			st = &RunStats{}
			use.Runs[call] = st
		}
		st.Count++
		st.TotalMillis += took.Milliseconds()
		if use.FirstUsed == nil {
			use.FirstUsed = &now
		}
		use.LastUsed = &now
	})
}

// Usage returns each client's use of a model.
func (s *Store) Usage(modelID string) (map[string]*Use, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	u, err := s.loadUsage()
	if err != nil {
		return nil, err
	}
	if u[modelID] == nil {
		return map[string]*Use{}, nil
	}
	return u[modelID], nil
}

// Tags are a model's tags: the identifiers every client reported for it.
func (s *Store) Tags(modelID string) []string {
	uses, err := s.Usage(modelID)
	if err != nil {
		return []string{}
	}
	ids := make([]string, 0, len(uses))
	for id := range uses {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	tags := []string{}
	for _, id := range ids {
		tags = union(tags, uses[id].Capabilities)
	}
	return tags
}

// matches reports whether tags hold every identifier of at least one inner
// array of a combination: the outer array is OR, each inner array AND.
func matches(tags []string, combination [][]string) bool {
	for _, and := range combination {
		if len(and) > 0 && subset(and, tags) {
			return true
		}
	}
	return false
}

// RecordFailure records that a client's load or call of a model failed, and why.
func (s *Store) RecordFailure(modelID, clientID, call string, e *APIError) error {
	return s.updateUse(modelID, clientID, func(use *Use, now time.Time) {
		if use.Failures == nil {
			use.Failures = &Failures{Errors: []RunError{}}
		}
		use.Failures.Count++
		use.Failures.Errors = append(use.Failures.Errors, RunError{Call: call, Code: e.Code, Message: e.Message, At: now})
		if n := len(use.Failures.Errors); n > maxRunErrors {
			use.Failures.Errors = use.Failures.Errors[n-maxRunErrors:]
		}
	})
}

// DeleteUsage forgets every use of a model, when the model is deleted.
func (s *Store) DeleteUsage(modelID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	u, err := s.loadUsage()
	if err != nil {
		return err
	}
	if _, ok := u[modelID]; !ok {
		return nil
	}
	delete(u, modelID)
	return s.saveUsage(u)
}

// Need is an ask for a model this computer does not have: the client, the
// model's URL and the capability combination it asked with. Kept in
// needs.json, shown only through the control interface.
type Need struct {
	ClientID     string     `json:"client_id"`
	URL          string     `json:"url"`
	Parts        []string   `json:"parts,omitempty"`
	Capabilities [][]string `json:"capabilities"`
	Count        int        `json:"count"`
	FirstAt      time.Time  `json:"first_at"`
	LastAt       time.Time  `json:"last_at"`
}

func (n *Need) key() string {
	b, _ := json.Marshal([]any{n.ClientID, n.URL, n.Parts, n.Capabilities})
	return string(b)
}

func (s *Store) needsPath() string { return filepath.Join(s.home, "needs.json") }

func (s *Store) loadNeeds() ([]*Need, error) {
	var out []*Need
	b, err := os.ReadFile(s.needsPath())
	if errors.Is(err, os.ErrNotExist) {
		return []*Need{}, nil
	}
	if err != nil {
		return nil, err
	}
	return out, json.Unmarshal(b, &out)
}

// RecordNeed records an ask for a model this computer does not have, counting
// repeats of the same ask by the same client.
func (s *Store) RecordNeed(n Need) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	needs, err := s.loadNeeds()
	if err != nil {
		return err
	}
	now := time.Now().UTC()
	found := false
	for _, e := range needs {
		if e.key() == n.key() {
			e.Count++
			e.LastAt = now
			found = true
			break
		}
	}
	if !found {
		n.Count, n.FirstAt, n.LastAt = 1, now, now
		needs = append(needs, &n)
	}
	return s.saveNeedsLocked(needs)
}

func (s *Store) saveNeedsLocked(needs []*Need) error {
	b, _ := json.MarshalIndent(needs, "", "  ")
	tmp := s.needsPath() + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmp, s.needsPath()); err != nil {
		return err
	}
	s.notify("needs")
	return nil
}

// Needs lists the asks for models this computer does not have, oldest first.
func (s *Store) Needs() ([]*Need, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.loadNeeds()
}

// RemoveClient is the user removing an app: its registration and token, its
// usage records on every model and its recorded needs are deleted. The models
// it used stay. If the app comes back, it registers as new.
func (s *Store) RemoveClient(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	clients, err := s.loadClients()
	if err != nil {
		return err
	}
	if _, ok := clients[id]; !ok {
		return errors.New("no client with id " + id)
	}
	u, err := s.loadUsage()
	if err != nil {
		return err
	}
	needs, err := s.loadNeeds()
	if err != nil {
		return err
	}
	delete(clients, id)
	if err := s.saveClients(clients); err != nil {
		return err
	}
	for modelID, uses := range u {
		delete(uses, id)
		if len(uses) == 0 {
			delete(u, modelID)
		}
	}
	if err := s.saveUsage(u); err != nil {
		return err
	}
	kept := needs[:0]
	for _, n := range needs {
		if n.ClientID != id {
			kept = append(kept, n)
		}
	}
	return s.saveNeedsLocked(kept)
}
