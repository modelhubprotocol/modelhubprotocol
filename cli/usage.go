package main

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// Use is what the hub records about one client and one model, kept on this
// computer in usage.json and shown only through the control interface, never to
// clients.
type Use struct {
	// Capabilities the client asked the model for, in its download requests.
	Capabilities []string `json:"capabilities"`
	// Capabilities the client ran the model with.
	UsedCapabilities []string   `json:"used_capabilities"`
	FirstAsked       *time.Time `json:"first_asked,omitempty"`
	LastAsked        *time.Time `json:"last_asked,omitempty"`
	FirstUsed        *time.Time `json:"first_used,omitempty"`
	LastUsed         *time.Time `json:"last_used,omitempty"`
	// Runs by capability: how many succeeded and the time they took.
	Runs map[string]*RunStats `json:"runs"`
	// Failed runs: how many, and the last ones' errors.
	Failures *Failures `json:"failures,omitempty"`
	// Fit tests the client ran on the model, by the SHA-256 of the suite.
	FitTests map[string]*FitTest `json:"fit_tests,omitempty"`
}

// FitTest is a fit test's result as the hub remembers it, so the same test is
// not run twice.
type FitTest struct {
	Suite     string         `json:"suite"`
	Passed    bool           `json:"passed"`
	PassRatio float64        `json:"pass_ratio"`
	TestedAt  time.Time      `json:"tested_at"`
	Result    map[string]any `json:"result"` // the response as first given
}

// Failures counts a client's failed runs of a model and keeps the last errors.
type Failures struct {
	Count  int        `json:"count"`
	Errors []RunError `json:"errors"` // the last maxRunErrors, oldest first
}

// RunError is one failed run.
type RunError struct {
	Capability string    `json:"capability"`
	Code       string    `json:"code"`
	Message    string    `json:"message"`
	At         time.Time `json:"at"`
}

const maxRunErrors = 20

// RunStats counts a client's successful runs of a model with one capability.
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
		use = &Use{Capabilities: []string{}, UsedCapabilities: []string{}, Runs: map[string]*RunStats{}}
		u[modelID][clientID] = use
	}
	f(use, time.Now().UTC())
	return s.saveUsage(u)
}

// RecordAsk records that a client asked for a model (a download request), with
// the capabilities it asked for.
func (s *Store) RecordAsk(modelID, clientID string, caps []string) error {
	return s.updateUse(modelID, clientID, func(use *Use, now time.Time) {
		use.Capabilities = union(use.Capabilities, caps)
		if use.FirstAsked == nil {
			use.FirstAsked = &now
		}
		use.LastAsked = &now
	})
}

// RecordRun records that a client ran a model with a capability, and how long
// the run took.
func (s *Store) RecordRun(modelID, clientID, capability string, took time.Duration) error {
	return s.updateUse(modelID, clientID, func(use *Use, now time.Time) {
		use.UsedCapabilities = union(use.UsedCapabilities, []string{capability})
		if use.Runs == nil {
			use.Runs = map[string]*RunStats{}
		}
		st := use.Runs[capability]
		if st == nil {
			st = &RunStats{}
			use.Runs[capability] = st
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

// RecordFailure records that a client's run of a model failed, and why.
func (s *Store) RecordFailure(modelID, clientID, capability string, e *APIError) error {
	return s.updateUse(modelID, clientID, func(use *Use, now time.Time) {
		if use.Failures == nil {
			use.Failures = &Failures{Errors: []RunError{}}
		}
		use.Failures.Count++
		use.Failures.Errors = append(use.Failures.Errors, RunError{Capability: capability, Code: e.Code, Message: e.Message, At: now})
		if n := len(use.Failures.Errors); n > maxRunErrors {
			use.Failures.Errors = use.Failures.Errors[n-maxRunErrors:]
		}
	})
}

// FitTestResult is the remembered result of a client's suite on a model, or nil.
func (s *Store) FitTestResult(modelID, clientID, suiteSHA string) (*FitTest, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	u, err := s.loadUsage()
	if err != nil {
		return nil, err
	}
	if use := u[modelID][clientID]; use != nil && use.FitTests != nil {
		return use.FitTests[suiteSHA], nil
	}
	return nil, nil
}

// RecordFitTest remembers a client's suite result on a model.
func (s *Store) RecordFitTest(modelID, clientID, suiteSHA string, ft *FitTest) error {
	return s.updateUse(modelID, clientID, func(use *Use, now time.Time) {
		if use.FitTests == nil {
			use.FitTests = map[string]*FitTest{}
		}
		use.FitTests[suiteSHA] = ft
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

// Need is a need nothing on this computer could serve: a client's resolve that
// answered missing. Kept in needs.json, shown only through the control interface.
type Need struct {
	ClientID   string    `json:"client_id"`
	Capability string    `json:"capability"`
	Preferred  *modelRef `json:"preferred,omitempty"`
	Formats    []string  `json:"formats,omitempty"`
	Count      int       `json:"count"`
	FirstAt    time.Time `json:"first_at"`
	LastAt     time.Time `json:"last_at"`
}

func (n *Need) key() string {
	k := n.ClientID + "\x00" + n.Capability + "\x00" + strings.Join(n.Formats, ",")
	if n.Preferred != nil {
		k += "\x00" + n.Preferred.Repo + "\x00" + n.Preferred.Revision + "\x00" + strings.Join(n.Preferred.Files, ",")
	}
	return k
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

// RecordNeed records a need no model on this computer could serve, counting
// repeats of the same need by the same client.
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
	return os.Rename(tmp, s.needsPath())
}

// Needs lists the needs nothing on this computer could serve, oldest first.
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
