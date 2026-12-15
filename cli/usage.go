package main

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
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
	return os.Rename(tmp, s.usagePath())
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
		use = &Use{Capabilities: []string{}, UsedCapabilities: []string{}}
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

// RecordUse records that a client ran a model with a capability.
func (s *Store) RecordUse(modelID, clientID, capability string) error {
	return s.updateUse(modelID, clientID, func(use *Use, now time.Time) {
		use.UsedCapabilities = union(use.UsedCapabilities, []string{capability})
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

// AddCapabilities adds capabilities to a stored model, so clients that ask for
// any of them are offered it. It does nothing for a model not in the store.
func (s *Store) AddCapabilities(modelID string, caps []string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, err := s.Model(modelID)
	if err != nil {
		return nil
	}
	merged := union(m.Capabilities, caps)
	if len(merged) == len(m.Capabilities) {
		return nil
	}
	m.Capabilities = merged
	return s.SaveModel(m)
}
