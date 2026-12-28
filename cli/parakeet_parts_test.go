package main

// Parakeet loads and runs on its own models: the CTC model vocabulary
// boosting runs on is fetched and loaded only when the app asks for it, as a
// part next to the model's url, and without it the boosting functions are
// refused. The models come from copies on this computer, served as Hugging
// Face serves them (the listings and checksums come from Hugging Face): set
// MHP_TEST_PARAKEET_V2_COPY to a folder holding
// FluidInference/parakeet-tdt-0.6b-v2-coreml's files, and
// MHP_TEST_PARAKEET_CTC_COPY to one holding
// FluidInference/parakeet-ctc-110m-coreml's.

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const (
	parakeetV2  = "https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v2-coreml"
	parakeetCtc = "https://huggingface.co/FluidInference/parakeet-ctc-110m-coreml"
)

// strictCopy refuses a file of any repository the copies do not map, so no
// model byte comes from Hugging Face.
type strictCopy struct{ *localCopy }

func (c strictCopy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if i := strings.Index(r.URL.Path, "/resolve/"); i > 0 && !strings.HasPrefix(r.URL.Path, "/api/") {
		if _, ok := c.repos[strings.TrimPrefix(r.URL.Path[:i], "/")]; !ok {
			c.mu.Lock()
			c.remote = append(c.remote, r.URL.Path)
			c.mu.Unlock()
			http.NotFound(w, r)
			return
		}
	}
	c.localCopy.ServeHTTP(w, r)
}

// parakeetHub is a hub with its own empty store whose Hugging Face is the
// copies: Parakeet v2's, and the CTC model's when withCtc.
func parakeetHub(t *testing.T, withCtc bool) (hubT, string, *localCopy) {
	t.Helper()
	v2, ctc := os.Getenv("MHP_TEST_PARAKEET_V2_COPY"), os.Getenv("MHP_TEST_PARAKEET_CTC_COPY")
	if v2 == "" || ctc == "" {
		t.Skip("set MHP_TEST_PARAKEET_V2_COPY and MHP_TEST_PARAKEET_CTC_COPY to folders holding copies of the models")
	}
	useBuiltHelpers(t)
	needRuntime(t, "coreml")
	repos := map[string]string{"FluidInference/parakeet-tdt-0.6b-v2-coreml": v2}
	if withCtc {
		repos["FluidInference/parakeet-ctc-110m-coreml"] = ctc
	}
	src := &localCopy{copyOnly: true, repos: repos}
	ts := httptest.NewServer(strictCopy{src})
	t.Cleanup(ts.Close)
	h := setupHubIn(t, nil, t.TempDir())
	t.Setenv("MHP_HF_ENDPOINT", ts.URL)
	h.srv.dl.hf = NewHF()
	return h, h.app("a"), src
}

// fetched is what the copies served: model bytes, listing bytes, and the
// files asked for that they refused.
func fetched(src *localCopy) (int64, int64, int) {
	src.mu.Lock()
	defer src.mu.Unlock()
	return src.local, src.listings, len(src.remote)
}

func downloadParakeet(t *testing.T, h hubT, tok string, parts ...string) *Model {
	t.Helper()
	body := ask(parakeetV2, and("transcribe"))
	if len(parts) > 0 {
		body["parts"] = parts
	}
	code, d := h.download(tok, body)
	if code != 202 || d["status"] != "done" {
		t.Fatalf("download: %d %v", code, d)
	}
	m, err := h.store.Model(d["model_id"].(string))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func ctcFiles(m *Model) []string {
	var out []string
	for _, f := range m.Files {
		if strings.Contains(f, "parakeet-ctc-") {
			out = append(out, f)
		}
	}
	return out
}

func call(t *testing.T, h hubT, tok, id, function string, args any) (int, map[string]any) {
	t.Helper()
	b, _ := json.Marshal(args)
	code, body := h.raw("POST", "/mhp/v1/models/"+id+"/api/"+function, tok, b)
	var out map[string]any
	_ = json.Unmarshal(body, &out)
	return code, out
}

func TestParakeetLoadsAndTranscribesWithoutTheCtcModel(t *testing.T) {
	h, tok, src := parakeetHub(t, false)
	m := downloadParakeet(t, h, tok)
	if files := ctcFiles(m); len(files) != 0 {
		t.Errorf("the model holds the CTC model's files %v, which no app asked for", files)
	}
	if _, err := os.Stat(filepath.Join(fluidHome(h.store.ModelDir(m.ID)), "Library/Application Support/FluidAudio/Models/parakeet-ctc-110m-coreml")); err == nil {
		t.Error("the model's folder holds a CTC model")
	}
	local, listings, refused := fetched(src)
	if code, out := h.do("POST", "/mhp/v1/models/"+m.ID+"/load", tok, map[string]any{"options": map[string]any{"manager": "AsrManager"}}); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	_, state := call(t, h, tok, m.ID, "make_decoder_state", map[string]any{})
	_, samples := speech(t, "The quick brown fox jumps over the lazy dog.")
	code, out := call(t, h, tok, m.ID, "transcribe", map[string]any{
		"audio_samples": base64.StdEncoding.EncodeToString(samples), "decoder_state": state["decoder_state"]})
	if text, _ := out["text"].(string); code != 200 || !strings.Contains(strings.ToLower(text), "quick brown fox") {
		t.Errorf("transcribe: %d %v", code, out)
	}
	if l, li, r := fetched(src); l != local || li != listings || r != refused {
		t.Errorf("loading and transcribing fetched model bytes %d, listing bytes %d, refused files %d: want none", l-local, li-listings, r-refused)
	}
}

func TestParakeetRefusesVocabularyBoostingWithoutTheCtcPart(t *testing.T) {
	h, tok, _ := parakeetHub(t, false)
	m := downloadParakeet(t, h, tok)
	for manager, functions := range map[string][]string{
		"AsrManager":              {"make_vocabulary_boosting_session", "vocabulary_has_ctc_rescoring_candidates", "vocabulary_rescore"},
		"SlidingWindowAsrManager": {"configure_vocabulary_boosting"},
	} {
		if code, out := h.do("POST", "/mhp/v1/models/"+m.ID+"/load", tok, map[string]any{"options": map[string]any{"manager": manager}}); code != 200 {
			t.Fatalf("load %s: %d %v", manager, code, out)
		}
		for _, f := range functions {
			code, out := call(t, h, tok, m.ID, f, map[string]any{"vocabulary": map[string]any{"terms": []any{map[string]any{"text": "LocalScribe"}}}})
			if code != 403 || errCode(out) != "call_not_allowed" || !strings.Contains(errMessage(out), parakeetCtc) {
				t.Errorf("%s %s: %d %v, want call_not_allowed naming %s", manager, f, code, out, parakeetCtc)
			}
		}
		h.do("POST", "/mhp/v1/models/"+m.ID+"/unload", tok, nil)
	}
}

func TestParakeetBoostsVocabularyWithTheCtcPart(t *testing.T) {
	h, tok, _ := parakeetHub(t, true)
	m := downloadParakeet(t, h, tok, parakeetCtc)
	if len(ctcFiles(m)) == 0 || strings.Join(m.Parts, ",") != parakeetCtc {
		t.Fatalf("files %v, parts %v: want the CTC model's files, asked as a part", m.Files, m.Parts)
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+m.ID+"/load", tok, map[string]any{"options": map[string]any{"manager": "AsrManager"}}); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	_, samples := speech(t, "Please send the notes to LocalScribe before Friday.")
	audio := base64.StdEncoding.EncodeToString(samples)
	_, state := call(t, h, tok, m.ID, "make_decoder_state", map[string]any{})
	code, tr := call(t, h, tok, m.ID, "transcribe", map[string]any{"audio_samples": audio, "decoder_state": state["decoder_state"]})
	if code != 200 {
		t.Fatalf("transcribe: %d %v", code, tr)
	}
	code, s := call(t, h, tok, m.ID, "make_vocabulary_boosting_session", map[string]any{
		"vocabulary": map[string]any{"terms": []any{map[string]any{"text": "LocalScribe"}}}})
	if code != 200 || s["session"] == nil {
		t.Fatalf("make_vocabulary_boosting_session: %d %v", code, s)
	}
	code, r := call(t, h, tok, m.ID, "vocabulary_rescore", map[string]any{
		"session": s["session"], "text": tr["text"], "token_timings": tr["token_timings"], "audio_samples": audio})
	if code != 200 {
		t.Errorf("vocabulary_rescore: %d %v", code, r)
	}
	t.Logf("transcript %q, rescored %v", tr["text"], r)
}

// A model stored by a check that loaded the CTC model with Parakeet, and no
// app asked for: a recheck drops the CTC model's files, from the record and
// the model's folder, fetches nothing, and Parakeet still transcribes.
func TestARecheckDropsTheFilesItsCheckNoLongerLoads(t *testing.T) {
	h, tok, src := parakeetHub(t, true)
	withCtc := downloadParakeet(t, h, tok, parakeetCtc)
	id := ModelID("FluidInference/parakeet-tdt-0.6b-v2-coreml", "main")
	dir := h.store.ModelDir(id)
	if err := os.CopyFS(dir, os.DirFS(h.store.ModelDir(withCtc.ID))); err != nil {
		t.Fatal(err)
	}
	old := *withCtc
	old.ID, old.Parts, old.FluidParts = id, nil, nil
	if err := h.store.SaveModel(&old); err != nil {
		t.Fatal(err)
	}
	ctcDir := filepath.Join(fluidHome(dir), "Library/Application Support/FluidAudio/Models/parakeet-ctc-110m-coreml")
	if _, err := os.Stat(ctcDir); err != nil || len(ctcFiles(&old)) == 0 {
		t.Fatalf("the model as the old check stored it has no CTC model: %v", err)
	}
	local, listings, refused := fetched(src)

	m, apiErr := h.srv.Recheck(context.Background(), id)
	if apiErr != nil {
		t.Fatalf("recheck: %v", apiErr)
	}
	if files := ctcFiles(m); len(files) != 0 {
		t.Errorf("after the recheck the record holds the CTC model's files %v", files)
	}
	if stored, _ := h.store.Model(id); stored == nil || len(ctcFiles(stored)) != 0 || len(stored.Files) != len(old.Files)-len(ctcFiles(&old)) {
		t.Errorf("stored record after the recheck: %v", stored)
	}
	if _, err := os.Stat(ctcDir); err == nil {
		t.Error("after the recheck the model's folder holds the CTC model")
	}
	for _, f := range m.Files {
		if m.Checksums[f] != old.Checksums[f] {
			t.Errorf("%s: checksum %s, stored %s", f, m.Checksums[f], old.Checksums[f])
		}
	}
	if l, li, r := fetched(src); l != local || li != listings || r != refused {
		t.Errorf("the recheck fetched model bytes %d, listing bytes %d, refused files %d: want none", l-local, li-listings, r-refused)
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": map[string]any{"manager": "AsrManager"}}); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	defer h.do("POST", "/mhp/v1/models/"+id+"/unload", tok, nil)
	_, state := call(t, h, tok, id, "make_decoder_state", map[string]any{})
	_, samples := speech(t, "The quick brown fox jumps over the lazy dog.")
	code, out := call(t, h, tok, id, "transcribe", map[string]any{
		"audio_samples": base64.StdEncoding.EncodeToString(samples), "decoder_state": state["decoder_state"]})
	if text, _ := out["text"].(string); code != 200 || !strings.Contains(strings.ToLower(text), "quick brown fox") {
		t.Errorf("transcribe after the recheck: %d %v", code, out)
	}
}
