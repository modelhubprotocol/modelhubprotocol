package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// ---- argmax-oss-swift: WhisperKit, SpeakerKit, TTSKit ----

// mlmodelc is a compiled Core ML model's files under dir, with content Core
// ML does not load: what a kit's check must answer about.
func mlmodelc(f *fakeHF, repo, dir string) *fakeHF {
	for _, p := range []string{"coremldata.bin", "model.mil", "metadata.json"} {
		f.add(repo, dir+"/"+p, []byte("not a model "+p))
	}
	return f
}

// A Core ML model FluidAudio does not know goes to argmax-oss-swift, whose
// check finds the kit that loads its layout, and that kit's own load answers.
// None of these models is real: each kit's load fails on them, naming the kit.
func TestArgmaxKitsAreFoundByTheirLayout(t *testing.T) {
	useBuiltHelpers(t)
	needRuntime(t, "coreml")
	if err := argmax.Available(); err != nil {
		t.Skip(err)
	}
	hf := newFakeHF()
	for _, m := range whisperModels() {
		mlmodelc(hf, "org/whisper", "tiny/"+m+".mlmodelc")
		mlmodelc(hf, "org/whisper", "base/"+m+".mlmodelc")
	}
	hf.add("org/whisper", "tiny/config.json", []byte(`{}`))
	for _, c := range []string{"speaker_segmenter/pyannote-v3/W8A16/SpeakerSegmenter", "speaker_embedder/pyannote-v3/W8A16/SpeakerEmbedder",
		"speaker_embedder/pyannote-v3/W8A16/SpeakerEmbedderPreprocessor", "speaker_clusterer/pyannote-v4/W32A32/PldaProjector",
		"speaker_segmenter/pyannote-v3/W32A32/SpeakerSegmenter"} {
		mlmodelc(hf, "org/speakers", c+".mlmodelc")
	}
	for _, c := range []string{"text_projector/12hz-0.6b-customvoice/W8A16", "code_embedder/12hz-0.6b-customvoice/W16A16",
		"multi_code_embedder/12hz-0.6b-customvoice/W16A16", "code_decoder/12hz-0.6b-customvoice/W8A16-stateful",
		"multi_code_decoder/12hz-0.6b-customvoice/W8A16-multifunction", "speech_decoder/12hz-0.6b-customvoice/W8A16-multifunction",
		"speech_decoder/12hz-0.6b-customvoice/W8A16"} {
		mlmodelc(hf, "org/voices", "qwen3_tts/"+c+"/Model.mlmodelc")
	}
	mlmodelc(hf, "org/other", "Thing.mlmodelc")
	h := setupHub(t, hf)
	tok := h.app("a")
	tree := func(repo, p string) string { return "https://huggingface.co/" + repo + "/tree/main/" + p }
	for _, c := range []struct {
		name, url string
		parts     []string
		code, msg string
	}{
		{"a WhisperKit model, by its folder", tree("org/whisper", "tiny"), nil, "load_failed", "WhisperKit: "},
		{"a repository of WhisperKit models, with no folder named", "https://huggingface.co/org/whisper", nil, "file_required", "org/whisper holds WhisperKit models side by side; name one by its folder's URL: base, tiny"},
		{"a WhisperKit model with parts", tree("org/whisper", "tiny"), []string{tree("org/whisper", "base")}, "load_failed", "a WhisperKit model is one folder; it has no parts"},
		{"SpeakerKit's default set", "https://huggingface.co/org/speakers", nil, "load_failed", "SpeakerKit: "},
		{"SpeakerKit with a segmenter of its own", "https://huggingface.co/org/speakers", []string{tree("org/speakers", "speaker_segmenter/pyannote-v3/W32A32")}, "load_failed", "SpeakerKit: "},
		{"SpeakerKit with a part that is no model's folder", "https://huggingface.co/org/speakers", []string{tree("org/speakers", "speaker_segmenter/pyannote-v3")}, "load_failed",
			"a SpeakerKit part is a model's folder <name>/<version>/<variant>"},
		{"SpeakerKit with a part of no model it loads", "https://huggingface.co/org/speakers", []string{tree("org/speakers", "speaker_other/v1/W8")}, "load_failed",
			"SpeakerKit loads speaker_segmenter, speaker_embedder and speaker_clusterer"},
		{"TTSKit's default set", "https://huggingface.co/org/voices", nil, "load_failed", "TTSKit: "},
		{"TTSKit with a speech decoder of its own", "https://huggingface.co/org/voices", []string{tree("org/voices", "qwen3_tts/speech_decoder/12hz-0.6b-customvoice/W8A16")}, "load_failed", "TTSKit: "},
		{"TTSKit with parts at two versions", "https://huggingface.co/org/voices", []string{
			tree("org/voices", "qwen3_tts/speech_decoder/12hz-0.6b-customvoice/W8A16"), tree("org/voices", "qwen3_tts/code_decoder/12hz-1.7b-customvoice/W8A16")},
			"load_failed", "TTSKit loads one version for every component"},
		{"TTSKit with a part of no component", "https://huggingface.co/org/voices", []string{tree("org/voices", "qwen3_tts/other/12hz-0.6b-customvoice/W8A16")}, "load_failed",
			"a TTSKit part is a component's folder qwen3_tts/<component>/<version>/<variant>"},
		{"a part in another repository", "https://huggingface.co/org/voices", []string{tree("org/speakers", "speaker_segmenter/pyannote-v3/W32A32")}, "bad_request",
			"argmax-oss-swift loads a model's parts from its own repository at its revision"},
		{"a Core ML model no kit loads", "https://huggingface.co/org/other", nil, "unsupported_model", "a Core ML model neither FluidAudio nor argmax-oss-swift loads"},
	} {
		t.Run(c.name, func(t *testing.T) {
			body := ask(c.url, and("speech-to-text"))
			if c.parts != nil {
				body["parts"] = c.parts
			}
			code, out := h.do("POST", "/mhp/v1/models/download", tok, body)
			if code < 400 || errCode(out) != c.code || !strings.Contains(errMessage(out), c.msg) {
				t.Fatalf("%d %v", code, out)
			}
			t.Logf("%d %s: %.400s", code, errCode(out), errMessage(out))
		})
	}
	for _, repo := range []string{"org/whisper", "org/speakers", "org/voices", "org/other"} {
		if n := hf.wholeDownloads(repo); n != 0 {
			t.Errorf("%s: %d files downloaded whole for a refused model", repo, n)
		}
	}
}

func whisperModels() []string { return []string{"MelSpectrogram", "AudioEncoder", "TextDecoder"} }

// The helper's functions: each kit's own, and none that opens the
// microphone or the speakers, which are refused by name.
func TestArgmaxKitsListTheirFunctions(t *testing.T) {
	useBuiltHelpers(t)
	if err := argmax.Available(); err != nil {
		t.Skip(err)
	}
	if v := argmax.Version(); v != "1.2.0" {
		t.Errorf("argmax-oss-swift %q, not 1.2.0", v)
	}
	argmax.load()
	want := map[string][]string{
		"WhisperKit": {"transcribe", "transcribe_audio_arrays", "transcribe_with_results", "transcribe_with_options", "transcribe_audio_file",
			"transcribe_audio_files", "transcribe_audio_files_with_results", "run_transcribe_task", "detect_language",
			"detect_language_audio_file", "clear_state", "device_name", "recommended_models"},
		"SpeakerKit": {"diarize", "update_segments", "centroid_cosine_distance", "nearest_speaker_centroid", "add_speaker_info", "generate_rttm", "release"},
		"TTSKit":     {"generate", "generate_with_speaker", "build_prompt_cache", "build_prompt_cache_with_speaker", "clear_state", "recommended_models"},
	}
	refused := map[string][]string{
		"WhisperKit": {"start_stream_transcription", "audio_processor.start_recording_live", "audio_processor.start_streaming_recording_live",
			"audio_processor.resume_recording_live", "audio_processor.pause_recording", "audio_processor.stop_recording", "audio_processor.setup_engine",
			"audio_processor.assign_audio_input", "audio_processor.setup_audio_session_for_device", "audio_processor.request_record_permission"},
		"TTSKit": {"play", "play_with_speaker"},
	}
	for kit, fs := range want {
		k, ok := argmax.kits[kit]
		if !ok {
			t.Errorf("no kit %s", kit)
			continue
		}
		own := k.Functions
		if kit == "WhisperKit" {
			// Then its components' functions: TestEveryWhisperKitComponentFunction calls each.
			own = nil
			for _, f := range k.Functions {
				if !strings.Contains(f, ".") && f != "release" {
					own = append(own, f)
				}
			}
			if len(k.Functions) != 68 {
				t.Errorf("WhisperKit and its components: %d functions", len(k.Functions))
			}
		}
		if strings.Join(own, ",") != strings.Join(fs, ",") {
			t.Errorf("%s: %v", kit, own)
		}
		if len(k.Refused) != len(refused[kit]) {
			t.Errorf("%s refuses %v", kit, k.Refused)
		}
		for _, f := range refused[kit] {
			if !strings.Contains(k.Refused[f], "the hub never opens the microphone or speakers") {
				t.Errorf("%s's %s: %q", kit, f, k.Refused[f])
			}
		}
	}
	found := false
	for _, r := range AvailableRuntimes() {
		if r.Name == "argmax-oss-swift" && r.Version == "1.2.0" && strings.Join(r.Formats, ",") == "coreml" {
			found = true
		}
	}
	if !found {
		t.Errorf("GET /hub does not list argmax-oss-swift 1.2.0: %v", AvailableRuntimes())
	}
}

// A stop line stops the call being answered: the helper answers the call's
// last line, and the next call is answered as usual. The helper here is a
// script that answers a call with a piece, then with the line it reads next.
func TestAStoppedCallEndsWithItsLastLine(t *testing.T) {
	script := filepath.Join(t.TempDir(), "helper")
	if err := os.WriteFile(script, []byte(`#!/bin/sh
echo '{"ready":true}'
read call
echo '{"piece":{"n":1}}'
read next
echo "{\"result\":$next}"
read call
echo '{"result":"second"}'
`), 0o700); err != nil {
		t.Fatal(err)
	}
	p, err := startHelper(context.Background(), nil, script)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	ctx, cancel := context.WithCancel(context.Background())
	res, err := p.Call(ctx, "long", nil, func([]byte) { cancel() })
	if err != nil || string(res) != `{"stop":true}` {
		t.Fatalf("the stopped call: %s %v", res, err)
	}
	res, err = p.Call(context.Background(), "next", nil, nil)
	if err != nil || string(res) != `"second"` {
		t.Fatalf("the call after it: %s %v", res, err)
	}
}

const whisperLargeV3 = "https://huggingface.co/argmaxinc/whisperkit-coreml/tree/main/openai_whisper-large-v3-v20240930_626MB"

// speech is a sentence said by macOS's own voice: 16 kHz mono float32 WAV,
// and its samples.
func speech(t *testing.T, text string) (wav []byte, samples []byte) {
	t.Helper()
	p := filepath.Join(t.TempDir(), "speech.wav")
	if out, err := exec.Command("say", "-o", p, "--data-format=LEF32@16000", text).CombinedOutput(); err != nil {
		t.Skipf("say: %v %s", err, out)
	}
	wav, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	for i := 12; i+8 <= len(wav); {
		n := int(binary.LittleEndian.Uint32(wav[i+4:]))
		if string(wav[i:i+4]) == "data" {
			return wav, wav[i+8 : i+8+n]
		}
		i += 8 + n + n%2
	}
	t.Fatal("no data chunk in the WAV say wrote")
	return nil, nil
}

// Every WhisperKit function is called on Whisper large-v3 (the model
// LocalScribe asks for), with speech. The test takes the model from the
// store; when it is not stored yet, MHP_TEST_WHISPERKIT_LOCAL_COPY names a
// folder holding a copy of its repositories (argmaxinc/whisperkit-coreml
// and openai/whisper-large-v3, each in a folder by its name), which a source
// in front of Hugging Face serves to the hub in their place: the hub reads
// the listings and checksums from Hugging Face, checks the copy against
// them and stores the model in ~/.modelhub/models. A file the copy does not
// hold is not fetched: the download fails and the test names it.
func TestEveryWhisperKitFunctionWithSpeech(t *testing.T) {
	useBuiltHelpers(t)
	if err := argmax.Available(); err != nil {
		t.Skip(err)
	}
	home, _ := os.UserHomeDir()
	models := filepath.Join(home, ".modelhub", "models")
	id := StoredModelID(mustURL(t, whisperLargeV3), nil)
	var h hubT
	var src *localCopy
	if _, err := os.Stat(filepath.Join(models, id, "model.json")); err == nil {
		h = setupRealHub(t)
	} else {
		dir := os.Getenv("MHP_TEST_WHISPERKIT_LOCAL_COPY")
		if dir == "" {
			t.Skip("Whisper large-v3 is not stored: set MHP_TEST_WHISPERKIT_LOCAL_COPY to a folder holding a copy of its repositories")
		}
		src = &localCopy{copyOnly: true, repos: map[string]string{
			"argmaxinc/whisperkit-coreml": filepath.Join(dir, "argmaxinc", "whisperkit-coreml"),
			"openai/whisper-large-v3":     filepath.Join(dir, "openai", "whisper-large-v3"),
		}}
		ts := httptest.NewServer(src)
		t.Cleanup(ts.Close)
		h = setupHubIn(t, nil, models)
		t.Setenv("MHP_HF_ENDPOINT", ts.URL)
		h.srv.dl.hf = NewHF()
		t.Cleanup(func() {
			src.mu.Lock()
			defer src.mu.Unlock()
			t.Logf("served from the copy: %d bytes; from Hugging Face: listings %d bytes, files %v", src.local, src.listings, src.remote)
		})
	}
	tok := h.app("a")
	_, d := h.download(tok, ask(whisperLargeV3, and("speech-to-text")))
	if src != nil && len(src.remote) != 0 {
		t.Fatalf("the copy does not hold %v", src.remote)
	}
	if d["status"] != "done" {
		t.Fatalf("download: %v", d)
	}
	m, err := h.store.Model(id)
	if err != nil {
		t.Fatal(err)
	}
	if m.Runtime != "argmax-oss-swift" || strings.Join(m.Loaders, ",") != "WhisperKit" {
		t.Fatalf("stored as %s %v", m.Runtime, m.Loaders)
	}
	tokenizer := false
	for _, f := range m.Files {
		if f == "openai/whisper-large-v3/tokenizer.json" {
			tokenizer = true
		}
	}
	if !tokenizer {
		t.Errorf("the tokenizer WhisperKit fetches is not among the model's files: %v", m.Files)
	}
	if rm, apiErr := h.srv.Recheck(context.Background(), id); apiErr != nil || strings.Join(rm.Loaders, ",") != "WhisperKit" {
		t.Errorf("the check on the stored model, offline: %v %v", rm, apiErr)
	}
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": map[string]any{"kit": "WhisperKit", "config": map[string]any{"verbose": false}}}); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	defer h.do("POST", "/mhp/v1/models/"+id+"/unload", tok, nil)

	wav, samples := speech(t, "The quick brown fox jumps over the lazy dog.")
	audio := base64.StdEncoding.EncodeToString(samples)
	file := base64.StdEncoding.EncodeToString(wav)
	en := `{"language":"en","temperature":0}`
	calls := map[string]string{
		"transcribe":                          `{"audio":"` + audio + `","decode_options":` + en + `}`,
		"transcribe_audio_arrays":             `{"audio_arrays":["` + audio + `"],"decode_options":` + en + `}`,
		"transcribe_with_results":             `{"audio_arrays":["` + audio + `"],"decode_options":` + en + `}`,
		"transcribe_with_options":             `{"audio_arrays":["` + audio + `"],"decode_options_array":[` + en + `]}`,
		"transcribe_audio_file":               `{"audio_file":"` + file + `","decode_options":` + en + `}`,
		"transcribe_audio_files":              `{"audio_files":["` + file + `"],"decode_options":` + en + `}`,
		"transcribe_audio_files_with_results": `{"audio_files":["` + file + `"],"decode_options":` + en + `}`,
		"run_transcribe_task":                 `{"audio":"` + audio + `","decode_options":` + en + `}`,
		"detect_language":                     `{"audio":"` + audio + `"}`,
		"detect_language_audio_file":          `{"audio_file":"` + file + `"}`,
		"clear_state":                         `{}`,
		"device_name":                         `{}`,
		"recommended_models":                  `{}`,
	}
	argmax.load()
	for _, f := range argmax.kits["WhisperKit"].Functions {
		if strings.Contains(f, ".") || f == "release" {
			continue // a component's: TestEveryWhisperKitComponentFunction
		}
		body, ok := calls[f]
		if !ok {
			t.Errorf("WhisperKit's %s: the test has no call for it", f)
			continue
		}
		code, answer := h.raw("POST", "/mhp/v1/models/"+id+"/api/"+f, tok, []byte(body))
		if code != 200 || bytes.Contains(answer, []byte(`"error"`)) {
			t.Errorf("WhisperKit's %s: %d %.300s", f, code, answer)
			continue
		}
		last := answer
		if i := bytes.LastIndexByte(bytes.TrimSpace(answer), '\n'); i >= 0 {
			last = answer[i+1:]
		}
		switch {
		case strings.HasPrefix(f, "transcribe") || f == "run_transcribe_task":
			if !bytes.Contains(bytes.ToLower(last), []byte("quick brown fox")) {
				t.Errorf("WhisperKit's %s heard: %.300s", f, last)
			}
		case strings.HasPrefix(f, "detect_language"):
			if !bytes.Contains(last, []byte(`"language":"en"`)) {
				t.Errorf("WhisperKit's %s: %.300s", f, last)
			}
		}
		t.Logf("%s: %.200s", f, last)
	}
	for f := range argmax.kits["WhisperKit"].Refused {
		if code, out := h.do("POST", "/mhp/v1/models/"+id+"/api/"+f, tok, map[string]any{}); code != 403 || errCode(out) != "call_not_allowed" ||
			!strings.Contains(errMessage(out), "microphone") {
			t.Errorf("WhisperKit's %s: %d %v", f, code, out)
		}
	}

	// A client that closes its request stops the call: WhisperKit answers
	// what it heard so far, and the next call is answered.
	long := bytes.Repeat(samples, 12)
	body := `{"audio":"` + base64.StdEncoding.EncodeToString(long) + `","decode_options":` + en + `}`
	start := time.Now()
	code, full := h.raw("POST", "/mhp/v1/models/"+id+"/api/transcribe", tok, []byte(body))
	whole := time.Since(start)
	if code != 200 {
		t.Fatalf("the long call: %d %.300s", code, full)
	}
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", h.url+"/mhp/v1/models/"+id+"/api/transcribe", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+tok)
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "application/x-ndjson" {
		t.Fatalf("the long call answers in pieces: %d %s", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	buf := make([]byte, 1)
	_, _ = resp.Body.Read(buf)
	stopped := time.Now()
	cancel()
	resp.Body.Close()
	code, next := h.raw("POST", "/mhp/v1/models/"+id+"/api/device_name", tok, []byte(`{}`))
	wait := time.Since(stopped)
	if code != 200 {
		t.Fatalf("the call after the stopped one: %d %s", code, next)
	}
	if wait > whole/2 {
		t.Errorf("the stopped call ran on: the next call waited %v; the whole call takes %v", wait, whole)
	} else {
		t.Logf("the whole call took %v; the next call, sent when the stopped one was closed, waited %v", whole, wait)
	}
}

// Served, WhisperKit runs offline: a stored model whose tokenizer is gone
// does not load, and nothing reaches the endpoint the kits download from.
func TestWhisperKitServesOffline(t *testing.T) {
	useBuiltHelpers(t)
	if err := argmax.Available(); err != nil {
		t.Skip(err)
	}
	home, _ := os.UserHomeDir()
	stored := filepath.Join(home, ".modelhub", "models", StoredModelID(mustURL(t, whisperLargeV3), nil))
	if _, err := os.Stat(filepath.Join(stored, "model.json")); err != nil {
		t.Skip("Whisper large-v3 is not stored: TestEveryWhisperKitFunctionWithSpeech stores it")
	}
	copyDir := filepath.Join(t.TempDir(), "model")
	// A clone of the stored folder (APFS): no byte is copied.
	if out, err := exec.Command("cp", "-cR", stored, copyDir).CombinedOutput(); err != nil {
		t.Fatalf("cp: %v %s", err, out)
	}
	if err := os.Remove(filepath.Join(fluidHome(copyDir), "models", "openai", "whisper-large-v3", "tokenizer.json")); err != nil {
		t.Fatal(err)
	}
	var reached atomic.Int64
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { reached.Add(1); http.NotFound(w, r) }))
	defer ts.Close()
	m := &Model{KitModel: "argmaxinc/whisperkit-coreml/openai_whisper-large-v3-v20240930_626MB", Revision: "main"}
	_, _, err := kitCheck(context.Background(), []string{"CFFIXED_USER_HOME=" + fluidHome(copyDir), "MHP_OFFLINE=1", "HF_ENDPOINT=" + ts.URL}, m)
	if err == nil {
		t.Fatal("WhisperKit loaded a model with no tokenizer, offline")
	}
	if n := reached.Load(); n != 0 {
		t.Errorf("served offline, the kit sent %d requests to its endpoint", n)
	}
	if _, err := os.Stat(filepath.Join(fluidHome(copyDir), "models", "openai", "whisper-large-v3", "tokenizer.json")); err == nil {
		t.Error("the kit fetched the tokenizer")
	}
	t.Logf("offline, with no tokenizer: %v", err)
}

// f16 is a float16 tensor of the shape, its values given.
func f16(shape []int, values []float32) map[string]any {
	b := make([]byte, 4*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	return map[string]any{"shape": shape, "data_type": "float16", "data": base64.StdEncoding.EncodeToString(b)}
}

// floatsOf reads a tensor's or a sample array's values.
func floatsOf(t *testing.T, v any) []float32 {
	t.Helper()
	s, ok := v.(string)
	if m, isMap := v.(map[string]any); isMap {
		s, ok = m["data"].(string)
	}
	b, err := base64.StdEncoding.DecodeString(s)
	if !ok || err != nil {
		t.Fatalf("not float32 samples: %.200v", v)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

// Every public function of WhisperKit's components (its AudioProcessor,
// FeatureExtractor, AudioEncoder, TextDecoder, tokenizer and SegmentSeeker)
// is called on the stored Whisper large-v3, in the order WhisperKit itself
// runs them: the audio padded, its mel spectrogram, the encoder's output,
// the decoder's inputs, the text decoded from them.
func TestEveryWhisperKitComponentFunction(t *testing.T) {
	useBuiltHelpers(t)
	if err := argmax.Available(); err != nil {
		t.Skip(err)
	}
	home, _ := os.UserHomeDir()
	id := StoredModelID(mustURL(t, whisperLargeV3), nil)
	if _, err := os.Stat(filepath.Join(home, ".modelhub", "models", id, "model.json")); err != nil {
		t.Skip("Whisper large-v3 is not stored: TestEveryWhisperKitFunctionWithSpeech stores it")
	}
	h := setupRealHub(t)
	tok := h.app("a")
	if code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": map[string]any{"kit": "WhisperKit"}}); code != 200 {
		t.Fatalf("load: %d %v", code, out)
	}
	defer h.do("POST", "/mhp/v1/models/"+id+"/unload", tok, nil)
	called := map[string]bool{}
	call := func(f string, args map[string]any) any {
		t.Helper()
		called[f] = true
		body, _ := json.Marshal(args)
		code, answer := h.raw("POST", "/mhp/v1/models/"+id+"/api/"+f, tok, body)
		last := bytes.TrimSpace(answer)
		if i := bytes.LastIndexByte(last, '\n'); i >= 0 {
			last = last[i+1:]
		}
		var v any
		if code != 200 || json.Unmarshal(last, &v) != nil {
			t.Fatalf("%s: %d %.400s", f, code, answer)
		}
		if m, ok := v.(map[string]any); ok && m["error"] != nil && len(m) == 1 {
			t.Fatalf("%s: %.400s", f, last)
		}
		t.Logf("%s: %.160s", f, last)
		return v
	}
	obj := func(v any) map[string]any { m, _ := v.(map[string]any); return m }
	num := func(v any) int { n, _ := v.(float64); return int(n) }

	wav, samples := speech(t, "The quick brown fox jumps over the lazy dog.")
	audio := base64.StdEncoding.EncodeToString(samples)
	file := base64.StdEncoding.EncodeToString(wav)

	// The tokenizer.
	hello := call("tokenizer.encode", map[string]any{"text": " hello world"}).([]any)
	if s := call("tokenizer.decode", map[string]any{"tokens": hello}); !strings.Contains(s.(string), "hello world") {
		t.Errorf("decode: %v", s)
	}
	words := obj(call("tokenizer.split_to_word_tokens", map[string]any{"token_ids": hello}))
	// WhisperKit's encode adds its special tokens around the text.
	if !strings.Contains(fmt.Sprint(words["words"]), " hello  world") {
		t.Errorf("split_to_word_tokens: %v", words)
	}
	id0 := func(s string) int { return num(call("tokenizer.convert_token_to_id", map[string]any{"token": s})) }
	eot, sot, en, transcribe, noTimestamps, time0 := id0("<|endoftext|>"), id0("<|startoftranscript|>"), id0("<|en|>"), id0("<|transcribe|>"), id0("<|notimestamps|>"), id0("<|0.00|>")
	if s := call("tokenizer.convert_id_to_token", map[string]any{"id": eot}); s != "<|endoftext|>" {
		t.Errorf("convert_id_to_token: %v", s)
	}

	// The audio, its mel spectrogram, the encoder's output.
	padded := call("audio_processor.pad_or_trim", map[string]any{"audio": audio, "start_at": 0, "to_length": 480000})
	mel := call("feature_extractor.log_mel_spectrogram", map[string]any{"audio": padded})
	encoded := call("audio_encoder.encode_features", map[string]any{"features": mel})
	if s := obj(encoded)["shape"]; s == nil {
		t.Fatalf("encode_features: %v", s)
	}

	// The decoder: its inputs, prefilled, the text decoded, the language.
	options := map[string]any{"language": "en", "temperature": 0, "without_timestamps": true, "word_timestamps": true}
	sampler := map[string]any{"temperature": 0, "eot_token": eot, "decoding_options": options}
	prompt := []int{sot, en, transcribe, noTimestamps}
	inputs := obj(call("text_decoder.prepare_decoder_inputs", map[string]any{"initial_prompt": prompt}))
	handle := inputs["decoder_inputs"]
	logits := obj(call("text_decoder.predict_logits", map[string]any{
		"input_ids": inputs["input_ids"], "cache_length": inputs["cache_length"], "key_cache": inputs["key_cache"], "value_cache": inputs["value_cache"],
		"kv_cache_update_mask": inputs["kv_cache_update_mask"], "encoder_output_embeds": encoded, "decoder_key_padding_mask": inputs["decoder_key_padding_mask"]}))
	if obj(logits["logits"])["shape"] == nil {
		t.Errorf("predict_logits: no logits")
	}
	call("text_decoder.prefill_decoder_inputs", map[string]any{"decoder_inputs": handle, "options": options})
	result := obj(call("text_decoder.decode_text", map[string]any{"encoder_output": encoded, "decoder_inputs": handle, "sampler": sampler, "options": options}))
	if !strings.Contains(strings.ToLower(result["text"].(string)), "quick brown fox") {
		t.Errorf("decode_text heard: %v", result["text"])
	}
	call("release", map[string]any{"decoder_inputs": handle})
	langInputs := obj(call("text_decoder.prepare_decoder_inputs", map[string]any{"initial_prompt": []int{sot}}))
	lang := obj(call("text_decoder.detect_language", map[string]any{"encoder_output": encoded, "decoder_inputs": langInputs["decoder_inputs"], "sampler": sampler, "options": options, "temperature": 0}))
	if lang["language"] != "en" {
		t.Errorf("detect_language: %v", lang["language"])
	}
	call("release", map[string]any{"decoder_inputs": langInputs["decoder_inputs"]})
	filtering := map[string]any{"language": "en", "suppress_blank": true, "suppress_tokens": []int{1}, "without_timestamps": false}
	if fs := call("text_decoder.create_logits_filters", map[string]any{"options": filtering, "initial_prompt_index": len(prompt)}).([]any); len(fs) < 3 {
		t.Errorf("create_logits_filters: none")
	}
	call("text_decoder.is_text_without_speech", map[string]any{"no_speech_prob": 0.1, "first_text_log_prob": -0.1, "alignment_weights": f16([]int{3, 4}, make([]float32, 12)), "rows": []int{0, 1}})
	kv := obj(call("text_decoder.update_kv_cache", map[string]any{
		"key_tensor": f16([]int{1, 2, 1, 4}, make([]float32, 8)), "key_slice": f16([]int{1, 2, 1, 1}, []float32{1, 2}),
		"value_tensor": f16([]int{1, 2, 1, 4}, make([]float32, 8)), "value_slice": f16([]int{1, 2, 1, 1}, []float32{3, 4}), "insert_at_index": 2}))
	if k := floatsOf(t, kv["key_tensor"]); k[2] != 1 || k[6] != 2 {
		t.Errorf("update_kv_cache: %v", k)
	}
	if code, _ := h.raw("POST", "/mhp/v1/models/"+id+"/api/text_decoder.update_kv_cache", tok, []byte(`{"key_tensor":`+mustJSON(f16([]int{1, 2, 1, 4}, make([]float32, 8)))+
		`,"key_slice":`+mustJSON(f16([]int{1, 2, 1, 1}, []float32{1, 2}))+`,"value_tensor":`+mustJSON(f16([]int{1, 2, 1, 4}, make([]float32, 8)))+
		`,"value_slice":`+mustJSON(f16([]int{1, 2, 1, 1}, []float32{3, 4}))+`,"insert_at_index":4}`)); code != 422 {
		t.Errorf("an update past the cache's end: %d", code)
	}
	aw := obj(call("text_decoder.update_alignment_weights", map[string]any{"alignment_tensor": f16([]int{3, 2}, make([]float32, 6)), "alignment_slice": f16([]int{1, 2}, []float32{5, 6}), "insert_at_index": 0}))
	if a := floatsOf(t, aw["alignment_tensor"]); a[2] != 5 || a[3] != 6 {
		t.Errorf("update_alignment_weights: %v", a)
	}

	// The segment seeker, on the result decoded.
	cache := obj(result["cache"])
	delete(result, "cache")
	seek := obj(call("segment_seeker.find_seek_point_and_segments", map[string]any{"decoding_result": result, "options": options,
		"all_segments_count": 0, "current_seek": 0, "segment_size": 480000, "sample_rate": 16000, "time_token": time0, "special_token": eot}))
	segments, _ := seek["segments"].([]any)
	if len(segments) == 0 {
		t.Fatalf("find_seek_point_and_segments: no segments: %v", seek)
	}
	timed := call("segment_seeker.add_word_timestamps", map[string]any{"segments": segments, "alignment_weights": cache["alignment_weights"],
		"seek": 0, "segment_size": 480000, "last_speech_timestamp": 0, "options": options})
	var alignment []any
	for _, s := range timed.([]any) {
		w, _ := obj(s)["words"].([]any)
		alignment = append(alignment, w...)
	}
	if len(alignment) == 0 {
		t.Fatalf("add_word_timestamps: no words")
	}
	limits := obj(call("segment_seeker.calculate_word_duration_constraints", map[string]any{"alignment": alignment}))
	call("segment_seeker.truncate_long_words_at_sentence_boundaries", map[string]any{"alignment": alignment, "max_duration": limits["max"]})
	call("segment_seeker.update_segments_with_word_timings", map[string]any{"segments": segments, "merged_alignment": alignment, "seek": 0,
		"last_speech_timestamp": 0, "constrained_median_duration": limits["median"], "max_duration": limits["max"]})

	// The audio processor: the audio file loaded, resampled, measured.
	buffer := call("audio_processor.load_audio", map[string]any{"audio_file": file})
	if n := len(floatsOf(t, obj(buffer)["channels"].([]any)[0])); n != len(samples)/4 {
		t.Errorf("load_audio: %d samples, not %d", n, len(samples)/4)
	}
	call("audio_processor.load_audio_from_file", map[string]any{"audio_file": file, "start_time": 0.5})
	call("audio_processor.load_audio_as_float_array", map[string]any{"audio_file": file, "channel_mode": map[string]any{"specific_channel": 0}})
	if r := call("audio_processor.load_audio_at", map[string]any{"audio_files": []string{file}}).([]any); obj(r[0])["result"] == nil {
		t.Errorf("load_audio_at: %v", r)
	}
	call("audio_processor.load_audio_async", map[string]any{"audio_file": file})
	half := call("audio_processor.resample_audio_from_file", map[string]any{"audio_file": file, "to_sample_rate": 8000, "channel_count": 1})
	if r := obj(half)["sample_rate"]; r != 8000.0 {
		t.Errorf("resample_audio_from_file: %v", r)
	}
	call("audio_processor.resample_audio", map[string]any{"buffer": buffer, "to_sample_rate": 8000, "channel_count": 1})
	call("audio_processor.resample_buffer", map[string]any{"buffer": buffer, "to_sample_rate": 8000, "channel_count": 1})
	call("audio_processor.convert_to_mono", map[string]any{"buffer": buffer, "mode": "sum_channels"})
	call("audio_processor.convert_buffer_to_array", map[string]any{"buffer": buffer})
	call("audio_processor.is_voice_detected", map[string]any{"relative_energy": []float64{0.5, 0.1}, "next_buffer_in_seconds": 0.1, "silence_threshold": 0.3})
	call("audio_processor.calculate_non_silent_chunks", map[string]any{"signal": audio})
	call("audio_processor.calculate_voice_activity_in_chunks", map[string]any{"signal": audio, "chunk_count": 4, "frame_length_samples": 1600})
	call("audio_processor.calculate_average_energy", map[string]any{"signal": audio})
	call("audio_processor.calculate_energy", map[string]any{"signal": audio})
	call("audio_processor.calculate_relative_energy", map[string]any{"signal": audio, "relative_to": 0.01})
	call("audio_processor.get_audio_devices", map[string]any{})
	call("audio_processor.pad_or_trim_audio", map[string]any{"audio": audio})
	if p := obj(call("audio_processor.create_waveform_image", map[string]any{"audio": audio, "width": 16, "height": 16}))["png"]; p == nil {
		t.Errorf("create_waveform_image: no PNG")
	}
	// process_buffer and purge_audio_samples, read back by the properties.
	before := len(floatsOf(t, call("audio_processor.audio_samples", map[string]any{})))
	energies := len(call("audio_processor.audio_energy", map[string]any{}).([]any))
	call("audio_processor.process_buffer", map[string]any{"buffer": audio})
	if n := len(floatsOf(t, call("audio_processor.audio_samples", map[string]any{}))); n != before+len(samples)/4 {
		t.Errorf("process_buffer: %d samples held, want %d", n, before+len(samples)/4)
	}
	energy := call("audio_processor.audio_energy", map[string]any{}).([]any)
	if len(energy) != energies+1 || obj(energy[len(energy)-1])["avg"] == nil {
		t.Errorf("process_buffer: audio_energy %v", energy)
	}
	if r := floatsOf(t, call("audio_processor.relative_energy", map[string]any{})); len(r) != len(energy) || r[len(r)-1] != float32(obj(energy[len(energy)-1])["rel"].(float64)) {
		t.Errorf("relative_energy: %v, not the rel of each energy", r)
	}
	if n := num(call("audio_processor.relative_energy_window", map[string]any{})); n != 20 {
		t.Errorf("relative_energy_window: %d", n)
	}
	if n := num(call("audio_processor.min_buffer_length", map[string]any{})); n != 1600 {
		t.Errorf("min_buffer_length: %d", n)
	}
	call("audio_processor.purge_audio_samples", map[string]any{"keeping_last": 100})
	if n := len(floatsOf(t, call("audio_processor.audio_samples", map[string]any{}))); n != 100 {
		t.Errorf("purge_audio_samples: %d samples held, want 100", n)
	}

	// The properties that can be set, set and read back.
	call("audio_processor.set_audio_samples", map[string]any{"audio_samples": base64.StdEncoding.EncodeToString(samples[:40])})
	if s := floatsOf(t, call("audio_processor.audio_samples", map[string]any{})); len(s) != 10 || s[9] != floatsOf(t, audio)[9] {
		t.Errorf("set_audio_samples: %v", s)
	}
	call("audio_processor.set_audio_energy", map[string]any{"audio_energy": []any{map[string]any{"rel": 0.5, "avg": 0.25, "max": 1, "min": 0}}})
	if e := call("audio_processor.audio_energy", map[string]any{}).([]any); len(e) != 1 || obj(e[0])["avg"] != 0.25 {
		t.Errorf("set_audio_energy: %v", e)
	}
	if r := floatsOf(t, call("audio_processor.relative_energy", map[string]any{})); len(r) != 1 || r[0] != 0.5 {
		t.Errorf("relative_energy after set_audio_energy: %v", r)
	}
	call("audio_processor.set_relative_energy_window", map[string]any{"relative_energy_window": 7})
	if n := num(call("audio_processor.relative_energy_window", map[string]any{})); n != 7 {
		t.Errorf("set_relative_energy_window: %d", n)
	}
	call("audio_processor.set_min_buffer_length", map[string]any{"min_buffer_length": 3200})
	if n := num(call("audio_processor.min_buffer_length", map[string]any{})); n != 3200 {
		t.Errorf("set_min_buffer_length: %d", n)
	}
	// process_buffer divides by their product: 0, below 0, or an overflow is refused.
	for f, v := range map[string]any{"set_relative_energy_window": 0, "set_min_buffer_length": -1} {
		name := strings.TrimPrefix(f, "set_")
		if code, _ := h.raw("POST", "/mhp/v1/models/"+id+"/api/audio_processor."+f, tok, []byte(`{"`+name+`":`+fmt.Sprint(v)+`}`)); code != 422 {
			t.Errorf("%s %v: %d, want 422", f, v, code)
		}
	}
	if code, _ := h.raw("POST", "/mhp/v1/models/"+id+"/api/audio_processor.set_relative_energy_window", tok, []byte(`{"relative_energy_window":4611686018427387904}`)); code != 422 {
		t.Errorf("an overflowing window: %d, want 422", code)
	}
	call("audio_processor.process_buffer", map[string]any{"buffer": audio}) // still runs with what was set
	call("audio_processor.set_relative_energy_window", map[string]any{"relative_energy_window": 20})
	call("audio_processor.set_min_buffer_length", map[string]any{"min_buffer_length": 1600})
	call("audio_processor.set_input_suppressed", map[string]any{"is_suppressed": true})
	if s := floatsOf(t, call("audio_processor.suppress_input_if_needed", map[string]any{"buffer": audio})); s[len(s)/2] != 0 {
		t.Errorf("suppress_input_if_needed left the samples")
	}
	call("audio_processor.set_input_suppressed", map[string]any{"is_suppressed": false})

	argmax.load()
	for _, f := range argmax.kits["WhisperKit"].Functions {
		if (strings.Contains(f, ".") || f == "release") && !called[f] {
			t.Errorf("WhisperKit's %s: the test does not call it", f)
		}
	}
}

func mustJSON(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}
