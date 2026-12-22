package main

// Each FluidAudio manager with its smallest model, through the hub: the check
// before download, the download from Hugging Face into the hub's store
// (~/.modelhub/models), the load and one call. Set
// MHP_TEST_FLUIDAUDIO_MANAGERS=1 to run it.

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

type managerCase struct {
	manager, url string
	config       map[string]any
	// calls are function and arguments; "$name" in arguments is the string
	// an earlier call answered as its field name, such as a handle.
	calls [][2]string
}

// fluidErrors are the errors FluidAudio itself gives a manager's calls on
// their input (one second of silence); the hub passes them back unchanged.
var fluidErrors = map[string]string{"OfflineDiarizerManager": "noSpeechDetected"}

func TestFluidAudioManagersWithTheirSmallestModels(t *testing.T) {
	if os.Getenv("MHP_TEST_FLUIDAUDIO_MANAGERS") != "1" {
		t.Skip("set MHP_TEST_FLUIDAUDIO_MANAGERS=1: it downloads each manager's smallest model from Hugging Face into ~/.modelhub/models")
	}
	useBuiltHelpers(t)
	needRuntime(t, "coreml")

	second := `"` + f32(16000, 0) + `"`
	hf := "https://huggingface.co/FluidInference/"
	cases := []managerCase{
		{"VadManager", hf + "silero-vad-coreml", nil, [][2]string{{"process", `{"samples":` + second + `}`}}},
		{"FsmnVadManager", hf + "fsmn-vad-coreml", nil, [][2]string{{"detect", `{"audio":` + second + `}`}}},
		{"LocalVqeManager", hf + "localvqe-coreml", nil, [][2]string{{"process", `{"mic":` + second + `}`}}},
		{"CuaS1FormsManager", hf + "cua-s1-forms-coreml", nil, [][2]string{{"score", `{"context":"Is the sky blue? Answer:","options":["yes","no"]}`}}},
		{"CampPlusEmbedder", hf + "campplus-coreml", nil, [][2]string{{"embed", `{"audio":` + second + `}`}}},
		{"CtcKeywordSpotter", hf + "parakeet-ctc-110m-coreml", nil, [][2]string{{"spot_keywords_with_log_probs",
			`{"audio_samples":` + second + `,"custom_vocabulary":{"terms":[{"text":"hello"}]}}`}}},
		{"InflectManager", hf + "inflect-v2-coreml/tree/main/nano", nil, [][2]string{{"synthesize", `{"text":"Hi."}`}}},
		{"ParadeeManager", hf + "paradee-8m-coreml/tree/main/v1.2/int8", nil, [][2]string{{"synthesize", `{"text":"Hi."}`}}},
		{"DiarizerManager", hf + "speaker-diarization-coreml", nil, [][2]string{{"perform_complete_diarization", `{"samples":` + second + `}`}}},
		{"OfflineDiarizerManager", hf + "speaker-diarization-coreml", nil, [][2]string{{"process", `{"audio":` + second + `}`}}},
		{"AsrManager", hf + "parakeet-redux-coreml", nil, [][2]string{
			{"make_decoder_state", `{}`}, {"transcribe", `{"audio_samples":` + second + `,"decoder_state":"$decoder_state"}`}}},
		{"SlidingWindowAsrManager", hf + "parakeet-redux-coreml", nil, [][2]string{
			{"start_streaming", `{}`}, {"stream_audio", `{"samples":` + second + `}`}, {"finish", `{}`}}},
		{"StreamingEouAsrManager", hf + "parakeet-realtime-eou-120m-coreml/tree/main/1280ms", nil,
			[][2]string{{"process_audio_buffer", `{"samples":` + second + `}`}, {"finish", `{}`}}},
		{"LSEENDDiarizer", hf + "ls-eend-coreml/tree/main/optimized/ami", nil, [][2]string{{"process_complete", `{"samples":` + second + `}`}}},
		{"KokoroAneManager", hf + "kokoro-82m-coreml/tree/main/ANE", nil, [][2]string{{"synthesize", `{"text":"Hi."}`}}},
	}
	for _, c := range cases {
		t.Run(c.manager, func(t *testing.T) {
			h := setupRealHub(t)
			tok := h.app("a")
			_, d := h.download(tok, ask(c.url, and("audio")))
			if d["status"] != "done" {
				t.Fatalf("download: %v", d)
			}
			id := d["model_id"].(string)
			m, _ := h.store.Model(id)
			if !contains(m.Loaders, c.manager) {
				t.Fatalf("loaders %v, want %s", m.Loaders, c.manager)
			}
			code, out := h.do("POST", "/mhp/v1/models/"+id+"/load", tok, map[string]any{"options": map[string]any{"manager": c.manager, "config": c.config}})
			if code != 200 {
				t.Fatalf("load: %d %v", code, out)
			}
			answered := map[string]string{}
			for _, call := range c.calls {
				args := call[1]
				for k, v := range answered {
					args = strings.ReplaceAll(args, `"$`+k+`"`, `"`+v+`"`)
				}
				code, body := h.raw("POST", "/mhp/v1/models/"+id+"/api/"+call[0], tok, []byte(args))
				var fields map[string]any
				if json.Unmarshal(firstLine(body), &fields) == nil {
					for k, v := range fields {
						if s, ok := v.(string); ok {
							answered[k] = s
						}
					}
				}
				if want := fluidErrors[c.manager]; want != "" {
					if code != 422 || !strings.Contains(string(body), `"runtime_error"`) || !strings.Contains(string(body), want) {
						t.Errorf("%s: %d %.300s, want FluidAudio's own %s", call[0], code, body, want)
					}
					continue
				}
				if code != 200 || !json.Valid(firstLine(body)) {
					t.Errorf("%s: %d %.300s", call[0], code, body)
				}
			}
			if l := leftovers(t, h.store); len(l) != 0 {
				t.Errorf("left behind: %v", l)
			}
		})
	}
}

func firstLine(b []byte) []byte {
	if i := strings.IndexByte(string(b), '\n'); i >= 0 {
		return b[:i]
	}
	return b
}
