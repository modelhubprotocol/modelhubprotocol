package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"unicode"

	ort "github.com/yalue/onnxruntime_go"
	"golang.org/x/text/unicode/norm"
)

// ---- ONNX, through ONNX Runtime ----
//
// text.embed for BERT-style sentence models (input_ids, attention_mask,
// token_type_ids in; last_hidden_state out; mean pooling, L2 normalized).

type onnxEngine struct {
	once    sync.Once
	initErr error
	mu      sync.Mutex
}

func init() { registerEngine(&onnxEngine{}) }

func (e *onnxEngine) Format() string { return "onnx" }

func onnxLibPath() string {
	if p := os.Getenv("MHP_ONNXRUNTIME_LIB"); p != "" {
		return p
	}
	for _, p := range []string{"/opt/homebrew/lib/libonnxruntime.dylib", "/usr/local/lib/libonnxruntime.dylib"} {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// Capabilities: the ONNX engine runs BERT-style sentence embedding models.
func (e *onnxEngine) Capabilities(repo string, files []string, config []byte) []string {
	return []string{"text.embed"}
}

func (e *onnxEngine) Available() error {
	if onnxLibPath() == "" {
		return fmt.Errorf("ONNX Runtime library not found (install onnxruntime)")
	}
	return nil
}

// disableOnnxTelemetry turns off ONNX Runtime's telemetry: its macOS release
// builds carry Microsoft's 1DS client, which keeps a device id and sends events
// to mobile.events.data.microsoft.com. ORT reads ORT_DISABLE_TELEMETRY when its
// environment is created; set to 1, it never creates the uploader, sends an event
// or stores a device id. mhp runs ORT in its own process, so it sets the
// variable itself, before loading the library; with cgo, os.Setenv also sets the
// C environment ORT reads.
func disableOnnxTelemetry() error {
	return os.Setenv("ORT_DISABLE_TELEMETRY", "1")
}

func (e *onnxEngine) init() error {
	e.once.Do(func() {
		if e.initErr = disableOnnxTelemetry(); e.initErr != nil {
			return
		}
		ort.SetSharedLibraryPath(onnxLibPath())
		e.initErr = ort.InitializeEnvironment()
	})
	return e.initErr
}

func onnxFile(m *Model, dir string) string {
	for _, f := range m.Files {
		if strings.HasSuffix(f, ".onnx") {
			return filepath.Join(dir, f)
		}
	}
	return ""
}

func (e *onnxEngine) Run(m *Model, dir, capability string, input map[string]any) (map[string]any, error) {
	if capability != "text.embed" {
		return nil, fmt.Errorf("onnx engine does not run %s yet", capability)
	}
	if err := e.init(); err != nil {
		return nil, err
	}
	text, _ := input["text"].(string)
	tok, err := loadWordPiece(filepath.Join(dir, "vocab.txt"))
	if err != nil {
		return nil, err
	}
	ids := tok.Encode(text, 256)
	n := int64(len(ids))
	mask := make([]int64, n)
	types := make([]int64, n)
	for i := range mask {
		mask[i] = 1
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	shape := ort.NewShape(1, n)
	tIDs, err := ort.NewTensor(shape, ids)
	if err != nil {
		return nil, err
	}
	defer tIDs.Destroy()
	tMask, _ := ort.NewTensor(shape, mask)
	defer tMask.Destroy()
	tTypes, _ := ort.NewTensor(shape, types)
	defer tTypes.Destroy()
	sess, err := ort.NewDynamicAdvancedSession(onnxFile(m, dir),
		[]string{"input_ids", "attention_mask", "token_type_ids"}, []string{"last_hidden_state"}, nil)
	if err != nil {
		return nil, err
	}
	defer sess.Destroy()
	outs := []ort.Value{nil}
	if err := sess.Run([]ort.Value{tIDs, tMask, tTypes}, outs); err != nil {
		return nil, err
	}
	defer outs[0].Destroy()
	hidden, ok := outs[0].(*ort.Tensor[float32])
	if !ok {
		return nil, fmt.Errorf("unexpected output type")
	}
	dims := hidden.GetShape()
	data := hidden.GetData()
	seq, width := int(dims[1]), int(dims[2])
	vec := make([]float64, width)
	for t := 0; t < seq; t++ {
		for j := 0; j < width; j++ {
			vec[j] += float64(data[t*width+j])
		}
	}
	var norm2 float64
	for j := range vec {
		vec[j] /= float64(seq)
		norm2 += vec[j] * vec[j]
	}
	norm2 = math.Sqrt(norm2)
	for j := range vec {
		vec[j] /= norm2
	}
	return map[string]any{"embedding": vec, "dimensions": width}, nil
}

// ---- a BERT WordPiece tokenizer (uncased) ----

type wordPiece struct{ vocab map[string]int64 }

var wpCache sync.Map

func loadWordPiece(path string) (*wordPiece, error) {
	if v, ok := wpCache.Load(path); ok {
		return v.(*wordPiece), nil
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("vocab.txt: %w", err)
	}
	defer f.Close()
	wp := &wordPiece{vocab: map[string]int64{}}
	sc := bufio.NewScanner(f)
	var i int64
	for sc.Scan() {
		wp.vocab[sc.Text()] = i
		i++
	}
	wpCache.Store(path, wp)
	return wp, sc.Err()
}

func (w *wordPiece) id(s string) int64 {
	if v, ok := w.vocab[s]; ok {
		return v
	}
	return w.vocab["[UNK]"]
}

// Encode lowercases, strips accents, splits on spaces and punctuation, then
// splits words into the longest vocabulary pieces; adds [CLS] and [SEP].
func (w *wordPiece) Encode(text string, maxLen int) []int64 {
	t := norm.NFD.String(strings.ToLower(text))
	var clean strings.Builder
	for _, r := range t {
		if unicode.Is(unicode.Mn, r) {
			continue
		}
		if unicode.IsPunct(r) || unicode.IsSymbol(r) {
			clean.WriteString(" " + string(r) + " ")
			continue
		}
		clean.WriteRune(r)
	}
	ids := []int64{w.id("[CLS]")}
	for _, word := range strings.Fields(clean.String()) {
		start := 0
		rs := []rune(word)
		var pieces []int64
		bad := false
		for start < len(rs) {
			end := len(rs)
			found := int64(-1)
			for end > start {
				sub := string(rs[start:end])
				if start > 0 {
					sub = "##" + sub
				}
				if v, ok := w.vocab[sub]; ok {
					found = v
					break
				}
				end--
			}
			if found < 0 {
				bad = true
				break
			}
			pieces = append(pieces, found)
			start = end
		}
		if bad {
			pieces = []int64{w.id("[UNK]")}
		}
		ids = append(ids, pieces...)
	}
	if len(ids) > maxLen-1 {
		ids = ids[:maxLen-1]
	}
	return append(ids, w.id("[SEP]"))
}
