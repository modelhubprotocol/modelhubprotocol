package main

// Stand-ins: a model's real header or structure, fetched by partial download,
// with the rest of each file empty at its real size (a sparse file). The
// runtime's own load runs on the stand-in before the hub downloads the model
// (task local-ai-hub-0014, the method tested 2026-12-19 for llama.cpp,
// FluidAudio's Core ML, ONNX Runtime and mlx-swift-lm).

import (
	"encoding/binary"
	"fmt"
	"io"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

func le32(b []byte) uint32 { return binary.LittleEndian.Uint32(b) }
func le64(b []byte) uint64 { return binary.LittleEndian.Uint64(b) }

// ---- GGUF ----

// readGGUFHeader reads a GGUF file's header: its metadata and tensor list, up
// to the start of the tensor data. It returns the metadata's string values.
func readGGUFHeader(r *RangeReader) (map[string]string, error) {
	c := &cursor{r: r}
	if m := c.bytes(4); c.err == nil && string(m) != "GGUF" {
		return nil, fmt.Errorf("%s is not a GGUF file", r.path)
	}
	version := c.bytes(4)
	if c.err != nil {
		return nil, c.err
	}
	if v := le32(version); v < 2 || v > 3 {
		return nil, fmt.Errorf("%s: GGUF version %d", r.path, v)
	}
	nTensors := int64(le64(c.bytes(8)))
	nKV := int64(le64(c.bytes(8)))
	if c.err != nil {
		return nil, c.err
	}
	str := func() string { return string(c.bytes(int64(le64(c.bytes(8))))) }
	sizes := map[uint32]int64{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
	meta := map[string]string{}
	alignment := int64(32)
	var value func(t uint32, key string)
	value = func(t uint32, key string) {
		switch {
		case t == 8:
			s := str()
			if key != "" {
				meta[key] = s
			}
		case t == 9:
			et := le32(c.bytes(4))
			n := int64(le64(c.bytes(8)))
			if c.err != nil {
				return
			}
			if sz, ok := sizes[et]; ok {
				c.bytes(n * sz) // read, so the stand-in holds it
				return
			}
			for i := int64(0); i < n && c.err == nil; i++ {
				value(et, "")
			}
		default:
			sz, ok := sizes[t]
			if !ok {
				c.err = fmt.Errorf("%s: unknown GGUF value type %d", r.path, t)
				return
			}
			b := c.bytes(sz)
			if key == "general.alignment" && t == 4 && c.err == nil {
				alignment = int64(le32(b))
			}
			if key != "" && c.err == nil && (t == 4 || t == 5) {
				meta[key] = strconv.FormatUint(uint64(le32(b)), 10)
			}
		}
	}
	for i := int64(0); i < nKV && c.err == nil; i++ {
		key := str()
		t := le32(c.bytes(4))
		if c.err != nil {
			break
		}
		value(t, key)
	}
	for i := int64(0); i < nTensors && c.err == nil; i++ {
		str()
		nd := int64(le32(c.bytes(4)))
		c.bytes(nd*8 + 4 + 8)
	}
	if c.err != nil {
		return nil, c.err
	}
	if alignment <= 0 {
		return nil, fmt.Errorf("%s: GGUF alignment %d", r.path, alignment)
	}
	// The padding up to the data, read too, so the stand-in is byte for byte
	// the real file up to the first tensor.
	start := (c.off + alignment - 1) / alignment * alignment
	if start > c.off && start <= r.size {
		c.bytes(start - c.off)
	}
	return meta, c.err
}

// ---- safetensors ----

// readSafetensorsHeader reads the 8-byte length and the JSON header.
func readSafetensorsHeader(r *RangeReader) error {
	c := &cursor{r: r}
	n := int64(le64(c.bytes(8)))
	if c.err != nil {
		return c.err
	}
	if n <= 0 || 8+n > r.size {
		return fmt.Errorf("%s: header length %d does not fit the file", r.path, n)
	}
	c.bytes(n)
	return c.err
}

// ---- ONNX ----

// The ONNX messages the walk descends into, by field number (onnx.proto).
// Every other field is read whole; the data of large tensors is left empty.
var onnxMessages = map[string]map[uint64]string{
	"model":     {7: "graph", 20: "training", 25: "function"},
	"training":  {1: "graph", 2: "graph"},
	"graph":     {1: "node", 5: "tensor", 15: "sparse"},
	"function":  {7: "node"},
	"node":      {5: "attribute"},
	"attribute": {5: "tensor", 6: "graph", 10: "tensor", 11: "graph", 22: "sparse", 23: "sparse"},
	"sparse":    {1: "tensor", 2: "tensor"},
	"tensor":    {13: "entry"},
	"entry":     {},
}

// Fields of a tensor whose bytes are its data and can be left empty without
// changing how the rest parses: raw_data, and the fixed-width packed
// float_data and double_data. Smaller than onnxKeepBelow, they are read too.
var onnxDataFields = map[uint64]bool{9: true, 4: true, 10: true}

const onnxKeepBelow = 64 << 10

// readONNX walks an ONNX model's protobuf, reading everything but the data
// of large tensors. It returns the external data files the model names.
func readONNX(r *RangeReader) ([]string, error) {
	c := &cursor{r: r}
	var external []string
	varint := func() uint64 {
		var v uint64
		for shift := uint(0); shift < 64 && c.err == nil; shift += 7 {
			b := c.bytes(1)
			if c.err != nil {
				return 0
			}
			v |= uint64(b[0]&0x7f) << shift
			if b[0] < 0x80 {
				return v
			}
		}
		if c.err == nil {
			c.err = fmt.Errorf("%s: bad varint at %d", r.path, c.off)
		}
		return 0
	}
	var walk func(kind string, end int64, entry map[string]string)
	walk = func(kind string, end int64, entry map[string]string) {
		for c.err == nil && c.off < end {
			key := varint()
			field, wire := key>>3, key&7
			switch wire {
			case 0:
				varint()
			case 1:
				c.bytes(8)
			case 5:
				c.bytes(4)
			case 2:
				n := int64(varint())
				if c.err != nil {
					return
				}
				if c.off+n > end {
					c.err = fmt.Errorf("%s: field %d at %d runs past its message", r.path, field, c.off)
					return
				}
				if sub, ok := onnxMessages[kind][field]; ok {
					if sub == "entry" {
						kv := map[string]string{}
						walk("entry", c.off+n, kv)
						if kv["1"] == "location" && kv["2"] != "" {
							external = append(external, kv["2"])
						}
						continue
					}
					walk(sub, c.off+n, nil)
					continue
				}
				if kind == "tensor" && onnxDataFields[field] && n >= onnxKeepBelow {
					c.skip(n)
					continue
				}
				b := c.bytes(n)
				if entry != nil && c.err == nil {
					entry[strconv.FormatUint(field, 10)] = string(b)
				}
			default:
				c.err = fmt.Errorf("%s: wire type %d at %d is not ONNX", r.path, wire, c.off)
			}
		}
	}
	walk("model", r.size, nil)
	if c.err != nil {
		return nil, c.err
	}
	sort.Strings(external)
	out := external[:0]
	for i, e := range external {
		if i == 0 || e != external[i-1] {
			out = append(out, e)
		}
	}
	return out, nil
}

// ---- Core ML ----

// coremlWeightRef matches a weight's place in a compiled model's model.mil,
// in either form Core ML writes:
// BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(64)) and
// BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(64)).
var coremlWeightRef = regexp.MustCompile(`BLOBFILE\(path\s*=\s*(?:string|tensor<string,\s*\[\]>)\("@model_path/([^"]+)"\),\s*offset\s*=\s*(?:uint64|tensor<uint64,\s*\[\]>)\((\d+)\)\)`)

// coremlWeight is a weight's place in a weight file. Mask is set for a sparse
// weight's bit mask: Core ML's load counts its set bits against the non-zero
// values, so the stand-in holds the mask's bytes too.
type coremlWeight struct {
	Offset int64
	Mask   bool
}

// coremlBlobAttribute is the attribute a BLOBFILE is the value of, from the
// text before it: "mask = tensor<uint8, [163840]>(" or "val = uint1[512](".
var coremlBlobAttribute = regexp.MustCompile(`(\w+)\s*=\s*[^=()]*\($`)

// coremlConstName is the name a const op gives its value: "w_mask = const()".
var coremlConstName = regexp.MustCompile(`(\w+)\s*=\s*const\(\)`)

// coremlMaskInput is a sparse op's mask given by name: "mask = w_mask" (iOS 17
// and 18's constexpr_sparse_to_dense) or "data_mask = w_mask" (iOS 18's
// constexpr_sparse_blockwise_shift_scale).
var coremlMaskInput = regexp.MustCompile(`(?:^|[(,\s])(?:mask|data_mask)\s*=\s*([A-Za-z_]\w*)\s*[,)]`)

// coremlWeightOffsets lists, for each weight file a model.mil names, its
// weights, sorted by offset.
func coremlWeightOffsets(mil []byte) map[string][]coremlWeight {
	masks := map[string]bool{}
	for _, m := range coremlMaskInput.FindAllSubmatch(mil, -1) {
		masks[string(m[1])] = true
	}
	out := map[string][]coremlWeight{}
	for _, line := range strings.Split(string(mil), "\n") {
		for _, loc := range coremlWeightRef.FindAllStringSubmatchIndex(line, -1) {
			w := coremlWeight{Offset: atoi64(line[loc[4]:loc[5]])}
			before := line[:loc[0]]
			if a := coremlBlobAttribute.FindStringSubmatch(before); a != nil {
				switch a[1] {
				case "mask", "data_mask":
					w.Mask = true
				case "val":
					if c := coremlConstName.FindStringSubmatch(before); c != nil && masks[c[1]] {
						w.Mask = true
					}
				}
			}
			file := line[loc[2]:loc[3]]
			out[file] = append(out[file], w)
		}
	}
	for _, ws := range out {
		sort.Slice(ws, func(a, b int) bool { return ws[a].Offset < ws[b].Offset })
	}
	return out
}

// coremlWeightHeader is the size of the header Core ML keeps at the start of a
// weight file and before each weight in it: the sentinel 0xDEADBEEF, the data
// type, the data's size in bytes (at 8) and its offset (at 16).
const coremlWeightHeader = 64

const coremlBlobSentinel = 0xDEADBEEF

// readCoreMLWeights reads a weight file's header, each weight's header, and
// the bytes of each sparse weight's mask. The headers are fetched together,
// then the masks they point to.
func readCoreMLWeights(r *RangeReader, weights []coremlWeight) error {
	headers := [][2]int64{{0, coremlWeightHeader}}
	for _, w := range weights {
		if w.Offset < 0 || w.Offset+coremlWeightHeader > r.size {
			return fmt.Errorf("%s: weight at %d is beyond the end of the file", r.path, w.Offset)
		}
		headers = append(headers, [2]int64{w.Offset, w.Offset + coremlWeightHeader})
	}
	if err := r.Prefetch(headers); err != nil {
		return err
	}
	b := make([]byte, coremlWeightHeader)
	if _, err := r.ReadAt(b, 0); err != nil {
		return err
	}
	var masks [][2]int64
	for _, w := range weights {
		if _, err := r.ReadAt(b, w.Offset); err != nil {
			return err
		}
		if !w.Mask {
			continue
		}
		if le32(b[0:4]) != coremlBlobSentinel {
			return fmt.Errorf("%s: the weight at %d has no Core ML weight header", r.path, w.Offset)
		}
		size, data := int64(le64(b[8:16])), int64(le64(b[16:24]))
		if data < 0 || size < 0 || data+size > r.size {
			return fmt.Errorf("%s: the mask at %d is beyond the end of the file", r.path, w.Offset)
		}
		masks = append(masks, [2]int64{data, data + size})
	}
	if err := r.Prefetch(masks); err != nil {
		return err
	}
	for _, m := range masks {
		if _, err := r.ReadAt(make([]byte, m[1]-m[0]), m[0]); err != nil {
			return err
		}
	}
	return nil
}

// standInReader serves a stand-in's bytes in order: the bytes read, zeros
// elsewhere, to the real size.
type standInReader struct {
	r   *RangeReader
	off int64
}

func (s *standInReader) Read(p []byte) (int, error) {
	if s.off >= s.r.size {
		return 0, io.EOF
	}
	n := int64(len(p))
	if s.off+n > s.r.size {
		n = s.r.size - s.off
	}
	s.r.mu.Lock()
	defer s.r.mu.Unlock()
	// The span holding s.off, or the next one after it.
	i := sort.Search(len(s.r.spans), func(i int) bool { return s.r.spans[i][1] > s.off })
	switch {
	case i < len(s.r.spans) && s.r.spans[i][0] <= s.off:
		if end := s.r.spans[i][1]; s.off+n > end {
			n = end - s.off
		}
		s.r.copyAt(p[:n], s.off)
	default:
		if i < len(s.r.spans) && s.off+n > s.r.spans[i][0] {
			n = s.r.spans[i][0] - s.off
		}
		clear(p[:n])
	}
	s.off += n
	return int(n), nil
}

// isMLModelcWeights reports whether a file holds weights the stand-in leaves empty.
func isMLModelcWeights(p string) bool {
	return strings.Contains(p, ".mlmodelc/") && strings.HasSuffix(p, ".bin") && strings.Contains(p, "/weights/")
}
