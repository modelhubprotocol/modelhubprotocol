package main

// ---- ONNX Runtime's C API, in the hub's own process ----
//
// The hub opens the ONNX Runtime library and calls its C API through the
// header of the release it is built for (onnxruntime/, ONNX Runtime 1.32.0,
// MIT). Values are made and read by ONNX Runtime itself, so every element
// type, and every shape, scalars included, is ONNX Runtime's own.

/*
#cgo CFLAGS: -I${SRCDIR}/onnxruntime
#include <dlfcn.h>
#include <stdlib.h>
#include "onnxruntime_c_api.h"

static const OrtApiBase *ortBase;
static const OrtApi *ort;

// mhpOrtOpen opens the library and gets the C API of this header's version.
static const char *mhpOrtOpen(const char *path) {
	void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (!h) return dlerror();
	const OrtApiBase *(*get)(void) = (const OrtApiBase *(*)(void))dlsym(h, "OrtGetApiBase");
	if (!get) return "the library has no OrtGetApiBase";
	ortBase = get();
	ort = ortBase->GetApi(ORT_API_VERSION);
	if (!ort) return "the library does not offer the C API this hub is built for";
	return NULL;
}
static const char *mhpOrtVersion(void) { return ortBase->GetVersionString(); }

static const char *mhpErrorMessage(OrtStatus *s) { return ort->GetErrorMessage(s); }
static void mhpReleaseStatus(OrtStatus *s) { ort->ReleaseStatus(s); }

static OrtStatus *mhpCreateEnv(const char *id, OrtEnv **out) { return ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, id, out); }

static OrtStatus *mhpCreateSessionOptions(OrtSessionOptions **out) { return ort->CreateSessionOptions(out); }
static void mhpReleaseSessionOptions(OrtSessionOptions *o) { ort->ReleaseSessionOptions(o); }
static OrtStatus *mhpSetExecutionMode(OrtSessionOptions *o, int m) { return ort->SetSessionExecutionMode(o, (ExecutionMode)m); }
static OrtStatus *mhpSetGraphOptimizationLevel(OrtSessionOptions *o, int l) { return ort->SetSessionGraphOptimizationLevel(o, (GraphOptimizationLevel)l); }
static OrtStatus *mhpSetIntraOpNumThreads(OrtSessionOptions *o, int n) { return ort->SetIntraOpNumThreads(o, n); }
static OrtStatus *mhpSetInterOpNumThreads(OrtSessionOptions *o, int n) { return ort->SetInterOpNumThreads(o, n); }
static OrtStatus *mhpSetCpuMemArena(OrtSessionOptions *o, int on) { return on ? ort->EnableCpuMemArena(o) : ort->DisableCpuMemArena(o); }
static OrtStatus *mhpSetMemPattern(OrtSessionOptions *o, int on) { return on ? ort->EnableMemPattern(o) : ort->DisableMemPattern(o); }
static OrtStatus *mhpSetLogSeverityLevel(OrtSessionOptions *o, int l) { return ort->SetSessionLogSeverityLevel(o, l); }
static OrtStatus *mhpAddConfigEntry(OrtSessionOptions *o, const char *k, const char *v) { return ort->AddSessionConfigEntry(o, k, v); }
static OrtStatus *mhpAppendProvider(OrtSessionOptions *o, const char *name, const char *const *keys, const char *const *values, size_t n) {
	return ort->SessionOptionsAppendExecutionProvider(o, name, keys, values, n);
}

static OrtStatus *mhpCreateSession(OrtEnv *env, const char *path, OrtSessionOptions *o, OrtSession **out) { return ort->CreateSession(env, path, o, out); }
static void mhpReleaseSession(OrtSession *s) { ort->ReleaseSession(s); }
static OrtStatus *mhpCount(OrtSession *s, int output, size_t *out) {
	return output ? ort->SessionGetOutputCount(s, out) : ort->SessionGetInputCount(s, out);
}
static OrtStatus *mhpName(OrtSession *s, int output, size_t i, OrtAllocator *a, char **out) {
	return output ? ort->SessionGetOutputName(s, i, a, out) : ort->SessionGetInputName(s, i, a, out);
}
static OrtStatus *mhpTypeInfo(OrtSession *s, int output, size_t i, OrtTypeInfo **out) {
	return output ? ort->SessionGetOutputTypeInfo(s, i, out) : ort->SessionGetInputTypeInfo(s, i, out);
}
static void mhpReleaseTypeInfo(OrtTypeInfo *t) { ort->ReleaseTypeInfo(t); }
static OrtStatus *mhpOnnxType(const OrtTypeInfo *t, enum ONNXType *out) { return ort->GetOnnxTypeFromTypeInfo(t, out); }
static OrtStatus *mhpTensorInfo(const OrtTypeInfo *t, const OrtTensorTypeAndShapeInfo **out) { return ort->CastTypeInfoToTensorInfo(t, out); }
static OrtStatus *mhpElementType(const OrtTensorTypeAndShapeInfo *i, ONNXTensorElementDataType *out) { return ort->GetTensorElementType(i, out); }
static OrtStatus *mhpDimensionsCount(const OrtTensorTypeAndShapeInfo *i, size_t *out) { return ort->GetDimensionsCount(i, out); }
static OrtStatus *mhpDimensions(const OrtTensorTypeAndShapeInfo *i, int64_t *out, size_t n) { return ort->GetDimensions(i, out, n); }
static OrtStatus *mhpElementCount(const OrtTensorTypeAndShapeInfo *i, size_t *out) { return ort->GetTensorShapeElementCount(i, out); }
static void mhpReleaseTensorInfo(OrtTensorTypeAndShapeInfo *i) { ort->ReleaseTensorTypeAndShapeInfo(i); }

static OrtStatus *mhpAllocator(OrtAllocator **out) { return ort->GetAllocatorWithDefaultOptions(out); }
static OrtStatus *mhpFree(OrtAllocator *a, void *p) { return ort->AllocatorFree(a, p); }

static OrtStatus *mhpMetadata(OrtSession *s, OrtModelMetadata **out) { return ort->SessionGetModelMetadata(s, out); }
static void mhpReleaseMetadata(OrtModelMetadata *m) { ort->ReleaseModelMetadata(m); }
static OrtStatus *mhpMetadataString(OrtModelMetadata *m, int which, OrtAllocator *a, char **out) {
	switch (which) {
	case 0: return ort->ModelMetadataGetProducerName(m, a, out);
	case 1: return ort->ModelMetadataGetGraphName(m, a, out);
	case 2: return ort->ModelMetadataGetDomain(m, a, out);
	default: return ort->ModelMetadataGetDescription(m, a, out);
	}
}
static OrtStatus *mhpMetadataVersion(OrtModelMetadata *m, int64_t *out) { return ort->ModelMetadataGetVersion(m, out); }
static OrtStatus *mhpMetadataKeys(OrtModelMetadata *m, OrtAllocator *a, char ***keys, int64_t *n) { return ort->ModelMetadataGetCustomMetadataMapKeys(m, a, keys, n); }
static OrtStatus *mhpMetadataLookup(OrtModelMetadata *m, OrtAllocator *a, const char *k, char **out) { return ort->ModelMetadataLookupCustomMetadataMap(m, a, k, out); }

static OrtStatus *mhpCreateTensor(OrtAllocator *a, const int64_t *shape, size_t n, int type, OrtValue **out) {
	return ort->CreateTensorAsOrtValue(a, shape, n, (ONNXTensorElementDataType)type, out);
}
static void mhpReleaseValue(OrtValue *v) { ort->ReleaseValue(v); }
static OrtStatus *mhpValueType(const OrtValue *v, enum ONNXType *out) { return ort->GetValueType(v, out); }
static OrtStatus *mhpValueCount(const OrtValue *v, size_t *out) { return ort->GetValueCount(v, out); }
static OrtStatus *mhpElement(const OrtValue *v, int i, OrtAllocator *a, OrtValue **out) { return ort->GetValue(v, i, a, out); }
static OrtStatus *mhpValueInfo(const OrtValue *v, OrtTensorTypeAndShapeInfo **out) { return ort->GetTensorTypeAndShape(v, out); }
static OrtStatus *mhpData(OrtValue *v, void **out) { return ort->GetTensorMutableData(v, out); }
static OrtStatus *mhpSizeInBytes(const OrtValue *v, size_t *out) { return ort->GetTensorSizeInBytes(v, out); }
static OrtStatus *mhpStringBuffer(OrtValue *v, size_t i, size_t n, char **out) { return ort->GetResizedStringTensorElementBuffer(v, i, n, out); }
static OrtStatus *mhpStringsLength(const OrtValue *v, size_t *out) { return ort->GetStringTensorDataLength(v, out); }
static OrtStatus *mhpStrings(const OrtValue *v, void *s, size_t n, size_t *offsets, size_t count) {
	return ort->GetStringTensorContent(v, s, n, offsets, count);
}

static OrtStatus *mhpRun(OrtSession *s, const char *const *in, const OrtValue *const *ins, size_t nin,
		const char *const *out, size_t nout, OrtValue **outs) {
	return ort->Run(s, NULL, in, ins, nin, out, nout, outs);
}
*/
import "C"

import (
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"strconv"
	"unsafe"
)

// ortElementTypes are ONNXTensorElementDataType's names, by value, as the
// header names them.
var ortElementTypes = []string{
	"ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED", "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT", "ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8",
	"ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8", "ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16", "ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16",
	"ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32", "ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64", "ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING",
	"ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL", "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16", "ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE",
	"ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32", "ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64", "ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64",
	"ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128", "ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16", "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN",
	"ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ", "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2", "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ",
	"ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4", "ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4", "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1",
	"ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2", "ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2", "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E8M0",
	"ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT6E2M3", "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT6E3M2",
}

// ortValueTypes are ONNXType's names, by value.
var ortValueTypes = []string{"ONNX_TYPE_UNKNOWN", "ONNX_TYPE_TENSOR", "ONNX_TYPE_SEQUENCE", "ONNX_TYPE_MAP",
	"ONNX_TYPE_OPAQUE", "ONNX_TYPE_SPARSETENSOR", "ONNX_TYPE_OPTIONAL"}

const ortString = C.ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING

func ortName(names []string, v int) string {
	if v >= 0 && v < len(names) {
		return names[v]
	}
	return fmt.Sprintf("%d", v)
}

// ortStatus is a call's error, and releases its status.
func ortStatus(s *C.OrtStatus) error {
	if s == nil {
		return nil
	}
	defer C.mhpReleaseStatus(s)
	return fmt.Errorf("%s", C.GoString(C.mhpErrorMessage(s)))
}

var ortEnv *C.OrtEnv

// ortOpen opens the library at path and makes the hub's environment.
func ortOpen(path string) error {
	p := C.CString(path)
	defer C.free(unsafe.Pointer(p))
	if msg := C.mhpOrtOpen(p); msg != nil {
		return fmt.Errorf("ONNX Runtime at %s: %s", path, C.GoString(msg))
	}
	id := C.CString("mhp")
	defer C.free(unsafe.Pointer(id))
	return ortStatus(C.mhpCreateEnv(id, &ortEnv))
}

func ortVersion() string { return C.GoString(C.mhpOrtVersion()) }

func ortAllocator() (*C.OrtAllocator, error) {
	var a *C.OrtAllocator
	return a, ortStatus(C.mhpAllocator(&a))
}

// ortTaken is a string ONNX Runtime allocated, freed.
func ortTaken(a *C.OrtAllocator, s *C.char) string {
	if s == nil {
		return ""
	}
	defer C.mhpFree(a, unsafe.Pointer(s))
	return C.GoString(s)
}

// ortOptions are session options being made.
type ortOptions struct{ o *C.OrtSessionOptions }

func newOrtOptions() (*ortOptions, error) {
	var o *C.OrtSessionOptions
	if err := ortStatus(C.mhpCreateSessionOptions(&o)); err != nil {
		return nil, err
	}
	return &ortOptions{o}, nil
}

func (o *ortOptions) release() { C.mhpReleaseSessionOptions(o.o) }

func cbool(b bool) C.int {
	if b {
		return 1
	}
	return 0
}

func (o *ortOptions) executionMode(m int) error {
	return ortStatus(C.mhpSetExecutionMode(o.o, C.int(m)))
}
func (o *ortOptions) graphOptimizationLevel(l int) error {
	return ortStatus(C.mhpSetGraphOptimizationLevel(o.o, C.int(l)))
}
func (o *ortOptions) intraOpNumThreads(n int) error {
	return ortStatus(C.mhpSetIntraOpNumThreads(o.o, C.int(n)))
}
func (o *ortOptions) interOpNumThreads(n int) error {
	return ortStatus(C.mhpSetInterOpNumThreads(o.o, C.int(n)))
}
func (o *ortOptions) cpuMemArena(on bool) error {
	return ortStatus(C.mhpSetCpuMemArena(o.o, cbool(on)))
}
func (o *ortOptions) memPattern(on bool) error { return ortStatus(C.mhpSetMemPattern(o.o, cbool(on))) }
func (o *ortOptions) logSeverityLevel(l int) error {
	return ortStatus(C.mhpSetLogSeverityLevel(o.o, C.int(l)))
}

func (o *ortOptions) configEntry(k, v string) error {
	ck, cv := C.CString(k), C.CString(v)
	defer C.free(unsafe.Pointer(ck))
	defer C.free(unsafe.Pointer(cv))
	return ortStatus(C.mhpAddConfigEntry(o.o, ck, cv))
}

// cstrings is a C array of C strings; free releases them.
type cstrings []*C.char

func newCstrings(ss []string) cstrings {
	out := make(cstrings, len(ss))
	for i, s := range ss {
		out[i] = C.CString(s)
	}
	return out
}

func (c cstrings) ptr() **C.char {
	if len(c) == 0 {
		return nil
	}
	return &c[0]
}

func (c cstrings) free() {
	for _, p := range c {
		C.free(unsafe.Pointer(p))
	}
}

func (o *ortOptions) provider(name string, options map[string]string) error {
	var keys, values []string
	for k, v := range options {
		keys, values = append(keys, k), append(values, v)
	}
	cn, ck, cv := C.CString(name), newCstrings(keys), newCstrings(values)
	defer C.free(unsafe.Pointer(cn))
	defer ck.free()
	defer cv.free()
	return ortStatus(C.mhpAppendProvider(o.o, cn, ck.ptr(), cv.ptr(), C.size_t(len(keys))))
}

// ortSession is a session on a model's file.
type ortSession struct{ s *C.OrtSession }

func newOrtSession(path string, o *ortOptions) (*ortSession, error) {
	p := C.CString(path)
	defer C.free(unsafe.Pointer(p))
	var s *C.OrtSession
	if err := ortStatus(C.mhpCreateSession(ortEnv, p, o.o, &s)); err != nil {
		return nil, err
	}
	return &ortSession{s}, nil
}

func (s *ortSession) release() { C.mhpReleaseSession(s.s) }

// onnxIOInfo is an input or output, as ONNX Runtime describes it.
type onnxIOInfo struct {
	Name         string  `json:"name"`
	OrtValueType string  `json:"ort_value_type"`
	Dimensions   []int64 `json:"dimensions"`
	DataType     string  `json:"data_type"`
}

// io is the session's inputs (output false) or outputs.
func (s *ortSession) io(output bool) ([]onnxIOInfo, error) {
	a, err := ortAllocator()
	if err != nil {
		return nil, err
	}
	var n C.size_t
	if err := ortStatus(C.mhpCount(s.s, cbool(output), &n)); err != nil {
		return nil, err
	}
	out := []onnxIOInfo{}
	for i := C.size_t(0); i < n; i++ {
		var name *C.char
		if err := ortStatus(C.mhpName(s.s, cbool(output), i, a, &name)); err != nil {
			return nil, err
		}
		info := onnxIOInfo{Name: ortTaken(a, name), Dimensions: []int64{}, DataType: ortElementTypes[0]}
		var ti *C.OrtTypeInfo
		if err := ortStatus(C.mhpTypeInfo(s.s, cbool(output), i, &ti)); err != nil {
			return nil, err
		}
		err := func() error {
			defer C.mhpReleaseTypeInfo(ti)
			var vt C.enum_ONNXType
			if err := ortStatus(C.mhpOnnxType(ti, &vt)); err != nil {
				return err
			}
			info.OrtValueType = ortName(ortValueTypes, int(vt))
			var tensor *C.OrtTensorTypeAndShapeInfo
			if err := ortStatus(C.mhpTensorInfo(ti, &tensor)); err != nil || tensor == nil {
				return err
			}
			et, dims, err := ortTensorInfo(tensor)
			info.DataType, info.Dimensions = ortName(ortElementTypes, et), dims
			return err
		}()
		if err != nil {
			return nil, err
		}
		out = append(out, info)
	}
	return out, nil
}

func ortTensorInfo(t *C.OrtTensorTypeAndShapeInfo) (int, []int64, error) {
	var et C.ONNXTensorElementDataType
	if err := ortStatus(C.mhpElementType(t, &et)); err != nil {
		return 0, nil, err
	}
	var n C.size_t
	if err := ortStatus(C.mhpDimensionsCount(t, &n)); err != nil {
		return 0, nil, err
	}
	dims := make([]int64, n)
	if n > 0 {
		if err := ortStatus(C.mhpDimensions(t, (*C.int64_t)(unsafe.Pointer(&dims[0])), n)); err != nil {
			return 0, nil, err
		}
	}
	return int(et), dims, nil
}

// metadata is the model's metadata, by OrtModelMetadata's functions.
func (s *ortSession) metadata() (map[string]any, error) {
	a, err := ortAllocator()
	if err != nil {
		return nil, err
	}
	var md *C.OrtModelMetadata
	if err := ortStatus(C.mhpMetadata(s.s, &md)); err != nil {
		return nil, err
	}
	defer C.mhpReleaseMetadata(md)
	out := map[string]any{}
	for i, k := range []string{"producer_name", "graph_name", "domain", "description"} {
		var v *C.char
		if err := ortStatus(C.mhpMetadataString(md, C.int(i), a, &v)); err != nil {
			return nil, err
		}
		out[k] = ortTaken(a, v)
	}
	var version C.int64_t
	if err := ortStatus(C.mhpMetadataVersion(md, &version)); err != nil {
		return nil, err
	}
	out["version"] = int64(version)
	var keys **C.char
	var n C.int64_t
	if err := ortStatus(C.mhpMetadataKeys(md, a, &keys, &n)); err != nil {
		return nil, err
	}
	var ks []*C.char
	if n > 0 {
		ks = unsafe.Slice(keys, int(n))
	}
	names := make([]string, len(ks))
	for i, k := range ks {
		names[i] = C.GoString(k)
	}
	custom, err := metadataMap(names,
		func(i int) (string, bool, error) {
			var v *C.char
			if err := ortStatus(C.mhpMetadataLookup(md, a, ks[i], &v)); err != nil {
				return "", false, err
			}
			return ortTaken(a, v), v != nil, nil
		},
		func(i int) { C.mhpFree(a, unsafe.Pointer(ks[i])) },
		func() {
			if keys != nil {
				C.mhpFree(a, unsafe.Pointer(keys))
			}
		})
	if err != nil {
		return nil, err
	}
	out["custom_metadata_map"] = custom
	return out, nil
}

// metadataMap is a model's custom metadata: the value of each key, by
// lookup. Every key and the key list are freed, whatever a lookup answers;
// the first lookup that fails is the error.
func metadataMap(keys []string, lookup func(i int) (string, bool, error), freeKey func(i int), freeList func()) (map[string]string, error) {
	defer freeList()
	custom := map[string]string{}
	var first error
	for i, k := range keys {
		if first == nil {
			v, ok, err := lookup(i)
			switch {
			case err != nil:
				first = err
			case ok:
				custom[k] = v
			}
		}
		freeKey(i)
	}
	if first != nil {
		return nil, first
	}
	return custom, nil
}

// ortValue is a value ONNX Runtime made.
type ortValue struct{ v *C.OrtValue }

func (v ortValue) release() {
	if v.v != nil {
		C.mhpReleaseValue(v.v)
	}
}

// newOrtTensor is a tensor ONNX Runtime makes, of an element type and shape,
// holding data: its elements' bytes as ONNX Runtime stores them, or, for a
// string tensor, its strings.
func newOrtTensor(et int, dims []int64, data []byte, strings []string) (ortValue, error) {
	a, err := ortAllocator()
	if err != nil {
		return ortValue{}, err
	}
	var shape *C.int64_t
	if len(dims) > 0 {
		shape = (*C.int64_t)(unsafe.Pointer(&dims[0]))
	}
	var v ortValue
	if err := ortStatus(C.mhpCreateTensor(a, shape, C.size_t(len(dims)), C.int(et), &v.v)); err != nil {
		return ortValue{}, err
	}
	if err := v.fill(et, data, strings); err != nil {
		v.release()
		return ortValue{}, err
	}
	return v, nil
}

func (v ortValue) fill(et int, data []byte, strings []string) error {
	if et == ortString {
		n, err := v.count()
		if err != nil {
			return err
		}
		if len(strings) != n {
			return fmt.Errorf("the tensor holds %d strings; strings has %d", n, len(strings))
		}
		for i, s := range strings {
			var buf *C.char
			if err := ortStatus(C.mhpStringBuffer(v.v, C.size_t(i), C.size_t(len(s)), &buf)); err != nil {
				return err
			}
			if len(s) > 0 {
				copy(unsafe.Slice((*byte)(unsafe.Pointer(buf)), len(s)), s)
			}
		}
		return nil
	}
	var n C.size_t
	if err := ortStatus(C.mhpSizeInBytes(v.v, &n)); err != nil {
		return err
	}
	if int(n) != len(data) {
		return fmt.Errorf("the tensor holds %d bytes; data has %d", n, len(data))
	}
	if n == 0 {
		return nil
	}
	var p unsafe.Pointer
	if err := ortStatus(C.mhpData(v.v, &p)); err != nil {
		return err
	}
	copy(unsafe.Slice((*byte)(p), int(n)), data)
	return nil
}

func (v ortValue) count() (int, error) {
	var info *C.OrtTensorTypeAndShapeInfo
	if err := ortStatus(C.mhpValueInfo(v.v, &info)); err != nil {
		return 0, err
	}
	defer C.mhpReleaseTensorInfo(info)
	var n C.size_t
	return int(n), ortStatus(C.mhpElementCount(info, &n))
}

// onnxTensor is a tensor as the API carries it.
type onnxTensor struct {
	ElementType string   `json:"element_type"`
	Dimensions  []int64  `json:"dimensions"`
	Data        string   `json:"data,omitempty"`
	Strings     []string `json:"strings,omitempty"`
}

// view is the value as the API carries it: a tensor as onnxTensor, a
// sequence as a list of its values, and a map as an object of its values by
// key, each value a scalar tensor.
func (v ortValue) view() (any, error) {
	var vt C.enum_ONNXType
	if err := ortStatus(C.mhpValueType(v.v, &vt)); err != nil {
		return nil, err
	}
	switch vt {
	case C.ONNX_TYPE_TENSOR:
		et, dims, data, strs, err := v.read()
		if err != nil {
			return nil, err
		}
		t := onnxTensor{ElementType: ortName(ortElementTypes, et), Dimensions: dims}
		if et == ortString {
			t.Strings = strs
		} else {
			t.Data = base64.StdEncoding.EncodeToString(data)
		}
		return t, nil
	case C.ONNX_TYPE_SEQUENCE:
		var n C.size_t
		if err := ortStatus(C.mhpValueCount(v.v, &n)); err != nil {
			return nil, err
		}
		out := []any{}
		for i := 0; i < int(n); i++ {
			e, err := v.element(i)
			if err != nil {
				return nil, err
			}
			x, err := e.view()
			e.release()
			if err != nil {
				return nil, err
			}
			out = append(out, x)
		}
		return out, nil
	case C.ONNX_TYPE_MAP:
		return v.mapView()
	}
	return nil, fmt.Errorf("a value of ONNX type %s has no form in the API", ortName(ortValueTypes, int(vt)))
}

// element is a sequence's i'th value, or a map's keys (0) or values (1).
func (v ortValue) element(i int) (ortValue, error) {
	a, err := ortAllocator()
	if err != nil {
		return ortValue{}, err
	}
	var e ortValue
	return e, ortStatus(C.mhpElement(v.v, C.int(i), a, &e.v))
}

// ortIntegers are the integer element types, by their size and signedness.
var ortIntegers = map[int]struct {
	size   int
	signed bool
}{
	C.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: {1, true}, C.ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: {1, false},
	C.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: {2, true}, C.ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: {2, false},
	C.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: {4, true}, C.ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: {4, false},
	C.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {8, true}, C.ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: {8, false},
}

// mapView is a map as an object: each key, a string or an integer in
// decimal, to its value as a scalar tensor.
func (v ortValue) mapView() (any, error) {
	keys, err := v.element(0)
	if err != nil {
		return nil, err
	}
	defer keys.release()
	values, err := v.element(1)
	if err != nil {
		return nil, err
	}
	defer values.release()
	kt, _, kdata, kstrs, err := keys.read()
	if err != nil {
		return nil, err
	}
	vt, _, vdata, vstrs, err := values.read()
	if err != nil {
		return nil, err
	}
	var names []string
	if kt == ortString {
		names = kstrs
	} else if in, ok := ortIntegers[kt]; ok {
		for i := 0; i+in.size <= len(kdata); i += in.size {
			b := make([]byte, 8)
			copy(b, kdata[i:i+in.size])
			u := binary.LittleEndian.Uint64(b)
			if in.signed {
				shift := uint(64 - 8*in.size)
				names = append(names, strconv.FormatInt(int64(u<<shift)>>shift, 10))
			} else {
				names = append(names, strconv.FormatUint(u, 10))
			}
		}
	} else {
		return nil, fmt.Errorf("a map's keys of element type %s have no form in the API", ortName(ortElementTypes, kt))
	}
	if (vt == ortString && len(vstrs) != len(names)) || (vt != ortString && len(names) > 0 && len(vdata)%len(names) != 0) {
		return nil, fmt.Errorf("a map whose %d keys and its values do not pair", len(names))
	}
	out := map[string]any{}
	for i, k := range names {
		t := onnxTensor{ElementType: ortName(ortElementTypes, vt), Dimensions: []int64{}}
		if vt == ortString {
			t.Strings = []string{vstrs[i]}
		} else {
			size := len(vdata) / len(names)
			t.Data = base64.StdEncoding.EncodeToString(vdata[i*size : (i+1)*size])
		}
		out[k] = t
	}
	return out, nil
}

// read is a tensor's type, shape and contents.
func (v ortValue) read() (et int, dims []int64, data []byte, strings []string, err error) {
	var info *C.OrtTensorTypeAndShapeInfo
	if err = ortStatus(C.mhpValueInfo(v.v, &info)); err != nil {
		return
	}
	et, dims, err = ortTensorInfo(info)
	C.mhpReleaseTensorInfo(info)
	if err != nil {
		return
	}
	if et == ortString {
		strings, err = v.strings()
		return
	}
	var n C.size_t
	if err = ortStatus(C.mhpSizeInBytes(v.v, &n)); err != nil || n == 0 {
		return
	}
	var p unsafe.Pointer
	if err = ortStatus(C.mhpData(v.v, &p)); err != nil {
		return
	}
	data = C.GoBytes(p, C.int(n))
	return
}

func (v ortValue) strings() ([]string, error) {
	count, err := v.count()
	if err != nil || count == 0 {
		return []string{}, err
	}
	var n C.size_t
	if err := ortStatus(C.mhpStringsLength(v.v, &n)); err != nil {
		return nil, err
	}
	buf := C.malloc(n + 1)
	defer C.free(buf)
	offsets := make([]C.size_t, count)
	if err := ortStatus(C.mhpStrings(v.v, buf, n, &offsets[0], C.size_t(count))); err != nil {
		return nil, err
	}
	all := C.GoBytes(buf, C.int(n))
	out := make([]string, count)
	for i := range out {
		end := len(all)
		if i+1 < count {
			end = int(offsets[i+1])
		}
		out[i] = string(all[offsets[i]:end])
	}
	return out, nil
}

// run is OrtApi::Run: the inputs by name, and the outputs asked for, which
// ONNX Runtime makes.
func (s *ortSession) run(inNames []string, ins []ortValue, outNames []string) ([]ortValue, error) {
	cin, cout := newCstrings(inNames), newCstrings(outNames)
	defer cin.free()
	defer cout.free()
	in := make([]*C.OrtValue, len(ins))
	for i, v := range ins {
		in[i] = v.v
	}
	outs := make([]*C.OrtValue, len(outNames))
	var inPtr, outPtr **C.OrtValue
	if len(in) > 0 {
		inPtr = &in[0]
	}
	if len(outs) > 0 {
		outPtr = &outs[0]
	}
	err := ortStatus(C.mhpRun(s.s, cin.ptr(), inPtr, C.size_t(len(in)), cout.ptr(), C.size_t(len(outs)), outPtr))
	values := make([]ortValue, len(outs))
	for i, v := range outs {
		values[i] = ortValue{v}
	}
	if err != nil {
		for _, v := range values {
			v.release()
		}
		return nil, err
	}
	return values, nil
}
