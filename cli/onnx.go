package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
)

// ---- ONNX Runtime, in the hub's own process ----
//
// The API is ONNX Runtime's own functions: get_input_output_info,
// get_model_metadata and run, through its C API (ortapi.go). Tensors travel
// as {"element_type": "ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT", "dimensions":
// [1, 3], "data": "<the elements' bytes as ONNX Runtime stores them, base64>"};
// a string tensor has "strings" in place of "data". A scalar has no
// dimensions. An output that is a sequence is a list of its values, and one
// that is a map an object of its values by key (a string, or an integer in
// decimal), each value a scalar tensor.

type onnxRuntime struct {
	once    sync.Once
	initErr error
}

func init() { registerRuntime(&onnxRuntime{}) }

func (*onnxRuntime) Name() string      { return "ONNX Runtime" }
func (*onnxRuntime) Formats() []string { return []string{"onnx"} }

func onnxLibPath() string {
	if p := os.Getenv("MHP_ONNXRUNTIME_LIB"); p != "" {
		return p
	}
	if exe, err := os.Executable(); err == nil {
		p := filepath.Join(filepath.Dir(exe), "libonnxruntime.dylib")
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	for _, p := range []string{"/opt/homebrew/lib/libonnxruntime.dylib", "/usr/local/lib/libonnxruntime.dylib"} {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

func (o *onnxRuntime) Available() error {
	if onnxLibPath() == "" {
		return fmt.Errorf("the ONNX Runtime library was not found (set MHP_ONNXRUNTIME_LIB)")
	}
	return o.init()
}

func (o *onnxRuntime) Version() string {
	if o.Available() != nil {
		return ""
	}
	return ortVersion()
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

func (o *onnxRuntime) init() error {
	o.once.Do(func() {
		if o.initErr = disableOnnxTelemetry(); o.initErr != nil {
			return
		}
		o.initErr = ortOpen(onnxLibPath())
	})
	return o.initErr
}

// Check creates a session on the stand-in: ONNX Runtime parses the model,
// reads its weights and external data, and builds its graph.
func (o *onnxRuntime) Check(ctx context.Context, dir string, m *Model) ([]string, error) {
	if err := o.init(); err != nil {
		return nil, err
	}
	so, err := newOrtOptions()
	if err != nil {
		return nil, err
	}
	defer so.release()
	s, err := newOrtSession(filepath.Join(dir, m.Main), so)
	if err != nil {
		return nil, err
	}
	s.release()
	return nil, nil
}

// onnxConfigKeys are the session configuration entries an app may set: those
// of onnxruntime_session_options_config_keys.h, without the ones that name a
// file or folder or write one (optimized_model_filepath,
// optimization.memory_optimizer_config, node_partition_config_file, collect_node_memory_stats_to_file, the
// ep.context file and source paths and ep.context_enable, compile_only,
// enable_profiling, debug_layout_transformation, and the MoE offload's
// popularity_file, source_root, derived_cache_dir and allow_file_backing).
var onnxConfigKeys = map[string]bool{}

func init() {
	for _, k := range strings.Fields(`
session.disable_prepacking ep.cpu.qmoe_deferred_scale session.use_env_allocators 
session.load_model_format session.save_model_format session.set_denormal_as_zero 
session.disable_quant_qdq session.disable_double_qdq_remover session.enable_quant_qdq_cleanup 
optimization.enable_gelu_approximation optimization.enable_cast_chain_elimination 
session.disable_aot_function_inlining session.function_expansion_node_limit 
session.function_expansion_byte_limit 
optimization.enable_memory_probe_recompute_config optimization.disable_specified_optimizers 
session.graph_optimizations_loop_level session.use_device_allocator_for_initializers 
session.prepack.enable_parallel session.inter_op.allow_spinning session.intra_op.allow_spinning 
session.intra_op.spin_duration_us session.inter_op.spin_duration_us 
session.intra_op.spin_backoff_max session.inter_op.spin_backoff_max 
session.use_ort_model_bytes_directly session.use_memory_mapped_ort_model 
ep.nnapi.partitioning_stop_ops session.dynamic_block_base session.force_spinning_stop 
session.strict_shape_type_inference session.allow_released_opsets_only 
session.intra_op_thread_affinities session.disable_cpu_ep_fallback ep.cuda.fpa_intb_gemm 
ep.cuda.fpa_intb_profile_m ep.cuda.fpa_intb_gemv_paired_k ep.cuda.fpa_intb_gemv_wave_aware 
ep.cuda.dsa_prefill_kernel session.kernel_dispatch_policy ep.cuda.matmul_nbits_m_chunk_size 
ep.cuda.enable_gemm_auto_tune ep.cuda.disable_fpa_intb_gemv_tc ep.cuda.disable_moe_gemv_tc 
ep.cuda.moe_gemv_tc_min_rows ep.cuda.fpa_intb_dequant_gemm_min_m ep.cuda.paged_attention_enable_xqa 
session.layer_assignment_settings session.name_based_layer_assignment session.max_shape_override 
ep.context_embed_mode ep.context_node_name_prefix ep.share_ep_contexts ep.stop_share_ep_contexts 
mlas.use_lut_gemm mlas.disable_kleidiai mlas.kleidiai.conv_igemm_max_work 
mlas.nchwc_pointwise_conv_max_input_channel_batch mlas.nchwc_depthwise_sliding 
session.qdq_matmulnbits_accuracy_level session.qdq_matmulnbits_block_size 
session.enable_dq_matmulnbits_fusion ep.dynamic.workload_type session.disable_model_compile 
ep.dynamic.qnn_htp_performance_mode session.record_ep_graph_assignment_info 
ep.enable_weightless_ep_context_nodes session.gqa_value_layout ep.enable_weightless 
ep.enable_weightless_mode session.intra_op_num_threads session.inter_op_num_threads 
session.enable_cpu_mem_arena session.enable_mem_pattern session.log_id session.log_severity_level 
session.log_verbosity_level session.graph_optimization_level session.execution_mode 
session.use_per_session_threads session.use_deterministic_compute session.moe.offload.mode 
session.moe.offload.cpu_execution session.moe.offload.placement 
session.moe.offload.device_expert_bytes session.moe.offload.host_expert_bytes 
session.moe.offload.device_working_bytes session.moe.offload.host_working_bytes 
session.moe.offload.pinned_bytes session.moe.offload.reserve_device_bytes 
session.moe.offload.budget_group session.moe.offload.gpu_device_mem_limit 
session.moe.offload.cpu_threads session.moe.offload.async_max_tokens 
session.moe.offload.prefill_wave_experts session.moe.offload.skip_zero_cold_doorbell 
session.moe.offload.min_expert_weight session.moe.offload.skip_tail_cold_only 
session.moe.offload.tail_substitution_threshold session.moe.offload.tail_substitution_min_rank 
session.moe.offload.node_overrides `) {
		onnxConfigKeys[k] = true
	}
}

// onnxOptions are the session options an app sets at load, by the names of
// ONNX Runtime's SessionOptions functions.
type onnxOptions struct {
	ExecutionMode          string            `json:"execution_mode,omitempty"`           // sequential, parallel
	GraphOptimizationLevel string            `json:"graph_optimization_level,omitempty"` // disable_all, basic, extended, all
	IntraOpNumThreads      *int              `json:"intra_op_num_threads,omitempty"`
	InterOpNumThreads      *int              `json:"inter_op_num_threads,omitempty"`
	CPUMemArena            *bool             `json:"cpu_mem_arena,omitempty"`
	MemPattern             *bool             `json:"mem_pattern,omitempty"`
	LogSeverityLevel       *int              `json:"log_severity_level,omitempty"`
	ConfigEntries          map[string]string `json:"config_entries,omitempty"`
	// ExecutionProviders are added in order; the CPU provider is always last.
	ExecutionProviders []onnxProvider `json:"execution_providers,omitempty"`
}

// onnxProvider is an execution provider built into ONNX Runtime on macOS:
// CoreML, with its provider options (ModelCacheDirectory, a folder, is the
// hub's and not allowed).
type onnxProvider struct {
	Name    string            `json:"name"`
	Options map[string]string `json:"options,omitempty"`
}

func parseOnnxOptions(options map[string]any) (*onnxOptions, *APIError) {
	var o onnxOptions
	if len(options) == 0 {
		return &o, nil
	}
	b, _ := json.Marshal(options)
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&o); err != nil {
		return nil, &APIError{400, "bad_request", "ONNX Runtime options: " + err.Error()}
	}
	for k := range o.ConfigEntries {
		if !onnxConfigKeys[k] {
			return nil, &APIError{400, "option_not_allowed", "ONNX Runtime config entry " + k + " is not one an app may set: entries that name or write files are the hub's"}
		}
	}
	for _, p := range o.ExecutionProviders {
		if p.Name != "CoreML" {
			return nil, &APIError{400, "bad_request", "ONNX Runtime on macOS adds the CoreML execution provider; " + p.Name + " is not one"}
		}
		if _, ok := p.Options["ModelCacheDirectory"]; ok {
			return nil, &APIError{400, "option_not_allowed", "CoreML option ModelCacheDirectory names a folder; it is not one an app may set"}
		}
	}
	return &o, nil
}

// session makes the ONNX Runtime session options; the caller releases them.
func (o *onnxOptions) session() (*ortOptions, error) {
	so, err := newOrtOptions()
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*ortOptions, error) { so.release(); return nil, err }
	modes := map[string]int{"sequential": 0, "parallel": 1} // ExecutionMode: ORT_SEQUENTIAL, ORT_PARALLEL
	if o.ExecutionMode != "" {
		m, ok := modes[o.ExecutionMode]
		if !ok {
			return fail(fmt.Errorf("execution_mode is sequential or parallel"))
		}
		if err := so.executionMode(m); err != nil {
			return fail(err)
		}
	}
	// GraphOptimizationLevel: ORT_DISABLE_ALL, ORT_ENABLE_BASIC, ORT_ENABLE_EXTENDED, ORT_ENABLE_ALL
	levels := map[string]int{"disable_all": 0, "basic": 1, "extended": 2, "all": 99}
	if o.GraphOptimizationLevel != "" {
		l, ok := levels[o.GraphOptimizationLevel]
		if !ok {
			return fail(fmt.Errorf("graph_optimization_level is disable_all, basic, extended or all"))
		}
		if err := so.graphOptimizationLevel(l); err != nil {
			return fail(err)
		}
	}
	steps := []func() error{}
	if o.IntraOpNumThreads != nil {
		steps = append(steps, func() error { return so.intraOpNumThreads(*o.IntraOpNumThreads) })
	}
	if o.InterOpNumThreads != nil {
		steps = append(steps, func() error { return so.interOpNumThreads(*o.InterOpNumThreads) })
	}
	if o.CPUMemArena != nil {
		steps = append(steps, func() error { return so.cpuMemArena(*o.CPUMemArena) })
	}
	if o.MemPattern != nil {
		steps = append(steps, func() error { return so.memPattern(*o.MemPattern) })
	}
	if o.LogSeverityLevel != nil {
		steps = append(steps, func() error { return so.logSeverityLevel(*o.LogSeverityLevel) })
	}
	keys := make([]string, 0, len(o.ConfigEntries))
	for k := range o.ConfigEntries {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		steps = append(steps, func() error { return so.configEntry(k, o.ConfigEntries[k]) })
	}
	for _, p := range o.ExecutionProviders {
		steps = append(steps, func() error { return so.provider(p.Name, p.Options) })
	}
	for _, step := range steps {
		if err := step(); err != nil {
			return fail(err)
		}
	}
	return so, nil
}

// Load makes a session on the model with the app's options, so options ONNX
// Runtime refuses fail the load, and reads its inputs and outputs.
func (o *onnxRuntime) Load(m *Model, dir string, options map[string]any) (Loaded, *APIError) {
	opts, apiErr := parseOnnxOptions(options)
	if apiErr != nil {
		return nil, apiErr
	}
	if err := o.init(); err != nil {
		return nil, &APIError{500, "runtime_error", err.Error()}
	}
	so, err := opts.session()
	if err != nil {
		return nil, &APIError{422, "runtime_error", err.Error()}
	}
	defer so.release()
	s, err := newOrtSession(filepath.Join(dir, m.Main), so)
	if err != nil {
		return nil, &APIError{422, "runtime_error", err.Error()}
	}
	l := &onnxLoaded{session: s}
	if l.inputs, err = s.io(false); err == nil {
		l.outputs, err = s.io(true)
	}
	if err != nil {
		s.release()
		return nil, &APIError{422, "runtime_error", err.Error()}
	}
	return l, nil
}

type onnxLoaded struct {
	mu              sync.Mutex
	session         *ortSession
	inputs, outputs []onnxIOInfo
	closed          bool
}

func (l *onnxLoaded) Serve(w http.ResponseWriter, r *http.Request, path string) {
	fn := strings.Trim(path, "/")
	if r.Method != "POST" {
		writeErr(w, &APIError{403, "call_not_allowed", "this runtime's API is POST {api}/{function}"})
		return
	}
	l.mu.Lock()
	closed := l.closed
	l.mu.Unlock()
	if closed {
		writeErr(w, &APIError{409, "not_loaded", "the model is not loaded; load it again"})
		return
	}
	switch fn {
	case "get_input_output_info":
		writeJSON(w, 200, map[string]any{"inputs": l.inputs, "outputs": l.outputs})
	case "get_model_metadata":
		l.metadata(w)
	case "run":
		l.run(w, r)
	default:
		writeErr(w, &APIError{403, "call_not_allowed", "the functions are get_input_output_info, get_model_metadata and run"})
	}
}

func (l *onnxLoaded) metadata(w http.ResponseWriter) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		writeErr(w, &APIError{409, "not_loaded", "the model is not loaded; load it again"})
		return
	}
	md, err := l.session.metadata()
	if err != nil {
		writeErr(w, &APIError{422, "runtime_error", err.Error()})
		return
	}
	writeJSON(w, 200, md)
}

// value is the tensor ONNX Runtime makes from t.
func (t onnxTensor) value() (ortValue, error) {
	et := -1
	for i, n := range ortElementTypes {
		if n == t.ElementType && i > 0 {
			et = i
		}
	}
	if et < 0 {
		return ortValue{}, fmt.Errorf("unknown element_type %q", t.ElementType)
	}
	var data []byte
	if et != ortString {
		var err error
		if data, err = base64.StdEncoding.DecodeString(t.Data); err != nil {
			return ortValue{}, fmt.Errorf("data: %w", err)
		}
	}
	return newOrtTensor(et, t.Dimensions, data, t.Strings)
}

// run is OrtApi::Run: {"inputs": {name: tensor}, "output_names": [...]}; without
// output_names, every output.
func (l *onnxLoaded) run(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Inputs      map[string]onnxTensor `json:"inputs"`
		OutputNames []string              `json:"output_names"`
	}
	body, err := io.ReadAll(r.Body)
	if err == nil {
		err = json.Unmarshal(body, &req)
	}
	if err != nil {
		writeErr(w, &APIError{400, "bad_request", err.Error()})
		return
	}
	names := make([]string, 0, len(req.Inputs))
	for n := range req.Inputs {
		names = append(names, n)
	}
	sort.Strings(names)
	outNames := req.OutputNames
	if len(outNames) == 0 {
		for _, o := range l.outputs {
			outNames = append(outNames, o.Name)
		}
	}
	var ins []ortValue
	defer func() {
		for _, v := range ins {
			v.release()
		}
	}()
	for _, n := range names {
		v, err := req.Inputs[n].value()
		if err != nil {
			writeErr(w, &APIError{400, "bad_request", n + ": " + err.Error()})
			return
		}
		ins = append(ins, v)
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		writeErr(w, &APIError{409, "not_loaded", "the model is not loaded; load it again"})
		return
	}
	outs, err := l.session.run(names, ins, outNames)
	if err != nil {
		writeErr(w, &APIError{422, "runtime_error", err.Error()})
		return
	}
	defer func() {
		for _, v := range outs {
			v.release()
		}
	}()
	res := map[string]any{}
	for i, v := range outs {
		t, err := v.view()
		if err != nil {
			writeErr(w, &APIError{422, "runtime_error", outNames[i] + ": " + err.Error()})
			return
		}
		res[outNames[i]] = t
	}
	writeJSON(w, 200, map[string]any{"outputs": res})
}

func (l *onnxLoaded) Close() {
	l.mu.Lock()
	defer l.mu.Unlock()
	if !l.closed {
		l.session.release()
	}
	l.closed = true
}
