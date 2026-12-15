package main

import (
	"os"
	"testing"
)

func TestOnnxTelemetryIsTurnedOffEvenWhenTheEnvironmentAsksForIt(t *testing.T) {
	t.Setenv("ORT_DISABLE_TELEMETRY", "0")
	if err := disableOnnxTelemetry(); err != nil {
		t.Fatal(err)
	}
	if got := os.Getenv("ORT_DISABLE_TELEMETRY"); got != "1" {
		t.Fatalf("ORT_DISABLE_TELEMETRY = %q, want 1", got)
	}
}

// The ONNX engine sets the variable before it loads ONNX Runtime, even when the
// library cannot be loaded.
func TestOnnxEngineInitTurnsTelemetryOffFirst(t *testing.T) {
	t.Setenv("ORT_DISABLE_TELEMETRY", "")
	t.Setenv("MHP_ONNXRUNTIME_LIB", "/nonexistent/libonnxruntime.dylib")
	_ = (&onnxEngine{}).init()
	if got := os.Getenv("ORT_DISABLE_TELEMETRY"); got != "1" {
		t.Fatalf("ORT_DISABLE_TELEMETRY = %q after init, want 1", got)
	}
}
