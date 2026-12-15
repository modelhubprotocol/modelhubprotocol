package main

import (
	"os/exec"
	"testing"
	"time"
)

func TestWatchParentCallsOnExitWhenTheProcessExits(t *testing.T) {
	cmd := exec.Command("sleep", "30")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan struct{})
	if err := watchParent(cmd.Process.Pid, func() { close(exited) }); err != nil {
		t.Fatal(err)
	}
	select {
	case <-exited:
		t.Fatal("onExit ran while the process was alive")
	case <-time.After(200 * time.Millisecond):
	}
	_ = cmd.Process.Kill()
	_ = cmd.Wait()
	select {
	case <-exited:
	case <-time.After(2 * time.Second):
		t.Fatal("onExit did not run after the process exited")
	}
}

func TestWatchParentOnAProcessAlreadyGone(t *testing.T) {
	cmd := exec.Command("true")
	if err := cmd.Run(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan struct{})
	if err := watchParent(cmd.Process.Pid, func() { close(exited) }); err != nil {
		t.Fatal(err)
	}
	select {
	case <-exited:
	case <-time.After(2 * time.Second):
		t.Fatal("onExit did not run for a process that was already gone")
	}
}
