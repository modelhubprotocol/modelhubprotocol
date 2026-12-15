//go:build !darwin

package main

import "errors"

// watchParent is implemented on macOS only (kqueue), the platform mhp supports.
func watchParent(pid int, onExit func()) error {
	return errors.New("--parent-pid is supported on macOS only")
}
