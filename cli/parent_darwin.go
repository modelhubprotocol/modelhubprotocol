package main

import (
	"errors"
	"syscall"
)

// watchParent calls onExit once when process pid exits, watched with kqueue's
// EVFILT_PROC/NOTE_EXIT. A pid that is already gone calls onExit at once.
func watchParent(pid int, onExit func()) error {
	kq, err := syscall.Kqueue()
	if err != nil {
		return err
	}
	ev := syscall.Kevent_t{
		Ident:  uint64(pid),
		Filter: syscall.EVFILT_PROC,
		Flags:  syscall.EV_ADD | syscall.EV_ONESHOT,
		Fflags: syscall.NOTE_EXIT,
	}
	if _, err := syscall.Kevent(kq, []syscall.Kevent_t{ev}, nil, nil); err != nil {
		syscall.Close(kq)
		if errors.Is(err, syscall.ESRCH) {
			go onExit()
			return nil
		}
		return err
	}
	go func() {
		defer syscall.Close(kq)
		out := make([]syscall.Kevent_t, 1)
		for {
			n, err := syscall.Kevent(kq, nil, out, nil)
			if errors.Is(err, syscall.EINTR) {
				continue
			}
			if err != nil || n > 0 {
				onExit()
				return
			}
		}
	}()
	return nil
}
