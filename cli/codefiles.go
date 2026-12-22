package main

import (
	"encoding/binary"
	"net/url"
	"path/filepath"
	"strings"
)

// Files that can run code when loaded are refused for every runtime:
// .ckpt, .pt, .pth, .pkl and .pickle always, and a .bin that is a pickle
// (Python's pickle, or PyTorch's zip of one). Files inside Core ML bundles
// are plain data.

type codeKind int

const (
	codeNone codeKind = iota
	codeAlways
	codeIfPickled
)

func codeFileKind(p string) codeKind {
	if strings.Contains(p, ".mlmodelc/") || strings.Contains(p, ".mlpackage/") {
		return codeNone
	}
	switch strings.ToLower(filepath.Ext(p)) {
	case ".ckpt", ".pt", ".pth", ".pkl", ".pickle":
		return codeAlways
	case ".bin":
		return codeIfPickled
	}
	return codeNone
}

// isPickled reads the start of a file. A pickle of protocol 2 to 5 starts
// with the PROTO opcode (0x80) and its protocol; PyTorch's format is a zip
// ("PK\x03\x04") holding one. Protocols 0 and 1 have no header: the file is
// read as their opcode stream, and is a pickle when the stream reaches STOP,
// or when at least pickleMinOpcodes valid opcodes run to the end of what is
// read. It reads pickleFirstRead bytes, and more, up to pickleMaxRead, only
// while the stream stays valid.
func isPickled(r *RangeReader) (bool, error) {
	if r.Size() < 2 {
		return false, nil
	}
	n := min(r.Size(), pickleFirstRead)
	for {
		b := make([]byte, n)
		if _, err := r.ReadAt(b, 0); err != nil {
			return false, err
		}
		if b[0] == 0x80 && b[1] >= 2 && b[1] <= 5 {
			return true, nil
		}
		if len(b) >= 4 && string(b[:4]) == "PK\x03\x04" {
			return true, nil
		}
		if v := walkPickle01(b, n == r.Size(), n >= pickleMaxRead); v != pickleNeedMore {
			return v == pickleYes, nil
		}
		n = min(r.Size(), n*2, pickleMaxRead)
	}
}

const (
	pickleFirstRead  = 4 << 10
	pickleMaxRead    = 64 << 10
	pickleMinOpcodes = 4
)

type pickleVerdict int

const (
	pickleNo pickleVerdict = iota
	pickleYes
	pickleNeedMore
)

// walkPickle01 reads b as a pickle of protocol 0 or 1: each opcode must be
// one of those protocols' and its argument well formed, and the stack must
// hold what each opcode takes. It answers pickleYes at STOP and pickleNo at
// the first thing a pickle cannot hold. When b ends first: pickleNo if b is
// the whole file (a pickle ends with STOP); if b is all that may be read
// (last), pickleYes when at least pickleMinOpcodes ran; else pickleNeedMore.
func walkPickle01(b []byte, whole, last bool) pickleVerdict {
	depth := 0
	var marks []int
	ops := 0
	ranOut := func() pickleVerdict {
		switch {
		case whole:
			return pickleNo
		case last && ops >= pickleMinOpcodes:
			return pickleYes
		case last:
			return pickleNo
		}
		return pickleNeedMore
	}
	// line skips an argument ended by a newline, of printable bytes.
	line := func(i int) (int, bool, bool) {
		for j := i; j < len(b); j++ {
			if b[j] == '\n' {
				return j + 1, true, false
			}
			if b[j] < 0x20 && b[j] != '\t' && b[j] != '\r' {
				return 0, false, false
			}
		}
		return 0, false, true
	}
	toMark := func() bool {
		if len(marks) == 0 {
			return false
		}
		depth = marks[len(marks)-1]
		marks = marks[:len(marks)-1]
		return true
	}
	for i := 0; i < len(b); {
		op := b[i]
		i++
		ok := true
		switch op {
		case 'I', 'L', 'F', 'S', 'V', 'P', 'g': // a line, then one more on the stack
			next, good, more := line(i)
			if more {
				return ranOut()
			}
			if !good {
				return pickleNo
			}
			i = next
			depth++
		case 'p': // PUT: a line, the stack unchanged
			next, good, more := line(i)
			if more {
				return ranOut()
			}
			if !good || depth < 1 {
				return pickleNo
			}
			i = next
		case 'c': // GLOBAL: module and name lines
			for k := 0; k < 2; k++ {
				next, good, more := line(i)
				if more {
					return ranOut()
				}
				if !good || next == i+1 {
					return pickleNo
				}
				i = next
			}
			depth++
		case 'i': // INST: module and name lines, then the marked items become one
			for k := 0; k < 2; k++ {
				next, good, more := line(i)
				if more {
					return ranOut()
				}
				if !good || next == i+1 {
					return pickleNo
				}
				i = next
			}
			ok = toMark()
			depth++
		case 'K', 'M', 'J', 'G', 'h', 'j': // fixed-size arguments, then one more
			size := map[byte]int{'K': 1, 'M': 2, 'J': 4, 'G': 8, 'h': 1, 'j': 4}[op]
			if i+size > len(b) {
				return ranOut()
			}
			i += size
			depth++
		case 'q', 'r': // BINPUT, LONG_BINPUT
			size := map[byte]int{'q': 1, 'r': 4}[op]
			if i+size > len(b) {
				return ranOut()
			}
			if depth < 1 {
				return pickleNo
			}
			i += size
		case 'U', 'T', 'X': // a length, then that many bytes
			size := 1
			if op != 'U' {
				size = 4
			}
			if i+size > len(b) {
				return ranOut()
			}
			n := int(b[i])
			if size == 4 {
				n = int(binary.LittleEndian.Uint32(b[i:]))
			}
			i += size
			if i+n > len(b) {
				ops++
				return ranOut()
			}
			i += n
			depth++
		case 'N', ']', '}', ')':
			depth++
		case '(':
			marks = append(marks, depth)
		case '.': // STOP
			if depth == 1 && len(marks) == 0 {
				return pickleYes
			}
			return pickleNo
		case '0':
			ok = depth >= 1
			depth--
		case '2':
			ok = depth >= 1
			depth++
		case 'Q': // BINPERSID
			ok = depth >= 1
		case '1': // POP_MARK
			ok = toMark()
		case 'R': // REDUCE
			ok = depth >= 2
			depth--
		case 'a', 'b': // APPEND, BUILD
			ok = depth >= 2
			depth--
		case 's': // SETITEM
			ok = depth >= 3
			depth -= 2
		case 'd', 'l', 't': // the marked items become one
			ok = toMark()
			depth++
		case 'e', 'u': // APPENDS, SETITEMS: the marked items go into the one below
			ok = len(marks) > 0 && marks[len(marks)-1] >= 1 && toMark()
		case 'o': // OBJ: the marked items, a class first, become one
			ok = len(marks) > 0 && depth > marks[len(marks)-1] && toMark()
			depth++
		default:
			return pickleNo
		}
		if !ok || depth < 0 {
			return pickleNo
		}
		if len(marks) > 0 && depth < marks[len(marks)-1] {
			return pickleNo
		}
		ops++
	}
	return ranOut()
}

func pathUnescape(s string) (string, error) { return url.PathUnescape(s) }
