package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http/httptrace"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"
)

// ---- the bytes a check fetched, kept for the download ----
//
// The check before download fetches parts of a model's files (headers, a
// Core ML model's weight headers) and some files whole (configurations,
// vocabularies); the download fetches the rest. keptBytes keeps every byte
// fetched on disk, in a folder of the download's own under the hub's partial
// folder, so a later read of the file, in the check, in the download or in a
// retry of it, takes them from there and fetches only the rest: no byte is
// downloaded twice. The folder stays while the download is failed, across a
// restart of the hub too, for its retry or a new request for the model; it
// goes when the download is done or cancelled.

type keptBytes struct {
	dir   string
	mu    sync.Mutex
	files map[string]*keptFile // keptKey -> file
	// removed is set when the folder goes: nothing more is written.
	removed bool
	// cond is signalled when a pump keeps bytes or ends; pumps counts the
	// pumps running.
	cond  *sync.Cond
	pumps sync.WaitGroup
}

// errKeptRemoved ends a write to kept bytes whose download was cancelled.
var errKeptRemoved = errors.New("the download was cancelled")

// keptFile is one source file's kept bytes: a file holding them at their
// offsets, and the ranges it holds, [start, end), sorted, none overlapping
// or touching.
type keptFile struct {
	path   string
	pieces [][2]int64
}

// keptDir is the folder of a download's kept bytes.
func keptDir(s *Store, downloadID string) string {
	return filepath.Join(s.home, "partial", downloadID+".kept")
}

// keptIndex is the file naming the ranges each kept file holds.
const keptIndex = "index.json"

// openKeptBytes is a download's kept bytes, with those an earlier attempt
// kept.
func openKeptBytes(s *Store, downloadID string) (*keptBytes, error) {
	dir := keptDir(s, downloadID)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	k := &keptBytes{dir: dir, files: map[string]*keptFile{}}
	k.cond = sync.NewCond(&k.mu)
	b, err := os.ReadFile(filepath.Join(dir, keptIndex))
	if errors.Is(err, os.ErrNotExist) {
		return k, nil
	}
	if err != nil {
		return nil, err
	}
	var index map[string][][2]int64
	if err := json.Unmarshal(b, &index); err != nil {
		return nil, fmt.Errorf("%s: %w", filepath.Join(dir, keptIndex), err)
	}
	for key, pieces := range index {
		kf := k.fileOf(key)
		if fi, err := os.Stat(kf.path); err == nil {
			for _, p := range pieces {
				// A range is kept only where the file holds it.
				kf.add(p[0], min(p[1], fi.Size()))
			}
		}
	}
	return k, nil
}

// saveLocked writes the index; k.mu must be held. The index never names a
// byte the kept files do not hold: it is written after the bytes.
func (k *keptBytes) saveLocked() error {
	if k.removed {
		return errKeptRemoved
	}
	index := map[string][][2]int64{}
	for key, kf := range k.files {
		index[key] = kf.pieces
	}
	b, err := json.Marshal(index)
	if err != nil {
		return err
	}
	tmp := filepath.Join(k.dir, keptIndex+".tmp")
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, filepath.Join(k.dir, keptIndex))
}

func keptKey(repo, rev, p string) string { return repo + "@" + rev + "/" + p }

// file is the kept file of a source file, made when first asked for; k.mu
// must be held.
func (k *keptBytes) file(repo, rev, p string) *keptFile { return k.fileOf(keptKey(repo, rev, p)) }

func (k *keptBytes) fileOf(key string) *keptFile {
	if kf := k.files[key]; kf != nil {
		return kf
	}
	sum := sha256.Sum256([]byte(key))
	kf := &keptFile{path: filepath.Join(k.dir, hex.EncodeToString(sum[:16]))}
	k.files[key] = kf
	return kf
}

// add records [start, end) as held, merging it with the ranges it meets.
func (kf *keptFile) add(start, end int64) {
	if start >= end {
		return
	}
	ps := append(kf.pieces, [2]int64{start, end})
	sort.Slice(ps, func(a, b int) bool { return ps[a][0] < ps[b][0] })
	merged := ps[:1]
	for _, p := range ps[1:] {
		last := &merged[len(merged)-1]
		if p[0] <= last[1] {
			last[1] = max(last[1], p[1])
			continue
		}
		merged = append(merged, p)
	}
	kf.pieces = merged
}

// keepRange keeps the bytes a RangeReader holds.
func (k *keptBytes) keepRange(rr *RangeReader) error {
	if k == nil {
		return nil
	}
	rr.mu.Lock()
	defer rr.mu.Unlock()
	if len(rr.held) == 0 {
		return nil
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.removed {
		return errKeptRemoved
	}
	kf := k.file(rr.repo, rr.rev, rr.path)
	out, err := os.OpenFile(kf.path, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return err
	}
	defer out.Close()
	for _, p := range rr.held {
		if _, err := out.WriteAt(p.b, p.off); err != nil {
			return err
		}
		kf.add(p.off, p.off+int64(len(p.b)))
	}
	return k.saveLocked()
}

// seed gives a RangeReader the kept bytes of its file, so it fetches none
// of them again.
func (k *keptBytes) seed(rr *RangeReader) error {
	if k == nil {
		return nil
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	kf := k.files[keptKey(rr.repo, rr.rev, rr.path)]
	if kf == nil {
		return nil
	}
	in, err := os.Open(kf.path)
	if err != nil {
		return err
	}
	defer in.Close()
	rr.mu.Lock()
	defer rr.mu.Unlock()
	for _, p := range kf.pieces {
		for _, m := range rr.missing(p[0], p[1]) {
			b := make([]byte, m[1]-m[0])
			if _, err := in.ReadAt(b, m[0]); err != nil {
				return err
			}
			i := sort.Search(len(rr.held), func(j int) bool { return rr.held[j].off > m[0] })
			rr.held = append(rr.held, rangePiece{})
			copy(rr.held[i+1:], rr.held[i:])
			rr.held[i] = rangePiece{m[0], b}
		}
	}
	return nil
}

// open reads a source file whole: its kept bytes from disk, the rest from
// Hugging Face by range, kept as they arrive. With no keptBytes, it fetches
// the file.
func (k *keptBytes) open(ctx context.Context, h *HF, repo, rev string, f *HFFile) (io.ReadCloser, error) {
	if k == nil {
		resp, err := h.Fetch(ctx, repo, rev, f.Path, 0, 0)
		if err != nil {
			return nil, err
		}
		return resp.Body, nil
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.removed {
		return nil, errKeptRemoved
	}
	kf := k.file(repo, rev, f.Path)
	file, err := os.OpenFile(kf.path, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return nil, err
	}
	return &splicedReader{ctx: ctx, h: h, repo: repo, rev: rev, f: f, file: file, k: k, kf: kf}, nil
}

// splicedReader reads a file in order. A kept range it reads from the kept
// file. For a gap, a pump fetches it with one range request and writes each
// byte to the kept file as it arrives, whether or not the reader is reading:
// a byte that arrived is kept, when the reader stops, the download fails
// or the hub stops.
type splicedReader struct {
	ctx       context.Context
	h         *HF
	repo, rev string
	f         *HFFile
	file      *os.File
	k         *keptBytes
	kf        *keptFile
	pos       int64
	pump      *pump
	// closed is set by Close; the file closes when its pump, if one runs,
	// ends too.
	closed bool
}

// pump is one gap's range request, writing into the kept file.
type pump struct {
	end  int64
	done bool
	err  error
	conn net.Conn // the request's connection, once it has one
}

func (s *splicedReader) Read(b []byte) (int, error) {
	if s.pos >= s.f.Size {
		return 0, io.EOF
	}
	k := s.k
	k.mu.Lock()
	for {
		if k.removed {
			k.mu.Unlock()
			return 0, errKeptRemoved
		}
		if end := s.kf.heldFrom(s.pos); end > s.pos {
			k.mu.Unlock()
			n := min(int64(len(b)), end-s.pos)
			got, err := s.file.ReadAt(b[:n], s.pos)
			s.pos += int64(got)
			if err == io.EOF && int64(got) == n {
				err = nil
			}
			return got, err
		}
		if s.pump != nil && s.pump.done {
			err := s.pump.err
			s.pump = nil
			if err != nil {
				k.mu.Unlock()
				return 0, fmt.Errorf("%s: %w", s.f.Path, err)
			}
			continue
		}
		if s.pump == nil {
			end := s.kf.nextFrom(s.pos, s.f.Size)
			s.pump = &pump{end: end}
			k.pumps.Add(1)
			go s.run(s.pump, s.pos, end)
		}
		k.cond.Wait()
	}
}

// run fetches [from, end) and keeps every byte that arrives.
func (s *splicedReader) run(p *pump, from, end int64) {
	k := s.k
	defer k.pumps.Done()
	trace := &httptrace.ClientTrace{GotConn: func(info httptrace.GotConnInfo) {
		k.mu.Lock()
		p.conn = info.Conn
		k.mu.Unlock()
	}}
	err := func() error {
		resp, err := s.h.Fetch(httptrace.WithClientTrace(s.ctx, trace), s.repo, s.rev, s.f.Path, from, end-from)
		if err != nil {
			return err
		}
		defer resp.Body.Close()
		buf := make([]byte, 256<<10)
		pos := from
		saved := time.Now()
		for pos < end {
			n, rerr := resp.Body.Read(buf[:min(int64(len(buf)), end-pos)])
			if n > 0 {
				k.mu.Lock()
				if k.removed {
					k.mu.Unlock()
					return errKeptRemoved
				}
				if _, werr := s.file.WriteAt(buf[:n], pos); werr != nil {
					k.mu.Unlock()
					return werr
				}
				s.kf.add(pos, pos+int64(n))
				pos += int64(n)
				var serr error
				if time.Since(saved) > time.Second {
					serr, saved = k.saveLocked(), time.Now()
				}
				k.cond.Broadcast()
				k.mu.Unlock()
				if serr != nil {
					return serr
				}
			}
			if rerr == io.EOF {
				break
			}
			if rerr != nil {
				return rerr
			}
		}
		if pos < end {
			return fmt.Errorf("short read at %d", pos)
		}
		return nil
	}()
	k.mu.Lock()
	defer k.mu.Unlock()
	if serr := k.saveLocked(); err == nil && serr != errKeptRemoved {
		err = serr
	}
	p.done, p.err = true, err
	if s.closed {
		_ = s.file.Close()
	}
	k.cond.Broadcast()
}

// heldFrom is the end of the kept range holding off, or off; k.mu held.
func (kf *keptFile) heldFrom(off int64) int64 {
	for _, p := range kf.pieces {
		if p[0] <= off && off < p[1] {
			return p[1]
		}
	}
	return off
}

// nextFrom is where the next kept range after off starts, or size; k.mu
// held.
func (kf *keptFile) nextFrom(off, size int64) int64 {
	for _, p := range kf.pieces {
		if p[0] > off {
			return p[0]
		}
	}
	return size
}

// Close ends the read. A gap's pump still fetching reads on for stopGrace,
// keeping what arrives, then ends.
func (s *splicedReader) Close() error {
	s.k.mu.Lock()
	defer s.k.mu.Unlock()
	s.closed = true
	if p := s.pump; p != nil && !p.done {
		if p.conn != nil {
			_ = p.conn.SetReadDeadline(time.Now().Add(stopGrace))
		}
		return nil
	}
	return s.file.Close()
}

// drop forgets a source file's kept bytes: they did not match its checksum.
func (k *keptBytes) drop(repo, rev, p string) error {
	if k == nil {
		return nil
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	key := keptKey(repo, rev, p)
	kf := k.files[key]
	if kf == nil {
		return nil
	}
	delete(k.files, key)
	if err := os.Remove(kf.path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return k.saveLocked()
}

// take moves a source file, kept whole, to dst.
func (k *keptBytes) take(repo, rev string, f *HFFile, dst string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.removed {
		return errKeptRemoved
	}
	key := keptKey(repo, rev, f.Path)
	kf := k.files[key]
	if kf == nil || (f.Size > 0 && (len(kf.pieces) != 1 || kf.pieces[0] != [2]int64{0, f.Size})) {
		return fmt.Errorf("%s is not kept whole", f.Path)
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
		return err
	}
	if err := os.Rename(kf.path, dst); err != nil {
		return err
	}
	delete(k.files, key)
	return k.saveLocked()
}

// remove deletes the kept bytes; a reader still open on them writes nothing
// more.
func (k *keptBytes) remove() {
	if k == nil {
		return
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	k.removed = true
	_ = os.RemoveAll(k.dir)
	if k.cond != nil {
		k.cond.Broadcast()
	}
}

// moveTo gives the kept bytes to another download: the folder becomes the
// other's.
func (k *keptBytes) moveTo(dir string) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.removed {
		return errKeptRemoved
	}
	if err := os.Rename(k.dir, dir); err != nil {
		return err
	}
	for _, kf := range k.files {
		kf.path = filepath.Join(dir, filepath.Base(kf.path))
	}
	k.dir = dir
	return nil
}
