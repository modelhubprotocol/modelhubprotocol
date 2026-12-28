package main

// A recheck of a stored FluidAudio model runs the check again the way a
// download runs it, with the stored files as its source in place of Hugging
// Face, into a new home: FluidAudio fetches what its check loads now, and the
// files it no longer loads stay behind in the old home, which is removed.
// Nothing comes from Hugging Face, and every file served is checked against
// the checksum stored with the model.

import (
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"io/fs"
	"net"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
)

// storedFile is one of a stored model's files, where it is in the model's
// folder, with the checksum stored with the model.
type storedFile struct {
	path     string // in its repository
	size     int64
	checksum string // "sha256:<hex>" or "git-sha1:<hex>"
	disk     string
}

// storedSource serves a stored model's files as Hugging Face serves them:
// each repository's listing, and its files, by their stored checksum.
type storedSource struct {
	commit map[string]string // repository -> commit
	repos  map[string][]storedFile
}

// newStoredSource finds each of the model's files in its folder by its
// checksum. A file not found there is not listed: a check that loads it
// fails, and the stored model is left as it is.
func newStoredSource(m *Model, home string) (*storedSource, error) {
	byChecksum := map[string]string{}
	err := filepath.WalkDir(home, func(p string, d fs.DirEntry, err error) error {
		if err != nil || !d.Type().IsRegular() {
			return err
		}
		sums, err := fileChecksums(p)
		if err != nil {
			return err
		}
		for _, c := range sums {
			if _, ok := byChecksum[c]; !ok {
				byChecksum[c] = p
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	s := &storedSource{commit: map[string]string{m.Repo: m.Commit}, repos: map[string][]storedFile{}}
	for _, k := range m.Files {
		parts := strings.SplitN(k, "/", 3)
		if len(parts) != 3 {
			return nil, fmt.Errorf("the stored file %s is not named by its repository", k)
		}
		c := m.Checksums[k]
		disk, ok := byChecksum[c]
		if !ok {
			continue
		}
		st, err := os.Stat(disk)
		if err != nil {
			return nil, err
		}
		repo := parts[0] + "/" + parts[1]
		s.repos[repo] = append(s.repos[repo], storedFile{path: parts[2], size: st.Size(), checksum: c, disk: disk})
	}
	return s, nil
}

// fileChecksums are a file's SHA-256 and Git blob hash, as Hugging Face
// publishes one or the other.
func fileChecksums(p string) ([]string, error) {
	f, err := os.Open(p)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	s256 := sha256.New()
	blob := sha1.New()
	fmt.Fprintf(blob, "blob %d\x00", st.Size())
	if _, err := io.Copy(io.MultiWriter(s256, blob), f); err != nil {
		return nil, err
	}
	sum := func(h hash.Hash) string { return hex.EncodeToString(h.Sum(nil)) }
	return []string{"sha256:" + sum(s256), "git-sha1:" + sum(blob)}, nil
}

var (
	storedAPIPath     = regexp.MustCompile(`^/api/models/([^/]+/[^/]+)/(tree|revision)/([^/]+)(/.*)?$`)
	storedResolvePath = regexp.MustCompile(`^/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$`)
)

func (s *storedSource) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	p := unescape(r.URL.EscapedPath())
	if m := storedAPIPath.FindStringSubmatch(p); m != nil {
		files, ok := s.repos[m[1]]
		if !ok {
			http.NotFound(w, r)
			return
		}
		if m[2] == "revision" {
			s.serveRevision(w, m[1], files)
		} else {
			s.serveTree(w, strings.TrimPrefix(m[4], "/"), files)
		}
		return
	}
	if m := storedResolvePath.FindStringSubmatch(p); m != nil {
		for _, f := range s.repos[m[1]] {
			if f.path == m[3] {
				file, err := os.Open(f.disk)
				if err != nil {
					http.Error(w, err.Error(), 500)
					return
				}
				defer file.Close()
				http.ServeContent(w, r, "", time.Time{}, file)
				return
			}
		}
	}
	http.NotFound(w, r)
}

func (s *storedSource) serveRevision(w http.ResponseWriter, repo string, files []storedFile) {
	type lfs struct {
		SHA256 string `json:"sha256"`
		Size   int64  `json:"size"`
	}
	type sibling struct {
		Rfilename string `json:"rfilename"`
		BlobID    string `json:"blobId,omitempty"`
		Size      int64  `json:"size"`
		LFS       *lfs   `json:"lfs,omitempty"`
	}
	out := struct {
		SHA      string    `json:"sha"`
		Gated    bool      `json:"gated"`
		Siblings []sibling `json:"siblings"`
	}{SHA: s.commit[repo], Siblings: []sibling{}}
	for _, f := range files {
		sb := sibling{Rfilename: f.path, Size: f.size}
		if h, ok := strings.CutPrefix(f.checksum, "sha256:"); ok {
			sb.LFS = &lfs{SHA256: h, Size: f.size}
		} else {
			sb.BlobID = strings.TrimPrefix(f.checksum, "git-sha1:")
		}
		out.Siblings = append(out.Siblings, sb)
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(out)
}

// serveTree lists what is in a folder of the repository, as Hugging Face's
// tree API does: its files, and its folders, each once.
func (s *storedSource) serveTree(w http.ResponseWriter, dir string, files []storedFile) {
	type lfs struct {
		Oid  string `json:"oid"`
		Size int64  `json:"size"`
	}
	type item struct {
		Type string `json:"type"`
		Path string `json:"path"`
		Size int64  `json:"size"`
		Oid  string `json:"oid,omitempty"`
		LFS  *lfs   `json:"lfs,omitempty"`
	}
	items := []item{}
	dirs := map[string]bool{}
	for _, f := range files {
		rest := f.path
		if dir != "" {
			var ok bool
			if rest, ok = strings.CutPrefix(f.path, dir+"/"); !ok {
				continue
			}
		}
		if i := strings.Index(rest, "/"); i >= 0 {
			sub := path.Join(dir, rest[:i])
			if !dirs[sub] {
				dirs[sub] = true
				items = append(items, item{Type: "directory", Path: sub})
			}
			continue
		}
		it := item{Type: "file", Path: f.path, Size: f.size}
		if h, ok := strings.CutPrefix(f.checksum, "sha256:"); ok {
			it.LFS = &lfs{Oid: h, Size: f.size}
		} else {
			it.Oid = strings.TrimPrefix(f.checksum, "git-sha1:")
		}
		items = append(items, it)
	}
	if len(items) == 0 && dir != "" {
		http.Error(w, `{"error":"no such folder"}`, 404)
		return
	}
	sort.Slice(items, func(i, j int) bool { return items[i].Path < items[j].Path })
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(items)
}

// recheckFluid runs FluidAudio's check on a stored model's files, served by
// a storedSource, into a new home in the model's folder. On success the new
// home replaces the old one, and the model's files, checksums and loaders
// are the ones the check fetched; on failure the model is left as it is.
// The caller holds the model's lock.
func (s *Server) recheckFluid(ctx context.Context, m *Model, dir string) (*Model, *APIError) {
	stored, err := newStoredSource(m, fluidHome(dir))
	if err != nil {
		return nil, &APIError{500, "internal", err.Error()}
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, &APIError{500, "internal", err.Error()}
	}
	srv := &http.Server{Handler: stored}
	go func() { _ = srv.Serve(ln) }()
	defer srv.Close()

	work, err := os.MkdirTemp(dir, "recheck-")
	if err != nil {
		return nil, &APIError{500, "internal", err.Error()}
	}
	defer os.RemoveAll(work)
	src := newFluidSource(ctx, newHFAt("http://"+ln.Addr().String()), false)
	loaders, err := runtimes["coreml"].(*coremlRuntime).prepare(ctx, m.FluidRepo, m.FluidParts, fluidHome(work), src)
	if err != nil {
		var ae *APIError
		if errors.As(err, &ae) {
			return nil, ae
		}
		return nil, refusal("load_failed", err.Error())
	}
	old := filepath.Join(work, "old-home")
	if err := os.Rename(fluidHome(dir), old); err != nil {
		return nil, &APIError{500, "internal", err.Error()}
	}
	if err := os.Rename(fluidHome(work), fluidHome(dir)); err != nil {
		_ = os.Rename(old, fluidHome(dir))
		return nil, &APIError{500, "internal", err.Error()}
	}
	n := *m
	n.Loaders = loaders
	n.Files = nil
	n.Checksums = map[string]string{}
	for k, f := range src.Fetched() {
		n.Files = append(n.Files, k)
		n.Checksums[k] = checksumOf(f)
	}
	sort.Strings(n.Files)
	if err := s.store.SaveModel(&n); err != nil {
		_ = os.Rename(fluidHome(dir), fluidHome(work))
		_ = os.Rename(old, fluidHome(dir))
		return nil, &APIError{500, "internal", err.Error()}
	}
	return &n, nil
}
