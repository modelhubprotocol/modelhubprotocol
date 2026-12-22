package main

import (
	"net/url"
	"path"
	"strings"
)

// ModelURL is a model as a client names it: a Hugging Face repository at a
// revision, and optionally one file (blob/resolve) or one folder (tree) of it.
type ModelURL struct {
	Repo     string
	Revision string
	// Path is the file or folder the URL names; empty for the whole repository.
	Path   string
	IsFile bool
}

// ParseModelURL reads https://huggingface.co/{org}/{repo}, .../tree/{rev}[/{folder}],
// .../blob/{rev}/{file} and .../resolve/{rev}/{file}.
func ParseModelURL(s string) (*ModelURL, *APIError) {
	bad := func(why string) *APIError { return &APIError{400, "bad_request", "url: " + why} }
	if s == "" {
		return nil, bad("required")
	}
	u, err := url.Parse(s)
	if err != nil {
		return nil, bad(err.Error())
	}
	if u.Scheme != "https" || u.Host != "huggingface.co" {
		return nil, &APIError{400, "unsupported_source", "the hub takes Hugging Face model URLs, https://huggingface.co/..."}
	}
	if u.RawQuery != "" || u.Fragment != "" {
		return nil, bad("no query or fragment")
	}
	parts := strings.Split(strings.Trim(u.EscapedPath(), "/"), "/")
	seg := make([]string, len(parts))
	for i, p := range parts {
		d, err := url.PathUnescape(p)
		if err != nil || d == "" || d == "." || d == ".." {
			return nil, bad("bad path")
		}
		seg[i] = d
	}
	if len(seg) < 2 {
		return nil, bad("needs an organization and a repository")
	}
	for _, p := range seg[:2] {
		if strings.Contains(p, "/") {
			return nil, bad("bad repository name")
		}
	}
	m := &ModelURL{Repo: seg[0] + "/" + seg[1], Revision: "main"}
	if len(seg) == 2 {
		return m, nil
	}
	if len(seg) < 4 && seg[2] != "tree" {
		return nil, bad("a file URL needs a revision and a file")
	}
	switch seg[2] {
	case "tree":
		if len(seg) < 4 {
			return nil, bad("tree needs a revision")
		}
	case "blob", "resolve":
		if len(seg) < 5 {
			return nil, bad(seg[2] + " needs a revision and a file")
		}
		m.IsFile = true
	default:
		return nil, bad("expected tree, blob or resolve after the repository")
	}
	m.Revision = seg[3]
	if len(seg) > 4 {
		m.Path = strings.Join(seg[4:], "/")
		if path.Clean(m.Path) != m.Path {
			return nil, bad("bad path")
		}
	}
	return m, nil
}

// String is the URL in its canonical form.
func (m *ModelURL) String() string {
	base := "https://huggingface.co/" + m.Repo
	esc := func(p string) string {
		var out []string
		for _, s := range strings.Split(p, "/") {
			out = append(out, url.PathEscape(s))
		}
		return strings.Join(out, "/")
	}
	switch {
	case m.IsFile:
		return base + "/blob/" + url.PathEscape(m.Revision) + "/" + esc(m.Path)
	case m.Path != "":
		return base + "/tree/" + url.PathEscape(m.Revision) + "/" + esc(m.Path)
	case m.Revision != "main":
		return base + "/tree/" + url.PathEscape(m.Revision)
	}
	return base
}
