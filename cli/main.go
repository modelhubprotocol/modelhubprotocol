// Command mhp is the reference command-line hub for the Model Hub Protocol.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"
)

const Version = "0.1.0"

const usage = `mhp: the Model Hub Protocol reference hub

usage:
  mhp serve [--port 7777] [--parent-pid <pid>] [--control-socket <path>]
                                run the hub on 127.0.0.1; with --parent-pid it
                                stops when process <pid> exits (macOS); with
                                --control-socket it also serves the user's
                                controls (accept, reject, the client
                                list, events) on that unix socket, mode 0600
  mhp clients                   list registered clients
  mhp accept <client-id>        accept a client (the user's approval)
  mhp reject <client-id>        reject a client
  mhp revoke <client-id>        revoke an accepted client
  mhp models                    list models in the store
  mhp version

The hub keeps its data in ~/.modelhub (MHP_HOME overrides it).
`

func main() {
	if len(os.Args) < 2 {
		fmt.Print(usage)
		os.Exit(2)
	}
	store, err := NewStore(Home())
	if err != nil {
		fatal(err)
	}
	switch os.Args[1] {
	case "serve":
		fs := flag.NewFlagSet("serve", flag.ExitOnError)
		port := fs.Int("port", 7777, "port on 127.0.0.1")
		parent := fs.Int("parent-pid", 0, "stop when the process with this pid exits (macOS)")
		control := fs.String("control-socket", "", "also serve the user's controls on this unix socket (mode 0600)")
		_ = fs.Parse(os.Args[2:])
		serve(store, *port, *parent, *control)
	case "clients":
		cs, err := store.Clients()
		if err != nil {
			fatal(err)
		}
		for _, c := range cs {
			fmt.Printf("%-30s %-9s %s\n", c.ID, c.Status, c.Name)
		}
	case "accept", "reject", "revoke":
		if len(os.Args) < 3 {
			fatal(fmt.Errorf("%s needs a client id", os.Args[1]))
		}
		status := map[string]string{"accept": "accepted", "reject": "rejected", "revoke": "revoked"}[os.Args[1]]
		if err := store.SetStatus(os.Args[2], status); err != nil {
			fatal(err)
		}
		fmt.Printf("%s %s\n", os.Args[2], status)
	case "models":
		ms, err := store.Models()
		if err != nil {
			fatal(err)
		}
		enc := json.NewEncoder(os.Stdout)
		for _, m := range ms {
			_ = enc.Encode(map[string]any{"id": m.ID, "url": m.URL, "format": m.Format, "capabilities": store.Tags(m.ID)})
		}
	case "version":
		fmt.Println(Version, protocolVersion)
	default:
		fmt.Print(usage)
		os.Exit(2)
	}
}

// serve runs the hub until SIGINT or SIGTERM, or until process parentPID exits
// when it is not 0. Either way it stops every engine, then the servers. With a
// controlSocket path it also serves the control interface there.
func serve(store *Store, port, parentPID int, controlSocket string) {
	addr := fmt.Sprintf("127.0.0.1:%d", port)
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		fatal(fmt.Errorf("cannot listen on %s: %w", addr, err))
	}
	srv := NewServer(store, fmt.Sprintf("http://%s/mhp/v1", addr))
	if err := srv.WriteDiscovery(); err != nil {
		fatal(err)
	}
	hs := &http.Server{Handler: srv.Handler(), ReadHeaderTimeout: 10 * time.Second}
	var cs *http.Server
	if controlSocket != "" {
		cln, err := listenControl(controlSocket)
		if err != nil {
			fatal(fmt.Errorf("--control-socket %s: %w", controlSocket, err))
		}
		cs = &http.Server{Handler: srv.ControlHandler(), ReadHeaderTimeout: 10 * time.Second}
		go func() { _ = cs.Serve(cln) }()
	}
	var once sync.Once
	shutdown := func() {
		once.Do(func() {
			srv.StopAll()
			srv.dl.Stop()
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if cs != nil {
				// Close, not Shutdown: open event streams never end on their own.
				_ = cs.Close()
				_ = os.Remove(controlSocket)
			}
			_ = hs.Shutdown(ctx)
		})
	}
	go func() {
		ch := make(chan os.Signal, 1)
		signal.Notify(ch, syscall.SIGINT, syscall.SIGTERM)
		<-ch
		shutdown()
	}()
	if parentPID != 0 {
		if err := watchParent(parentPID, func() {
			fmt.Fprintf(os.Stderr, "mhp: process %d exited; stopping\n", parentPID)
			shutdown()
		}); err != nil {
			fatal(fmt.Errorf("--parent-pid %d: %w", parentPID, err))
		}
	}
	fmt.Fprintf(os.Stderr, "mhp %s listening on %s (runtimes: %v)\n", Version, addr, AvailableRuntimes())
	if err := hs.Serve(ln); err != nil && err != http.ErrServerClosed {
		fatal(err)
	}
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "mhp:", err)
	os.Exit(1)
}
