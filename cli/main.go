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
	"syscall"
	"time"
)

const Version = "0.1.0"

const usage = `mhp: the Model Hub Protocol reference hub

usage:
  mhp serve [--port 7777]       run the hub on 127.0.0.1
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
		_ = fs.Parse(os.Args[2:])
		serve(store, *port)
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
			_ = enc.Encode(map[string]any{"id": m.ID, "format": m.Format, "capabilities": m.Capabilities})
		}
	case "version":
		fmt.Println(Version, protocolVersion)
	default:
		fmt.Print(usage)
		os.Exit(2)
	}
}

func serve(store *Store, port int) {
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
	go func() {
		ch := make(chan os.Signal, 1)
		signal.Notify(ch, syscall.SIGINT, syscall.SIGTERM)
		<-ch
		StopAll()
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = hs.Shutdown(ctx)
	}()
	fmt.Fprintf(os.Stderr, "mhp %s listening on %s (formats: %v)\n", Version, addr, SupportedFormats())
	if err := hs.Serve(ln); err != nil && err != http.ErrServerClosed {
		fatal(err)
	}
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "mhp:", err)
	os.Exit(1)
}
