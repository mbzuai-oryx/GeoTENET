#!/usr/bin/env python3
"""Serve a local Overpass database at http://127.0.0.1:<port>/api/<program> without Apache."""

import argparse
import os
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

PROGRAMS = ("interpreter", "status", "timestamp", "kill_my_queries")
QUERY_TIMEOUT = 600  # hard stop for one CGI run; Overpass enforces the query's own [timeout:] first


class Handler(BaseHTTPRequestHandler):
    cgi_dir = None
    protocol_version = "HTTP/1.0"

    def _run(self, body):
        url = urlsplit(self.path)
        name = url.path.rstrip("/").split("/")[-1]
        program = self.cgi_dir / name
        if not url.path.startswith("/api/") or name not in PROGRAMS or not program.is_file():
            self.send_error(404, "Unknown Overpass program")
            return
        env = dict(os.environ, GATEWAY_INTERFACE="CGI/1.1", REQUEST_METHOD=self.command, QUERY_STRING=url.query,
                   CONTENT_LENGTH=str(len(body)), CONTENT_TYPE=self.headers.get("Content-Type", ""),
                   REMOTE_ADDR=self.client_address[0], SERVER_NAME="127.0.0.1",
                   SERVER_PORT=str(self.server.server_address[1]), SCRIPT_NAME=url.path, SERVER_PROTOCOL="HTTP/1.0")
        try:
            done = subprocess.run([str(program)], input=body, env=env, capture_output=True, timeout=QUERY_TIMEOUT)
        except subprocess.TimeoutExpired:
            self.send_error(504, "Overpass query exceeded the local hard limit")
            return
        head, _, payload = done.stdout.partition(b"\n\n")
        if not _:  # CGI programs separate headers with CRLF or LF
            head, _, payload = done.stdout.partition(b"\r\n\r\n")
        status, headers = 200, []
        for line in head.decode("latin-1").splitlines():
            key, _, value = line.partition(":")
            if key.strip().lower() == "status":
                status = int(value.split()[0])
            elif key.strip():
                headers.append((key.strip(), value.strip()))
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self._run(b"")

    def do_POST(self):
        self._run(self.rfile.read(int(self.headers.get("Content-Length") or 0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exec-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    Handler.cgi_dir = (args.exec_dir / "cgi-bin").resolve()
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
