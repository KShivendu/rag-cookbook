#!/usr/bin/env python3
"""Static server for hnsw-viz with sensible caching.

- *.html  -> no-store (so edits show on refresh)
- everything else (.bin / .npy / .js / .json / .css / vendor) -> cached
  (max-age) so the large index .bin files are NOT re-downloaded every refresh.

The feder bundle is loaded with a `?ts=` cache-buster in the HTML, so it stays
fresh regardless of caching here. Binds 0.0.0.0 so the tailnet can reach it.

  python serve.py [port] [host]      # defaults: 8000 0.0.0.0
"""
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

CACHE_SECONDS = 86400  # 1 day


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        path = self.path.split("?", 1)[0].lower()
        if path.endswith(".html") or path.endswith("/"):
            # HTML: always revalidate so edits show immediately.
            self.send_header("Cache-Control", "no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
        else:
            # Large/static assets (indexes, datasets, vendor): cache them.
            self.send_header("Cache-Control", f"public, max-age={CACHE_SECONDS}")
        super().end_headers()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    host = sys.argv[2] if len(sys.argv) > 2 else "0.0.0.0"
    print(f"serving hnsw-viz at http://{host}:{port} (html: no-store, assets: {CACHE_SECONDS}s)")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
