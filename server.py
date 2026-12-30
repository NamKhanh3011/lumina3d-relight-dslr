"""Lumina3D — Threading HTTP server entry point."""

from __future__ import annotations

import argparse
import os
from http.server import ThreadingHTTPServer

from backend import billing_db, sample_generator
from backend.api_handler import ApiHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Lumina3D 3D Relight & DSLR Bokeh Studio Server")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"), help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8082")), help="Port to bind")
    args = parser.parse_args()

    billing_db.init_db()
    samples = sample_generator.generate_samples(force=False)
    ApiHandler.server_port = args.port

    server = ThreadingHTTPServer((args.host, args.port), ApiHandler)
    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    print(f"Lumina3D server running at http://{display_host}:{args.port}")
    print(f"Loaded {len(samples)} studio sample photos.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Lumina3D server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
