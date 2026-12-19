"""Standalone HTTP preview server for Category 20 Edge AI & IoT Portal."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser

PORT = 8085
ROOT = Path(__file__).resolve().parent


def main() -> None:
    handler = partial(SimpleHTTPRequestHandler, directory=str(ROOT))
    for port in range(PORT, PORT + 10):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), handler)
            url = f"http://127.0.0.1:{port}/index.html"
            print(f"Serving Category 20 Edge AI & IoT Portal at {url}")
            webbrowser.open(url)
            server.serve_forever()
            break
        except OSError:
            continue


if __name__ == "__main__":
    main()
