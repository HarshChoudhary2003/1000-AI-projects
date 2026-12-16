#!/usr/bin/env python3
"""Meta & Hybrid AI OS Studio - One-Click Browser Launcher for Projects 0961-1000."""

import http.server
import os
import socketserver
import threading
import time
import webbrowser

PORT = 8095
DIRECTORY = os.path.dirname(os.path.abspath(__file__))


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def log_message(self, format, *args):
        pass


def open_browser():
    time.sleep(0.7)
    url = f"http://localhost:{PORT}/index.html"
    print("\n" + "=" * 68)
    print("  Meta & Hybrid AI Operating System Studio (Projects 0961-1000)")
    print(f"  Serving at: {url}")
    print("  Press Ctrl+C to stop the studio server.")
    print("=" * 68 + "\n")
    webbrowser.open(url)


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    for p in range(PORT, PORT + 10):
        try:
            httpd = socketserver.TCPServer(("", p), Handler)
            PORT = p
            break
        except OSError:
            continue

    threading.Thread(target=open_browser, daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStudio server stopped.")
