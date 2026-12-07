"""`useml monitor view`: the dashboard of the private Space, opened on this computer
without signing in to Hugging Face in the browser.

A small server on 127.0.0.1 serves the page and forwards its read requests (`/api/...`)
to the Space with this machine's Hugging Face token, the one the agent already uses. The
token stays in this process: the page never sees it. Read only: the requests that change
the dashboard (forgetting a machine) are refused; "ask every machine now" is passed on.

    useml monitor view                      # the installed page
    useml monitor view --html index.html    # a page being written, on the real data

Like `useml monitor serve`, the address holds a random key (`?token=`, then a cookie):
another program or web page of this computer cannot read the dashboard through it.
"""
from __future__ import annotations

import hmac
import re
import secrets
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

#: What the page may ask for: reads, and "ask every machine for everything now".
ALLOWED = {"GET": ("/api/",), "POST": ("/api/refresh",)}
COOKIE = "useml_view"
#: One request to the Space at a time: useml's network guard allows one thread with open
#: connections (the download policy), and the page asks several things at once.
_UPSTREAM = threading.Lock()


_STATIC = re.compile(r'<script src="static/([\w.-]+\.js)"></script>|'
                     r'<link rel="stylesheet" href="static/([\w.-]+\.css)">')


def assemble(page: Path) -> str:
    """The page with its static files inlined (as the dashboard sends it: space/app.py)."""
    def inline(match: re.Match) -> str:
        script, style = match.groups()
        text = (page.parent / "static" / (script or style)).read_text(encoding="utf-8")
        return f"<script>\n{text}</script>" if script else f"<style>\n{text}</style>"

    return _STATIC.sub(inline, page.read_text(encoding="utf-8"))


def _handler(*, remote: str, hf_token: str, key: str, page: Path):
    class Handler(BaseHTTPRequestHandler):
        server_version = "useml-view"

        def log_message(self, *args) -> None:          # quiet: the page polls every 10 s
            pass

        def _allowed(self, query: dict) -> bool:
            given = (query.get("token") or [""])[0]
            if not given:
                for part in (self.headers.get("Cookie") or "").split(";"):
                    name, _, value = part.strip().partition("=")
                    if name == COOKIE:
                        given = value
            return bool(given) and hmac.compare_digest(given, key)

        def _send(self, status: int, body: bytes, kind: str = "application/json",
                  extra: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _route(self, method: str) -> None:
            url = urllib.parse.urlsplit(self.path)
            query = urllib.parse.parse_qs(url.query)
            if not self._allowed(query):
                return self._send(403, b'{"detail":"forbidden: open the address useml printed"}')
            if method == "GET" and url.path == "/":
                extra = {}
                if query.get("token"):
                    extra["Set-Cookie"] = f"{COOKIE}={key}; HttpOnly; SameSite=Strict; Path=/"
                try:
                    body = assemble(page).encode()           # read again: edits show on reload
                except OSError as error:
                    return self._send(500, f"cannot read {page}: {error}".encode(), "text/plain")
                return self._send(200, body, "text/html; charset=utf-8", extra)
            if not url.path.startswith(ALLOWED.get(method, ())):
                return self._send(405, b'{"detail":"read only: useml monitor view does not change the dashboard"}')
            # Forward, without the local key, with the Hugging Face token of this machine.
            kept = [(k, v) for k, v in urllib.parse.parse_qsl(url.query, keep_blank_values=True) if k != "token"]
            if url.path == "/api/watch":
                # Requests to the Space go one at a time here: a watch held 20 s would hold
                # the page's other requests too. Asked without waiting, the page paces itself.
                kept.append(("hold", "0"))
            target = remote + url.path + (f"?{urllib.parse.urlencode(kept)}" if kept else "")
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else (b"{}" if method == "POST" else None)
            request = urllib.request.Request(target, data=body, method=method, headers={
                "Authorization": f"Bearer {hf_token}", "User-Agent": "useml-view",
                **({"Content-Type": "application/json"} if body is not None else {})})
            with _UPSTREAM:
                try:
                    with urllib.request.urlopen(request, timeout=90) as response:
                        status, data = response.status, response.read()
                        kind = response.headers.get("Content-Type", "application/json")
                except urllib.error.HTTPError as error:
                    with error:
                        status, data = error.code, error.read() or b"{}"
                        kind = error.headers.get("Content-Type", "application/json")
                except Exception as error:                 # noqa: BLE001 — always answer the page
                    detail = str(error).replace('"', "'")[:300]
                    status, data, kind = 502, f'{{"detail":"the dashboard did not answer: {detail}"}}'.encode(), "application/json"
            return self._send(status, data, kind)

        def do_GET(self) -> None:
            self._route("GET")

        def do_POST(self) -> None:
            self._route("POST")

    return Handler


def view(*, port: int = 8790, html=None, url: str | None = None) -> None:
    """Serve the dashboard of this machine's Space on 127.0.0.1:<port> until Ctrl-C."""
    from ._agent import dashboard_url, hub_token, load_settings
    from . import space_folder

    remote = (url or dashboard_url(load_settings())).rstrip("/")
    page = Path(html).expanduser().resolve() if html else space_folder() / "index.html"
    if not page.is_file():
        raise FileNotFoundError(f"no page at {page}")
    key = secrets.token_urlsafe(24)
    server = ThreadingHTTPServer(("127.0.0.1", port),
                                 _handler(remote=remote, hf_token=hub_token(), key=key, page=page))
    print(f"dashboard: http://127.0.0.1:{port}/?token={key}\n"
          f"data: {remote} (read only, with this machine's Hugging Face token)\n"
          f"page: {'the installed one' if not html else page}\n"
          f"Ctrl-C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
