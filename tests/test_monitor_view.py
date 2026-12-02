"""`useml monitor view`: the Space's dashboard on 127.0.0.1, read only, with the token of
this machine added on the way out and never shown to the page."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from useml.monitor._view import _handler


def _serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _get(url, method="GET", cookie=None):
    request = urllib.request.Request(url, method=method, data=b"{}" if method == "POST" else None,
                                     headers={"Cookie": cookie} if cookie else {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read(), response.headers
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers


def test_view_forwards_reads_with_the_token(tmp_path):
    seen = []

    class Remote(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            body = json.dumps({"projects": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

    remote, remote_url = _serve(Remote)
    page = tmp_path / "index.html"
    page.write_text("<html>dashboard</html>")
    local, url = _serve(_handler(remote=remote_url, hf_token="hf_secret", key="k1", page=page))
    try:
        assert _get(f"{url}/")[0] == 403                          # no key: nothing
        assert _get(f"{url}/api/projects")[0] == 403
        status, body, headers = _get(f"{url}/?token=k1")
        assert status == 200 and body == b"<html>dashboard</html>"
        assert "useml_view=k1" in headers.get("Set-Cookie", "")
        status, body, _ = _get(f"{url}/api/projects?x=1", cookie="useml_view=k1")
        assert status == 200 and json.loads(body) == {"projects": []}
        assert seen[-1] == ("/api/projects?x=1", "Bearer hf_secret")  # the key is not sent on
        assert b"hf_secret" not in body
        assert _get(f"{url}/api/forget?token=k1", method="POST")[0] == 405   # read only
        assert _get(f"{url}/agent/push?token=k1", method="POST")[0] == 405
        assert _get(f"{url}/api/refresh?token=k1", method="POST")[0] == 200
    finally:
        local.shutdown()
        remote.shutdown()
