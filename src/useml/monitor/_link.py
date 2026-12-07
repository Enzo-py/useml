"""THE LINK: the agent's one HTTPS connection to the dashboard, kept open between requests.

One TCP connection, reused (HTTP/1.1 keep-alive), opened by this machine, never accepted:
nothing listens. Through `HTTPS_PROXY` when the machine has one (a CONNECT tunnel, like
urllib), unless `NO_PROXY` names the dashboard. A connection the network closed is
opened again once, transparently.
"""
from __future__ import annotations

import http.client
import json
import logging
import ssl
import urllib.parse
import urllib.request

log = logging.getLogger("useml.monitor")


class DashboardError(Exception):
    """The dashboard answered with an HTTP error (`status`), or not at all (`status` 0)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


_RETRY = (http.client.RemoteDisconnected, http.client.CannotSendRequest,
          http.client.BadStatusLine, ConnectionResetError, BrokenPipeError)


class Link:
    def __init__(self, url: str, headers: dict) -> None:
        self.url = url.rstrip("/")
        parsed = urllib.parse.urlsplit(self.url)
        self.secure = parsed.scheme == "https"
        self.host = parsed.hostname or ""
        self.port = parsed.port or (443 if self.secure else 80)
        self.prefix = parsed.path.rstrip("/")
        self.headers = {**headers, "Connection": "keep-alive"}
        self.connection: http.client.HTTPConnection | None = None
        self.opened = 0                    # connections opened: 1 while the network holds

    def _proxy(self) -> tuple[str, int] | None:
        proxies = urllib.request.getproxies()
        proxy = proxies.get("https" if self.secure else "http")
        if not proxy or urllib.request.proxy_bypass(self.host):
            return None
        parsed = urllib.parse.urlsplit(proxy if "//" in proxy else f"http://{proxy}")
        return parsed.hostname or "", parsed.port or 8080

    def _open(self, timeout: float) -> http.client.HTTPConnection:
        proxy = self._proxy()
        target = proxy or (self.host, self.port)
        if self.secure:
            connection = http.client.HTTPSConnection(*target, timeout=timeout,
                                                     context=ssl.create_default_context())
        else:
            connection = http.client.HTTPConnection(*target, timeout=timeout)
        if proxy:
            connection.set_tunnel(self.host, self.port)
        self.opened += 1
        return connection

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def request(self, method: str, path: str, body: dict | None = None,
                timeout: float = 60.0) -> dict:
        data = None if body is None else json.dumps(body, default=str).encode()
        headers = dict(self.headers)
        if data is not None:
            headers["Content-Type"] = "application/json"
        for attempt in (1, 2):
            if self.connection is None:
                self.connection = self._open(timeout)
            self.connection.timeout = timeout
            if self.connection.sock is not None:
                self.connection.sock.settimeout(timeout)
            try:
                self.connection.request(method, self.prefix + path, body=data, headers=headers)
                response = self.connection.getresponse()
                raw = response.read()
            except _RETRY as error:
                self.close()               # the network closed an idle connection
                if attempt == 2:
                    raise DashboardError(0, f"connection lost: {error}") from None
                log.debug("connection closed by the network; opening it again")
                continue
            except (OSError, http.client.HTTPException) as error:
                self.close()
                raise DashboardError(0, f"cannot reach {self.host}: {error}") from None
            if response.will_close:
                self.close()
            if response.status >= 400:
                raise DashboardError(response.status,
                                     f"{method} {path}: {response.status} {response.reason}")
            try:
                return json.loads(raw or b"{}")
            except ValueError:
                raise DashboardError(response.status, f"{method} {path}: not JSON") from None
        raise AssertionError("unreachable")
