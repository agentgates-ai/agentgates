"""The starter's one service: reports, over a socket only the image's
container is given.

The door asks for a report that binds the values it names (its own keys):

    POST /v1/report   {"nonces": ["k1…", "t1…"]}
    ->  {"kind": "amd-sev-snp", "report": <base64>, "settings": <base64>,
         "certs": {"vcek": <base64 DER> | null}}

    GET /v1/info      what the starter found at this start (never a report)

The 64 bytes the processor signs into the report are

    SHA-512("agentgates/starter/report/v1" 00 <settings document> 00 <nonce> 00 <nonce> …)

so a report says two things at once: this machine, started with exactly
these settings (whose it is, which API and AI door it obeys, which image it
runs, what its GPU check found), holds the keys the nonces name. Whatever
asks, the settings are the starter's own: no caller can have another owner
written into a report.

A nonce is 10 to 74 characters of [A-Za-z0-9._-], six at most, as on the
other machines' token services, so the bytes that are hashed read one way
only.
"""

from __future__ import annotations

import base64
import collections
import hashlib
import json
import os
import re
import socket
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler

LABEL = b"agentgates/starter/report/v1"
NONCE = re.compile(r"[A-Za-z0-9._-]{10,74}")
MAX_NONCES = 6
SOCKET_DIR = "/run/agentgates"
SOCKET_PATH = SOCKET_DIR + "/starter.sock"
# Reports kept by what they bind: the door asks for the same one again and
# again, and the processor is asked once.
KEPT = 16
# New reports a minute, whoever asks: a job's own code can reach this socket
# too, and the processor's firmware is one queue for the whole machine.
NEW_A_MINUTE = 12


class ReportError(Exception):
    def __init__(self, words: str, status: int = 400):
        super().__init__(words)
        self.status = status


def report_data(settings_doc: bytes, nonces: list[str]) -> bytes:
    """PURE. The 64 bytes a report carries for these settings and nonces."""
    if b"\x00" in settings_doc:
        raise ReportError("the settings document holds a zero byte", 500)
    parts = [LABEL, settings_doc] + [n.encode() for n in nonces]
    return hashlib.sha512(b"\x00".join(parts)).digest()


def check_nonces(nonces) -> list[str]:
    if not isinstance(nonces, list) or not 1 <= len(nonces) <= MAX_NONCES:
        raise ReportError(f"name 1 to {MAX_NONCES} nonces")
    for n in nonces:
        if not isinstance(n, str) or not NONCE.fullmatch(n):
            raise ReportError("a nonce is 10 to 74 characters of letters, digits, dot, dash and underscore")
    return nonces


class Reports:
    """The reports this machine gives. `ask` is the processor (snp.Device.report);
    `certs` answers the chip's certificate when it has been fetched."""

    def __init__(self, settings_doc: bytes, ask, kind: str = "amd-sev-snp", certs=None, info: dict | None = None, clock=time.monotonic):
        self.settings_doc = settings_doc
        self.ask = ask
        self.kind = kind
        self.certs = certs or (lambda: {"vcek": None})
        self.info = info or {}
        self.clock = clock
        self.lock = threading.Lock()
        self.kept: collections.OrderedDict[tuple, bytes] = collections.OrderedDict()
        self.asked: collections.deque[float] = collections.deque()

    def report(self, nonces: list[str]) -> dict:
        nonces = check_nonces(nonces)
        key = tuple(nonces)
        with self.lock:
            report = self.kept.get(key)
            if report is None:
                now = self.clock()
                while self.asked and now - self.asked[0] > 60:
                    self.asked.popleft()
                if len(self.asked) >= NEW_A_MINUTE:
                    raise ReportError("this machine gives a few new reports a minute: ask again shortly", 429)
                self.asked.append(now)
                try:
                    report = self.ask(report_data(self.settings_doc, nonces))
                except ReportError:
                    raise
                except Exception as err:  # noqa: BLE001 - the processor's own words, for the door's log
                    raise ReportError(str(err)[:300], 503)
                self.kept[key] = report
                while len(self.kept) > KEPT:
                    self.kept.popitem(last=False)
            else:
                self.kept.move_to_end(key)
        certs = self.certs() or {}
        return {
            "kind": self.kind,
            "report": base64.b64encode(report).decode(),
            "settings": base64.b64encode(self.settings_doc).decode(),
            "certs": {"vcek": certs.get("vcek")},
        }


class _Handler(BaseHTTPRequestHandler):
    server_version = "agentgates-starter"
    # One call a connection: nothing unread is ever taken for a next call.
    protocol_version = "HTTP/1.0"
    # A connection that says nothing is closed after this many seconds: a
    # program in the container cannot hold the starter's threads open.
    timeout = 15

    def log_message(self, fmt, *args):  # the starter's own log says what matters
        pass

    def address_string(self):  # a unix socket has no peer address
        return "container"

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/info":
            return self._send(200, self.server.reports.info)
        self._send(404, {"error": "no such path"})

    def do_POST(self):
        if self.path != "/v1/report":
            return self._send(404, {"error": "no such path"})
        try:
            length = int(self.headers.get("Content-Length") or "0")
            if not 0 < length <= 4096:
                raise ReportError("send a small JSON body")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ReportError("send a JSON object")
            self._send(200, self.server.reports.report(body.get("nonces")))
        except ReportError as err:
            self._send(err.status, {"error": str(err)})
        except (ValueError, OSError) as err:
            self._send(400, {"error": f"the request does not read ({type(err).__name__})"})


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True
    # At most this many calls at once; one more is closed unanswered.
    MAX_CALLS = 16

    def __init__(self, path: str, reports: Reports):
        self.reports = reports
        self._calls = threading.BoundedSemaphore(self.MAX_CALLS)
        super().__init__(path, _Handler)

    def process_request(self, request, client_address):
        if not self._calls.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._calls.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._calls.release()


def serve(reports: Reports, path: str = SOCKET_PATH) -> _Server:
    """The socket, made in a folder of its own: the container is given that
    folder and nothing else of the system's."""
    folder = os.path.dirname(path)
    os.makedirs(folder, mode=0o755, exist_ok=True)
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    server = _Server(path, reports)
    os.chmod(path, 0o666)
    threading.Thread(target=server.serve_forever, name="reports", daemon=True).start()
    return server


class UnixHTTP:
    """A caller's side of the socket (the tests'; the door has its own)."""

    def __init__(self, path: str, timeout: float = 30):
        self.path = path
        self.timeout = timeout

    def call(self, method: str, url: str, body: dict | None = None) -> tuple[int, dict]:
        from http.client import HTTPConnection

        class Conn(HTTPConnection):
            def connect(conn):  # noqa: N805
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(self.timeout)
                s.connect(self.path)
                conn.sock = s

        conn = Conn("starter", timeout=self.timeout)
        try:
            data = json.dumps(body).encode() if body is not None else None
            conn.request(method, url, body=data, headers={"Content-Type": "application/json", **({"Content-Length": str(len(data))} if data is not None else {})})
            res = conn.getresponse()
            return res.status, json.loads(res.read() or b"{}")
        finally:
            conn.close()
