"""The machine's proof where no gateway stands in front of it: a token an
attestation service signs.

On such a machine the container system under this image (its launcher) holds
the processor's quote. It hands a workload no quote of its own; it asks an
attestation service to check the quote and the record of what it launched,
and gives back a signed token that names:

  - the system: a production image of the container system, debug off since
    boot, on an Intel TDX machine;
  - the workload: this image by its digest, its command, and the settings the
    machine was started with (who owns it, which API it reads);
  - up to six values the workload chose (nonces), which is how this door ties
    its own keys to the token.

The door asks for one with two nonces:

    "k1" + hex(SHA-256("agentgates/train/machine-key/v1" || the machine key's bytes))
    "t1" + hex(SHA-256(the https key's public half, as DER))

so the token says: the machine that runs this image for this owner holds this
seal key and serves this https key. The owner's computer checks the token's
signature against the signer's own published keys, every field above, and
that the https key is the one its connection uses, before it sends the
machine anything.

Two signers are known. Which one a machine has is set when it is made, never
by a call: the launcher answers one of the two paths and refuses the other.

    /v1/intel/token   Intel's attestation service (Intel Trust Authority)
    /v1/token         the cloud's own attestation service

A token lives about an hour (Intel's less). It is asked again once it is
older than REFRESH_S, in the background, so GET /key never waits on it past
its first ask.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import threading
import time
from http.client import HTTPConnection

LAUNCHER_SOCKET = "/run/container_launcher/teeserver.sock"
AUDIENCE = "https://agentgates.ai/train-door"
KEY_NONCE_PREFIX = "k1"
MACHINE_KEY_LABEL = "agentgates/train/machine-key/v1"
REFRESH_S = 4 * 60
# The two paths of the launcher's token server, the signer each one asks, and
# the token type asked of it. The cloud's own signer is asked for the type
# whose key chain rides in the token (its root changes every ten years; its
# other type is checked against keys that change every few weeks).
SIGNERS = (
    ("intel", "/v1/intel/token", "OIDC"),
    ("cloud", "/v1/token", "PKI"),
)


class AttestError(Exception):
    pass


def key_nonce(machine_key_raw: bytes) -> str:
    """The nonce that names the machine's seal key."""
    return KEY_NONCE_PREFIX + hashlib.sha256(MACHINE_KEY_LABEL.encode() + machine_key_raw).hexdigest()


class _UnixHTTP(HTTPConnection):
    def __init__(self, path: str, timeout: float = 30):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self._path)
        self.sock = s


def launcher_token(path: str, token_type: str, nonces: list[str], socket_path: str = LAUNCHER_SOCKET, audience: str = AUDIENCE, timeout: float = 30) -> str:
    """One token from the launcher's token server. Its answer is the token's
    text; anything else is the launcher's own words for why not."""
    for n in nonces:
        if not 10 <= len(n.encode()) <= 74:
            raise AttestError("a nonce is 10 to 74 bytes")
    conn = _UnixHTTP(socket_path, timeout=timeout)
    try:
        body = json.dumps({"audience": audience, "token_type": token_type, "nonces": nonces}).encode()
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
        res = conn.getresponse()
        raw = res.read(1 << 20)
        text = raw.decode("utf-8", "replace").strip()
        if res.status != 200:
            raise AttestError(f"the machine's token service answered {res.status}: {text[:200]}")
        if text.count(".") != 2 or len(text) < 100:
            raise AttestError("the machine's token service answered something that is no token")
        return text
    finally:
        conn.close()


def token_claims(token: str) -> dict:
    """The token's claims, unchecked: only for the door's own notes (when it
    ends). The owner's computer checks the signature; the door never needs to."""
    try:
        part = token.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except (ValueError, IndexError):
        return {}


class TokenProof:
    """The machine's signed token for its two keys, asked of the launcher and
    kept until it is REFRESH_S old."""

    def __init__(self, machine_key_raw: bytes, tls_pin: str, socket_path: str | None = None, ask=None):
        self.nonces = [key_nonce(machine_key_raw), tls_pin]
        self.socket_path = socket_path or os.environ.get("AGENTGATES_LAUNCHER_SOCKET", LAUNCHER_SOCKET)
        self.ask = ask or launcher_token
        self.lock = threading.Lock()
        self.token: str | None = None
        self.signer: str | None = None
        self.at = 0.0
        self.failure: str | None = None
        self.failed_at = 0.0
        self._refreshing: threading.Thread | None = None

    def _fetch(self) -> tuple[str, str]:
        why = []
        # The signer that answered before is asked first.
        order = sorted(SIGNERS, key=lambda s: 0 if s[0] == self.signer else 1)
        for signer, path, token_type in order:
            try:
                return signer, self.ask(path, token_type, self.nonces, self.socket_path)
            except (OSError, AttestError) as err:
                why.append(f"{signer}: {str(err)[:160]}")
        raise AttestError("; ".join(why))

    def proof(self) -> dict:
        """{"token", "signer", "nonces"} or {"token": None, "why"}. The first
        ask waits for the token service; later ones answer what is kept and
        ask again in the background once it is old."""
        with self.lock:
            now = time.time()
            if self.token is not None:
                if now - self.at > REFRESH_S:
                    self._refresh_in_background()
                return {"token": self.token, "signer": self.signer, "nonces": list(self.nonces)}
            if self.failure is not None and now - self.failed_at < 15:
                return {"token": None, "why": self.failure}
            try:
                self.signer, self.token = self._fetch()
                self.at = time.time()
                self.failure = None
                return {"token": self.token, "signer": self.signer, "nonces": list(self.nonces)}
            except AttestError as err:
                self.failure = str(err)[:400]
                self.failed_at = time.time()
                return {"token": None, "why": self.failure}

    def _refresh_in_background(self) -> None:
        if self._refreshing is not None and self._refreshing.is_alive():
            return

        def run():
            try:
                signer, token = self._fetch()
            except AttestError as err:
                # The kept token stays until it ends; the next ask tries again.
                print(f"[door] the proof's token was not renewed: {str(err)[:200]}", flush=True)
                return
            with self.lock:
                self.signer, self.token, self.at = signer, token, time.time()

        self._refreshing = threading.Thread(target=run, name="proof-token", daemon=True)
        self._refreshing.start()

    def health(self) -> dict:
        if self.token is not None:
            return {"quote": True}
        if self.failure is not None:
            return {"quote": False, "why": self.failure[:200]}
        return {"quote": None, "why": "asking the machine's token service"}


def launcher_present(socket_path: str | None = None) -> bool:
    """Whether this machine runs under the container system whose launcher
    hands out tokens: its socket is there."""
    return os.path.exists(socket_path or os.environ.get("AGENTGATES_LAUNCHER_SOCKET", LAUNCHER_SOCKET))
