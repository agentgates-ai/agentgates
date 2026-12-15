"""The machine's proof where no gateway stands in front of it.

Two kinds of machine have none, and each proves itself its own way: under a
container system whose launcher hands out signed tokens, the proof is a token
an attestation service signs (TokenProof, below); on the machine system this
repository builds itself (train/system), it is the processor's own signed
report, asked of that system's starter (ReportProof, at the end).

A token an attestation service signs:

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
        try:
            s.settimeout(self.timeout)
            s.connect(self._path)
        except OSError:
            s.close()
            raise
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

    NAME = "token"

    def answer(self, base: dict) -> dict:
        """What GET /key says of this proof, on top of the key's own fields."""
        proof = self.proof()
        if not proof.get("token"):
            return {**base, "token": None, "why": str(proof.get("why") or "the machine's token service gave no token")}
        return {**base, "token": proof["token"], "signer": proof["signer"], "nonces": proof["nonces"]}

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


# ── the processor's own report, on the machine system this repository builds ──

STARTER_SOCKET = "/run/agentgates/starter.sock"
# Asked again this often while the chip's certificate has not come with it
# (the starter fetches it from the chip maker in the background; the report
# itself is kept, and the processor is not asked again).
CERT_RETRY_S = 60


def starter_socket() -> str:
    return os.environ.get("AGENTGATES_STARTER_SOCKET", STARTER_SOCKET)


def starter_present(socket_path: str | None = None) -> bool:
    """Whether this machine runs on the machine system of this repository:
    its starter's socket is there."""
    return os.path.exists(socket_path or starter_socket())


def starter_call(method: str, url: str, body: dict | None = None, socket_path: str | None = None, timeout: float = 60) -> dict:
    """One call to the starter. Its answer is a JSON object; anything else is
    the starter's own words for why not."""
    conn = _UnixHTTP(socket_path or starter_socket(), timeout=timeout)
    try:
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"}
        if data is not None:
            headers["Content-Length"] = str(len(data))
        conn.request(method, url, body=data, headers=headers)
        res = conn.getresponse()
        raw = res.read(1 << 20)
        try:
            out = json.loads(raw)
        except ValueError:
            raise AttestError(f"the machine's starter answered {res.status} and no JSON")
        if res.status != 200 or not isinstance(out, dict):
            raise AttestError(f"the machine's starter answered {res.status}: {str(out.get('error') if isinstance(out, dict) else out)[:200]}")
        return out
    finally:
        conn.close()


def starter_info(socket_path: str | None = None) -> dict:
    """What the starter found when the machine started (its check of the
    GPUs, where /data lives), for the door's own health words. {} when it
    cannot be asked."""
    try:
        return starter_call("GET", "/v1/info", socket_path=socket_path, timeout=10)
    except (OSError, AttestError):
        return {}


class ReportProof:
    """The processor's signed report for the door's two keys, asked of the
    starter once and kept: a report does not end. It carries, signed by the
    processor: the machine's launch measurement (its firmware, kernel and
    start-up files, which hold the hash of everything else it runs), and the
    hash of the settings the starter read (who owns the machine, which API
    and AI door it obeys, which image it runs, what its GPU check found)
    together with the two values below. The owner's computer checks the
    chip maker's signature, the measurement against the list it holds, the
    settings, and that the https key is the one its connection uses."""

    NAME = "report"

    def __init__(self, machine_key_raw: bytes, tls_pin: str, socket_path: str | None = None, ask=None):
        self.nonces = [key_nonce(machine_key_raw), tls_pin]
        self.socket_path = socket_path or starter_socket()
        self.ask = ask or (lambda nonces, sock: starter_call("POST", "/v1/report", {"nonces": nonces}, socket_path=sock))
        self.lock = threading.Lock()
        self.kept: dict | None = None
        self.at = 0.0
        self.failure: str | None = None
        self.failed_at = 0.0

    def _fetch(self) -> dict:
        try:
            got = self.ask(self.nonces, self.socket_path)
        except OSError as err:
            raise AttestError(f"the machine's starter could not be asked ({err.strerror or type(err).__name__})")
        if not isinstance(got, dict) or not isinstance(got.get("report"), str) or not isinstance(got.get("settings"), str):
            raise AttestError("the machine's starter answered something that is no report")
        certs = got.get("certs") if isinstance(got.get("certs"), dict) else {}
        return {"kind": str(got.get("kind") or ""), "report": got["report"], "settings": got["settings"], "certs": {"vcek": certs.get("vcek") if isinstance(certs.get("vcek"), str) else None}}

    def proof(self) -> dict:
        """{"report", "settings", "certs", "kind", "nonces"} or {"report":
        None, "why"}."""
        with self.lock:
            now = time.time()
            if self.kept is not None and (self.kept["certs"]["vcek"] is not None or now - self.at < CERT_RETRY_S):
                return {**self.kept, "nonces": list(self.nonces)}
            if self.kept is None and self.failure is not None and now - self.failed_at < 15:
                return {"report": None, "why": self.failure}
            try:
                self.kept = self._fetch()
                self.at = time.time()
                self.failure = None
            except AttestError as err:
                if self.kept is None:
                    self.failure = str(err)[:400]
                    self.failed_at = time.time()
                    return {"report": None, "why": self.failure}
                # The kept report stands; its certificate is asked for again later.
                self.at = time.time()
            return {**self.kept, "nonces": list(self.nonces)}

    def answer(self, base: dict) -> dict:
        proof = self.proof()
        if not proof.get("report"):
            return {**base, "report": None, "why": str(proof.get("why") or "the machine's starter gave no report")}
        return {**base, "kind": proof["kind"], "report": proof["report"], "settings": proof["settings"], "certs": proof["certs"], "nonces": proof["nonces"]}

    def health(self) -> dict:
        if self.kept is not None:
            return {"quote": True}
        if self.failure is not None:
            return {"quote": False, "why": self.failure[:200]}
        return {"quote": None, "why": "asking the machine's starter"}


# ── a plain machine: no proof at all ─────────────────────────────────────────

# What a plain machine says of itself wherever a proof would stand.
PLAIN_WORDS = ("a plain machine: its GPU is not in confidential mode and nothing proves what runs here, "
               "so whoever runs the machine can read what is on it")


class PlainProof:
    """A plain machine (one with no confidential mode, sold as such): nothing
    proves what runs on it, and whoever runs the machine can read it. GET /key
    says so beside the two keys the door holds (this machine's seal key, and
    the https key its seller handed it when the machine was made), and gives
    no proof. The owner's computer reaches the door over that https key alone,
    as Agentgates recorded it when it made the machine; it sends an encrypted
    model here only when its owner says so for this machine."""

    NAME = "none"

    def __init__(self, machine_key_raw: bytes, tls_pin: str):
        self.nonces = [key_nonce(machine_key_raw), tls_pin]

    def proof(self) -> dict:
        return {"plain": True, "nonces": list(self.nonces)}

    def answer(self, base: dict) -> dict:
        return {**base, "plain": True, "tls": self.nonces[1], "why": PLAIN_WORDS}

    def health(self) -> dict:
        return {"quote": None, "plain": True, "why": PLAIN_WORDS}


def confidential_system_present() -> bool:
    """Whether anything here makes this a confidential machine: the machine
    system's starter, the container system's launcher, or a quote service.
    A plain machine has none of them."""
    dstack = os.environ.get("AGENTGATES_DSTACK_SOCKET", "/var/run/dstack.sock")
    return starter_present() or launcher_present() or os.path.exists(dstack)
