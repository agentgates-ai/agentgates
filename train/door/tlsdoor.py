"""The door's own https, for a machine with no gateway in front of it.

On a machine whose provider ends https at its own gateway, the door serves
plain http behind it (server.serve). Where nothing stands in front, the door
serves https itself, with a key it makes when it starts:

  the key      ECDSA P-256, made in this process, kept in the machine's memory
               only as long as the door runs, never on its disk: a machine
               with no memory-backed place to load it from does not start
               its door
  the cert     self-signed, for that key alone. No authority vouches for it
               and none has to: the machine's proof names the key
  the pin      "t1" + hex(SHA-256(the key's public half, as DER)): what the
               machine's proof carries (attest.py), and what a caller compares
               with the key the connection really uses

So a caller checks the proof first, then talks only to the key the proof
names. A machine anyone else puts at the same address has another key, and a
proof that is not this machine's.

A call may name the key it sees in its query (`tls=<pin>`), under the
caller's signature: the door refuses one that names another key, so a party
in the middle that ends the caller's connection with a key of its own gets no
answer through it (server.Handler.signed).

The TLS handshake runs in each connection's own thread, never in the accept
loop: a caller that opens a connection and says nothing holds one thread, not
the door. With no gateway in front, the door also keeps its own count: at most
MAX_CONNECTIONS at once, and MAX_PER_ADDRESS from one address, so one caller
that opens many and says nothing cannot take them all.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import socket
import ssl
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

PIN_PREFIX = "t1"
HANDSHAKE_S = 20
MAX_CONNECTIONS = 64
# The AI door asks from a few addresses: as many connections from one
# address as the model's line holds (serving.py QUEUE_MAX), and a few more
# for its reads of the line.
MAX_PER_ADDRESS = 40


class TlsError(Exception):
    pass


def pin_of_spki(spki_der: bytes) -> str:
    """The pin of a key: "t1" and the SHA-256 of its public half (DER)."""
    return PIN_PREFIX + hashlib.sha256(spki_der).hexdigest()


class DoorKey:
    """The door's https key and its self-signed certificate. ssl loads only
    files, so they are loaded from the machine's memory and nowhere else: a
    file that exists only in memory (memfd), or one in /dev/shm removed once
    loaded. A machine with neither does not get a door with its key on a
    disk: context() refuses."""

    def __init__(self, cert_pem: bytes, key_pem: bytes, spki_der: bytes):
        self.cert_pem = cert_pem
        self.key_pem = key_pem
        self.pin = pin_of_spki(spki_der)

    def context(self, folder: str | None = None) -> ssl.SSLContext:
        """`folder` is a test's own (a machine with no memory-backed place);
        the door never passes one."""
        def fresh() -> ssl.SSLContext:
            made = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            made.minimum_version = ssl.TLSVersion.TLSv1_2
            return made

        ctx = fresh()
        if folder is None and hasattr(os, "memfd_create") and os.path.isdir("/proc/self/fd"):
            fds = []
            try:
                for name, pem in (("door-cert", self.cert_pem), ("door-key", self.key_pem)):
                    fd = os.memfd_create(name)
                    fds.append(fd)
                    os.write(fd, pem)
                ctx.load_cert_chain(f"/proc/self/fd/{fds[0]}", f"/proc/self/fd/{fds[1]}")
                return ctx
            except (OSError, ssl.SSLError):
                # This machine does not load from such a file: /dev/shm below.
                ctx = fresh()
            finally:
                for fd in fds:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        if folder is None:
            if not os.path.isdir("/dev/shm"):
                raise TlsError("this machine has no memory-backed place to load the door's https key from, and it is never written to a disk")
            folder = "/dev/shm"
        cert_fd, cert_path = tempfile.mkstemp(prefix="door-cert-", dir=folder)
        key_fd, key_path = tempfile.mkstemp(prefix="door-key-", dir=folder)
        try:
            os.fchmod(key_fd, 0o600)
            with os.fdopen(cert_fd, "wb") as f:
                f.write(self.cert_pem)
            with os.fdopen(key_fd, "wb") as f:
                f.write(self.key_pem)
            ctx.load_cert_chain(cert_path, key_path)
        finally:
            for p in (cert_path, key_path):
                try:
                    Path(p).unlink()
                except OSError:
                    pass
        return ctx


def make_door_key(name: str = "agentgates-door", handed: bytes | None = None) -> DoorKey:
    """A new key and its certificate. The package (pyca/cryptography) is the
    image's own, the one the seal uses.

    `handed`: on a plain machine, the key its seller made when it sold the
    machine (an ECDSA P-256 private key: PKCS#8 as base64url on one line, or
    PEM), whose fingerprint Agentgates recorded before the machine was asked
    for. With no proof on such a machine, that record is what callers hold
    the door's key against. Any other key, or a key that does not parse,
    stops the door."""
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
    except ImportError as err:  # pragma: no cover - the image carries it
        raise TlsError(f"this machine's image has no certificate library ({err})")
    if handed is not None:
        try:
            text = handed.strip()
            if text.startswith(b"-----BEGIN"):
                key = serialization.load_pem_private_key(text, password=None)
            else:
                import base64
                key = serialization.load_der_private_key(base64.urlsafe_b64decode(text + b"=" * (-len(text) % 4)), password=None)
        except (ValueError, TypeError) as err:
            raise TlsError(f"the https key this machine was handed does not read ({type(err).__name__})")
        if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(key.curve, ec.SECP256R1):
            raise TlsError("the https key this machine was handed is not an ECDSA P-256 key")
    else:
        key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(hours=1))
        # Longer than any machine lives; the proof, not this date, is what a
        # caller trusts.
        .not_valid_after(now + datetime.timedelta(days=400))
        # Its own authority: a caller that trusts this one certificate, and
        # nothing else, accepts exactly this key.
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, content_commitment=False, key_encipherment=False, data_encipherment=False,
                                     key_agreement=False, crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
        .sign(key, hashes.SHA256())
    )
    spki = key.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return DoorKey(
        cert.public_bytes(serialization.Encoding.PEM),
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()),
        spki,
    )


class CappedServer(ThreadingHTTPServer):
    """A server with https ended here (`context`; None: plain http, a test's)
    that holds so many connections at once, and so many from one address.
    Each connection's handshake runs in its own thread, within HANDSHAKE_S."""

    daemon_threads = True

    def __init__(self, address, handler, context: ssl.SSLContext | None, max_connections: int = MAX_CONNECTIONS, max_per_address: int = MAX_PER_ADDRESS):
        if ":" in str(address[0]):
            self.address_family = socket.AF_INET6
        super().__init__(address, handler)
        self.tls_context = context
        self.max_connections = max_connections
        self.max_per_address = max_per_address
        self._open: dict[str, int] = {}
        self._open_lock = threading.Lock()

    def _take(self, address: str) -> bool:
        with self._open_lock:
            if sum(self._open.values()) >= self.max_connections or self._open.get(address, 0) >= self.max_per_address:
                return False
            self._open[address] = self._open.get(address, 0) + 1
            return True

    def _give(self, address: str) -> None:
        with self._open_lock:
            left = self._open.get(address, 0) - 1
            if left > 0:
                self._open[address] = left
            else:
                self._open.pop(address, None)

    def process_request(self, request, client_address):
        # Full, or this address holds its share: turned away at once, and the
        # door keeps answering everyone else.
        address = str(client_address[0]) if client_address else ""
        if not self._take(address):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._give(address)
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._give(str(client_address[0]) if client_address else "")

    def finish_request(self, request, client_address):
        if self.tls_context is None:
            self.RequestHandlerClass(request, client_address, self)
            return
        request.settimeout(HANDSHAKE_S)
        try:
            tls = self.tls_context.wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError):
            # No handshake: a scanner, plain http, or a caller that went away.
            return
        try:
            tls.settimeout(None)
            self.RequestHandlerClass(tls, client_address, self)
        finally:
            try:
                tls.close()
            except OSError:
                pass


class TlsDoorServer(CappedServer):
    """The door's server with https ended here."""

    def __init__(self, address, handler, context: ssl.SSLContext, **room):
        super().__init__(address, handler, context, **room)
