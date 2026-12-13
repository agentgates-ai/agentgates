"""The door's own https, for a machine with no gateway in front of it.

On a machine whose provider ends https at its own gateway, the door serves
plain http behind it (server.serve). Where nothing stands in front, the door
serves https itself, with a key it makes when it starts:

  the key      ECDSA P-256, made in this process, kept in the machine's memory
               (/dev/shm) only as long as the door runs, never on its disk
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
the door.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import ssl
import tempfile
from http.server import ThreadingHTTPServer
from pathlib import Path

PIN_PREFIX = "t1"
HANDSHAKE_S = 20


class TlsError(Exception):
    pass


def pin_of_spki(spki_der: bytes) -> str:
    """The pin of a key: "t1" and the SHA-256 of its public half (DER)."""
    return PIN_PREFIX + hashlib.sha256(spki_der).hexdigest()


class DoorKey:
    """The door's https key and its self-signed certificate, as files in the
    machine's memory (ssl loads only files) that are removed once loaded."""

    def __init__(self, cert_pem: bytes, key_pem: bytes, spki_der: bytes):
        self.cert_pem = cert_pem
        self.key_pem = key_pem
        self.pin = pin_of_spki(spki_der)

    def context(self) -> ssl.SSLContext:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        folder = "/dev/shm" if os.path.isdir("/dev/shm") else None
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


def make_door_key(name: str = "agentgates-door") -> DoorKey:
    """A new key and its certificate. The package (pyca/cryptography) is the
    image's own, the one the seal uses."""
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
    except ImportError as err:  # pragma: no cover - the image carries it
        raise TlsError(f"this machine's image has no certificate library ({err})")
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


class TlsDoorServer(ThreadingHTTPServer):
    """The door's server with https ended here. Each connection's handshake
    runs in its own thread, within HANDSHAKE_S."""

    daemon_threads = True

    def __init__(self, address, handler, context: ssl.SSLContext):
        super().__init__(address, handler)
        self.tls_context = context

    def finish_request(self, request, client_address):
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
