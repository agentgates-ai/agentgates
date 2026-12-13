"""Sealed weights: a job's trained model sealed on the machine to its owner's
own key, kept wherever the owner keeps it, and opened only on a machine the
owner's key grants.

THE SEAL, VERSION 2 (Agentgates Cov3nant docs/SEAL-V2-SPEC-2026-12-03.md).
The same construction as seal2.ts in every repo of ours that seals, suite 1
(X25519 with ML-KEM-1024): a seal opens only with both private halves.

    (kem_ct, ss_m) = ML-KEM-1024.Encaps(ek)
    (esk, epk)     = a fresh X25519 key pair
    ss_c           = X25519(esk, pk_c)
    transcript     = SHA-512(0x01 || epk || kem_ct || pk_c || ek)
    okm            = HKDF-SHA-512(ikm = ss_m || ss_c, salt = "seal-v2",
                                  info = transcript, L = 44)
    body           = AES-256-GCM(okm[0:32], okm[32:44], aad = context, plaintext)
    blob           = "v2." + base64url(0x01 || epk || kem_ct || body)

A key's halves come from one root (spec 3.1): the curve secret is
HKDF-SHA-512(root, "seal-v2/x25519", purpose, 32), the ML-KEM seed (d || z)
HKDF-SHA-512(root, "seal-v2/ml-kem-1024", purpose, 64).

SEALED WEIGHTS, VERSION 1. A folder: `sealed.json` (the manifest) and one
`NNNN.sealed` per file of the job's output.

    content key K   32 random bytes, one per sealed model
    file list hash  L = SHA-256("agentgates-sealed-weights-files:v1\\n" ||
                                chunk "\\n" || for each file: name " " bytes "\\n")
    wrap            seal v2 of K to the owner's key, context
                    "agentgates/train/sealed-weights/v1|<model>|<owner>|<L>"
    file key        HKDF-SHA-512(K, "agentgates/train/sealed-weights/v1/file",
                                 "<model>|<index>|<name>", 32)
    chunk j         AES-256-GCM(file key, nonce = j as 11 bytes big-endian ||
                    0x01 on the last chunk else 0x00, no aad, 4 MiB of the
                    file); a file of 0 bytes is one empty last chunk
    grant           seal v2 of K to a machine's key, context
                    "agentgates/train/sealed-weights-grant/v1|<model>|<owner>|<L>|<machine key id>"

A changed, dropped, reordered, cut or added byte, file or name fails a tag:
the list hash is in the wrap's context, every chunk's index and the last one
are in its nonce, and each file key names the file. There is no way to open a
file without K, and K opens only with the owner's key or a grant.

The package (pyca/cryptography: ML-KEM on OpenSSL, X25519, AES-GCM) is loaded
the first time a seal is made or opened, so the rest of the door runs without
it.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import socket
import threading
import time
from dataclasses import dataclass
from http.client import HTTPConnection
from pathlib import Path

SEAL2_BLOB_PREFIX = "v2."
SEAL2_KEY_PREFIX = "k2."
SUITE_X25519_MLKEM1024 = 1
SUITE_NAME = "X25519-MLKEM1024"
CURVE_BYTES = 32
KEM_PUBLIC_BYTES = 1568
KEM_CIPHERTEXT_BYTES = 1568
KEM_SEED_BYTES = 64
TAG_BYTES = 16
KEY_BYTES = 32
NONCE_BYTES = 12
KEM_Q = 3329
PUBLIC_KEY_BYTES = 1 + CURVE_BYTES + KEM_PUBLIC_BYTES  # 1601
SEAL_OVERHEAD = 1 + CURVE_BYTES + KEM_CIPHERTEXT_BYTES + TAG_BYTES  # 1617

FORMAT_VERSION = 1
KIND = "agentgates-sealed-weights"
CHUNK = 4 << 20
WRAP_LABEL = "agentgates/train/sealed-weights/v1"
GRANT_LABEL = "agentgates/train/sealed-weights-grant/v1"
FILE_LABEL = "agentgates/train/sealed-weights/v1/file"
LIST_LABEL = "agentgates-sealed-weights-files:v1"
MANIFEST = "sealed.json"
# The machine's own key: a quote binds it under this label (report data =
# SHA-512(label || the key's bytes)), and its halves come from this purpose.
MACHINE_KEY_LABEL = "agentgates/train/machine-key/v1"
MACHINE_KEY_PURPOSE = "agentgates.ai/train-machine-seal"

MODEL_ID = re.compile(r"^m_[0-9a-f]{20}$")
SEALED_NAME = re.compile(r"^[0-9]{4}\.sealed$")
# A name inside a sealed model: the job's output path, relative, of plain
# characters (so its line in the list hash reads one way everywhere).
NAME_SEGMENT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")
MAX_FILES = 4096
MAX_NAME = 512


class SealError(Exception):
    def __init__(self, words: str, code: str = "cannot_open", status: int = 400):
        super().__init__(words)
        self.code = code
        self.status = status


# ── bytes and text ──────────────────────────────────────────────────────────

def b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def unb64u(text: str) -> bytes:
    if not isinstance(text, str) or not re.fullmatch(r"[A-Za-z0-9_-]*", text):
        raise SealError("that is not base64url", "bad_encoding")
    try:
        raw = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError):
        raise SealError("that is not base64url", "bad_encoding")
    # One spelling of one value: what decodes must encode back the same.
    if b64u(raw) != text:
        raise SealError("that is not base64url", "bad_encoding")
    return raw


def hkdf_sha512(ikm: bytes, salt: bytes, info: bytes, length: int) -> bytes:
    """RFC 5869 with SHA-512."""
    prk = hmac.new(salt, ikm, hashlib.sha512).digest()
    out = b""
    block = b""
    counter = 1
    while len(out) < length:
        block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha512).digest()
        out += block
        counter += 1
    return out[:length]


def _crypto():
    try:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.asymmetric import mlkem, x25519
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as err:  # pragma: no cover - the image carries it
        raise SealError(f"this machine's image has no seal library ({err})", "seal_unavailable", 503)
    return mlkem, x25519, AESGCM, InvalidTag


# ── keys ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PublicKey:
    curve: bytes
    kem: bytes

    def raw(self) -> bytes:
        return bytes([SUITE_X25519_MLKEM1024]) + self.curve + self.kem

    def text(self) -> str:
        return SEAL2_KEY_PREFIX + b64u(self.raw())

    def key_id(self) -> str:
        return b64u(hashlib.sha256(self.raw()).digest())


class SecretKey:
    """Both private halves, held in this process only."""

    def __init__(self, curve_secret: bytes, kem_seed: bytes):
        mlkem, x25519, _, _ = _crypto()
        if len(curve_secret) != CURVE_BYTES or len(kem_seed) != KEM_SEED_BYTES:
            raise SealError("a key is a 32-byte curve secret and a 64-byte ML-KEM seed", "bad_secret")
        self._curve = x25519.X25519PrivateKey.from_private_bytes(curve_secret)
        self._kem = mlkem.MLKEM1024PrivateKey.from_seed_bytes(kem_seed)
        self.public = PublicKey(self._curve.public_key().public_bytes_raw(), self._kem.public_key().public_bytes_raw())

    def kem_shared(self, ciphertext: bytes) -> bytes:
        return self._kem.decapsulate(ciphertext)

    def curve_shared(self, peer: bytes) -> bytes:
        _, x25519, _, _ = _crypto()
        return self._curve.exchange(x25519.X25519PublicKey.from_public_bytes(peer))


def seal_root_from_seed(bip39_seed: bytes) -> bytes:
    """An account's seal root from the BIP-39 seed of its twelve words."""
    if len(bip39_seed) != 64:
        raise SealError("a BIP-39 seed is 64 bytes", "bad_root")
    return hkdf_sha512(bip39_seed, b"seal-root-v2", b"", 64)


def key_from_root(root: bytes, purpose: str) -> SecretKey:
    if len(root) < 32 or not purpose:
        raise SealError("a seal root is at least 32 bytes and names its purpose", "bad_root")
    p = purpose.encode("utf-8")
    return SecretKey(hkdf_sha512(root, b"seal-v2/x25519", p, CURVE_BYTES), hkdf_sha512(root, b"seal-v2/ml-kem-1024", p, KEM_SEED_BYTES))


def kem_key_in_range(kem: bytes) -> bool:
    """FIPS 203 7.2: every 12-bit coefficient of an encapsulation key is below q."""
    for i in range(0, 1536, 3):
        a = kem[i] | ((kem[i + 1] & 0x0F) << 8)
        b = (kem[i + 1] >> 4) | (kem[i + 2] << 4)
        if a >= KEM_Q or b >= KEM_Q:
            return False
    return True


def _curve_shared(secret, peer: bytes) -> bytes:
    """X25519, refusing a small-order point (an all-zero secret)."""
    _, x25519, _, _ = _crypto()
    try:
        if isinstance(secret, SecretKey):
            shared = secret.curve_shared(peer)
        else:
            shared = secret.exchange(x25519.X25519PublicKey.from_public_bytes(peer))
    except ValueError:
        raise SealError("that key's curve half is a small-order point", "bad_public_key")
    if len(shared) != 32 or not any(shared):
        raise SealError("that key's curve half is a small-order point", "bad_public_key")
    return shared


def decode_public_key(text: str) -> PublicKey:
    if not isinstance(text, str) or not text.startswith(SEAL2_KEY_PREFIX):
        raise SealError("that is not a version 2 public key (k2.)", "bad_public_key")
    try:
        raw = unb64u(text[len(SEAL2_KEY_PREFIX):])
    except SealError:
        raise SealError("that is not a version 2 public key (k2.)", "bad_public_key")
    if len(raw) != PUBLIC_KEY_BYTES or raw[0] != SUITE_X25519_MLKEM1024:
        raise SealError("that is not an X25519 and ML-KEM-1024 key", "bad_public_key")
    pk = PublicKey(raw[1:1 + CURVE_BYTES], raw[1 + CURVE_BYTES:])
    if not kem_key_in_range(pk.kem):
        raise SealError("that key's ML-KEM half is not a key", "bad_public_key")
    # Any clamped scalar sends a small-order point to zero.
    _, x25519, _, _ = _crypto()
    _curve_shared(x25519.X25519PrivateKey.from_private_bytes(b"\x55" * 32), pk.curve)
    return pk


# ── the one seal ────────────────────────────────────────────────────────────

def _okm(kem_shared: bytes, curve_shared: bytes, epk: bytes, kem_ct: bytes, to: PublicKey) -> bytes:
    transcript = hashlib.sha512(bytes([SUITE_X25519_MLKEM1024]) + epk + kem_ct + to.curve + to.kem).digest()
    return hkdf_sha512(kem_shared + curve_shared, b"seal-v2", transcript, KEY_BYTES + NONCE_BYTES)


def seal2(to: PublicKey | str, plaintext: bytes, context: str) -> str:
    mlkem, x25519, AESGCM, _ = _crypto()
    pk = decode_public_key(to) if isinstance(to, str) else to
    kem_shared, kem_ct = mlkem.MLKEM1024PublicKey.from_public_bytes(pk.kem).encapsulate()
    esk = x25519.X25519PrivateKey.generate()
    epk = esk.public_key().public_bytes_raw()
    shared = _curve_shared(esk, pk.curve)
    okm = _okm(kem_shared, shared, epk, kem_ct, pk)
    body = AESGCM(okm[:KEY_BYTES]).encrypt(okm[KEY_BYTES:], plaintext, context.encode("utf-8"))
    return SEAL2_BLOB_PREFIX + b64u(bytes([SUITE_X25519_MLKEM1024]) + epk + kem_ct + body)


def open2(key: SecretKey, blob: str, context: str) -> bytes:
    """Opens with both halves or not at all; never says which half failed."""
    _, _, AESGCM, InvalidTag = _crypto()
    if not isinstance(blob, str) or not blob.startswith(SEAL2_BLOB_PREFIX):
        raise SealError("that is not a version 2 sealed item", "bad_blob")
    raw = unb64u(blob[len(SEAL2_BLOB_PREFIX):])
    if len(raw) < SEAL_OVERHEAD or raw[0] != SUITE_X25519_MLKEM1024:
        raise SealError("that sealed item is malformed", "bad_blob")
    epk = raw[1:1 + CURVE_BYTES]
    kem_ct = raw[1 + CURVE_BYTES:1 + CURVE_BYTES + KEM_CIPHERTEXT_BYTES]
    body = raw[1 + CURVE_BYTES + KEM_CIPHERTEXT_BYTES:]
    try:
        okm = _okm(key.kem_shared(kem_ct), _curve_shared(key, epk), epk, kem_ct, key.public)
        return AESGCM(okm[:KEY_BYTES]).decrypt(okm[KEY_BYTES:], body, context.encode("utf-8"))
    except (InvalidTag, ValueError, SealError):
        raise SealError("this key does not open that sealed item", "cannot_open")


# ── sealed weights ──────────────────────────────────────────────────────────

def check_name(name: str) -> str:
    if not isinstance(name, str) or not name or len(name) > MAX_NAME:
        raise SealError("a file in a sealed model has a name of 1 to 512 characters", "bad_manifest")
    for seg in name.split("/"):
        if not NAME_SEGMENT.fullmatch(seg):
            raise SealError(f'"{name[:80]}" is not a name a sealed model keeps: letters, digits, . _ - and / between folders', "bad_manifest")
    return name


def list_hash(chunk: int, files: list[dict]) -> str:
    lines = [LIST_LABEL, str(chunk)] + [f"{check_name(f['name'])} {int(f['bytes'])}" for f in files]
    return hashlib.sha256(("\n".join(lines) + "\n").encode("ascii")).hexdigest()


def wrap_context(model: str, owner: str, files_hash: str) -> str:
    return f"{WRAP_LABEL}|{model}|{owner}|{files_hash}"


def grant_context(model: str, owner: str, files_hash: str, machine_key_id: str) -> str:
    return f"{GRANT_LABEL}|{model}|{owner}|{files_hash}|{machine_key_id}"


def file_key(content_key: bytes, model: str, index: int, name: str) -> bytes:
    return hkdf_sha512(content_key, FILE_LABEL.encode(), f"{model}|{index}|{name}".encode("utf-8"), KEY_BYTES)


def chunk_nonce(j: int, last: bool) -> bytes:
    return j.to_bytes(11, "big") + (b"\x01" if last else b"\x00")


def chunk_count(size: int, chunk: int = CHUNK) -> int:
    return max(1, -(-size // chunk))


def sealed_size(size: int, chunk: int = CHUNK) -> int:
    return size + TAG_BYTES * chunk_count(size, chunk)


def seal_file(src: Path, dst: Path, key: bytes, size: int, chunk: int = CHUNK) -> dict:
    """Streams one file through AES-256-GCM, chunk by chunk, into dst. Its
    size must stay what it was when the list was made."""
    _, _, AESGCM, _ = _crypto()
    aead = AESGCM(key)
    n = chunk_count(size, chunk)
    h = hashlib.sha256()
    written = 0
    tmp = dst.with_name(dst.name + ".part")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        for j in range(n):
            want = min(chunk, size - j * chunk)
            data = fin.read(want)
            if len(data) != want:
                raise SealError(f"{src.name} changed while it was sealed", "seal_failed", 409)
            out = aead.encrypt(chunk_nonce(j, j == n - 1), data, None)
            fout.write(out)
            h.update(out)
            written += len(out)
        if fin.read(1):
            raise SealError(f"{src.name} changed while it was sealed", "seal_failed", 409)
    os.replace(tmp, dst)
    return {"sealedBytes": written, "sha256": h.hexdigest()}


def open_file(src: Path, dst: Path, key: bytes, size: int, chunk: int = CHUNK) -> None:
    _, _, AESGCM, InvalidTag = _crypto()
    aead = AESGCM(key)
    n = chunk_count(size, chunk)
    if src.stat().st_size != sealed_size(size, chunk):
        raise SealError(f"{src.name} is not the length its manifest names", "file_mismatch")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        for j in range(n):
            plain = min(chunk, size - j * chunk)
            try:
                fout.write(aead.decrypt(chunk_nonce(j, j == n - 1), fin.read(plain + TAG_BYTES), None))
            except InvalidTag:
                raise SealError(f"{src.name} does not open: a changed byte, or another model's file", "cannot_open")
    os.replace(tmp, dst)


WEIGHTS = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".npz", ".ckpt")


def output_files(out_dir: Path, checkpoints: bool = False) -> tuple[list[tuple[str, Path]], list[str]]:
    """Every file a job wrote, by its path under the output folder, in one
    order, and what is left out, each said: hidden files and folders, links,
    names of other characters than a sealed model keeps, and the trainer's
    resumable states (checkpoint-<n>/) unless asked. When the job's weights
    are only in its checkpoints (a stopped job), the checkpoints go in."""
    out_dir = out_dir.resolve()
    found, ckpt, left = [], [], []
    for p in sorted(out_dir.rglob("*")):
        if p.is_dir() and not p.is_symlink():
            continue
        rel = p.relative_to(out_dir).as_posix()
        segs = rel.split("/")
        if p.name.startswith(".") and p.name.endswith(".sha256"):
            continue  # the door's own hash marks
        if p.is_symlink() or not p.is_file() or any(seg.startswith(".") for seg in segs):
            left.append(rel)
            continue
        try:
            entry = (check_name(rel), p)
        except SealError:
            left.append(rel)
            continue
        (ckpt if any(re.fullmatch(r"checkpoint-\d+", seg) for seg in segs[:-1]) else found).append(entry)
    if ckpt:
        weights_outside = any(name.endswith(WEIGHTS) for name, _ in found)
        if checkpoints or not weights_outside:
            found = sorted(found + ckpt)
        else:
            left.extend(sorted({name.split("/")[0] + "/" for name, _ in ckpt}))
    if not found:
        raise SealError("the job wrote nothing to seal", "no_output", 404)
    if len(found) > MAX_FILES:
        raise SealError(f"the job wrote {len(found)} files: a sealed model holds at most {MAX_FILES}", "too_many_files")
    return found, left


def seal_output(out_dir: Path, dest_root: Path, owner: str, to: PublicKey, *, job: str | None = None, checkpoints: bool = False, chunk: int = CHUNK, progress=None) -> dict:
    """Seals a job's output into dest_root/<model>/ and answers its manifest.
    The manifest is written last: a folder without one is not a sealed model."""
    files, left_out = output_files(out_dir, checkpoints)
    sizes = [(name, path, path.stat().st_size) for name, path in files]
    need = sum(sealed_size(s, chunk) for _, _, s in sizes)
    if shutil.disk_usage(dest_root if dest_root.exists() else dest_root.parent).free < need + (1 << 30):
        raise SealError(f"the machine's disk has no room to seal {need / 1e9:.1f} GB (and keep 1 GB free)", "disk_full", 507)
    model = "m_" + secrets.token_hex(10)
    folder = dest_root / model
    folder.mkdir(parents=True)
    content_key = bytearray(secrets.token_bytes(KEY_BYTES))
    listed = []
    try:
        for i, (name, path, size) in enumerate(sizes):
            if progress:
                progress(i, len(sizes), name)
            fk = file_key(bytes(content_key), model, i, name)
            sealed_name = f"{i:04d}.sealed"
            got = seal_file(path, folder / sealed_name, fk, size, chunk)
            listed.append({"name": name, "bytes": size, "sealed": sealed_name, **got})
        files_hash = list_hash(chunk, listed)
        manifest = {
            "v": FORMAT_VERSION,
            "kind": KIND,
            "model": model,
            "owner": owner,
            "to": to.key_id(),
            "wrap": seal2(to, bytes(content_key), wrap_context(model, owner, files_hash)),
            "chunk": chunk,
            "files": listed,
            "filesHash": files_hash,
            "bytes": sum(f["bytes"] for f in listed),
            "sealedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **({"job": job} if job else {}),
        }
        tmp = folder / (MANIFEST + ".part")
        tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        os.replace(tmp, folder / MANIFEST)
        return {**manifest, "leftOut": left_out[:50]} if left_out else manifest
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        for i in range(len(content_key)):
            content_key[i] = 0


def read_manifest(folder: Path) -> dict:
    try:
        manifest = json.loads((folder / MANIFEST).read_text("utf-8"))
    except (OSError, ValueError):
        raise SealError("no sealed model here (its sealed.json is missing or unreadable)", "unknown_model", 404)
    return check_manifest(manifest)


def check_manifest(m) -> dict:
    """The manifest's shape, and that its list hash is its own."""
    if not isinstance(m, dict) or m.get("v") != FORMAT_VERSION or m.get("kind") != KIND:
        raise SealError("that is not a sealed model's manifest (version 1)", "bad_manifest")
    if not isinstance(m.get("model"), str) or not MODEL_ID.fullmatch(m["model"]):
        raise SealError("the manifest's model id is not m_ and 20 hex", "bad_manifest")
    if not isinstance(m.get("owner"), str) or not m["owner"] or len(m["owner"]) > 64:
        raise SealError("the manifest names no owner", "bad_manifest")
    if not isinstance(m.get("wrap"), str) or not m["wrap"].startswith(SEAL2_BLOB_PREFIX):
        raise SealError("the manifest carries no sealed content key", "bad_manifest")
    chunk = m.get("chunk")
    if not isinstance(chunk, int) or isinstance(chunk, bool) or not 4096 <= chunk <= 64 << 20:
        raise SealError("the manifest's chunk size is out of range", "bad_manifest")
    files = m.get("files")
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        raise SealError("the manifest lists no files", "bad_manifest")
    seen = set()
    for i, f in enumerate(files):
        if not isinstance(f, dict) or not isinstance(f.get("bytes"), int) or isinstance(f.get("bytes"), bool) or f["bytes"] < 0:
            raise SealError("a file in the manifest has no size", "bad_manifest")
        check_name(f.get("name"))
        if f["name"] in seen:
            raise SealError(f'the manifest lists "{f["name"][:80]}" twice', "bad_manifest")
        seen.add(f["name"])
        if f.get("sealed") != f"{i:04d}.sealed":
            raise SealError("the manifest's sealed file names are not in order", "bad_manifest")
        if f.get("sealedBytes") != sealed_size(f["bytes"], chunk) or not re.fullmatch(r"[0-9a-f]{64}", str(f.get("sha256", ""))):
            raise SealError("a file in the manifest has no sealed length or hash", "bad_manifest")
    if m.get("filesHash") != list_hash(chunk, files):
        raise SealError("the manifest's list hash is not its list's", "bad_manifest")
    if m.get("bytes") != sum(f["bytes"] for f in files):
        raise SealError("the manifest's size is not its files' sum", "bad_manifest")
    return m


def content_key_with(key: SecretKey, manifest: dict, *, grant: str | None = None, machine_key_id: str | None = None) -> bytes:
    """K from the owner's wrap (grant None) or from a machine's grant."""
    files_hash = list_hash(manifest["chunk"], manifest["files"])
    if grant is None:
        k = open2(key, manifest["wrap"], wrap_context(manifest["model"], manifest["owner"], files_hash))
    else:
        k = open2(key, grant, grant_context(manifest["model"], manifest["owner"], files_hash, machine_key_id or ""))
    if len(k) != KEY_BYTES:
        raise SealError("that sealed item is not a content key", "cannot_open")
    return k


def make_grant(owner_key: SecretKey, manifest: dict, machine: PublicKey) -> str:
    """The owner's word that one machine may open this model: K, opened with
    the owner's key, sealed to the machine's. The CLI makes it on the owner's
    computer; here for the build's own check."""
    k = content_key_with(owner_key, manifest)
    files_hash = list_hash(manifest["chunk"], manifest["files"])
    return seal2(machine, k, grant_context(manifest["model"], manifest["owner"], files_hash, machine.key_id()))


def open_sealed(folder: Path, dest: Path, content_key: bytes, progress=None) -> dict:
    """Every file of a sealed model into dest/<name>, written into a folder
    beside dest first: dest appears whole or not at all."""
    manifest = read_manifest(folder)
    for f in manifest["files"]:
        p = folder / f["sealed"]
        if not p.is_file() or p.stat().st_size != f["sealedBytes"]:
            raise SealError(f'{f["sealed"]} ({f["name"]}) is missing or not its length: send it again', "missing_file", 409)
    if shutil.disk_usage(dest.parent if dest.parent.exists() else dest.parent.parent).free < manifest["bytes"] + (1 << 30):
        raise SealError(f"the machine's disk has no room to open {manifest['bytes'] / 1e9:.1f} GB", "disk_full", 507)
    work = dest.with_name(dest.name + ".opening")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        for i, f in enumerate(manifest["files"]):
            if progress:
                progress(i, len(manifest["files"]), f["name"])
            target = (work / f["name"]).resolve()
            if work.resolve() not in target.parents:
                raise SealError(f'"{f["name"][:80]}" would land outside the model\'s folder', "bad_manifest")
            open_file(folder / f["sealed"], target, file_key(content_key, manifest["model"], i, f["name"]), f["bytes"], manifest["chunk"])
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(work, dest)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return {"model": manifest["model"], "files": len(manifest["files"]), "bytes": manifest["bytes"]}


# ── the machine's own key, and its quote ────────────────────────────────────

DSTACK_SOCKET = "/var/run/dstack.sock"


class _UnixHTTP(HTTPConnection):
    def __init__(self, path: str, timeout: float = 30):
        super().__init__("dstack", timeout=timeout)
        self._path = path

    def connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self._path)
        self.sock = s


def dstack_call(path: str, body: dict, socket_path: str = DSTACK_SOCKET) -> dict:
    """One call to the machine's quote service (dstack's guest agent)."""
    conn = _UnixHTTP(socket_path, timeout=10)
    try:
        data = json.dumps(body).encode()
        conn.request("POST", path, body=data, headers={"Content-Type": "application/json", "Content-Length": str(len(data))})
        res = conn.getresponse()
        raw = res.read()
        if res.status != 200:
            raise SealError(f"the machine's quote service answered {res.status}", "no_quote", 503)
        out = json.loads(raw)
        if not isinstance(out, dict) or "error" in out:
            raise SealError(f"the machine's quote service refused: {str(out.get('error') if isinstance(out, dict) else out)[:200]}", "no_quote", 503)
        return out
    finally:
        conn.close()


class MachineKey:
    """This machine's seal key: a root of 32 random bytes made when the door
    starts, kept in this process only and never written anywhere. A grant is
    sealed to it after the owner's computer checked its quote. A restart makes
    a new key; a grant to the old one opens nothing and the owner grants again
    (what was opened stays opened)."""

    def __init__(self, socket_path: str | None = None, quote_fn=None, token_proof=None):
        root = bytearray(secrets.token_bytes(32))
        try:
            self.key = key_from_root(bytes(root), MACHINE_KEY_PURPOSE)
        finally:
            for i in range(len(root)):
                root[i] = 0
        self.socket_path = socket_path or os.environ.get("AGENTGATES_DSTACK_SOCKET", DSTACK_SOCKET)
        self.quote_fn = quote_fn
        # A machine with no gateway in front of it proves its keys with a
        # token an attestation service signs (attest.TokenProof) or with the
        # processor's own report (attest.ReportProof), set once the door has
        # its https key; None where the proof is a quote.
        self.token_proof = token_proof
        self.lock = threading.Lock()
        self.answer: dict | None = None
        self.failure: str | None = None
        self.failed_at = 0.0
        self._warm_lock = threading.Lock()
        self._warming: threading.Thread | None = None

    @property
    def public(self) -> PublicKey:
        return self.key.public

    def report_data(self) -> bytes:
        return hashlib.sha512(MACHINE_KEY_LABEL.encode() + self.public.raw()).digest()

    def published(self) -> dict:
        """The key, the label its quote binds it under, the quote, the boot
        record and the machine's setup as it measured it. Asked once.

        On a machine that proves itself with a signed token: the key, the
        token, who signed it and the two values it carries (this key's, and
        the door's https key's). The token is renewed while the door runs, so
        this answer is made each time. On a machine that proves itself with
        the processor's own report (attest.ReportProof): the key, the report,
        the settings document it carries, the chip's certificate when the
        starter has it, and the same two values."""
        if self.token_proof is not None:
            base = {
                "v": 2,
                "proof": self.token_proof.NAME,
                "suite": SUITE_NAME,
                "publicKey": self.public.text(),
                "keyId": self.public.key_id(),
                "label": MACHINE_KEY_LABEL,
            }
            return self.token_proof.answer(base)
        with self.lock:
            if self.answer is not None:
                return self.answer
            base = {
                "v": 1,
                "suite": SUITE_NAME,
                "publicKey": self.public.text(),
                "keyId": self.public.key_id(),
                "label": MACHINE_KEY_LABEL,
                "reportData": self.report_data().hex(),
            }
            try:
                if self.quote_fn is not None:
                    proof = self.quote_fn(self.report_data())
                else:
                    if not os.path.exists(self.socket_path):
                        raise SealError("this machine has no quote service: its setup does not give the door one", "no_quote", 503)
                    q = dstack_call("/GetQuote", {"report_data": self.report_data().hex()}, self.socket_path)
                    info = dstack_call("/Info", {}, self.socket_path)
                    tcb = info.get("tcb_info")
                    tcb = json.loads(tcb) if isinstance(tcb, str) and tcb else (tcb or {})
                    proof = {
                        "quote": q.get("quote"),
                        "eventLog": q.get("event_log"),
                        "appId": info.get("app_id"),
                        "composeHash": info.get("compose_hash"),
                        "appCompose": tcb.get("app_compose"),
                        "osImageHash": info.get("os_image_hash"),
                    }
                if not proof.get("quote"):
                    raise SealError(str(proof.get("why") or "the quote service gave no quote"), "no_quote", 503)
                self.answer = {**base, **proof}
                self.failure = None
            except (OSError, ValueError, SealError) as err:
                # Not kept: the next ask tries the quote service again.
                self.failure = str(err)[:200]
                self.failed_at = time.time()
                return {**base, "quote": None, "why": str(err)}
            return self.answer

    def warm(self) -> None:
        """Asks the quote service in the background (at the door's start, and
        again a minute after a failure), so /health never waits on it."""
        if self.token_proof is not None:
            threading.Thread(target=self.token_proof.proof, name="proof-token-first", daemon=True).start()
            return
        with self._warm_lock:
            if self.answer is not None or (self._warming is not None and self._warming.is_alive()):
                return
            if self.failure is not None and time.time() - self.failed_at < 60:
                return
            self._warming = threading.Thread(target=self.published, name="seal-key-quote", daemon=True)
            self._warming.start()

    def health(self) -> dict:
        """What /health says of the seal key, never waiting: a quote, none
        (and why), or still asked."""
        if self.token_proof is not None:
            return self.token_proof.health()
        a = self.answer
        if a is not None:
            return {"quote": True} if a.get("quote") else {"quote": False, "why": str(a.get("why") or "the quote service gave no quote")[:200]}
        self.warm()
        if self.failure is not None:
            return {"quote": False, "why": self.failure}
        return {"quote": None, "why": "asking the machine's quote service"}
