"""The training machine's door: who may use it.

Every call but the health check is signed by the machine's owner, the wallet
that bought it, the same way the Agentgates API signs an owner's call: an
X-Wallet-Auth header holding base64 JSON {address, timestamp, nonce,
signature} over the four lines METHOD, path (with its query), nonce and
timestamp. An EVM wallet signs them as a personal message (EIP-191); a Solana
wallet signs the same text with ed25519.

Python's standard library alone: Keccak-256, secp256k1 key recovery, ed25519
verification and base58, written out here so the door installs nothing.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets

# ─── Keccak-256 (the Ethereum hash, not SHA3-256) ───────────────────────────

_MASK = (1 << 64) - 1
_RC = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)
# The rotation of lane (x, y), indexed _ROT[x][y].
_ROT = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)


def _rol(v: int, n: int) -> int:
    return ((v << n) | (v >> (64 - n))) & _MASK if n else v


def _keccak_f(a: list[list[int]]) -> list[list[int]]:
    for rc in _RC:
        c = [a[x][0] ^ a[x][1] ^ a[x][2] ^ a[x][3] ^ a[x][4] for x in range(5)]
        d = [c[(x - 1) % 5] ^ _rol(c[(x + 1) % 5], 1) for x in range(5)]
        a = [[a[x][y] ^ d[x] for y in range(5)] for x in range(5)]
        b = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                b[y][(2 * x + 3 * y) % 5] = _rol(a[x][y], _ROT[x][y])
        a = [[b[x][y] ^ ((~b[(x + 1) % 5][y]) & b[(x + 2) % 5][y]) for y in range(5)] for x in range(5)]
        a[0][0] ^= rc
    return a


def keccak256(data: bytes) -> bytes:
    rate = 136
    state = [[0] * 5 for _ in range(5)]
    msg = bytearray(data)
    msg.append(0x01)
    while len(msg) % rate:
        msg.append(0)
    msg[-1] |= 0x80
    for off in range(0, len(msg), rate):
        block = msg[off:off + rate]
        for i in range(rate // 8):
            state[i % 5][i // 5] ^= int.from_bytes(block[8 * i:8 * i + 8], "little")
        state = _keccak_f(state)
    return b"".join(state[i % 5][i // 5].to_bytes(8, "little") for i in range(4))


# ─── secp256k1 ──────────────────────────────────────────────────────────────

_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_G = (
    0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
    0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
    1,
)
_INF = (0, 0, 0)


def _jdouble(p: tuple[int, int, int]) -> tuple[int, int, int]:
    x, y, z = p
    if z == 0 or y == 0:
        return _INF
    s = 4 * x * y * y % _P
    m = 3 * x * x % _P
    nx = (m * m - 2 * s) % _P
    ny = (m * (s - nx) - 8 * pow(y, 4, _P)) % _P
    nz = 2 * y * z % _P
    return (nx, ny, nz)


def _jadd(p: tuple[int, int, int], q: tuple[int, int, int]) -> tuple[int, int, int]:
    if p[2] == 0:
        return q
    if q[2] == 0:
        return p
    x1, y1, z1 = p
    x2, y2, z2 = q
    z1z1 = z1 * z1 % _P
    z2z2 = z2 * z2 % _P
    u1 = x1 * z2z2 % _P
    u2 = x2 * z1z1 % _P
    s1 = y1 * z2 * z2z2 % _P
    s2 = y2 * z1 * z1z1 % _P
    if u1 == u2:
        return _jdouble(p) if s1 == s2 else _INF
    h = (u2 - u1) % _P
    r = (s2 - s1) % _P
    h2 = h * h % _P
    h3 = h * h2 % _P
    u1h2 = u1 * h2 % _P
    nx = (r * r - h3 - 2 * u1h2) % _P
    ny = (r * (u1h2 - nx) - s1 * h3) % _P
    nz = h * z1 * z2 % _P
    return (nx, ny, nz)


def _jmul(p: tuple[int, int, int], k: int) -> tuple[int, int, int]:
    out = _INF
    for bit in bin(k)[2:]:
        out = _jdouble(out)
        if bit == "1":
            out = _jadd(out, p)
    return out


def _affine(p: tuple[int, int, int]) -> tuple[int, int] | None:
    if p[2] == 0:
        return None
    zi = pow(p[2], -1, _P)
    zi2 = zi * zi % _P
    return (p[0] * zi2 % _P, p[1] * zi2 * zi % _P)


def _address_of_point(x: int, y: int) -> str:
    return "0x" + keccak256(x.to_bytes(32, "big") + y.to_bytes(32, "big"))[-20:].hex()


def eip191_hash(message: str) -> bytes:
    body = message.encode("utf-8")
    return keccak256(b"\x19Ethereum Signed Message:\n" + str(len(body)).encode("ascii") + body)


def recover_address(message: str, signature_hex: str) -> str | None:
    """The EVM address that signed `message` as a personal message, lowercased,
    or None when the signature does not parse or recovers nothing."""
    sig_text = signature_hex[2:] if signature_hex.startswith("0x") else signature_hex
    if not re.fullmatch(r"[0-9a-fA-F]{130}", sig_text):
        return None
    sig = bytes.fromhex(sig_text)
    r = int.from_bytes(sig[0:32], "big")
    s = int.from_bytes(sig[32:64], "big")
    v = sig[64]
    if v >= 27:
        v -= 27
    if v not in (0, 1) or not (1 <= r < _N) or not (1 <= s < _N):
        return None
    alpha = (pow(r, 3, _P) + 7) % _P
    beta = pow(alpha, (_P + 1) // 4, _P)
    if beta * beta % _P != alpha:
        return None
    y = beta if (beta & 1) == v else _P - beta
    e = int.from_bytes(eip191_hash(message), "big") % _N
    rinv = pow(r, -1, _N)
    q = _jadd(_jmul(_G, (-e * rinv) % _N), _jmul((r, y, 1), (s * rinv) % _N))
    point = _affine(q)
    if point is None:
        return None
    return _address_of_point(*point)


def evm_address_of(private_key: int) -> str:
    point = _affine(_jmul(_G, private_key))
    assert point is not None
    return _address_of_point(*point)


def sign_eip191(private_key: int, message: str) -> str:
    """A personal-message signature (0x + 130 hex), low s. The door never
    signs; tests and the build's own check do."""
    e = int.from_bytes(eip191_hash(message), "big") % _N
    while True:
        k = secrets.randbelow(_N - 1) + 1
        point = _affine(_jmul(_G, k))
        assert point is not None
        r = point[0] % _N
        if r == 0:
            continue
        s = pow(k, -1, _N) * (e + r * private_key) % _N
        if s == 0:
            continue
        recid = point[1] & 1
        if s > _N // 2:
            s = _N - s
            recid ^= 1
        return "0x" + (r.to_bytes(32, "big") + s.to_bytes(32, "big") + bytes([27 + recid])).hex()


# ─── ed25519 (RFC 8032) and base58 ──────────────────────────────────────────

_EP = 2 ** 255 - 19
_EL = 2 ** 252 + 27742317777372353535851937790883648493
_ED = -121665 * pow(121666, -1, _EP) % _EP
_EI = pow(2, (_EP - 1) // 4, _EP)


def _ed_add(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = a
    x2, y2, z2, t2 = b
    aa = (y1 - x1) * (y2 - x2) % _EP
    bb = (y1 + x1) * (y2 + x2) % _EP
    cc = t1 * 2 * _ED * t2 % _EP
    dd = z1 * 2 * z2 % _EP
    e, f, g, h = bb - aa, dd - cc, dd + cc, bb + aa
    return (e * f % _EP, g * h % _EP, f * g % _EP, e * h % _EP)


def _ed_mul(s: int, p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    q = (0, 1, 1, 0)
    while s > 0:
        if s & 1:
            q = _ed_add(q, p)
        p = _ed_add(p, p)
        s >>= 1
    return q


def _ed_equal(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return (a[0] * b[2] - b[0] * a[2]) % _EP == 0 and (a[1] * b[2] - b[1] * a[2]) % _EP == 0


def _ed_x(y: int, sign: int) -> int | None:
    if y >= _EP:
        return None
    x2 = (y * y - 1) * pow(_ED * y * y + 1, -1, _EP) % _EP
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_EP + 3) // 8, _EP)
    if (x * x - x2) % _EP != 0:
        x = x * _EI % _EP
    if (x * x - x2) % _EP != 0:
        return None
    if (x & 1) != sign:
        x = _EP - x
    return x


def _ed_point(raw: bytes) -> tuple[int, int, int, int] | None:
    if len(raw) != 32:
        return None
    y = int.from_bytes(raw, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _ed_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % _EP)


_EGY = 4 * pow(5, -1, _EP) % _EP
_EGX = _ed_x(_EGY, 0)
assert _EGX is not None
_EG = (_EGX, _EGY, 1, _EGX * _EGY % _EP)


def _ed_encode(p: tuple[int, int, int, int]) -> bytes:
    zi = pow(p[2], -1, _EP)
    x = p[0] * zi % _EP
    y = p[1] * zi % _EP
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def ed25519_verify(public: bytes, message: bytes, signature: bytes) -> bool:
    if len(public) != 32 or len(signature) != 64:
        return False
    a = _ed_point(public)
    r = _ed_point(signature[:32])
    if a is None or r is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _EL:
        return False
    h = int.from_bytes(hashlib.sha512(signature[:32] + public + message).digest(), "little") % _EL
    return _ed_equal(_ed_mul(s, _EG), _ed_add(r, _ed_mul(h, a)))


def ed25519_keys(seed: bytes) -> tuple[bytes, int, bytes]:
    """(public key, secret scalar, prefix) of a 32-byte seed. Tests only."""
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return _ed_encode(_ed_mul(a, _EG)), a, h[32:]


def ed25519_sign(seed: bytes, message: bytes) -> bytes:
    public, a, prefix = ed25519_keys(seed)
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _EL
    rr = _ed_encode(_ed_mul(r, _EG))
    h = int.from_bytes(hashlib.sha512(rr + public + message).digest(), "little") % _EL
    s = (r + h * a) % _EL
    return rr + int.to_bytes(s, 32, "little")


_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def b58decode(text: str) -> bytes:
    n = 0
    for ch in text:
        i = _B58.find(ch)
        if i < 0:
            raise ValueError("not base58")
        n = n * 58 + i
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    return b"\x00" * (len(text) - len(text.lstrip("1"))) + raw


def b58encode(raw: bytes) -> str:
    n = int.from_bytes(raw, "big")
    out = ""
    while n:
        n, rem = divmod(n, 58)
        out = _B58[rem] + out
    return "1" * (len(raw) - len(raw.lstrip(b"\x00"))) + out


# ─── Addresses and the header ───────────────────────────────────────────────

EVM_ADDRESS = re.compile(r"^0x[0-9a-fA-F]{40}$")
NONCE = re.compile(r"^[0-9a-zA-Z_-]{8,128}$")


def owner_key(address: str) -> str | None:
    """An owner as the door compares it: EVM lowercased, Solana exact; None
    for anything else."""
    a = (address or "").strip()
    if EVM_ADDRESS.fullmatch(a):
        return a.lower()
    try:
        if len(b58decode(a)) == 32 and 32 <= len(a) <= 44:
            return a
    except ValueError:
        return None
    return None


def message_of(method: str, path: str, nonce: str, timestamp: int) -> str:
    return f"{method.upper()}\n{path}\n{nonce}\n{timestamp}"


def decode_header(header: str | None) -> dict | None:
    if not header or not header.strip():
        return None
    try:
        claims = json.loads(base64.b64decode(header.strip(), validate=False).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(claims, dict):
        return None
    address = claims.get("address")
    nonce = claims.get("nonce")
    signature = claims.get("signature")
    try:
        timestamp = int(claims.get("timestamp"))
    except (TypeError, ValueError, OverflowError):
        return None
    if abs(timestamp) > 1 << 40:
        return None
    if not isinstance(address, str) or not isinstance(nonce, str) or not isinstance(signature, str):
        return None
    if owner_key(address) is None or not NONCE.fullmatch(nonce):
        return None
    return {"address": address, "timestamp": timestamp, "nonce": nonce, "signature": signature}


def signature_holds(claims: dict, method: str, path: str) -> bool:
    message = message_of(method, path, claims["nonce"], claims["timestamp"])
    address = claims["address"]
    if EVM_ADDRESS.fullmatch(address):
        return recover_address(message, claims["signature"]) == address.lower()
    try:
        sig = base64.b64decode(claims["signature"], validate=True)
        return ed25519_verify(b58decode(address), message.encode("utf-8"), sig)
    except Exception:
        return False


def header_for(private_key: int, method: str, path: str, timestamp: int, nonce: str | None = None) -> str:
    """The header an EVM key signs for one call. Tests and the build's check."""
    nonce = nonce or secrets.token_hex(16)
    signature = sign_eip191(private_key, message_of(method, path, nonce, timestamp))
    claims = {"address": evm_address_of(private_key), "timestamp": timestamp, "nonce": nonce, "signature": signature}
    return base64.b64encode(json.dumps(claims).encode("utf-8")).decode("ascii")
