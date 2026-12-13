#!/usr/bin/env python3
"""What smoke.sh asks of the started system's door, and checks.

    smoke_check.py <train folder> <host> <port> <owner key hex> <watcher key hex> <manifest.json>

  - the door serves https with a key of its own, and its health says the
    starter's check of the GPUs (none on the runner);
  - the watcher the settings name reads the proof, over that key, and the
    proof is the starter's: of the test kind (the runner has no confidential
    processor), its settings the ones the config disk carried and the image
    the system was built with, and its 64 bytes the hash of those settings
    and of the two values that name the door's keys;
  - the owner reads the machine's status; anyone else reads nothing.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import ssl
import sys
import time

train, host, port, owner_key, watch_key, manifest_path = sys.argv[1:7]
sys.path.insert(0, train)
sys.path.insert(0, train + "/system")

from door import agauth  # noqa: E402
from starter import reports, snp  # noqa: E402

OWNER_KEY = int(owner_key, 16)
WATCH_KEY = int(watch_key, 16)
OWNER = agauth.evm_address_of(OWNER_KEY)
WATCH = agauth.evm_address_of(WATCH_KEY)
manifest = json.load(open(manifest_path))


def need(cond: bool, words: str) -> None:
    if not cond:
        raise SystemExit(f"not as it should be: {words}")


ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE


def call(method: str, path: str, key: int | None = None):
    conn = http.client.HTTPSConnection(host, int(port), timeout=60, context=ctx)
    headers = {"X-Wallet-Auth": agauth.header_for(key, method, path, int(time.time()))} if key is not None else {}
    conn.request(method, path, headers=headers)
    res = conn.getresponse()
    der = conn.sock.getpeercert(True)
    body = res.read()
    conn.close()
    return res.status, (json.loads(body) if body else None), der


status, health, der = call("GET", "/health")
need(status == 200 and health.get("ok") is True, f"/health answered {status} {health}")
need(health.get("gpuCheck", {}).get("ok") is False and "no GPU" in str(health["gpuCheck"].get("why")), f"the health check does not say the starter's GPU check: {health}")

# The pin of the key the connection uses: "t1" and the SHA-256 of its public half.
from cryptography import x509  # noqa: E402
from cryptography.hazmat.primitives import serialization  # noqa: E402

spki = x509.load_der_x509_certificate(der).public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
pin = "t1" + hashlib.sha256(spki).hexdigest()

status, body, _ = call("GET", f"/key?tls={pin}", WATCH_KEY)
need(status == 200, f"the watcher's read of the proof answered {status} {body}")
key = body["key"]
need(key.get("proof") == "report" and key.get("kind") == "test", f"the proof is {key.get('proof')} of kind {key.get('kind')}")
doc = base64.b64decode(key["settings"])
settings = json.loads(doc)
need(settings["owner"] == OWNER and settings["watch"] == WATCH and settings["rentDoor"] is None, f"the settings are not the config disk's: {settings}")
need(settings["api"] == "https://api.agentgates.ai", "the API is not the config disk's")
need(settings["image"] == manifest["image"] and settings["imageVersion"] == manifest["imageVersion"] and settings["system"] == manifest["system"], f"the image or system is not the built one: {settings}")
need(settings["data"] == "disk", f"/data is in {settings['data']}")
need(settings["gpu"]["ok"] is False and settings["gpu"]["count"] == 0, f"the GPU verdict: {settings['gpu']}")
nonces = key["nonces"]
need(len(nonces) == 2 and nonces[1] == pin, "the proof does not name the https key the connection uses")
report = base64.b64decode(key["report"])
need(len(report) == snp.REPORT_SIZE, "the report is not a report's size")
need(report[snp.OFF_REPORT_DATA:snp.OFF_REPORT_DATA + 64] == reports.report_data(doc, nonces), "the report does not carry the hash of the settings and the two key values")

# A call that names another key is refused; a stranger reads nothing.
status, body, _ = call("GET", "/key?tls=t1" + "00" * 32, WATCH_KEY)
need(status == 421, f"a call that names another https key answered {status}")
status, body, _ = call("GET", f"/key?tls={pin}", int("77" * 32, 16))
need(status in (401, 403), f"a stranger's read of the proof answered {status}")
status, body, _ = call("GET", "/status", OWNER_KEY)
need(status == 200 and body.get("owner") == OWNER and body.get("gpuCheck", {}).get("ok") is False, f"the owner's status answered {status} {body}")
status, body, _ = call("GET", "/status", WATCH_KEY)
need(status in (401, 403), f"the watcher's read of the status answered {status}")
print(f"the door's proof checks out: settings {doc.decode()}")
