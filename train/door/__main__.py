"""python -m door: the training machine's door.

Behind a provider's gateway: plain http on port 8080, its proof a quote from
the machine's quote service (seal.MachineKey).

With no gateway in front of it: https on port 8443 with a key the door
makes, and nothing loaded onto a GPU that is not in confidential mode. Its
proof names that https key and the machine's seal key, and is (attest.py):
a token an attestation service signs, where the machine runs under a
container system whose launcher hands them out; or the processor's own signed
report, asked of the starter, on the machine system this repository builds
(train/system).

On a plain machine (AGENTGATES_PLAIN=1: one with no confidential mode, sold
as such): https on port 8443 with the key its seller handed it
(AGENTGATES_DOOR_KEY, taken out of this process's settings once read), no
proof, the GPU's mode said and nothing refused for it, no code of the
owner's, and at most AGENTGATES_DATA_CAP_GB of data moved through the door.
A machine with anything confidential on it never starts as a plain one.

One of several plain machines sold together (AGENTGATES_CLUSTER_KEY,
cluster.py): the first starts its door as above and runs its jobs on all of
them; the others start none, and do what the first asks."""

import json
import os
import threading
from pathlib import Path

from . import attest, cluster
from .models import Models
from .server import Door, read_gpus, serve

HERE = Path(__file__).resolve().parent.parent


def member(place, handed: str | None, trainer: str | None, plain: bool) -> None:
    """Any machine of a cluster but its first: no door, no owner's call. It
    knows the first one by its https key: the one both were handed, or its
    fingerprint alone (AGENTGATES_CLUSTER_PIN)."""
    pin = os.environ.get("AGENTGATES_CLUSTER_PIN")
    if handed and not pin:
        from .tlsdoor import make_door_key
        pin = make_door_key(handed=handed.encode("utf-8")).pin
    if plain and not pin:
        raise SystemExit("a machine of a cluster is told the first machine's https key (AGENTGATES_DOOR_KEY, or its fingerprint as AGENTGATES_CLUSTER_PIN): none was")
    data = Path(os.environ.get("AGENTGATES_TRAIN_DATA", "/data"))
    print(f"[cluster] {cluster.machine(place.rank, place.machines)}, asking {place.head} what to do", flush=True)
    cluster.Member(
        place, cluster.Head(place.key, place.head, place.door, pin), data,
        Models(Path(os.environ.get("AGENTGATES_TRAIN_MODELS", str(HERE / "models.json"))), data / f"machine-{place.rank + 1}" / "models"),
        version=os.environ.get("AGENTGATES_TRAIN_VERSION", "dev"), gpus=read_gpus(),
        api=os.environ.get("AGENTGATES_API", "https://api.agentgates.ai"), trainer=json.loads(trainer) if trainer else None,
    ).run()


def main() -> None:
    trainer = os.environ.get("AGENTGATES_TRAINER_CMD")
    # The key a plain machine's seller handed it: read once, then gone from
    # this process's settings, so no program the door starts inherits it.
    handed = os.environ.pop("AGENTGATES_DOOR_KEY", None)
    plain = os.environ.get("AGENTGATES_PLAIN") == "1"
    if plain and attest.confidential_system_present():
        raise SystemExit("AGENTGATES_PLAIN is for a machine with no confidential mode, and this one has a confidential system: it starts as what it is")
    if plain and not handed:
        raise SystemExit("a plain machine is handed its https key (AGENTGATES_DOOR_KEY) by its seller: none was")
    # This machine's place in a cluster, or None (cluster.py).
    place = cluster.place_of(os.environ)
    on_cpu = os.environ.get("AGENTGATES_ALLOW_CPU") == "1"
    if place is not None and not plain and not on_cpu:
        raise SystemExit("a cluster is made of plain machines (AGENTGATES_PLAIN=1): this one was not started as one")
    if place is not None and place.rank > 0:
        return member(place, handed, trainer, plain)
    cap_gb = os.environ.get("AGENTGATES_DATA_CAP_GB")
    if plain and not (place is not None and not cap_gb) and not (cap_gb and cap_gb.isdigit() and 0 < int(cap_gb) <= 100_000):
        raise SystemExit("a plain machine moves at most the data its price covers (AGENTGATES_DATA_CAP_GB, whole GB): none was set")
    on_starter = attest.starter_present()
    own_https = on_starter or attest.launcher_present() or plain
    tls = None
    if own_https:
        from .tlsdoor import make_door_key
        tls = make_door_key(handed=handed.encode("utf-8") if plain and handed else None)
    door = Door(
        owner=os.environ.get("AGENTGATES_OWNER", ""),
        data_root=Path(os.environ.get("AGENTGATES_TRAIN_DATA", "/data")),
        catalog=Path(os.environ.get("AGENTGATES_TRAIN_MODELS", str(HERE / "models.json"))),
        api=os.environ.get("AGENTGATES_API", "https://api.agentgates.ai"),
        version=os.environ.get("AGENTGATES_TRAIN_VERSION", "dev"),
        trainer=json.loads(trainer) if trainer else None,
        rent_door=os.environ.get("AGENTGATES_RENT_DOOR") or None,
        watch=os.environ.get("AGENTGATES_WATCH") or None,
        tls_pin=tls.pin if tls is not None else None,
        gpu_must_be_confidential=own_https and not plain,
        plain=plain,
        data_cap_gb=int(cap_gb) if plain and cap_gb else None,
        place=place,
        # Its own name, as its seller made it: the AI door's calls name it.
        machine_name=os.environ.get("AGENTGATES_MACHINE_NAME") or None,
        # What the starter found before it started this image: its own check
        # of the GPUs (it hands the container no GPU that did not pass).
        starter=attest.starter_info() if on_starter else None,
    )
    if door.cluster is not None:
        others = cluster.listen(door.cluster, tls)
        threading.Thread(target=others.serve_forever, name="cluster", daemon=True).start()
        print(f"[cluster] {cluster.machine(0, place.machines)}, the others are answered on port {place.door}", flush=True)
    port = int(os.environ.get("PORT", "8443" if own_https else "8080"))
    if tls is not None:
        # The proof names both keys: this machine's seal key and the https
        # key the door serves.
        key = door.sealed.machine_key()
        if plain:
            key.token_proof = attest.PlainProof(key.public.raw(), tls.pin)
        else:
            key.token_proof = attest.ReportProof(key.public.raw(), tls.pin) if on_starter else attest.TokenProof(key.public.raw(), tls.pin)
    server = serve(door, port, tls=tls)
    # The seal key and its quote, asked now in the background: /health and
    # GET /key then answer at once.
    try:
        door.sealed.machine_key().warm()
    except Exception as err:  # noqa: BLE001 - the door serves without it, and says why
        print(f"[door] no machine key: {err}", flush=True)
    gpus = ", ".join(g["name"] for g in door.gpus) or "none"
    kind = (f"serving renters through Agentgates ({door.rent})" if door.rent else "training") + (", plain (no confidential mode)" if plain else "")
    print(f"[door] Agentgates training machine {door.version}, {kind}: owner {door.owner}, GPUs {gpus} (confidential mode: {door.gpu_mode().get('cc')}), port {port}{' (its own https)' if tls is not None else ''}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
