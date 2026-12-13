"""python -m door: the training machine's door.

Behind a provider's gateway: plain http on port 8080, its proof a quote from
the machine's quote service (seal.MachineKey).

With no gateway in front of it (the machine runs under a container system
whose launcher hands out signed tokens, attest.py): https on port 8443 with a
key the door makes, its proof a token that names that key and the machine's
seal key, and nothing loaded onto a GPU that is not in confidential mode."""

import json
import os
from pathlib import Path

from . import attest
from .server import Door, serve

HERE = Path(__file__).resolve().parent.parent


def main() -> None:
    trainer = os.environ.get("AGENTGATES_TRAINER_CMD")
    own_https = attest.launcher_present()
    tls = None
    if own_https:
        from .tlsdoor import make_door_key
        tls = make_door_key()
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
        gpu_must_be_confidential=own_https,
    )
    port = int(os.environ.get("PORT", "8443" if own_https else "8080"))
    if tls is not None:
        # The proof is a token that names both keys: this machine's seal key
        # and the https key the door serves.
        key = door.sealed.machine_key()
        key.token_proof = attest.TokenProof(key.public.raw(), tls.pin)
    server = serve(door, port, tls=tls)
    # The seal key and its quote, asked now in the background: /health and
    # GET /key then answer at once.
    try:
        door.sealed.machine_key().warm()
    except Exception as err:  # noqa: BLE001 - the door serves without it, and says why
        print(f"[door] no machine key: {err}", flush=True)
    gpus = ", ".join(g["name"] for g in door.gpus) or "none"
    kind = f"serving renters through Agentgates ({door.rent})" if door.rent else "training"
    print(f"[door] Agentgates training machine {door.version}, {kind}: owner {door.owner}, GPUs {gpus} (confidential mode: {door.gpu_mode().get('cc')}), port {port}{' (its own https)' if tls is not None else ''}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
