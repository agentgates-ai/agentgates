"""python -m door: the training machine's door, on port 8080."""

import json
import os
from pathlib import Path

from .server import Door, serve

HERE = Path(__file__).resolve().parent.parent


def main() -> None:
    trainer = os.environ.get("AGENTGATES_TRAINER_CMD")
    door = Door(
        owner=os.environ.get("AGENTGATES_OWNER", ""),
        data_root=Path(os.environ.get("AGENTGATES_TRAIN_DATA", "/data")),
        catalog=Path(os.environ.get("AGENTGATES_TRAIN_MODELS", str(HERE / "models.json"))),
        api=os.environ.get("AGENTGATES_API", "https://api.agentgates.ai"),
        version=os.environ.get("AGENTGATES_TRAIN_VERSION", "dev"),
        trainer=json.loads(trainer) if trainer else None,
        rent_door=os.environ.get("AGENTGATES_RENT_DOOR") or None,
    )
    port = int(os.environ.get("PORT", "8080"))
    server = serve(door, port)
    # The seal key and its quote, asked now in the background: /health and
    # GET /key then answer at once.
    try:
        door.sealed.machine_key().warm()
    except Exception as err:  # noqa: BLE001 - the door serves without it, and says why
        print(f"[door] no machine key: {err}", flush=True)
    gpus = ", ".join(g["name"] for g in door.gpus) or "none"
    kind = f"serving renters through Agentgates ({door.rent})" if door.rent else "training"
    print(f"[door] Agentgates training machine {door.version}, {kind}: owner {door.owner}, GPUs {gpus}, port {port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
