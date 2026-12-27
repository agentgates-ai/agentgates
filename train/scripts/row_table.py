"""Writes what a row costs, model by model, into architectures.json
("rowCost"), from what trainer/rowroom.py counted.

    python3 tests/check_row_memory.py survey <org>/<name> ... > counted.txt     (with the trainer's libraries, no GPU)
    python3 scripts/row_table.py counted.txt ...

Each line of a survey names a model, its config's kind and sizes, and the
bytes a row of 1,024, 4,096 and 16,384 tokens takes on a GPU beside the
weights while an adapter trains. The table keeps, by the model's kind, width
and number of layers (every model trained further from one keeps its shape,
and finds itself here), the bytes a token and the bytes a pair of words of the
line through the longest two that no counted row stands above. A mixture's
experts are in its name: Llama 4 runs every one of them on every token, so its
two sizes, alike in all else, cost six times one another.

"rowKinds" keeps, for each kind, how far its counted sizes stood at the most
from what their widths alone say (door/hub.py row_guess): what a size of it
nobody counted is given; "*", the furthest of all, for a kind nobody counted.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from door import hub  # noqa: E402

FILE = Path(__file__).resolve().parent.parent / "architectures.json"


# (A kind is never given less than this of what its widths say.)
LEAST = 0.7


def cost(rows: dict[int, int]) -> list[float]:
    """(bytes a token, bytes a pair): a row of n tokens takes at most
    a * n + b * n * n, for every row counted."""
    low, high = sorted(rows)[-2:]
    pair = max(0.0, (rows[high] / high - rows[low] / low) / (high - low))
    pair = math.ceil(pair * 10) / 10
    return [int(math.ceil(max(n / k - pair * k for k, n in rows.items()) / 1000) * 1000), pair]


def main() -> int:
    table = json.loads(FILE.read_text("utf-8"))
    found, kinds = {}, dict(table.get("rowKinds") or {})
    kinds.pop("*", None)
    for name in sys.argv[1:]:
        for line in Path(name).read_text("utf-8").splitlines():
            line = line[line.find('{"model"'):] if '{"model"' in line else ""
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if "rows" not in d or "sizes" not in d:
                continue
            sizes = d["sizes"]
            entry = {"model_type": d["type"], "hidden": sizes["hidden_size"], "layers": sizes["num_hidden_layers"], "experts": hub.experts_of(sizes),
                     "moe": bool(hub.experts_of(sizes)), "params": 1, **hub.attention_of(sizes)}
            key = hub.row_key(entry)
            made = cost({int(k): v for k, v in d["rows"].items()})
            kinds[d["type"]] = max(kinds.get(d["type"], LEAST), math.ceil(100 * made[0] / hub.row_guess(entry)[0]) / 100)
            if key in found and found[key][0] != made:
                made = [max(a, b) for a, b in zip(made, found[key][0])]
            found[key] = (made, d["model"])
    table["rowCost"] = {**(table.get("rowCost") or {}), **{k: v[0] for k, v in found.items()}}
    table["rowCost"] = {k: table["rowCost"][k] for k in sorted(table["rowCost"])}
    table["rowKinds"] = {**{k: kinds[k] for k in sorted(kinds)}, "*": max(kinds.values(), default=2.0)}
    FILE.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    for k in sorted(found):
        print(f"{k:36} {found[k][0][0] / 1e6:8.3f} MB a token  {found[k][0][1]:8.1f} bytes a pair   {found[k][1]}")
    print("kinds:", table["rowKinds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
