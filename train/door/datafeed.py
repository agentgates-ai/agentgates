"""Market data read inside the machine, free while its owner rents it.

The owner's CLI hands the machine a data grant: the owner's wallet signs that
this machine may read the data lane for it until a time. The API reads it
free while that wallet rents this GPU machine, and never charges it. Here it
is sent as the X-Data-Grant header of every read.

A read answers at most a page of rows and where the next page starts
(`next`); a fetch goes on from each `next` until the span is done.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DATASET = re.compile(r"^[a-z][a-z0-9-]{1,40}$")
PARAMS = ("market", "wallet", "from", "to", "asOf", "at", "kind")
USER_AGENT = "agentgates-train"


class FeedError(Exception):
    pass


def check_spec(spec) -> dict:
    if not isinstance(spec, dict):
        raise FeedError("a dataset to fetch is an object like {\"dataset\": \"candles\", \"market\": \"BTC\", \"from\": \"2026-12-01\", \"out\": \"btc.jsonl\"}")
    dataset = spec.get("dataset")
    if not isinstance(dataset, str) or not DATASET.fullmatch(dataset):
        raise FeedError("\"dataset\" names one of the datasets (GET /api/data lists them)")
    out = spec.get("out") or f"{dataset}.jsonl"
    if not isinstance(out, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", out):
        raise FeedError("\"out\" is a file name (letters, digits, . _ -)")
    clean = {"dataset": dataset, "out": out}
    for key in PARAMS:
        value = spec.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or len(value) > 200:
            raise FeedError(f"\"{key}\" must be text")
        clean[key] = value
    return clean


def _get(url: str, grant: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"X-Data-Grant": grant, "Accept": "application/json", "User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8"))
            words = body.get("error") or f"HTTP {e.code}"
            code = body.get("code")
        except Exception:
            words, code = f"HTTP {e.code}", None
        if code == "no_rows":
            return {"rows": [], "next": None, "count": 0}
        raise FeedError(words)


def row_object(columns, row):
    if not isinstance(row, list) or not columns:
        return row
    return {(columns[i] if i < len(columns) else f"c{i}"): v for i, v in enumerate(row)}


def fetch(api: str, grant: str, spec: dict, out_path: Path, *, max_pages: int = 5000, timeout: float = 90.0, on_page=None, getter=_get) -> dict:
    """Every row of one dataset span into a JSON lines file. Returns
    {"rows", "pages"}. Raises FeedError with the API's own words."""
    if not grant:
        raise FeedError("this machine holds no data grant yet: agentgates train start gives it one")
    spec = check_spec(spec)
    query = {k: spec[k] for k in PARAMS if k in spec}
    rows = 0
    pages = 0
    tmp = out_path.with_name(out_path.name + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        while True:
            url = f"{api}/api/data/{spec['dataset']}?{urllib.parse.urlencode(query)}"
            body = None
            for attempt in range(5):
                try:
                    body = getter(url, grant, timeout)
                    break
                except FeedError:
                    raise
                except Exception as err:
                    if attempt == 4:
                        raise FeedError(f"the data door did not answer: {err}")
                    time.sleep(2 * (attempt + 1))
            columns = body.get("columns")
            for row in body.get("rows") or []:
                f.write(json.dumps(row_object(columns, row), separators=(",", ":")) + "\n")
                rows += 1
            pages += 1
            if on_page:
                on_page(rows, pages)
            nxt = body.get("next")
            if not nxt or "at" in query or pages >= max_pages:
                break
            # The API names a next page only inside the span asked; the same
            # page twice would never end.
            if query.get("from") == nxt:
                break
            query["from"] = nxt
    tmp.replace(out_path)
    return {"rows": rows, "pages": pages}
