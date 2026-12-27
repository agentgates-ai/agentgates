"""With the trainer's libraries, no GPU and no weights: the open models people
use most, each trained one step the way the trainer does, from its repository's own
text files: its config, its tokenizer and chat template, its class at its real
size on no device with the trainer's adapter on it, and one training step on a
row of 64 tokens, on tensors that hold no numbers (trainer/rowroom.py). A
model the door accepts and that fails here is a machine paid for and a job
that fails once the weights are down: Qwen4 35B-A3B was one, its tokenizer in
a file the trainer does not read (Train your AI session 32).

The door is asked what it says of each (door/hub.py read_entry). One it
refuses for its kind or its tokenizer is opened too, and named if it would
have trained.

    python3 tests/check_models_open.py <part> <of parts>
    python3 tests/check_models_open.py <org>/<name> ...
    python3 tests/check_models_open.py classes <part> <of parts>

The last: every class architectures.json says trains, by its own default
config, one training step on a row of text: one that asks for an image, or
for more than a row holds, trains nothing here.

Not part of the image's build: what people use changes by the day.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import multiprocessing
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "trainer"))

from door import hub  # noqa: E402

TAGS = ("text-generation", "image-text-to-text", "any-to-any", "audio-text-to-text", "video-text-to-text")
LISTS = [(tag, sort) for tag in TAGS for sort in ("downloads", "likes")]
OPENED_ANYWAY = ("needs_maker_code", "no_tokenizer")  # refused, and opened to see whether rightly
TEXT_MAX = 64 << 20
SECONDS = 900
TEXT_ALONE = "it trains, on its text alone: its processor of images does not load"
# Said by tensors that hold no numbers alone (a model that reads a number in
# the middle of its step): no finding, and named apart.
NOT_JUDGED = ("DataDependentOutputException", "DynamicOutputShapeException", "UnsupportedOperatorException", "UnsupportedFakeTensorException", "GuardOnDataDependentSymNode")


def get(url: str) -> bytes:
    """Bytes at a URL, asked again when the Hub says to wait."""
    for turn in range(7):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hub.UA), timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            if err.code not in (408, 429, 500, 502, 503, 504) or turn == 6:
                raise
            time.sleep(min(60, 5 * 2**turn))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if turn == 6:
                raise
            time.sleep(5 * (turn + 1))
    raise OSError(url)


def popular() -> list[tuple[str, str]]:
    """(repository, revision) of the most downloaded and most liked models
    whose class the door says trains, those anyone can fetch."""
    archs, seen = hub.architectures(), {}
    for tag, sort in LISTS:
        fields = "".join(f"&expand[]={f}" for f in ("config", "siblings", "gated", "private", "sha"))
        for m in json.loads(get(f"{hub.HUB}/api/models?pipeline_tag={tag}&sort={sort}&direction=-1&limit=1000{fields}")):
            named = ((m.get("config") or {}).get("architectures") or [None])[0]
            if named in archs["trains"] and not m.get("gated") and not m.get("private") and any(s["rfilename"].endswith(".safetensors") for s in m.get("siblings") or []):
                seen[m["id"]] = m["sha"]
    return sorted(seen.items())


def door_says(repo: str, revision: str) -> str:
    """"" when the door accepts the model, else its refusal's code."""
    def read(url: str, binary: bool = False, timeout: float = 60.0):
        try:
            data = get(url)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            raise
        return data if binary else json.loads(data)

    try:
        hub.read_entry(repo, revision, read)
        return ""
    except hub.HubError as err:
        return err.code


def fetch(repo: str, revision: str, folder: Path) -> None:
    """The text files a machine fetches of this model, without its weights."""
    info = json.loads(get(f"{hub.HUB}/api/models/{repo}/revision/{revision}?blobs=true"))
    for s in info.get("siblings") or []:
        name, size = s["rfilename"], s.get("size") or 0
        if not hub.kept(name) or not hub.safe_name(name) or name.endswith((".safetensors", ".safetensors.index.json", ".md")) or size > TEXT_MAX:
            continue
        to = folder / name
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(get(f"{hub.HUB}/{repo}/resolve/{revision}/{urllib.request.quote(name)}"))


def one_step(folder: str) -> None:
    """One training step on a row of 64 tokens, no number in it. The trainer
    runs under autocast, which a few models ask for (xLSTM)."""
    import rowroom
    import torch

    try:
        rowroom.rows(folder, [64])
    except RuntimeError as err:
        if "scalar type" not in str(err) and "same dtype" not in str(err):
            raise
        with torch.autocast("cpu", dtype=torch.bfloat16):
            rowroom.rows(folder, [64])


def open_one(folder: str, out) -> None:
    """In a process of its own: what the trainer does before it reads a
    weight. Sends "" or the step that failed and its error."""
    step = "libraries"
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        os.dup2(1, 2)
        import transformers

        import run

        step = "config"
        transformers.AutoConfig.from_pretrained(folder, trust_remote_code=False)
        step = "tokenizer"
        tok, _ = run.chat_writer(folder)
        if len(tok("BTC rose 2% today.", add_special_tokens=False)["input_ids"]) < 3:
            raise ValueError("it reads a sentence as fewer than three tokens")
        # What TRL loads by itself for a model that takes images: its
        # processor, or the tokenizer it is handed instead.
        step = "processor"
        handed = run.text_tokenizer(folder)
        step = "training"
        one_step(folder)
        out.send(TEXT_ALONE if handed is not None else "")
    except BaseException as err:  # noqa: BLE001 - said, and judged by the caller
        out.send(f"{step}: {type(err).__name__}: {' '.join(str(err).split())[:260]}")


def class_step(name: str, folder: str, out) -> None:
    """In a process of its own: the class's default config, and one training
    step on it. Sends "", or "unbuilt: ..." where the defaults alone build no
    model, or why the step fails."""
    built = False
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        os.dup2(1, 2)
        import torch
        import transformers

        cls = getattr(transformers, name)
        config = cls.config_class()
        with torch.device("meta"):
            cls._from_config(config)
        built = True
        config.architectures = [name]
        config.save_pretrained(folder)
        one_step(folder)
        out.send("")
    except BaseException as err:  # noqa: BLE001 - said, and judged by the caller
        out.send(f"{'training' if built else 'unbuilt'}: {type(err).__name__}: {' '.join(str(err).split())[:260]}")


def apart(target, *args) -> str:
    """What `target` sends, run in a process of its own."""
    fork = multiprocessing.get_context("fork")
    here, there = fork.Pipe(duplex=False)
    for turn in range(20):
        p = fork.Process(target=target, args=(*args, there), daemon=True)
        try:
            p.start()
            break
        except RuntimeError:  # a library guards the moment of a fork; the next one passes
            if turn == 19:
                raise
            time.sleep(0.5)
    there.close()
    why = "it did not end in time"
    try:
        if here.poll(SECONDS):
            why = here.recv()
    except EOFError:
        p.join(5)
        why = f"its process ended with code {p.exitcode}"
    p.kill()
    p.join()
    return why


def judge_class(name: str) -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as tmp:
        return name, apart(class_step, name, tmp)


def classes(part: int, of: int) -> int:
    names = hub.architectures()["trains"][part::of]
    failed, unjudged, unbuilt, trained = [], [], [], 0
    with cf.ThreadPoolExecutor(4) as pool:
        for name, why in pool.map(judge_class, names):
            if not why:
                trained += 1
                continue
            kind = unbuilt if why.startswith("unbuilt") else unjudged if any(n in why for n in NOT_JUDGED) else failed
            kind.append(name)
            print(f"{'NOT BUILT FROM ITS DEFAULTS' if kind is unbuilt else 'its step not judged' if kind is unjudged else 'LISTED AND IT DOES NOT TRAIN'}: {name}: {why}", flush=True)
    print(json.dumps({"classes": len(names), "train": trained, "do not train": failed, "not judged": unjudged, "not built": unbuilt}))
    return 1 if failed else 0


def judge(item: tuple[str, str]) -> tuple[str, str, str]:
    """(repository, the door's refusal or "", why it does not open or "")."""
    repo, revision = item
    try:
        said = door_says(repo, revision)
        if said and said not in OPENED_ANYWAY:
            return repo, said, ""
        with tempfile.TemporaryDirectory() as tmp:
            fetch(repo, revision, Path(tmp))
            return repo, said, apart(open_one, tmp)
    except Exception as err:  # noqa: BLE001 - the Hub did not answer: not a finding
        return repo, "unread", f"{type(err).__name__}: {str(err)[:120]}"


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "classes":
        import peft  # noqa: F401 - the libraries once, before the processes that use them
        import torch
        import transformers  # noqa: F401

        torch.set_num_threads(1)
        return classes(int(sys.argv[2]), int(sys.argv[3]))
    if len(sys.argv) == 3 and all(a.isdigit() for a in sys.argv[1:]):
        items = popular()
        print(f"{len(items)} models in use whose class trains here", flush=True)
        items = items[int(sys.argv[1])::int(sys.argv[2])]
    else:
        items = [(r, json.loads(get(f"{hub.HUB}/api/models/{r}"))["sha"]) for r in sys.argv[1:]]
    # The libraries once, before the processes that use them are made.
    import peft  # noqa: F401
    import torch
    import transformers  # noqa: F401

    import run  # noqa: F401

    torch.set_num_threads(1)
    sold_and_fail, refused_and_open, unread, unjudged, opened, refused = [], [], [], [], 0, {}
    with cf.ThreadPoolExecutor(5) as pool:
        for repo, said, why in pool.map(judge, items):
            if said == "unread":
                unread.append((repo, why))
            elif said:
                why = "" if why == TEXT_ALONE else why
                refused[said] = refused.get(said, 0) + 1
                if said in OPENED_ANYWAY:
                    print(f"refused ({said}), {'and it does not train: ' + why if why else 'YET IT TRAINS'}: {repo}", flush=True)
                    if not why:
                        refused_and_open.append(repo)
            elif why == TEXT_ALONE:
                print(f"{why}: {repo}", flush=True)
                opened += 1
            elif any(name in why for name in NOT_JUDGED):
                print(f"accepted, its step not judged: {repo}: {why}", flush=True)
                unjudged.append(repo)
            elif why:
                print(f"ACCEPTED AND IT DOES NOT TRAIN: {repo}: {why}", flush=True)
                sold_and_fail.append(repo)
            else:
                opened += 1
    print(json.dumps({"train": opened, "accepted and do not train": len(sold_and_fail), "not judged": len(unjudged), "refused": refused, "refused yet train": len(refused_and_open), "unread": unread[:20]}))
    return 1 if sold_and_fail or refused_and_open else 0


if __name__ == "__main__":
    sys.exit(main())
