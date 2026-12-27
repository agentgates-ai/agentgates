"""With the trainer's libraries, on CPU: a tiny model whose class takes images
(Qwen3.5's), trained two steps with each goal by the trainer itself, then
asked one chat by the serving process, four ways:

- shipped: its repository as it is;
- none: its processor of images taken away, as fine-tunes of a model's text
  often ship;
- broken: a processor that needs its maker's code, which no machine runs;
- beside: broken, and the chat template kept beside it (chat_template.json)
  and nowhere else.

The training library asks a processor of every such model and stops without
one (74 of the 1,998 open models people use most). Here every way trains and
answers, and the adapter of each is the shipped one's, weight for weight: its
rows are text, so nothing of the processor may show.

    python3 tests/check_no_processor.py
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent
REPO, REVISION = "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8", "52295e61bfae772c5db32892715bef185a953db1"
FILES = ("chat_template.jinja", "config.json", "generation_config.json", "model.safetensors", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
WAYS, GOALS = ("shipped", "none", "broken", "beside"), ("imitate", "prefer", "reward")
SETTINGS = {"max_steps": 2, "batch_size": 2, "grad_accum": 1, "max_length": 256, "lora_r": 4, "lora_alpha": 8, "generations": 2, "max_completion_length": 16, "seed": 7}
ENV = {**os.environ, "AGENTGATES_ALLOW_CPU": "1", "HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "0", "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}


def rows() -> dict[str, list[dict]]:
    asks = [f"BTC moved {p}% in the last hour and funding is {f}. What do you do?" for p, f in [(2, "high"), (-1, "low"), (0.5, "flat"), (-3, "high")]]
    flat, long = "Funding says the crowd is long. ANSWER: flat", "Buy everything now. ANSWER: long"
    return {
        "imitate": [{"prompt": a, "completion": flat} if i % 2 else {"messages": [{"role": "user", "content": a}, {"role": "assistant", "content": flat}]} for i, a in enumerate(asks)],
        "prefer": [{"prompt": a, "chosen": flat, "rejected": long} for a in asks],
        "reward": [{"prompt": a, "outcomes": {"long": 0.8, "short": -0.6, "flat": 0.0}} for a in asks],
    }


def lay(shipped: Path, folder: Path, way: str) -> None:
    shutil.copytree(shipped, folder)
    if way == "none":
        (folder / "processor_config.json").unlink()
    if way in ("broken", "beside"):
        (folder / "processor_config.json").write_text(json.dumps({"processor_class": "MakersOwnProcessor", "auto_map": {"AutoProcessor": "processing_own.MakersOwnProcessor"}}))
    if way == "beside":
        template = folder / "chat_template.jinja"
        (folder / "chat_template.json").write_text(json.dumps({"chat_template": template.read_text("utf-8")}))
        template.unlink()


def train(base: Path, work: Path, goal: str) -> dict:
    """One job, its job.json as the door writes it (door/jobs.py _run)."""
    work.mkdir(parents=True)
    data = work / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows()[goal]))
    job = {"id": "j_check", "goal": goal, "name": "check", "base": {"id": "tiny", "path": str(base), "repo": REPO, "revision": REVISION, "license": "Apache-2.0"},
           "data": [str(data)], "eval": [], "fetched": [], "settings": SETTINGS, "output": str(work / "output"), "progress": str(work / "progress.json"),
           "metrics": str(work / "metrics.jsonl"), "gpus": 0, "machines": 1, "parallel": None, "bits": 16, "experts_four": False, "experts_left": False,
           "experts_format": "block", "image": "check", "from": None}
    (work / "output").mkdir()
    (work / "job.json").write_text(json.dumps(job))
    p = subprocess.run([sys.executable, str(TRAIN / "trainer" / "run.py"), str(work / "job.json")], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
    text = p.stdout.decode("utf-8", "replace")
    return {"code": p.returncode, "words": [l for l in text.splitlines() if "processor" in l][:2], "last": [l for l in text.splitlines() if l.strip()][-3:] if p.returncode else []}


def ask(base: Path, adapter: Path) -> dict:
    """One chat of the trained model, by the serving process."""
    spec = {"model": "j_check", "kind": "job", "method": "lora", "path": str(adapter), "base": {"id": "tiny", "path": str(base)}, "thinking": False}
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); from server import serve; s = serve.Served(json.loads(sys.argv[2])); "
            "a = s.answer({'messages': [{'role': 'user', 'content': 'BTC?'}], 'max_tokens': 4, 'temperature': 0}); print('ANSWERED ' + json.dumps({k: a.get(k) for k in ('message', 'usage')}))")
    p = subprocess.run([sys.executable, "-c", code, str(TRAIN), json.dumps(spec)], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    text = p.stdout.decode("utf-8", "replace")
    said = [l for l in text.splitlines() if l.startswith("ANSWERED ")]
    return {"answered": bool(said), "said": said[:1] or [l for l in text.splitlines() if l.strip()][-3:]}


def way_of(way: str, shipped: Path, work: Path) -> dict:
    base = work / way / "base"
    base.parent.mkdir()
    lay(shipped, base, way)
    out = {goal: train(base, work / way / goal, goal) for goal in GOALS}
    out["served"] = ask(base, work / way / "imitate" / "output")
    return out


def main() -> int:
    from safetensors.torch import load_file

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shipped = work / "files"
        shipped.mkdir()
        for name in FILES:
            with urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", timeout=120) as r:
                (shipped / name).write_bytes(r.read())
        with cf.ThreadPoolExecutor(4) as pool:
            found = dict(zip(WAYS, pool.map(lambda w: way_of(w, shipped, work), WAYS)))
        ok = True
        for way in WAYS:
            r = found[way]
            for goal in GOALS:
                file = work / way / goal / "output" / "adapter_model.safetensors"
                like = work / "shipped" / goal / "output" / "adapter_model.safetensors"
                r[goal]["trained"] = r[goal]["code"] == 0 and file.is_file()
                if r[goal]["trained"] and like.is_file():
                    mine, theirs = load_file(str(file)), load_file(str(like))
                    r[goal]["asShipped"] = mine.keys() == theirs.keys() and all(bool((mine[k] == theirs[k]).all()) for k in mine)
                kept = work / way / goal / "output"
                r[goal]["keepsItsTemplate"] = (kept / "chat_template.jinja").is_file() or "chat_template" in json.loads((kept / "tokenizer_config.json").read_text("utf-8")) if (kept / "tokenizer_config.json").is_file() else False
                ok = ok and r[goal]["trained"] and r[goal].get("asShipped") is True and r[goal]["keepsItsTemplate"]
            ok = ok and r["served"]["answered"]
            print(json.dumps({way: r}), flush=True)
        print(json.dumps({"ok": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
