"""On CPU, with the trainer's libraries and bitsandbytes: a mixture spread
across processes as it loads, its experts at 4 bits (trainer/spread.py with
`experts_four`, trainer/fourbit.py quantize_blocks), holds byte for byte the
experts one process makes 4 bits from the same model, and trains alike.

    python3 tests/check_fourbit_spread.py

Small mixtures with random weights, made here:

- glm5: GLM-5 Next shaped as GLM-5.3 Flash, kept at 8 bits in blocks of 128
  by 128 as its files are (tests/check_spread.py's), its experts one at a
  time on disk; and glm5-partial, the same with a weight kept at 8 bits
  whose rows are not whole blocks (192), opened as the trainer opens it;
- glm53-left and v4: GLM-5.3's and DeepSeek V4 Pro's (tests/check_spread.py's,
  stored as their files are: 8-bit blocks; V4's experts at 4 bits already, in
  another format, opened to 16 first);
- inkling: Inkling's (tests/check_spread.py's), all of a layer's experts in
  one tensor on disk, their gates' and ups' rows taking turns;
- qwen35: Qwen3.5's mixture (Qwen3.6 35B-A3B's family), saved twice: its
  experts one tensor a projection, as its repository ships them, and one
  expert at a time, as transformers writes them.

The reference is the model loaded whole in one process the trainer's way
(TRL's create_model_from_path, 16 bits, 8-bit blocks opened), each layer's
experts then made 4 bits in the "block" format (each block of 64 values its
own 32-bit scale). Spread as the trainer spreads it at 4 bits (each process
its own whole experts, the rest at 16 bits under FSDP2), on two processes,
and glm5 on four too (one expert each), it passes when:

1. every experts tensor a process holds is 4 bits, no DTensor, and outside
   FSDP2, while the other weights are FSDP2's at 16 bits;
2. each process's experts are, byte for byte, the reference's experts of the
   same numbers: the 4-bit codes, the scales in 32 bits, and their 16-bit
   reading (so on any number of GPUs the bytes are the same);
3. the answer, the loss and every gradient of an adapter attached the
   trainer's way agree with the reference's to bfloat16's rounding (the
   experts' sums run in another order across processes);
4. on the reference, one call reading a layer's experts back gives each
   expert exactly what bitsandbytes' own calls give that expert made 4 bits
   and read back alone;
5. loaded the way the serving process loads a model trained so
   (server/serve.py load_model: its experts alone at 4 bits, made as they
   load, every other weight at 16 bits, 8-bit blocks opened as the trainer
   opens them), the model holds the reference's experts byte for byte, no
   4-bit linear layer, and answers exactly as the reference; experts its
   files keep one at a time were opened and made 4 bits one at a time; and
   on one word at a time, where a layer reads back only the experts the word
   goes to, it answers exactly as when it reads them all;
6. the serving process's placement across GPUs (trainer/fourbit.py
   alone_device_map, on no device here) counts the experts at 4 bits: the
   model goes on two GPUs that hold 75% of it each, on none that hold 10%,
   and on two that each hold all of it, it is shared: neither holds more
   than half of it and its largest layer;
7. transformers' reserve of each GPU's memory before loading counts the
   experts at 4 bits (fourbit.count_experts_at_four_bits).
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINER = HERE.parent / "trainer"
sys.path.insert(0, str(TRAINER))
sys.path.insert(0, str(HERE))

import check_spread as cs  # noqa: E402

PROCESSES = 2

QWEN35 = dict(vocab_size=512, hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
              linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=8, linear_value_head_dim=4,
              num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
              max_position_embeddings=512)


def make(kind: str, folder: Path) -> dict:
    """The small model's folder: glm5 as tests/check_spread.py makes it (8-bit
    blocks), qwen35 one tensor a projection or one expert at a time."""
    import torch

    if kind in ("glm5", "glm53-left", "v4", "inkling"):
        return cs.make(kind, folder)
    if kind == "glm5-partial":
        # A weight kept at 8 bits whose rows are not whole blocks (q_a_proj
        # of 192 rows: two blocks' scales, which transformers would spread
        # over blocks of 96, with no error), as A.X-K2's kv_a_proj_with_mqa
        # is (576 rows; the second model's review of Train your AI session
        # 30, finding 1).
        saved = dict(cs.GLM5_TEXT)
        cs.GLM5_TEXT["q_lora_rank"] = 192
        try:
            return cs.make("glm5", folder)
        finally:
            cs.GLM5_TEXT.clear()
            cs.GLM5_TEXT.update(saved)
    from safetensors.torch import save_file
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    config = Qwen3_5MoeTextConfig(**QWEN35)
    model = Qwen3_5MoeForCausalLM(config).to(torch.bfloat16)
    cs.randomize(model)
    model.save_pretrained(str(folder))
    if kind == "qwen35-fused":
        for f in folder.glob("*.safetensors"):
            f.unlink()
        index = folder / "model.safetensors.index.json"
        if index.exists():
            index.unlink()
        save_file({k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}, str(folder / "model.safetensors"))
    names = []
    for f in folder.glob("*.safetensors"):
        from safetensors import safe_open

        with safe_open(str(f), "pt") as h:
            names += list(h.keys())
    fused = sum(1 for n in names if re.search(r"\.experts\.(gate_up_proj|down_proj)$", n))
    one = sum(1 for n in names if re.search(r"\.experts\.\d+\.", n))
    right = (fused > 0 and one == 0) if kind == "qwen35-fused" else (one > 0 and fused == 0)
    if not right:
        raise SystemExit(f"{kind}: the folder holds {fused} fused experts tensors and {one} of single experts")
    return {"kind": kind, "fusedExpertsTensors": fused, "singleExpertTensors": one}


def load(folder: str, distributed: dict | None = None):
    """The trainer's own loading (TRL's create_model_from_path), its experts
    read through the image's experts implementation."""
    import torch
    from trl.trainer.utils import create_model_from_path

    import fourbit

    kwargs = {"dtype": torch.bfloat16, "use_kernels": False, "device_map": None, "experts_implementation": fourbit.EXPERTS}
    if distributed:
        kwargs["distributed_config"] = distributed
    return create_model_from_path(folder, **kwargs)


def experts_tensors(model) -> list[tuple[str, object, str]]:
    """Every experts tensor of the model: (its module's name, the module, the
    tensor's name), in the model's order."""
    import fourbit

    out = []
    for name, module in model.named_modules():
        if not (hasattr(module, "has_gate") and hasattr(module, "is_transposed")):
            continue
        for p in fourbit.EXPERT_PARAMS:
            if getattr(module, p, None) is not None:
                out.append((name, module, p))
    return out


def worker(folder: str, out_file: str) -> None:
    """One process of a spread load at 4 bits (under torchrun): what it holds,
    its answer and its adapter's step, written for the first process to
    compare."""
    import torch
    import torch.distributed as dist
    from safetensors.torch import save_file
    from transformers.distributed.utils import is_dtensor

    import fourbit
    import spread

    world = int(os.environ["WORLD_SIZE"])
    if cs.left_alone(Path(folder).name):
        cs.adapter.leave_experts_alone(cs.adapter.type_of(folder))
    fourbit.install(fourbit.FORMAT_BLOCK)
    spread.install(folder, experts_four=True)
    distributed = spread.config(world, folder)
    said: dict = {"distributed": distributed}
    with spread.OwnMemoryPeak() as peak:
        model = load(folder, distributed)
    rank = dist.get_rank()
    own = {}
    held, at4 = fourbit.experts_held_at_4_bits(model)
    experts_params = {id(getattr(m, p)) for _, m, p in experts_tensors(model)}
    managed = sum(1 for p in model.parameters() if id(p) not in experts_params and is_dtensor(p))
    unmanaged = sum(1 for p in model.parameters() if id(p) not in experts_params and not is_dtensor(p))
    said.update(oneAtATime=os.environ.get("HF_DEACTIVATE_ASYNC_LOAD") == "1", expertsHeld=held, expertsAt4Bits=at4, expertsDtensors=sum(1 for _, m, p in experts_tensors(model) if is_dtensor(getattr(m, p))),
                otherDtensors=managed, otherPlain=unmanaged, linear4bit=sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit"),
                localExperts=sorted({int(getattr(m, "num_experts", 0)) for _, m, _ in experts_tensors(model)}))
    for name, module, p in experts_tensors(model):
        t = getattr(module, p)
        if fourbit.is_quantized(t):
            own[f"__codes__.{name}.{p}"] = t.data.reshape(-1).contiguous()
            own[f"__absmax__.{name}.{p}"] = t.quant_state.absmax.contiguous()
            own[f"__read__.{name}.{p}"] = fourbit.dequantized(t, torch.bfloat16).contiguous()
    model.requires_grad_(False)
    try:
        own["__logits__"] = cs.forward(model, rank).contiguous()
    except Exception as err:  # noqa: BLE001 - said, compared against the reference's
        import traceback

        said["forwardError"] = f"{type(err).__name__}: {str(err)[:300]}"
        said["forwardTrace"] = [l.strip()[:160] for l in traceback.format_exc().splitlines() if l.strip().startswith("File")][-8:]
    try:
        own.update(cs.adapter_step(cs.attach(model), rank))
    except Exception as err:  # noqa: BLE001
        import traceback

        said["adapterError"] = f"{type(err).__name__}: {str(err)[:300]}"
        said["adapterTrace"] = [l.strip()[:160] for l in traceback.format_exc().splitlines() if l.strip().startswith("File")][-10:]
    # Still 4 bits after a training step.
    said["expertsAt4BitsAfter"] = fourbit.experts_held_at_4_bits(model)[1]
    save_file(own, f"{out_file}.{rank}")
    if rank == 0:
        # (tests/check_spread.py's compare reads the first process's weights
        # from here; this check compares the experts itself.)
        save_file({"__none__": torch.zeros(1)}, out_file)
    Path(f"{out_file}.{rank}.json").write_text(json.dumps({**said, "rank": rank, "ownPeakMb": round(peak.peak_kb / 1e3, 1)}))
    dist.barrier()
    dist.destroy_process_group()


def serve_worker(folder: str, out_file: str) -> None:
    """The model loaded the serving process's way (server/serve.py
    load_model), its experts alone at 4 bits in the "block" format; what it
    holds and its answer on each row, written for the parent to compare."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig

    sys.path.insert(0, str(HERE.parent))
    os.environ["AGENTGATES_ALLOW_CPU"] = "1"
    import transformers

    from server import serve
    from trainer import fourbit as served_fourbit

    torch.set_num_threads(1)
    spec = {"quantize": "4bit", "experts_four": True, "experts_alone": True, "experts_format": served_fourbit.FORMAT_BLOCK}
    config = AutoConfig.from_pretrained(folder, trust_remote_code=False)
    cls = getattr(transformers, config.architectures[0])
    model = serve.load_model(spec, folder, config, cls, False, {})
    own, said = {}, {}
    held, at4 = served_fourbit.experts_held_at_4_bits(model, served_fourbit.FORMAT_BLOCK)
    said.update(oneAtATime=os.environ.get("HF_DEACTIVATE_ASYNC_LOAD") == "1", expertsHeld=held, expertsAt4Bits=at4,
                linear4bit=sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit"),
                otherDtypes=sorted({str(p.dtype) for n, p in model.named_parameters() if not served_fourbit.is_quantized(p)}))
    for name, module, p in experts_tensors(model):
        t = getattr(module, p)
        if served_fourbit.is_quantized(t):
            own[f"__codes__.{name}.{p}"] = t.data.reshape(-1).contiguous()
            own[f"__absmax__.{name}.{p}"] = t.quant_state.absmax.contiguous()
    model.requires_grad_(False)
    for row in range(len(cs.TOKENS)):
        own[f"__logits__@{row}"] = cs.forward(model, row).contiguous()
    # One word at a time: the experts it goes to, read alone, against all.
    reads, plain_read = [], served_fourbit.dequantized_experts

    def counted(p, chosen, dtype):
        reads.append(int(chosen.numel()))
        return plain_read(p, chosen, dtype)

    served_fourbit.dequantized_experts = counted
    words = sorted({t for row in cs.TOKENS for t in row})
    same = True
    for word in words:
        said_by = []
        for chosen_alone in (True, False):
            served_fourbit.READ_CHOSEN = chosen_alone
            with torch.no_grad():
                said_by.append(model(input_ids=torch.tensor([[word]]), use_cache=False).logits)
        same = same and torch.equal(*said_by)
    served_fourbit.READ_CHOSEN = True
    said.update(openedAlone=served_fourbit.OPENED_ALONE, wordsAlone=len(words), readsOfChosen=len(reads), chosenAtMost=max(reads, default=0), sameWordAlone=bool(same))
    save_file(own, out_file)
    Path(out_file + ".json").write_text(json.dumps(said))


def serve_load(folder: Path, work: Path, whole: dict, one_by_one: bool) -> dict:
    """5: the serving process's loading, against the reference
    (`one_by_one`: the model's files keep its experts one at a time)."""
    import torch
    from safetensors.torch import load_file

    out = work / f"served-{folder.name}.safetensors"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    run = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--serve", str(folder), str(out)], env=env, capture_output=True, text=True, timeout=600)
    if run.returncode != 0 or not out.exists():
        lines = [l.strip() for l in (run.stderr or "").splitlines() + (run.stdout or "").splitlines() if l.strip()]
        why = [l for l in lines if re.match(r"^[A-Za-z_.]*(Error|Exception)\b", l)]
        return {"ok": False, "failed": " | ".join(l[:300] for l in (why[:3] or lines[-6:]))}
    said = json.loads(Path(str(out) + ".json").read_text())
    have = load_file(str(out))
    differ = [k for k in whole if k.startswith(("__codes__.", "__absmax__.")) and (k not in have or not torch.equal(have[k], whole[k]))]
    answers = [k for k in whole if k.startswith("__logits__@")]
    same_answers = all(k in have and torch.equal(have[k], whole[k]) for k in answers)
    ok = (not differ and said.get("oneAtATime") and said.get("expertsHeld") and said.get("expertsAt4Bits") == said.get("expertsHeld") and said.get("linear4bit") == 0
          and bool(answers) and same_answers
          and said.get("openedAlone") == (said.get("expertsHeld") if one_by_one else 0)
          and said.get("sameWordAlone") and said.get("readsOfChosen", 0) > 0)
    return {"ok": bool(ok), **said, "expertsDiffer": differ[:6], "answersCompared": len(answers), "sameAnswers": same_answers}


def placement(folder: Path) -> dict:
    """6: alone_device_map counts the experts at 4 bits."""
    import torch
    import transformers
    from transformers import AutoConfig

    import fourbit

    cfg = AutoConfig.from_pretrained(str(folder), trust_remote_code=False)
    cls = getattr(transformers, cfg.architectures[0])
    with torch.device("meta"):
        model = cls(cfg)
    size = 0
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            size += p.numel() * (fourbit.BLOCK_BYTES if fourbit.is_expert_param(module, name) else 2)
    out = {"bytesAt4Bits": int(size)}
    try:
        placed = fourbit.alone_device_map(folder, [int(size * 0.75), int(size * 0.75)])
        out["onTwo"] = sorted({str(v) for v in placed.values()})
    except ValueError as err:
        out["onTwo"] = f"refused: {str(err)[:200]}"
    # Shared: neither of two GPUs that hold it all has more than half of it
    # and its largest layer.
    placed = fourbit.alone_device_map(folder, [int(size * 2), int(size * 2)])
    held, largest = {}, 0
    for where, gpu in placed.items():
        part = sum(p.numel() * (fourbit.BLOCK_BYTES if fourbit.is_expert_param(m, n) else 2)
                   for m in (model.get_submodule(where) if where else model).modules() for n, p in m.named_parameters(recurse=False))
        held[gpu] = held.get(gpu, 0) + part
        largest = max(largest, part)
    out["shared"] = {str(k): int(v) for k, v in sorted(held.items())}
    out["largestPart"] = int(largest)
    shared = len(held) == 2 and max(held.values()) <= size / 2 + largest * 1.01
    try:
        fourbit.alone_device_map(folder, [int(size * 0.1), int(size * 0.1)])
        out["onSmall"] = "placed"
    except ValueError:
        out["onSmall"] = "refused"
    out["ok"] = out["onTwo"] == ["0", "1"] and out["onSmall"] == "refused" and shared
    return out


def warmup_count(folder: Path) -> dict:
    """7: transformers' reserve of a GPU's memory before loading
    (modeling_utils.get_total_byte_count) counts the experts at 4 bits once
    fourbit.count_experts_at_four_bits is on, every other weight as before
    (the GPU proof's first run: 20.88 GiB a card reserved at 16 bits)."""
    import torch
    import transformers
    from transformers import AutoConfig, modeling_utils

    import fourbit

    cfg = AutoConfig.from_pretrained(str(folder), trust_remote_code=False)
    cls = getattr(transformers, cfg.architectures[0])
    with torch.device("meta"):
        model = cls(cfg).to(torch.bfloat16)
    where = {n: torch.device("cuda", 0) for n, _ in model.named_parameters()}
    # What counting the experts at 4 bits takes off: each experts tensor's
    # 16 bits, less its 4-bit size.
    less = 0
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            if fourbit.is_expert_param(module, name):
                less += p.numel() * p.element_size() - int(p.numel() * fourbit.BLOCK_BYTES)
    saved = fourbit._WARMUP_FOUR
    try:
        fourbit._WARMUP_FOUR = False
        before = sum(modeling_utils.get_total_byte_count(model, where, None).values())
        fourbit.count_experts_at_four_bits()
        after = sum(modeling_utils.get_total_byte_count(model, where, None).values())
    finally:
        fourbit._WARMUP_FOUR = saved
    return {"before": before, "after": after, "less": less, "ok": less > 0 and before - after == less}


def spread_load(folder: Path, work: Path, processes: int) -> dict:
    out = work / f"four-{folder.name}-{processes}.safetensors"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(processes), "--master_addr", "127.0.0.1",
           "--master_port", str(cs.free_port()), str(Path(__file__).resolve()), "--worker", str(folder), str(out)]
    try:
        run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return {"failed": "no answer in 15 minutes"}
    ranks = [json.loads(Path(f"{out}.{r}.json").read_text()) for r in range(processes) if Path(f"{out}.{r}.json").exists()]
    if run.returncode != 0 or len(ranks) != processes:
        lines = [l.strip() for l in (run.stderr or "").splitlines() + (run.stdout or "").splitlines() if l.strip()]
        why = [l for l in lines if re.match(r"^[A-Za-z_.]*(Error|Exception)\b", l)]
        return {"failed": " | ".join(l[:300] for l in (why[:3] or lines[-6:]))}
    return {"file": str(out), "ranks": ranks}


def reference(folder: Path) -> tuple[dict, dict]:
    """The model whole in one process, its experts made 4 bits one expert at a
    time after it loads; its experts' bytes, each row's answer and an
    adapter's step on it, and the check of the one-call reading (4)."""
    import torch
    from bitsandbytes.functional import dequantize_4bit

    import fourbit
    import spread

    torch.set_num_threads(1)
    # A checkpoint kept at 8 bits in blocks, opened as the trainer opens it.
    spread.install_fp8_opening(folder)
    model = load(str(folder))
    whole: dict = {}
    said: dict = {"exactReadBack": True, "experts": 0}
    for name, module, p in experts_tensors(model):
        t = getattr(module, p).detach()
        packed, state = fourbit.quantize_blocks(t.to(torch.bfloat16).contiguous())
        held = fourbit.held_at_4_bits(packed, state)
        module._parameters[p] = held
        read = fourbit.dequantized(held, torch.bfloat16)
        whole[f"__codes__.{name}.{p}"] = packed.reshape(-1).contiguous()
        whole[f"__absmax__.{name}.{p}"] = state.absmax.contiguous()
        whole[f"__read__.{name}.{p}"] = read.contiguous()
        # 4: each expert alone, made 4 bits and read back by bitsandbytes'
        # own calls, reads back what the one call reads for it.
        for e in range(t.shape[0]):
            pe, se = fourbit.quantize_blocks(t[e:e + 1].to(torch.bfloat16).contiguous())
            if not torch.equal(dequantize_4bit(pe, se), read[e:e + 1]):
                said["exactReadBack"] = False
        said["experts"] += int(t.shape[0])
    model.requires_grad_(False)
    for row in range(len(cs.TOKENS)):
        whole[f"__logits__@{row}"] = cs.forward(model, row)
    peft = cs.attach(model)
    for row in range(len(cs.TOKENS)):
        whole.update({f"{k}@{row}": v for k, v in cs.adapter_step(peft, row).items()})
    return whole, said


def compare_experts(whole: dict, spread_file: str, processes: int) -> dict:
    """2: each process's experts against the reference's of the same numbers,
    byte for byte."""
    import torch
    from safetensors.torch import load_file

    differ, seen = [], 0
    for rank in range(processes):
        have = load_file(f"{spread_file}.{rank}")
        names = sorted(k[len("__codes__."):] for k in whole if k.startswith("__codes__."))
        for name in names:
            if f"__codes__.{name}" not in have:
                differ.append(f"rank {rank}: {name} not held at 4 bits")
                continue
            read = whole[f"__read__.{name}"]
            experts = read.shape[0]
            k = experts // processes
            lo, hi = rank * k, (rank + 1) * k
            per_bytes = whole[f"__codes__.{name}"].numel() // experts
            per_scales = whole[f"__absmax__.{name}"].numel() // experts
            same = (torch.equal(have[f"__codes__.{name}"], whole[f"__codes__.{name}"][lo * per_bytes:hi * per_bytes])
                    and torch.equal(have[f"__absmax__.{name}"], whole[f"__absmax__.{name}"][lo * per_scales:hi * per_scales])
                    and torch.equal(have[f"__read__.{name}"], read[lo:hi]))
            seen += 1
            if not same:
                differ.append(f"rank {rank}: {name}, experts {lo} to {hi - 1}")
    return {"expertsTensorsCompared": seen, "expertsDiffer": differ[:8], "expertsDifferCount": len(differ)}


def check(kind: str, work: Path, runs: list[int]) -> dict:
    folder = work / kind
    folder.mkdir()
    result: dict = {"model": kind, "made": make(kind, folder)}
    if cs.left_alone(kind):
        cs.adapter.leave_experts_alone(cs.adapter.type_of(folder))
    whole, said = reference(folder)
    result["reference"] = said
    ok = said["exactReadBack"] and said["experts"] > 0
    result["served"] = serve_load(folder, work, whole, kind not in ("qwen35-fused", "inkling"))
    result["placement"] = placement(folder)
    result["warmup"] = warmup_count(folder)
    ok = ok and result["served"]["ok"] and result["placement"]["ok"] and result["warmup"]["ok"]
    for processes in runs:
        s = spread_load(folder, work, processes)
        key = f"on{processes}"
        if "file" not in s:
            result[key] = s
            ok = False
            continue
        ranks = s["ranks"]
        r = {"ranks": [{k: v for k, v in x.items() if k in ("distributed", "oneAtATime", "expertsHeld", "expertsAt4Bits", "expertsAt4BitsAfter", "expertsDtensors",
                                                         "otherDtensors", "otherPlain", "linear4bit", "localExperts", "ownPeakMb", "forwardError",
                                                         "adapterError", "forwardTrace", "adapterTrace")} for x in ranks]}
        r.update(compare_experts(whole, s["file"], processes))
        # 3: answers, losses and gradients, kept whole on their GPUs: to
        # bfloat16's rounding (tests/check_spread.py's measure).
        r.update({k: v for k, v in cs.compare({k: v for k, v in whole.items() if k.startswith("__") and "@" in k}, s["file"], processes, exact=False).items()
                  if k in ("sameAnswer", "sameStep", "adapterGradients", "answerWorstRelativeDiff", "gradientWorstRelativeDiff", "lossWorstRelativeDiff")})
        held_ok = all(x.get("oneAtATime") and x.get("expertsHeld") and x.get("expertsAt4Bits") == x.get("expertsHeld") and x.get("expertsAt4BitsAfter") == x.get("expertsHeld")
                      and x.get("expertsDtensors") == 0 and x.get("otherDtensors", 0) > 0 and x.get("linear4bit") == 0
                      and (x.get("distributed") or {}).get("ep_size") == processes for x in ranks)
        r["ok"] = bool(held_ok and r["expertsDifferCount"] == 0 and r["expertsTensorsCompared"] > 0 and r.get("sameAnswer") and r.get("sameStep"))
        ok = ok and r["ok"]
        result[key] = r
    result["ok"] = ok
    return result


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3])
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "--serve":
        serve_worker(sys.argv[2], sys.argv[3])
        return 0
    import bitsandbytes
    import torch
    import transformers

    import fourbit

    fourbit.install(fourbit.FORMAT_BLOCK)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        kinds = {"glm5": [PROCESSES, 4], "glm5-partial": [PROCESSES], "qwen35-fused": [PROCESSES], "qwen35-one": [PROCESSES], "glm53-left": [PROCESSES, 4], "v4": [PROCESSES, 4], "inkling": [PROCESSES, 4]}
        for kind in sys.argv[1:] or kinds:
            r = check(kind, Path(tmp), kinds[kind])
            print(json.dumps(r), flush=True)
            results.append(r)
    ok = all(r["ok"] for r in results)
    print(json.dumps({"ok": ok, "torch": torch.__version__, "transformers": transformers.__version__, "bitsandbytes": bitsandbytes.__version__}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
