"""Serves one model on the training machine through vLLM, the inference
engine, many chats at once: the process the door starts for POST /serve
(door/serving.py) in the image's own Python for it (/opt/engine: vLLM and the
PyTorch it was built for, beside the trainer's), on the machine's GPUs.

Train your AI session 19 (Carlos 2026-12-16: "if we dont improve the speed
this is never going to take off"). transformers' own generate (server/serve.py)
answers one chat at a time, at about 6 tokens a second on Qwen3.8 27B on one
RTX PRO 6000 (session 17). The engine reads the model's weights once for
every chat it answers at that moment, keeps compiled GPU graphs, and pages
each chat's memory, so it answers SLOTS chats in about the time of one.

It speaks the door's JSON lines as server/serve.py does: a chat in on its
stdin, its answer out on its stdout with the chat's id, in the order answers
end; {"cancel": "<id>"} stops that chat's answer at once. Its first line out
says it is ready, or why it is not ({"failed": ...}), and the door then
serves the model with transformers instead. Its own words, and every line
vLLM and its helper processes write, go to stderr, which the door keeps in
serve.log; no chat is written there.

A chat is read exactly as server/serve.py reads it: the model's own chat
template (transformers, in this Python), the prompt turned into tokens here,
and the answer read back by door/toolcalls.py from the tokens the model
wrote. The engine is given token ids and gives token ids, so a chat counts
the same tokens on both, a tool call is read the same way, and the engine's
own tool-call and reasoning readers are never used. Sampling starts from the
model's generation_config.json, as transformers' generate does.

A model trained as an adapter is served on its base with the adapter (and
answers as its base when a chat says "adapter": false). Before it says ready,
the engine reads one fixed text with the adapter and without it: identical
readings mean the engine did not apply the adapter, so it says why and the
door serves the model with transformers, never the base under the trained
model's name.

    python3 engine.py <spec.json>
    python3 engine.py --check     what this Python holds (the image's build runs it)
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from door import toolcalls as T  # noqa: E402
# The module the image's own 4-bit loader uses (server/fourbit_engine.py):
# imported here too, so `engine.py --check` fails at once in a Python that
# cannot import it.
from trainer import fourbit  # noqa: E402,F401
from server.fourbit_engine import FORMAT_KEY  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
# The context the engine reads when the owner names none: a trading swarm's
# turns fit, and the GPU keeps room to answer many chats at once.
DEFAULT_CONTEXT = 32768
# The adapter ranks the engine keeps room for (vLLM's own list).
LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)
# Of each GPU's memory, what the engine may take (weights, compiled graphs,
# and the chats' memory).
GPU_SHARE = 0.90
# A model up to this share of one GPU's memory is served on one GPU.
ONE_GPU_SHARE = 0.70
# The fixed text both readings of an adapter's check are taken on.
CHECK_TEXT = ("BTC trades at 97,250 after a week of falling funding rates. "
              "Write the one trade you would place now, its size, its stop and why.")

# The door reads this process's stdout: the answers go there, through a
# handle of their own, and everything else written to stdout (vLLM's logs,
# its helper processes') goes to stderr instead.
_PROTO = None


def proto_init() -> None:
    """The door's own handle on this process's stdout, and stdout itself
    pointed at stderr: before vLLM is imported, so its logs and those of the
    processes it starts never reach the door's lines."""
    global _PROTO
    if _PROTO is None:
        _PROTO = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
        os.dup2(2, 1)


def out(obj: dict) -> None:
    proto_init()
    _PROTO.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTO.flush()


def say(line: str) -> None:
    print(f"[engine] {line}", file=sys.stderr, flush=True)


class Cancelled(Exception):
    """The door said this chat's caller left: its answer is stopped."""


class NotServed(Exception):
    """The engine cannot serve this model: said in words, and the door serves
    it with transformers."""


def engine_env(cache: Path) -> None:
    """vLLM's settings, before it is imported: offline, nothing reported to
    anyone, its caches on the machine's disk (compiled kernels, never weights
    or chats), its own sampler. The image holds no CUDA compiler, so vLLM
    turns FlashInfer off and uses its own compiled kernels (and Triton's, which
    the image's C compiler builds)."""
    cache.mkdir(parents=True, exist_ok=True)
    env = {
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_CACHE_ROOT": str(cache / "vllm"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
        "FLASHINFER_WORKSPACE_BASE": str(cache / "flashinfer"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        # Across several GPUs vLLM sums each layer's parts with FlashInfer's
        # all-reduce, which it turns on without the check FlashInfer's other
        # kernels have and which compiles itself at the first start: on 4
        # H200s it stopped the engine ("Could not find nvcc", Train your AI
        # session 22, proof 1a). vLLM's own all-reduce instead.
        "VLLM_ALLREDUCE_USE_FLASHINFER": "0",
    }
    for k, v in env.items():
        os.environ[k] = v


def load_api():
    """vLLM's names this file uses, from the installed version."""
    import vllm
    from vllm import SamplingParams, TokensPrompt
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.lora.request import LoRARequest
    from vllm.v1.engine.async_llm import AsyncLLM

    return {"vllm": vllm, "SamplingParams": SamplingParams, "TokensPrompt": TokensPrompt,
            "AsyncEngineArgs": AsyncEngineArgs, "LoRARequest": LoRARequest, "AsyncLLM": AsyncLLM}


def hf_loaders() -> dict:
    """transformers' readers of a model's folder, in this Python."""
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer, GenerationConfig

    return {"AutoConfig": AutoConfig, "AutoProcessor": AutoProcessor, "AutoTokenizer": AutoTokenizer, "GenerationConfig": GenerationConfig}


def folder_bytes(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.glob("*.safetensors") if f.is_file())


def lora_rank(folder: Path) -> int:
    """The largest rank of an adapter, from its adapter_config.json."""
    cfg = json.loads((folder / "adapter_config.json").read_text("utf-8"))
    ranks = [int(cfg.get("r") or 8)] + [int(v) for v in (cfg.get("rank_pattern") or {}).values() if isinstance(v, (int, float))]
    return max(ranks)


# A key of an adapter's weights on a mixture's routed experts as one
# fused weight (PEFT trains them for the Mixtral and Qwen2-MoE families,
# GLM-4.5 Air among them): "...mlp.experts.lora_A...", no expert's number.
# vLLM reads such an adapter with its mixed format on the engine and
# is_3d_lora_weight on the adapter's request, both.
FUSED_EXPERTS = re.compile(r"\.experts\.(?!\d)")


def adapter_has_fused_experts(folder: Path) -> bool:
    """Whether an adapter trained a mixture's routed experts as one fused
    weight, read from its safetensors headers alone. vLLM serves such an
    adapter only with its mixed format for mixtures' adapters (proof 1a of
    Train your AI session 22, GLM-4.5 Air on 4 H200s: "LoRA adapter 1
    contains fused 3D MoE weights ... Start the engine with
    enable_mixed_moe_lora_format=True"); so read, a Qwen3 30B-A3B adapter
    answered as transformers serves it (one A100, the same session)."""
    for f in sorted(folder.glob("adapter_model*.safetensors")):
        try:
            with f.open("rb") as h:
                n = int.from_bytes(h.read(8), "little")
                if not 0 < n < 1 << 28:
                    continue
                header = json.loads(h.read(n))
        except (OSError, ValueError):
            continue
        if any(FUSED_EXPERTS.search(k) for k in header if k != "__metadata__"):
            return True
    return False


def adapter_layer_names(folder: Path) -> set[str]:
    """The last name of every layer an adapter holds weights for, read from
    its safetensors headers alone (`...self_attn.q_proj.lora_A.weight` names
    q_proj)."""
    names: set[str] = set()
    for f in sorted(folder.glob("adapter_model*.safetensors")):
        try:
            with f.open("rb") as h:
                n = int.from_bytes(h.read(8), "little")
                if not 0 < n < 1 << 28:
                    continue
                header = json.loads(h.read(n))
        except (OSError, ValueError):
            continue
        for key in header:
            if ".lora_A." in key or ".lora_B." in key:
                names.add(key.split(".lora_", 1)[0].rsplit(".", 1)[-1])
    return names


def adapter_targets(folder: Path) -> list[str] | None:
    """The layers an adapter trained, by the last part of their names, read
    from the weights it holds (PEFT's own list in adapter_config.json can
    name a layer by a longer, dotted ending that vLLM does not match, and
    vLLM drops the weights of a layer it did not wrap without a word: the
    second model's review of Train your AI session 28, finding 4). None
    where it holds none, or trains a mixture's experts themselves."""
    cfg = json.loads((folder / "adapter_config.json").read_text("utf-8"))
    names = adapter_layer_names(folder)
    if cfg.get("target_parameters") or not names or any(n == "experts" or n.isdigit() for n in names):
        return None
    return sorted(names)


def room_for(rank: int) -> int:
    for r in LORA_RANKS:
        if rank <= r:
            return r
    raise NotServed(f"the adapter's rank is {rank}: the engine serves adapters up to rank {LORA_RANKS[-1]}")


def gpus_for(spec: dict, heads: int, weights: int) -> int:
    """How many of the machine's GPUs the model is shared across: the fewest
    that hold it with room to answer (one GPU answers fastest), each a
    number that divides its attention heads."""
    gpus = spec.get("gpu_list") or []
    n = len(gpus)
    if n <= 1:
        return 1
    each = min(float(g.get("memoryGb") or 0) for g in gpus) * 1e9
    fits = [tp for tp in (1, 2, 4, 8) if tp <= n and (not heads or heads % tp == 0)]
    for tp in fits:
        if not each or weights / tp <= ONE_GPU_SHARE * each:
            return tp
    return fits[-1] if fits else 1


class Served:
    """The model, its tokenizer and chat template, the engine, and how a
    chat becomes the engine's request."""

    def __init__(self, spec: dict, api: dict, hf: dict | None = None):
        hf = hf or hf_loaders()
        AutoConfig, AutoTokenizer, GenerationConfig = hf["AutoConfig"], hf["AutoTokenizer"], hf["GenerationConfig"]
        self.api = api
        self.spec = spec
        self.method = spec["method"]
        # An adapter trained on top of a model trained in full is served on
        # that model's weights ("weights", the folder the door names), never
        # the base's.
        weights = spec.get("weights") or (spec["base"]["path"] if self.method in ("lora", "base") else spec["path"])
        self.weights = weights
        config = AutoConfig.from_pretrained(weights, trust_remote_code=False)
        text = getattr(config, "text_config", None) or config
        self.multimodal = getattr(config, "vision_config", None) is not None
        # A mixture whose experts the image reads at 4 bits: the door's
        # decision ("experts_four", door/serving.py), from the base model's
        # entry, as it plans training.
        self.mixture = bool(spec.get("experts_four"))
        self.model_context = int(getattr(text, "max_position_embeddings", 0) or DEFAULT_CONTEXT)
        asked = spec.get("context")
        self.context = min(int(asked), self.model_context) if asked else min(DEFAULT_CONTEXT, self.model_context)
        heads = int(getattr(text, "num_attention_heads", 0) or 0)
        size = int(spec.get("bytes") or 0) if self.method in ("lora", "base") else 0
        self.weights_bytes = size or folder_bytes(Path(weights))
        # Read at 4 bits, the model is served on one GPU (the door sends the
        # engine only a model one GPU holds so): 4 bits shared across GPUs is
        # proven nowhere.
        self.tp = 1 if spec.get("quantize") == "4bit" else gpus_for(spec, heads, self.weights_bytes)
        self.slots = max(1, min(int(spec.get("slots") or 16), 256))
        # The tokenizer and chat template server/serve.py reads, from the same folder.
        own = spec["path"] if self.method != "base" and spec.get("path") and any((Path(spec["path"]) / n).is_file() for n in TOKENIZER_FILES) else None
        if spec.get("tokenizer_from_base") and spec.get("base") and spec["base"].get("path"):
            own = None
            for_tokens = spec["base"]["path"]
        else:
            for_tokens = weights
        self.tokenizer_source = own or for_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_source, trust_remote_code=False)
        if not self.tokenizer.chat_template:
            try:
                self.tokenizer.chat_template = getattr(hf["AutoProcessor"].from_pretrained(self.tokenizer_source, trust_remote_code=False), "chat_template", None)
            except Exception:
                # A processor that does not load: its own error, as before,
                # unless the door carries a template for this model's type.
                if T.carried_template(weights) is None:
                    raise
        # A model whose repository ships no chat template and whose type the
        # door carries one for (DeepSeek V3.2, V4) is written by the door's.
        self.ours = T.own_or_carried(self.tokenizer, weights)
        if not self.tokenizer.chat_template:
            raise NotServed("the model has no chat template, so a chat cannot be written for it")
        if self.ours:
            say(T.carried_words(self.ours))
        # Sampling as transformers' generate samples: from the model's own
        # generation_config.json, its defaults where it names none.
        try:
            gen = GenerationConfig.from_pretrained(weights)
        except Exception:  # noqa: BLE001 - a model with none samples with the defaults
            gen = GenerationConfig()
        eos = gen.eos_token_id
        ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tokenizer.eos_token_id}
        self.eos = sorted(i for i in ids if isinstance(i, int))
        # How its chats are written (a call's arguments the way its own
        # chat template takes them) and how its answers are read: the call
        # form that template writes, its marks kept when its tokens are
        # turned into text.
        self.render = T.template_render(self.tokenizer)
        self.reader = T.reader_for(self.tokenizer, self.render, self.eos)
        say(self.reader.words)
        self.sampling = bool(gen.do_sample)
        self.defaults = {
            "temperature": float(gen.temperature if gen.temperature is not None else 1.0),
            "top_p": float(gen.top_p if gen.top_p is not None else 1.0),
            "top_k": int(gen.top_k) if gen.top_k else 0,
            "repetition_penalty": float(gen.repetition_penalty if gen.repetition_penalty is not None else 1.0),
            "min_p": float(gen.min_p) if getattr(gen, "min_p", None) else 0.0,
        }
        self.thinking = bool(spec.get("thinking"))
        self.lora = None
        self.rank = None
        self.fused_experts = False
        # A mixture read at 4 bits (server/fourbit_engine.py): vLLM wraps
        # every layer an adapter could touch, a mixture's experts among them,
        # and its wrapper of the experts takes no 4-bit layer ("Old-style
        # modular kernel not supported"). The adapter's own layers are named
        # to it instead, so the experts, which the adapter leaves alone, are
        # not wrapped.
        self.lora_targets = None
        if self.method == "lora":
            self.rank = room_for(lora_rank(Path(spec["path"])))
            self.fused_experts = adapter_has_fused_experts(Path(spec["path"]))
            if spec.get("quantize") == "4bit" and self.mixture:
                self.lora_targets = adapter_targets(Path(spec["path"]))
                if self.lora_targets is None or self.fused_experts:
                    raise NotServed("at 4 bits the engine serves an adapter on a mixture of experts that names the layers it trained and leaves the experts alone")
            # An adapter with fused experts says so on its request too, beside
            # the engine's mixed format (vLLM reads both).
            self.lora = api["LoRARequest"](lora_name="owner", lora_int_id=1, lora_path=spec["path"],
                                           **({"is_3d_lora_weight": True} if self.fused_experts else {}))
        self.engine = None

    # ── the engine ──────────────────────────────────────────────────────────

    def engine_args(self, context: int):
        AsyncEngineArgs = self.api["AsyncEngineArgs"]
        want = {
            "model": self.weights,
            # vLLM's own tokenizer reads nothing of a chat here (token ids in,
            # token ids out): the weights' folder, which always holds a model's
            # config. An adapter's folder has none, and vLLM logged four errors
            # and tried again before it loaded (the GPU test of 2026-12-17).
            "tokenizer": self.weights,
            "dtype": "bfloat16",
            "trust_remote_code": False,
            "max_model_len": context,
            "gpu_memory_utilization": GPU_SHARE,
            "tensor_parallel_size": self.tp,
            "max_num_seqs": self.slots,
            "load_format": "safetensors" if self.spec.get("safetensors_only") else "auto",
            "enforce_eager": bool(self.spec.get("eager")),
            # The owner's ask: the weights read at 8 bits on the GPU, or at 4
            # bits through bitsandbytes (a model its GPU cannot hold at 8):
            # vLLM's bitsandbytes plugin makes them 4 bits as it loads them
            # (NF4, as the trainer read them), and sets its own loader.
            **({"quantization": "fp8"} if self.spec.get("quantize") == "fp8" else {}),
            **({"quantization": "bitsandbytes"} if self.spec.get("quantize") == "4bit" else {}),
            # The format a mixture's experts are made 4 bits in, the door's
            # (server/fourbit_engine.py reads it in every process the engine
            # starts): the one the model trained in.
            **({"model_loader_extra_config": {FORMAT_KEY: self.spec.get("experts_format") or "layer"}}
               if self.spec.get("quantize") == "4bit" and self.mixture else {}),
            "seed": 0,
            "disable_log_stats": True,
            "enable_log_requests": False,
        }
        if self.multimodal:
            # A chat here is text alone: the model's vision part is not loaded.
            want["language_model_only"] = True
        if self.lora is not None:
            want.update(enable_lora=True, max_lora_rank=self.rank, max_loras=1, max_cpu_loras=1)
            if self.fused_experts:
                want["enable_mixed_moe_lora_format"] = True
            if self.lora_targets:
                want["lora_target_modules"] = list(self.lora_targets)
        known = {f.name for f in dataclasses.fields(AsyncEngineArgs)}
        for k in [k for k in want if k not in known]:
            if k in ("enable_log_requests", "language_model_only"):
                want.pop(k)
                continue
            raise NotServed(f"this vLLM has no setting {k}")
        return AsyncEngineArgs(**want)

    def start(self) -> None:
        """Starts the engine, the model on the GPUs. A context the GPUs'
        memory cannot hold for one chat is lowered once to what vLLM says
        fits."""
        AsyncLLM = self.api["AsyncLLM"]
        context = self.context
        try:
            self.engine = AsyncLLM.from_engine_args(self.engine_args(context))
        except Exception as err:  # noqa: BLE001 - one lower context, then words
            fits = re.search(r"maximum model length is (\d+)", str(err))
            lower = (int(fits.group(1)) // 1024) * 1024 if fits else 0
            if not lower or lower >= context or lower < 4096:
                raise
            say(f"{context} tokens of context do not fit beside the weights: served with {lower}")
            context = lower
            self.engine = AsyncLLM.from_engine_args(self.engine_args(context))
        self.context = context

    # ── a chat ──────────────────────────────────────────────────────────────

    def prompt(self, req: dict) -> tuple[list[int], bool, bool, list]:
        """The chat as the model reads it, in tokens: its template, as
        server/serve.py writes it; whether it ended with the thinking's
        opening, or with its close; the chat's tools."""
        tools = req.get("tools") or None
        thinking = self.thinking if req.get("thinking") is None else bool(req["thinking"])
        try:
            text = self.render(req["messages"], tools, True, thinking)
        except Exception as err:  # noqa: BLE001 - the template's own words go back
            raise T.ChatError(f"the model's chat template does not take these messages: {str(err)[:200]}", "bad_messages")
        opened, closed = self.reader.opened(text), self.reader.closed(text)
        ids = list(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        return ids, opened, closed, tools or []

    def params(self, req: dict, limit: int):
        """How the answer is sampled: the model's own defaults, then what the
        chat asks (a temperature of 0 answers the likeliest word each time)."""
        p = dict(self.defaults)
        temperature = req.get("temperature")
        if temperature is not None:
            p["temperature"] = float(temperature)
        elif not self.sampling:
            p["temperature"] = 0.0
        if req.get("top_p") is not None:
            p["top_p"] = float(req["top_p"])
        if not p["top_k"]:
            p.pop("top_k")
        if not p["min_p"]:
            p.pop("min_p")
        seed = req.get("seed")
        return self.api["SamplingParams"](max_tokens=limit, stop_token_ids=self.eos, detokenize=False,
                                          seed=int(seed) if seed is not None else None, **p)

    async def check_adapter(self) -> None:
        """Reads one fixed text with the adapter and without it: identical
        readings mean the adapter was not applied."""
        ids = list(self.tokenizer(CHECK_TEXT, add_special_tokens=False)["input_ids"])
        prompt = self.api["TokensPrompt"](prompt_token_ids=ids)
        # prompt_logprobs=1: each text token's own reading, beside the likeliest one.
        params = self.api["SamplingParams"](max_tokens=1, temperature=0.0, prompt_logprobs=1, detokenize=False)

        async def reading(name: str, lora) -> list[float]:
            last = None
            async for o in self.engine.generate(prompt, params, request_id=f"adapter-check-{name}", lora_request=lora):
                last = o
            if last is None or not last.prompt_logprobs:
                raise NotServed("the engine gave no reading of the adapter's check")
            values = []
            for token, at in zip(ids, last.prompt_logprobs):
                if at is None:
                    continue
                got = at.get(token)
                values.append(round(float(got.logprob), 6) if got is not None else None)
            return values

        base = await reading("base", None)
        trained = await reading("adapter", self.lora)
        if not any(v is not None for v in base):
            raise NotServed("the engine gave no reading of the adapter's check")
        if base == trained:
            raise NotServed("the engine read the adapter's check exactly as its base reads it, so it did not apply the adapter")
        moved = sum(1 for a, b in zip(base, trained) if a != b)
        say(f"the adapter is applied: it changes {moved} of {len(base)} readings of the check")

    async def answer(self, req: dict, rid: str, cancelled: set) -> dict:
        started = time.time()
        ids, opened, closed, tools = self.prompt(req)
        n_in = len(ids)
        limit = int(req.get("max_tokens") or T.DEFAULT_MAX_TOKENS)
        if n_in + limit > self.context:
            raise T.ChatError(f"the chat is {n_in} tokens and asks for up to {limit} more: this model is served reading {self.context} at most", "too_long")
        if rid in cancelled:
            raise Cancelled()
        lora = self.lora if self.lora is not None and req.get("adapter") is not False else None
        deadline = started + float(req.get("max_seconds") or 540)
        stream = self.engine.generate(self.api["TokensPrompt"](prompt_token_ids=ids), self.params(req, limit), request_id=rid, lora_request=lora)
        it = stream.__aiter__()
        last = None
        timed_out = False
        while True:
            left = deadline - time.time()
            if left <= 0:
                timed_out = True
                break
            try:
                o = await asyncio.wait_for(it.__anext__(), timeout=left)
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError:
                timed_out = True
                break
            last = o
            if o.finished:
                break
        if timed_out:
            # Its own limit in time (the door's ANSWER_LIMIT_S): what it wrote
            # so far is its answer, read "length", and the model stays served.
            try:
                await stream.aclose()
            except Exception:  # noqa: BLE001 - the request is gone either way
                pass
        if rid in cancelled:
            raise Cancelled()
        done = last.outputs[0] if last is not None and last.outputs else None
        new = list(done.token_ids) if done is not None else []
        n_out = len(new)
        ended = bool(done is not None and done.finish_reason == "stop" and not timed_out)
        for i, t in enumerate(new):
            if t in self.eos:
                new, ended = new[:i], True
                break
        read = self.reader.read(self.reader.text(new), tools, opened, ended, closed)
        if read.get("error"):
            say(f"an answer's text could not be read in its form ({read['error']}): it was given back as words")
        if read["tool_calls"]:
            finish = "tool_calls"
        elif ended and not read["unfinished"] and not read["cut_in_thinking"]:
            finish = "stop"
        else:
            finish = "length"
        message = {"role": "assistant", "content": read["content"] if read["content"] or not read["tool_calls"] else None}
        if read["tool_calls"]:
            message["tool_calls"] = read["tool_calls"]
        if read["reasoning"]:
            message["reasoning_content"] = read["reasoning"]
        return {"message": message, "finish_reason": finish,
                "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
                "seconds": round(time.time() - started, 2)}


def gpu_reading(spec: dict) -> tuple[str, float | None]:
    """The GPUs' names and the memory used on them, read from the driver
    (no GPU context of this process's own)."""
    try:
        import pynvml

        pynvml.nvmlInit()
        n = pynvml.nvmlDeviceGetCount()
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(n)]
        name = pynvml.nvmlDeviceGetName(handles[0]) if handles else "no GPU"
        name = name.decode() if isinstance(name, bytes) else name
        used = sum(pynvml.nvmlDeviceGetMemoryInfo(h).used for h in handles)
        return f"{n}x {name}", round(used / 1e9, 1)
    except Exception:  # noqa: BLE001 - the door's own GPU list says it then
        gpus = spec.get("gpu_list") or []
        return (f"{len(gpus)}x {gpus[0].get('name')}" if gpus else "unknown"), None


def read_inbox(loop, chats: asyncio.Queue) -> None:
    """The door's lines, read on a thread of their own and handed to the
    engine's loop."""
    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                loop.call_soon_threadsafe(chats.put_nowait, msg)
    finally:
        loop.call_soon_threadsafe(chats.put_nowait, None)


async def serve(spec: dict, api: dict | None = None, hf: dict | None = None) -> int:
    """Loads the model and answers the door's chats until its stdin ends.
    `api` and `hf`: a test's stand-ins for vLLM and transformers."""
    api = api or load_api()
    try:
        served = Served(spec, api, hf)
        say(f"loading {spec['model']} ({served.method}) on {served.tp} GPU{'s' if served.tp > 1 else ''}, reading up to {served.context} tokens, {served.slots} chats at once")
        started = time.time()
        served.start()
        if served.lora is not None:
            await served.check_adapter()
    except Exception as err:  # noqa: BLE001 - the door says it in words, and serves with transformers
        say(f"not loaded: {type(err).__name__}: {str(err)[:600]}")
        out({"failed": f"{type(err).__name__}: {str(err)[:300]}"})
        return 1
    device, memory = gpu_reading(spec) if hf is None else (f"{len(spec.get('gpu_list') or [])}x stand-in", None)
    say(f"loaded {spec['model']} in {time.time() - started:.1f} s on {device}")
    out({"ready": True, "device": device, "memoryGb": memory, "context": served.context, "slots": served.slots,
         "engine": f"vllm {api['vllm'].__version__}", "calls": served.reader.form, "toolsListed": served.reader.tools_listed, "template": served.ours})

    chats: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    threading.Thread(target=read_inbox, args=(loop, chats), name="inbox", daemon=True).start()
    cancelled: set[str] = set()
    running: dict[str, asyncio.Task] = {}
    dead = asyncio.Event()

    async def one(req: dict) -> None:
        rid = req.get("id")
        try:
            out({"id": rid, "ok": True, **(await served.answer(req, rid, cancelled))})
        except (Cancelled, asyncio.CancelledError):
            # The door waits for this line to hand the chat's place on.
            say("an answer was stopped: its caller left")
            out({"id": rid, "ok": False, "code": "cancelled", "error": "its caller left, so the answer was stopped"})
        except T.ChatError as err:
            out({"id": rid, "ok": False, "error": str(err), "code": err.code})
        except Exception as err:  # noqa: BLE001 - one answer fails; a dead engine ends the process
            short = f"{type(err).__name__}: {str(err)[:300]}"
            say(f"an answer failed: {short}")
            out({"id": rid, "ok": False, "code": "answer_failed", "error": short})
            if "EngineDead" in type(err).__name__ or (served.engine is not None and getattr(served.engine, "errored", False)):
                say("the engine stopped working, which every later answer would meet: the serving process ends")
                dead.set()
        finally:
            running.pop(rid, None)
            cancelled.discard(rid)

    while not dead.is_set():
        getting = asyncio.ensure_future(chats.get())
        waiting = asyncio.ensure_future(dead.wait())
        done, _ = await asyncio.wait({getting, waiting}, return_when=asyncio.FIRST_COMPLETED)
        if getting not in done:
            getting.cancel()
            break
        waiting.cancel()
        msg = getting.result()
        if msg is None:
            break
        if set(msg) == {"cancel"} and isinstance(msg["cancel"], str):
            rid = msg["cancel"]
            cancelled.add(rid)
            task = running.get(rid)
            if task is not None:
                task.cancel()
            continue
        rid = msg.get("id")
        if not isinstance(rid, str) or rid in running:
            continue
        task = asyncio.create_task(one(msg))

        def stopped_before_it_began(t: asyncio.Task, rid: str = rid) -> None:
            # A chat stopped before its task ran wrote nothing: its line is
            # written here, so the door hands its place on.
            if t.cancelled():
                running.pop(rid, None)
                cancelled.discard(rid)
                out({"id": rid, "ok": False, "code": "cancelled", "error": "its caller left, so the answer was stopped"})

        task.add_done_callback(stopped_before_it_began)
        running[rid] = task
    for task in list(running.values()):
        task.cancel()
    return 3 if dead.is_set() else 0


def check() -> int:
    """What this Python holds: vLLM's names this file uses, the PyTorch and
    CUDA it was built for, and the door's reader. The image's build runs it
    (on a machine with no GPU, where nothing is loaded)."""
    api = load_api()
    import torch
    import transformers

    fields = {f.name for f in dataclasses.fields(api["AsyncEngineArgs"])}
    missing = [k for k in ("model", "tokenizer", "max_model_len", "gpu_memory_utilization", "tensor_parallel_size", "max_num_seqs", "enable_lora",
                           "max_lora_rank", "max_loras", "max_cpu_loras", "load_format", "enforce_eager", "language_model_only",
                           "enable_mixed_moe_lora_format", "lora_target_modules", "model_loader_extra_config") if k not in fields]
    if missing:
        print(json.dumps({"ok": False, "missing": missing}))
        return 1
    wait = [{"type": "function", "function": {"name": "wait", "parameters": {"type": "object", "properties": {}}}}]
    read = T.read_answer('<tool_call>\n{"name": "wait", "arguments": {}}\n</tool_call>', wait, False)
    if [c["function"]["name"] for c in read["tool_calls"]] != ["wait"]:
        print(json.dumps({"ok": False, "reader": read}))
        return 1
    # vLLM's own bitsandbytes plugin, found and registered the way the engine
    # finds it when it starts: weights read at 4 bits.
    try:
        from importlib.metadata import version as installed

        from vllm.model_executor.layers.quantization import get_quantization_config
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        # The image's own loader in the plugin's place (server/fourbit_engine.py,
        # through the entry point the image's build writes): a mixture's
        # experts made 4 bits as the trainer makes them.
        from server import fourbit_engine

        loader = fourbit_engine.registered()
        if loader != "FourBitExpertsLoader":
            raise RuntimeError(f"the bitsandbytes load format is read by {loader}, not the image's own loader")
        wrong = fourbit_engine.reads_at_16()
        if wrong:
            raise RuntimeError(wrong)
        four_bits = f"{get_quantization_config('bitsandbytes').__name__}, vllm-bnb-plugin {installed('vllm-bnb-plugin')}, {loader}"
    except Exception as err:  # noqa: BLE001 - said, and the build stops
        print(json.dumps({"ok": False, "fourBits": f"{type(err).__name__}: {str(err)[:300]}"}))
        return 1
    print(json.dumps({"ok": True, "vllm": api["vllm"].__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
                      "transformers": transformers.__version__, "reader": "a tool call reads back", "fourBits": four_bits}))
    return 0


def main(argv: list[str]) -> int:
    if argv == ["--check"]:
        return check()
    if len(argv) != 1:
        raise SystemExit("usage: engine.py <spec.json> | --check")
    proto_init()
    spec = json.loads(Path(argv[0]).read_text("utf-8"))
    engine_env(Path(spec.get("cache") or "/data/engine-cache"))
    try:
        return asyncio.run(serve(spec))
    except Exception as err:  # noqa: BLE001 - said, and the process ends
        say(f"the engine ended: {type(err).__name__}: {str(err)[:400]}")
        out({"failed": f"{type(err).__name__}: {str(err)[:300]}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
