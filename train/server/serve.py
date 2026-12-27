"""Serves one model on the training machine to its owner with transformers'
own generate, one chat at a time: the process the door starts for POST /serve
(door/serving.py) when the inference engine (server/engine.py) is not asked
for or cannot load the model, on every GPU of the machine.

It reads the spec the door wrote (the model's folder, an adapter's base,
whether it thinks before it answers), loads the weights the way the trainer
loaded them (the class its config names, bf16 on the GPUs, an adapter on its
base), and answers one chat at a time: a JSON line in on its stdin, a JSON
line out on its stdout. Its first line out says it is ready, or why it is
not. Its own words go to stderr, which the door keeps in serve.log; no chat
is written there.

A chat whose caller left is stopped (Train your AI session 14): the door
sends {"cancel": "<the chat's id>"}, read on a thread of its own while the
model answers, and the answer stops at its next word (a rule generate asks
after each one) with {"id", "ok": false, "code": "cancelled"}. A chat stopped
before its turn is not begun.

    python3 serve.py <spec.json>
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from door import toolcalls as T  # noqa: E402
from trainer import fourbit  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")


def out(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def say(line: str) -> None:
    print(f"[serve] {line}", file=sys.stderr, flush=True)


class Cancelled(Exception):
    """The door said this chat's caller left: its answer is stopped."""


class Inbox:
    """What the door sends, read on a thread of its own, so a stop reaches an
    answer while the model writes it. Chats wait in the order they came; a
    stop ({"cancel": id}) is kept until its chat ends (the last KEEP, for a
    stop that crossed its chat's end)."""

    KEEP = 256

    def __init__(self, stream):
        self.chats: queue.Queue = queue.Queue()
        self.stops: OrderedDict[str, bool] = OrderedDict()
        self.lock = threading.Lock()
        threading.Thread(target=self._read, args=(stream,), name="inbox", daemon=True).start()

    def _read(self, stream) -> None:
        try:
            for raw in stream:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if set(msg) == {"cancel"} and isinstance(msg["cancel"], str):
                    with self.lock:
                        self.stops[msg["cancel"]] = True
                        while len(self.stops) > self.KEEP:
                            self.stops.popitem(last=False)
                    continue
                self.chats.put(msg)
        finally:
            self.chats.put(None)

    def stopped(self, rid) -> bool:
        if not isinstance(rid, str):
            return False
        with self.lock:
            return rid in self.stops

    def done(self, rid) -> None:
        with self.lock:
            self.stops.pop(rid, None)


def opened_config(config):
    """The config that opens a checkpoint kept at fewer bits to 16 as it
    loads, as the trainer loads it (TRL's create_model_from_path: FP8 and
    MXFP4), or None for one kept at 16."""
    quant = getattr(config, "quantization_config", None)
    method = (quant.get("quant_method") if isinstance(quant, dict) else getattr(quant, "quant_method", None)) if quant is not None else None
    method = str(getattr(method, "value", method) or "").lower()
    if method == "fp8":
        from transformers import FineGrainedFP8Config

        return FineGrainedFP8Config(dequantize=True)
    if method == "mxfp4":
        from transformers import Mxfp4Config

        return Mxfp4Config(dequantize=True)
    return None


def alone_device_map(weights) -> dict:
    """Where a model held "experts alone" goes across the machine's GPUs
    (trainer/fourbit.py alone_device_map): whole layers in order, shared as
    evenly as they go, each GPU keeping free one layer's experts read back
    to 16 bits and room for a chat beside the layers it holds (the door says
    before a job starts when a machine cannot: door/hub.py
    answer_problem)."""
    import torch

    back = fourbit.experts_read_back_bytes(weights)
    usable = []
    for i in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(i)
        usable.append(max(0, int(free * 0.9) - back - (2 << 30)))
    placed = fourbit.alone_device_map(weights, usable)
    say(f"its layers shared across {len(set(placed.values()))} of {len(usable)} GPUs, its experts at 4 bits, every other weight at 16")
    return placed


def load_model(spec: dict, weights: str, config, cls, cuda: bool, safe: dict):
    """The model's weights loaded as the spec says (bf16 on the GPUs, or at
    4 bits as the model trained), as the trainer loaded them."""
    import torch

    # Every listed model fits one GPU: "sequential" keeps it on the first
    # (one GPU answers faster than a model split across them), spilling to
    # the next only for a model that does not fit.
    # The owner's ask: the weights read at 4 bits (NF4, the compute in
    # bf16), as an adapter trained at 4 bits read them.
    four = {}
    experts_four = False
    device_map = "sequential" if cuda else None
    dtype = torch.bfloat16 if cuda else torch.float32
    # A checkpoint kept at 8 bits in blocks, wherever it is opened to 16 bits
    # (below, for a model trained with its experts alone at 4 bits; by
    # transformers itself on a GPU older than compute capability 8.9): each
    # value with its own block's scale, as the trainer opened it
    # (trainer/spread.py install_fp8_opening; what the second model's second
    # pass over Train your AI session 30 left).
    from trainer import adapter, kda, spread

    # (Linear layers worked out a part at a time, as the trainer does: a long
    # question ran out of memory otherwise; trainer/kda.py.)
    kda.install(adapter.type_of(weights))
    if spread.block_of(weights) is not None:
        spread.install_fp8_opening(weights)
    if spec.get("quantize") == "4bit":
        # Only a mixture's experts at 4 bits, every other weight at 16:
        # a model trained at 4 bits across GPUs, held as the trainer held
        # it (trainer/spread.py; the door says so from its model.json).
        alone = bool(spec.get("experts_four") and spec.get("experts_alone"))
        if not cuda and not (alone and os.environ.get("AGENTGATES_ALLOW_CPU") == "1"):
            raise RuntimeError("weights read at 4 bits are served on a GPU alone")
        # The format its experts are made 4 bits in: the one the model
        # trained in (its model.json), as the door says.
        fmt = spec.get("experts_format") or fourbit.FORMAT_LAYER
        if alone:
            fourbit.install(fmt)
            fourbit.install_alone(fmt)
            four["experts_implementation"] = fourbit.EXPERTS
            # A checkpoint kept at 8 bits (or 4, MXFP4) is opened to 16
            # bits as the trainer opens it (TRL's create_model_from_path).
            opened = opened_config(config)
            if opened is not None:
                four["quantization_config"] = opened
            if cuda:
                device_map = alone_device_map(weights)
            dtype = torch.bfloat16
            experts_four = True
        else:
            from transformers import BitsAndBytesConfig

            four = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                              bnb_4bit_compute_dtype=torch.bfloat16)}
            # A mixture whose experts the image reads at 4 bits
            # (trainer/fourbit.py): its experts made 4 bits as they load, as
            # the trainer made them, where transformers' 4 bits keep them at
            # 16 (as for any other mixture, served so when asked). The door
            # decides it (door/serving.py, "experts_four"), from the base
            # model's entry, as it plans training.
            if spec.get("experts_four"):
                fourbit.install(fmt)
                four["experts_implementation"] = fourbit.EXPERTS
                experts_four = True
    model = cls.from_pretrained(weights, dtype=dtype, device_map=device_map, trust_remote_code=False,
                                # No kernels from Hugging Face: offline they fail to
                                # download and no model loads on a GPU (the Dockerfile says why).
                                use_kernels=False, **safe, **four)
    if experts_four:
        held, at4 = fourbit.experts_held_at_4_bits(model, fmt)
        if not held:
            # (A dense model whose config names experts, as the trainer
            # trains it: trainer/run.py.)
            say("its config names experts and it holds no experts layer: it is served as a dense model, its weights read at 4 bits")
        elif at4 != held:
            raise RuntimeError(f"{at4} of the model's {held} experts tensors were read at 4 bits")
        else:
            say(f"its experts read at 4 bits as the trainer reads them: {held} tensors" + (f", {fourbit.OPENED_ALONE} of them an expert at a time" if fourbit.OPENED_ALONE else ""))
    return model


class Served:
    def __init__(self, spec: dict):
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class Stop(StoppingCriteria):
            """Asked by generate after each word: true once the door said
            this chat's caller left."""

            def __init__(self, stopped):
                self.stopped = stopped

            def __call__(self, input_ids, scores, **kwargs):
                return torch.full((input_ids.shape[0],), bool(self.stopped()), device=input_ids.device, dtype=torch.bool)

        self.stop_rule = lambda stopped: StoppingCriteriaList([Stop(stopped)])
        cuda = torch.cuda.is_available()
        if not cuda and os.environ.get("AGENTGATES_ALLOW_CPU") != "1":
            raise RuntimeError("this machine's GPUs are not visible to the serving process, so nothing is served")
        self.method = spec["method"]
        # An adapter trained on top of a model trained in full is served on
        # that model's weights ("weights", the folder the door names), never
        # the base's.
        weights = spec.get("weights") or (spec["base"]["path"] if self.method in ("lora", "base") else spec["path"])
        started = time.time()
        # A machine that serves renters loads safetensors alone (door/serving.py
        # checked the files before this process started).
        safe = {"use_safetensors": True} if spec.get("safetensors_only") else {}
        config = AutoConfig.from_pretrained(weights, trust_remote_code=False)
        # The class the config names, as the trainer loads it (TRL's
        # create_model_from_path): an adapter's weights fit only that class.
        cls = getattr(transformers, (config.architectures or [""])[0], None) or AutoModelForCausalLM
        model = load_model(spec, weights, config, cls, cuda, safe)
        if self.method == "lora":
            from peft import PeftModel

            from trainer import adapter

            if adapter.experts_untouched(spec["path"]):
                adapter.leave_experts_alone(adapter.type_of(weights))
            model = PeftModel.from_pretrained(model, spec["path"], is_trainable=False)
        model.eval()
        self.model = model
        # The trained model's own tokenizer and chat template (the trainer
        # saves them beside it), else its base's.
        own = spec["path"] if self.method != "base" and spec.get("path") and any((Path(spec["path"]) / n).is_file() for n in TOKENIZER_FILES) else None
        # A machine that serves renters reads every model with its base's
        # tokenizer and template: the tokens a renter is charged for are
        # counted the way the base model counts them.
        if spec.get("tokenizer_from_base") and spec.get("base") and spec["base"].get("path"):
            own = None
            weights_for_tokens = spec["base"]["path"]
        else:
            weights_for_tokens = weights
        source = own or weights_for_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False)
        if not self.tokenizer.chat_template:
            from transformers import AutoProcessor

            try:
                self.tokenizer.chat_template = getattr(AutoProcessor.from_pretrained(source, trust_remote_code=False), "chat_template", None)
            except Exception:
                # A processor that does not load: its own error, as before,
                # unless the door carries a template for this model's type,
                # or the model keeps no processor at all.
                if T.carried_template(weights) is None and T.ships_processor(source):
                    raise
        # A model whose repository ships no chat template and whose type the
        # door carries one for (DeepSeek V3.2, V4) is written by the door's.
        self.ours = T.own_or_carried(self.tokenizer, weights)
        if not self.tokenizer.chat_template:
            raise RuntimeError("the model has no chat template, so a chat cannot be written for it")
        if self.ours:
            say(T.carried_words(self.ours))
        text = getattr(config, "text_config", None) or config
        self.context = int(getattr(text, "max_position_embeddings", 0) or 32768)
        gen = getattr(model, "generation_config", None)
        eos = getattr(gen, "eos_token_id", None)
        ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tokenizer.eos_token_id}
        self.eos = {i for i in ids if isinstance(i, int)}
        self.pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else min(self.eos) if self.eos else 0
        # How its chats are written (a call's arguments the way its own
        # chat template takes them) and how its answers are read: the call
        # form that template writes, its marks kept when its tokens are
        # turned into text.
        self.render = T.template_render(self.tokenizer)
        self.reader = T.reader_for(self.tokenizer, self.render, self.eos)
        say(self.reader.words)
        self.device = model.get_input_embeddings().weight.device
        self.thinking = bool(spec.get("thinking"))
        n = torch.cuda.device_count() if cuda else 0
        self.where = f"{n}x {torch.cuda.get_device_name(0)}" if n else "cpu"
        say(f"loaded {spec['model']} ({self.method}{', on ' + (spec.get('on') or spec['base']['id']) if spec.get('base') and self.method == 'lora' else ''}) "
            f"in {time.time() - started:.1f} s on {self.where}; it reads up to {self.context} tokens")

    def memory_gb(self) -> float | None:
        torch = self.torch
        if not torch.cuda.is_available():
            return None
        return round(sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 1e9, 1)

    def answer(self, req: dict, stopped=None) -> dict:
        """One chat's answer. `stopped`: whether the door said its caller
        left; asked before the model starts and after each word, and the
        answer then ends with Cancelled."""
        torch = self.torch
        started = time.time()
        tools = req.get("tools") or None
        thinking = self.thinking if req.get("thinking") is None else bool(req["thinking"])
        try:
            prompt = self.render(req["messages"], tools, True, thinking)
        except Exception as err:  # noqa: BLE001 - the template's own words go back
            raise T.ChatError(f"the model's chat template does not take these messages: {str(err)[:200]}", "bad_messages")
        opened, closed = self.reader.opened(prompt), self.reader.closed(prompt)
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        n_in = int(enc["input_ids"].shape[1])
        limit = int(req.get("max_tokens") or T.DEFAULT_MAX_TOKENS)
        if n_in + limit > self.context:
            raise T.ChatError(f"the chat is {n_in} tokens and asks for up to {limit} more: this model reads {self.context} at most", "too_long")
        # Its own limit in time (the door's ANSWER_LIMIT_S): a slow answer ends
        # there as "length", and the model stays served.
        kwargs = {"max_new_tokens": limit, "pad_token_id": self.pad, "max_time": float(req.get("max_seconds") or 540)}
        if req.get("temperature") is not None:
            if req["temperature"] == 0:
                kwargs["do_sample"] = False
            else:
                kwargs.update(do_sample=True, temperature=float(req["temperature"]))
        if req.get("top_p") is not None:
            kwargs["top_p"] = float(req["top_p"])
        if req.get("seed") is not None:
            torch.manual_seed(int(req["seed"]))
        off = self.method == "lora" and req.get("adapter") is False
        if stopped is not None:
            kwargs["stopping_criteria"] = self.stop_rule(stopped)
            if stopped():
                raise Cancelled()
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode(), (self.model.disable_adapter() if off else nullcontext()):
            made = self.model.generate(**enc, **kwargs)
        if stopped is not None and stopped():
            raise Cancelled()
        new = made[0][n_in:].tolist()
        n_out = len(new)
        ended = False
        for i, t in enumerate(new):
            if t in self.eos:
                new, ended = new[:i], True
                break
        read = self.reader.read(self.reader.text(new), tools or [], opened, ended, closed)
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


def main(spec_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text("utf-8"))
    try:
        served = Served(spec)
    except Exception as err:  # noqa: BLE001 - the door says it in words
        say(f"not loaded: {type(err).__name__}: {str(err)[:400]}")
        out({"failed": f"{type(err).__name__}: {str(err)[:300]}"})
        return 1
    import transformers

    out({"ready": True, "device": served.where, "memoryGb": served.memory_gb(), "context": served.context,
         "slots": 1, "engine": f"transformers {transformers.__version__}", "calls": served.reader.form, "toolsListed": served.reader.tools_listed,
         "template": served.ours})
    inbox = Inbox(sys.stdin)
    while True:
        req = inbox.chats.get()
        if req is None:
            break
        rid = req.get("id")
        try:
            out({"id": rid, "ok": True, **served.answer(req, lambda: inbox.stopped(rid))})
        except Cancelled:
            say("an answer was stopped: its caller left")
            out({"id": rid, "ok": False, "code": "cancelled", "error": "its caller left, so the answer was stopped"})
        except T.ChatError as err:
            out({"id": rid, "ok": False, "error": str(err), "code": err.code})
        except Exception as err:  # noqa: BLE001 - one answer fails, the model stays served
            short = f"{type(err).__name__}: {str(err)[:300]}"
            memory = "out of memory" in str(err).lower()
            if memory and served.torch.cuda.is_available():
                served.torch.cuda.empty_cache()
            say(f"an answer failed: {short}")
            out({"id": rid, "ok": False, "code": "out_of_memory" if memory else "answer_failed",
                 "error": "the answer needs more GPU memory than is free: ask with a shorter chat or a lower max_tokens" if memory else short})
            # Any other error of the GPU leaves it unusable for every later
            # answer: the process ends, and the door says the model failed.
            if not memory and "cuda" in str(err).lower():
                say("the GPU reported an error that every later answer would meet: the serving process ends")
                return 3
        finally:
            inbox.done(rid)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: serve.py <spec.json>")
    raise SystemExit(main(sys.argv[1]))
