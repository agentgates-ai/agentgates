"""Serves one model on the training machine to its owner: the process the door
starts for POST /serve (door/serving.py), on every GPU of the machine.

It reads the spec the door wrote (the model's folder, an adapter's base,
whether it thinks before it answers), loads the weights the way the trainer
loaded them (the class its config names, bf16 on the GPUs, an adapter on its
base), and answers one chat at a time: a JSON line in on its stdin, a JSON
line out on its stdout. Its first line out says it is ready, or why it is
not. Its own words go to stderr, which the door keeps in serve.log; no chat
is written there.

    python3 serve.py <spec.json>
"""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from door import toolcalls as T  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")


def out(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def say(line: str) -> None:
    print(f"[serve] {line}", file=sys.stderr, flush=True)


class Served:
    def __init__(self, spec: dict):
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        cuda = torch.cuda.is_available()
        if not cuda and os.environ.get("AGENTGATES_ALLOW_CPU") != "1":
            raise RuntimeError("this machine's GPUs are not visible to the serving process, so nothing is served")
        self.method = spec["method"]
        weights = spec["base"]["path"] if self.method in ("lora", "base") else spec["path"]
        started = time.time()
        # A machine that serves renters loads safetensors alone (door/serving.py
        # checked the files before this process started).
        safe = {"use_safetensors": True} if spec.get("safetensors_only") else {}
        config = AutoConfig.from_pretrained(weights, trust_remote_code=False)
        # The class the config names, as the trainer loads it (TRL's
        # create_model_from_path): an adapter's weights fit only that class.
        cls = getattr(transformers, (config.architectures or [""])[0], None) or AutoModelForCausalLM
        # Every listed model fits one GPU: "sequential" keeps it on the first
        # (one GPU answers faster than a model split across them), spilling to
        # the next only for a model that does not fit.
        model = cls.from_pretrained(weights, dtype=torch.bfloat16 if cuda else torch.float32,
                                    device_map="sequential" if cuda else None, trust_remote_code=False, **safe)
        if self.method == "lora":
            from peft import PeftModel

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

            self.tokenizer.chat_template = getattr(AutoProcessor.from_pretrained(source, trust_remote_code=False), "chat_template", None)
        if not self.tokenizer.chat_template:
            raise RuntimeError("the model has no chat template, so a chat cannot be written for it")
        text = getattr(config, "text_config", None) or config
        self.context = int(getattr(text, "max_position_embeddings", 0) or 32768)
        gen = getattr(model, "generation_config", None)
        eos = getattr(gen, "eos_token_id", None)
        ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tokenizer.eos_token_id}
        self.eos = {i for i in ids if isinstance(i, int)}
        self.pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else min(self.eos) if self.eos else 0
        self.device = model.get_input_embeddings().weight.device
        self.thinking = bool(spec.get("thinking"))
        n = torch.cuda.device_count() if cuda else 0
        self.where = f"{n}x {torch.cuda.get_device_name(0)}" if n else "cpu"
        say(f"loaded {spec['model']} ({self.method}{', on ' + spec['base']['id'] if spec.get('base') and self.method == 'lora' else ''}) "
            f"in {time.time() - started:.1f} s on {self.where}; it reads up to {self.context} tokens")

    def memory_gb(self) -> float | None:
        torch = self.torch
        if not torch.cuda.is_available():
            return None
        return round(sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 1e9, 1)

    def answer(self, req: dict) -> dict:
        torch = self.torch
        started = time.time()
        tools = req.get("tools") or None
        thinking = self.thinking if req.get("thinking") is None else bool(req["thinking"])
        try:
            prompt = self.tokenizer.apply_chat_template(T.template_messages(req["messages"]), tools=tools, add_generation_prompt=True,
                                                        tokenize=False, enable_thinking=thinking)
        except Exception as err:  # noqa: BLE001 - the template's own words go back
            raise T.ChatError(f"the model's chat template does not take these messages: {str(err)[:200]}", "bad_messages")
        opened = prompt.rstrip().endswith(T.THINK_OPEN)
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
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode(), (self.model.disable_adapter() if off else nullcontext()):
            made = self.model.generate(**enc, **kwargs)
        new = made[0][n_in:].tolist()
        n_out = len(new)
        ended = False
        for i, t in enumerate(new):
            if t in self.eos:
                new, ended = new[:i], True
                break
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        read = T.read_answer(text, tools or [], opened)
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
    out({"ready": True, "device": served.where, "memoryGb": served.memory_gb(), "context": served.context})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        rid = req.get("id")
        try:
            out({"id": rid, "ok": True, **served.answer(req)})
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
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: serve.py <spec.json>")
    raise SystemExit(main(sys.argv[1]))
