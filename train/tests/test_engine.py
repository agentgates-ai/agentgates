"""The inference engine's serving process (server/engine.py) and the door that
starts it (door/serving.py): Python's standard library alone, with stand-ins
for vLLM and for transformers' readers of a model's folder. The image's
build also checks the real ones in the engine's own Python (engine.py
--check); a GPU is never part of the build.

    python3 -I tests/test_engine.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from door.server import Door, serve  # noqa: E402
from test_door import FAKE_TRAINER, OWNER, Downloader, fake_catalog  # noqa: E402
from test_serve import FAKE_SERVER, OPEN, WAIT, ServeCase  # noqa: E402

os.environ["TRAIN_DIR"] = str(HERE.parent)

# Stand-ins for vLLM and transformers, as engine.py reads them. A tokenizer
# of characters (each one its code, 0 the end); an engine that writes "answer
# to <the question>", or a tool call when the question says [tool], slowly
# for [slow] (half a second) and [long] (about 30 seconds), and that reads
# an adapter's check text differently with the adapter unless FAKE_ENGINE is
# lora_noop.
FAKES = r'''
import asyncio, dataclasses, json, os, sys, time, types


class Tok:
    eos_token_id = 0

    def __init__(self, template="stand-in", closes=False):
        self.chat_template, self.closes = template, closes

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, enable_thinking=False, thinking=False):
        parts = [f"<|{m['role']}|>{m.get('content') or ''}" for m in messages]
        if tools:
            parts.insert(0, "<|tools|>" + json.dumps([t["function"]["name"] for t in tools]))
        # (`closes`: a template that ends its prompt with the thinking's
        # close when thinking is off, as Qwen3's and DeepSeek V3.1's do.)
        return "".join(parts) + "<|assistant|>" + ("<think>" if enable_thinking else "</think>" if self.closes else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i)


class Gen:
    def __init__(self, do_sample=False):
        self.do_sample, self.temperature, self.top_p, self.top_k = do_sample, 0.7, 0.8, 20
        self.repetition_penalty, self.min_p, self.eos_token_id = 1.05, None, [0, 7]


def hf(mode=""):
    class AutoConfig:
        @staticmethod
        def from_pretrained(path, trust_remote_code=False):
            return types.SimpleNamespace(max_position_embeddings=8192 if mode == "small" else 4096, num_attention_heads=8,
                                         **({"num_experts": 8} if mode == "mixture" else {}))

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, trust_remote_code=False):
            return Tok(None if mode == "no_template" else "stand-in", closes=mode == "closes")

    class AutoProcessor:
        @staticmethod
        def from_pretrained(path, trust_remote_code=False):
            return types.SimpleNamespace(chat_template=None)

    class GenerationConfig:
        @staticmethod
        def from_pretrained(path):
            return Gen(do_sample=mode == "sampling")

    return {"AutoConfig": AutoConfig, "AutoTokenizer": AutoTokenizer, "AutoProcessor": AutoProcessor, "GenerationConfig": GenerationConfig}


class SamplingParams:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class TokensPrompt(dict):
    def __init__(self, prompt_token_ids):
        super().__init__(prompt_token_ids=prompt_token_ids)


class LoRARequest:
    def __init__(self, lora_name, lora_int_id, lora_path, is_3d_lora_weight=False):
        self.lora_path = lora_path
        self.is_3d_lora_weight = is_3d_lora_weight


@dataclasses.dataclass
class AsyncEngineArgs:
    model: str = ""
    tokenizer: str = ""
    dtype: str = ""
    trust_remote_code: bool = False
    max_model_len: int = 0
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    max_num_seqs: int = 1
    load_format: str = "auto"
    enforce_eager: bool = False
    seed: int = 0
    disable_log_stats: bool = False
    enable_log_requests: bool = False
    language_model_only: bool = False
    enable_lora: bool = False
    max_lora_rank: int = 16
    max_loras: int = 1
    max_cpu_loras: int = 1
    quantization: str = ""
    enable_mixed_moe_lora_format: bool = False
    lora_target_modules: list = None
    model_loader_extra_config: dict = None


class Out:
    def __init__(self, ids, finished, reason=None, prompt_logprobs=None):
        self.outputs = [types.SimpleNamespace(token_ids=list(ids), finish_reason=reason)]
        self.finished = finished
        self.prompt_logprobs = prompt_logprobs


class Engine:
    def __init__(self, args, mode):
        self.args, self.mode, self.errored = args, mode, False
        self.inflight = self.most = 0
        self.aborted = []

    @classmethod
    def from_engine_args(cls, args):
        mode = os.environ.get("FAKE_ENGINE", "")
        print("[stand-in] args " + json.dumps(dataclasses.asdict(args), sort_keys=True), file=sys.stderr, flush=True)
        if mode == "fail":
            raise RuntimeError("a stand-in engine that cannot load this model")
        if mode == "small" and args.max_model_len > 4096:
            raise ValueError("To serve at least one request with the models's max seq len (8192), more KV cache is needed. Based on the available memory, the estimated maximum model length is 5000. Try increasing")
        return cls(args, mode)

    async def generate(self, prompt, params, request_id, lora_request=None):
        ids = prompt["prompt_token_ids"]
        if getattr(params, "prompt_logprobs", None):
            moved = 0.0 if (lora_request is None or self.mode == "lora_noop") else 0.25
            yield Out([65], True, "length", [None] + [{t: types.SimpleNamespace(logprob=-1.0 - moved)} for t in ids[1:]])
            return
        text = "".join(chr(i) for i in ids)
        q = text.rsplit("<|user|>", 1)[-1].split("<|", 1)[0]
        if "[tool]" in q:
            answer = '<tool_call>\n{"name": "wait", "arguments": {"reason": "' + ("adapter" if lora_request else "base") + '"}}\n</tool_call>'
        elif "[sampled]" in q:
            answer = "t=" + str(params.temperature) + " k=" + str(getattr(params, "top_k", None)) + " p=" + str(params.top_p) + " seed=" + str(params.seed)
        else:
            answer = "answer to " + q
        delay = 0.5 if "[slow]" in q else 30.0 if "[long]" in q else 0.0
        step = delay / len(answer)
        self.inflight += 1
        self.most = max(self.most, self.inflight)
        if "[slow]" in q:
            # Slow chats wait (5 s at most) for each other: on a busy machine
            # (the image's build) eight sent at once can reach the engine
            # more than an answer apart, and the count of chats at once
            # would say the machine's speed, not the door's.
            for _ in range(500):
                if self.inflight >= 8:
                    break
                await asyncio.sleep(0.01)
        made = []
        try:
            for c in answer:
                if step:
                    await asyncio.sleep(step)
                made.append(ord(c))
                yield Out(made, False)
            made.append(0)
            yield Out(made, True, "stop")
        except (asyncio.CancelledError, GeneratorExit):
            self.aborted.append(request_id)
            print("[stand-in] aborted " + request_id, file=sys.stderr, flush=True)
            raise
        finally:
            self.inflight -= 1
            print(f"[stand-in] at once {self.most}", file=sys.stderr, flush=True)


def api():
    return {"vllm": types.SimpleNamespace(__version__="0.0-stand-in"), "SamplingParams": SamplingParams, "TokensPrompt": TokensPrompt,
            "AsyncEngineArgs": AsyncEngineArgs, "LoRARequest": LoRARequest, "AsyncLLM": Engine}
'''

# The engine's process with the stand-ins, as the door starts it.
RUNNER = r'''
import asyncio, importlib.util, json, os, sys
sys.path.insert(0, os.environ["TRAIN_DIR"])
sys.path.insert(0, os.environ["FAKES_DIR"])
import engine_fakes as F
spec = json.load(open(sys.argv[1]))
s = importlib.util.spec_from_file_location("engine", os.path.join(os.environ["TRAIN_DIR"], "server", "engine.py"))
E = importlib.util.module_from_spec(s)
s.loader.exec_module(E)
E.proto_init()
raise SystemExit(asyncio.run(E.serve(spec, api=F.api(), hf=F.hf(os.environ.get("FAKE_ENGINE", "")))))
'''

_fakes_dir = tempfile.TemporaryDirectory()
FAKES_DIR = Path(_fakes_dir.name)
(FAKES_DIR / "engine_fakes.py").write_text(FAKES)
(FAKES_DIR / "engine_runner.py").write_text(RUNNER)
os.environ["FAKES_DIR"] = str(FAKES_DIR)
sys.path.insert(0, str(FAKES_DIR))
import engine_fakes as F  # noqa: E402

_spec = importlib.util.spec_from_file_location("engine", HERE.parent / "server" / "engine.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)


def spec_of(**kw) -> dict:
    s = {"model": "toy-1b", "method": "base", "path": "/models/toy", "base": {"id": "toy-1b", "path": "/models/toy"}, "thinking": False,
         "gpus": 1, "gpu_list": [{"name": "NVIDIA RTX PRO 6000", "memoryGb": 96}], "slots": 16, "eager": False, "context": None,
         "cache": "/tmp/engine-cache", "bytes": 1000, "safetensors_only": False, "tokenizer_from_base": False}
    s.update(kw)
    return s


def chat(content: str, **kw) -> dict:
    return {"messages": [{"role": "user", "content": content}], **kw}


class ServedTests(unittest.TestCase):
    """The engine process's own reading of a chat, without the door."""

    def setUp(self):
        os.environ.pop("FAKE_ENGINE", None)

    def served(self, mode: str = "", **kw):
        os.environ["FAKE_ENGINE"] = mode
        s = E.Served(spec_of(**kw), F.api(), F.hf(mode))
        s.start()
        return s

    def answer(self, s, req: dict, rid: str = "r1", cancelled=None) -> dict:
        return asyncio.run(s.answer(req, rid, cancelled if cancelled is not None else set()))

    def test_sampling_starts_from_the_models_own_settings(self):
        greedy = self.served()
        p = greedy.params(chat("x"), 64)
        self.assertEqual((p.temperature, p.top_k, p.top_p, p.repetition_penalty, p.max_tokens, p.detokenize, p.stop_token_ids), (0.0, 20, 0.8, 1.05, 64, False, [0, 7]),
                         "a model whose settings do not sample answers its likeliest word, as transformers' generate does")
        p = greedy.params(chat("x", temperature=0.4, top_p=0.5, seed=7), 64)
        self.assertEqual((p.temperature, p.top_p, p.seed), (0.4, 0.5, 7))
        sampled = self.served("sampling")
        self.assertEqual(sampled.params(chat("x"), 8).temperature, 0.7)
        self.assertEqual(sampled.params(chat("x", temperature=0), 8).temperature, 0.0)

    def test_an_answer_is_read_from_the_tokens_the_model_wrote(self):
        s = self.served()
        got = self.answer(s, chat("BTC is flat."))
        self.assertEqual(got["message"], {"role": "assistant", "content": "answer to BTC is flat."})
        self.assertEqual(got["finish_reason"], "stop")
        self.assertEqual(got["usage"]["prompt_tokens"], len("<|user|>BTC is flat.<|assistant|>"))
        self.assertEqual(got["usage"]["completion_tokens"], len("answer to BTC is flat.") + 1, "the end token counts, as transformers counts it")

    def test_how_the_prompt_ended_reaches_the_reader(self):
        # The prompt opened the thinking, closed it, or neither: the
        # engine's process reads the answer by it, as server/serve.py does.
        s = self.served()
        self.assertEqual(s.prompt(chat("x"))[1:3], (False, False))
        self.assertEqual(s.prompt(chat("x", thinking=True))[1:3], (True, False))
        # Neither: words before a close read as a thinking, as always.
        got = self.answer(s, chat("a </think> b"))
        self.assertEqual((got["message"]["content"], got["message"].get("reasoning_content")), ("b", "answer to a"))
        # The prompt itself ended with the close: a close in the words is words.
        closing = self.served("closes")
        self.assertEqual(closing.prompt(chat("x"))[1:3], (False, True))
        got = self.answer(closing, chat("a </think> b"))
        self.assertEqual(got["message"], {"role": "assistant", "content": "answer to a </think> b"})

    def test_a_model_that_ships_no_chat_template_is_written_by_the_doors_own(self):
        # A model whose config names a type the door carries a template
        # for (DeepSeek V4): served, and said; any other with none is not.
        import tempfile
        with self.assertRaises(E.NotServed):
            self.served("no_template")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({"model_type": "deepseek_v4"}))
            s = self.served("no_template", path=tmp, base={"id": "toy-1b", "path": tmp})
            self.assertEqual(s.ours, "deepseek_v4")
            self.assertIn("tool_calls", s.tokenizer.chat_template)
            self.assertEqual(self.answer(s, chat("BTC is flat."))["message"]["content"], "answer to BTC is flat.")
        self.assertIsNone(self.served().ours, "a model with its own template keeps its own")

    def test_a_tool_call_is_read_by_the_doors_own_reader(self):
        s = self.served()
        got = self.answer(s, chat("[tool] what now?", tools=[WAIT]))
        self.assertEqual(got["finish_reason"], "tool_calls")
        call = got["message"]["tool_calls"][0]["function"]
        self.assertEqual((call["name"], json.loads(call["arguments"])), ("wait", {"reason": "base"}))
        self.assertIsNone(got["message"]["content"])

    def test_a_chat_longer_than_the_context_is_refused_before_the_engine(self):
        s = self.served()
        with self.assertRaises(Exception) as caught:
            self.answer(s, chat("x" * 4000, max_tokens=512))
        self.assertEqual(getattr(caught.exception, "code", None), "too_long")
        self.assertIn("4096 at most", str(caught.exception))

    def test_an_answer_ends_at_its_time_limit_with_what_it_wrote(self):
        s = self.served()
        started = time.time()
        got = self.answer(s, chat("[long] think it through", max_seconds=0.6))
        self.assertLess(time.time() - started, 3)
        self.assertEqual(got["finish_reason"], "length")
        self.assertTrue("answer to [long] think it through".startswith(got["message"]["content"] or ""), got)
        self.assertEqual(s.engine.aborted, ["r1"], "the engine stops the request at the limit")

    def test_a_chat_stopped_before_it_runs_is_never_asked(self):
        s = self.served()
        with self.assertRaises(E.Cancelled):
            self.answer(s, chat("x"), cancelled={"r1"})
        self.assertEqual(s.engine.most, 0)

    def test_a_context_that_does_not_fit_is_lowered_once_to_what_fits(self):
        s = self.served("small")
        self.assertEqual((s.context, s.engine.args.max_model_len), (4096, 4096))

    def test_an_owners_context_and_eager_reach_the_engine(self):
        s = self.served(context=2048, eager=True)
        self.assertEqual((s.engine.args.max_model_len, s.engine.args.enforce_eager, s.engine.args.quantization), (2048, True, ""))
        s = self.served(quantize="fp8")
        self.assertEqual(s.engine.args.quantization, "fp8", "the weights read at 8 bits")
        s = self.served(context=1 << 20)
        self.assertEqual(s.engine.args.max_model_len, 4096, "never more than the model reads")

    def test_an_adapter_is_served_on_its_base_and_checked(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "adapter_config.json").write_text(json.dumps({"r": 24, "rank_pattern": {"q_proj": 40}}))
        s = self.served(method="lora", path=str(folder))
        self.assertEqual((s.engine.args.enable_lora, s.engine.args.max_lora_rank), (True, 64), "room for its largest rank")
        self.assertEqual((s.engine.args.model, s.engine.args.tokenizer), ("/models/toy", "/models/toy"), "vLLM reads the base's folder, which holds a config, never the adapter's")
        asyncio.run(s.check_adapter())
        got = self.answer(s, chat("[tool] now?", tools=[WAIT]))
        self.assertEqual(json.loads(got["message"]["tool_calls"][0]["function"]["arguments"]), {"reason": "adapter"})
        got = self.answer(s, chat("[tool] now?", tools=[WAIT], adapter=False))
        self.assertEqual(json.loads(got["message"]["tool_calls"][0]["function"]["arguments"]), {"reason": "base"})

    def test_an_adapter_trained_on_a_model_trained_in_full_is_served_on_that_models_weights(self):
        # The door names their folder ("weights"): the engine loads the model
        # from it, with the adapter from its own, and never the base's.
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "adapter_config.json").write_text(json.dumps({"r": 16}))
            s = self.served(method="lora", path=tmp, weights="/models/kept/weights", on="m_" + "a" * 20)
            self.assertEqual((s.weights, s.engine.args.model, s.engine.args.tokenizer, s.lora.lora_path), ("/models/kept/weights", "/models/kept/weights", "/models/kept/weights", tmp))
            # Renters' chats are written with the base model's tokenizer still.
            s = self.served(method="lora", path=tmp, weights="/models/kept/weights", tokenizer_from_base=True)
            self.assertEqual((s.weights, s.tokenizer_source), ("/models/kept/weights", "/models/toy"))

    def test_an_adapter_the_engine_did_not_apply_is_never_served_as_its_base(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "adapter_config.json").write_text(json.dumps({"r": 16}))
        s = self.served("lora_noop", method="lora", path=str(folder))
        with self.assertRaises(E.NotServed) as caught:
            asyncio.run(s.check_adapter())
        self.assertIn("did not apply the adapter", str(caught.exception))

    def test_an_adapter_with_fused_experts_is_read_in_the_mixed_format(self):
        # PEFT trains GLM-4.5 Air's routed experts as one fused weight; vLLM
        # reads such an adapter only in its mixed format (proof 1a of Train
        # your AI session 22). One without them is served as before.
        def adapter(keys) -> str:
            folder = Path(tempfile.mkdtemp())
            (folder / "adapter_config.json").write_text(json.dumps({"r": 16}))
            header = json.dumps({k: {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]} for k in keys}).encode()
            (folder / "adapter_model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 4)
            return str(folder)
        fused = adapter(["base_model.model.model.layers.1.mlp.experts.lora_A.weight", "base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight"])
        plain = adapter(["base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight", "base_model.model.model.layers.1.mlp.experts.3.up_proj.lora_A.weight"])
        s = self.served(method="lora", path=fused)
        self.assertEqual((s.engine.args.enable_mixed_moe_lora_format, s.lora.is_3d_lora_weight), (True, True), "the engine's format and the request's flag, both")
        s = self.served(method="lora", path=plain)
        self.assertEqual((s.engine.args.enable_mixed_moe_lora_format, s.lora.is_3d_lora_weight), (False, False))

    def test_an_adapter_on_a_mixture_at_4_bits_names_its_layers_to_the_engine(self):
        # Session 28: vLLM wraps a mixture's experts for adapters, and its
        # wrapper takes no 4-bit layer ("Old-style modular kernel not
        # supported"); the adapter's own layers are named instead, so the
        # experts it leaves alone stay as the image's loader made them. The
        # names come from the weights the adapter holds, by their last part:
        # PEFT's own list can end a name with a dotted part vLLM does not
        # match, and vLLM drops a layer's weights it did not wrap (the
        # review's finding 4).
        def adapter(keys, **cfg) -> str:
            folder = Path(tempfile.mkdtemp())
            (folder / "adapter_config.json").write_text(json.dumps({"r": 16, "target_modules": ["self_attn.q_proj", "mlp.gate_proj"], **cfg}))
            header = json.dumps({k: {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]} for k in keys}).encode()
            (folder / "adapter_model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 4)
            return str(folder)
        keys = ["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                "base_model.model.model.layers.1.linear_attn.in_proj_qkv.lora_A.weight", "base_model.model.model.layers.1.mlp.shared_expert.gate_proj.lora_B.weight"]
        # Whether the experts are 4 bits is the door's decision, in the spec
        # (the review's second pass: a model's own config can name experts
        # it has none of, a dense Nemotron-H trained in full).
        s = self.served("mixture", method="lora", quantize="4bit", experts_four=True, path=adapter(keys))
        self.assertEqual((s.engine.args.quantization, s.engine.args.lora_target_modules), ("bitsandbytes", ["gate_proj", "in_proj_qkv", "q_proj"]))
        # The experts' format reaches the engine's loader in every process it
        # starts: the spec's, else train-v0.19.0's "layer".
        self.assertEqual(s.engine.args.model_loader_extra_config, {"agentgates_experts_format": "layer"})
        block = self.served("mixture", method="lora", quantize="4bit", experts_four=True, experts_format="block", path=adapter(keys))
        self.assertEqual(block.engine.args.model_loader_extra_config, {"agentgates_experts_format": "block"})
        # Where the door did not decide so (full width, a dense model, or a
        # mixture it does not read at 4 bits), nothing is named, as before.
        self.assertIsNone(self.served("mixture", method="lora", path=adapter(keys)).engine.args.lora_target_modules)
        self.assertIsNone(self.served("mixture", method="lora", quantize="4bit", path=adapter(keys)).engine.args.lora_target_modules)
        # An adapter that trains the experts themselves, or holds no layer's
        # weights: not the engine's on 4-bit experts.
        for folder in (adapter(keys, target_parameters=["experts.gate_up_proj"]), adapter(keys[:1] + ["base_model.model.model.layers.1.mlp.experts.lora_A.weight"]),
                       adapter([])):
            with self.assertRaises(E.NotServed) as caught:
                self.served("mixture", method="lora", quantize="4bit", experts_four=True, path=folder)
            self.assertIn("leaves the experts alone", str(caught.exception))

    def test_a_rank_beyond_the_engines_room_is_said(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "adapter_config.json").write_text(json.dumps({"r": 1024}))
        with self.assertRaises(E.NotServed):
            self.served(method="lora", path=str(folder))

    def test_a_model_is_shared_across_the_fewest_gpus_that_hold_it(self):
        eight = [{"name": "H200", "memoryGb": 141}] * 8
        self.assertEqual(E.gpus_for({"gpu_list": eight}, 64, 60e9), 1)
        self.assertEqual(E.gpus_for({"gpu_list": eight}, 64, 300e9), 4)
        self.assertEqual(E.gpus_for({"gpu_list": eight}, 64, 1500e9), 8)
        self.assertEqual(E.gpus_for({"gpu_list": eight}, 12, 300e9), 4, "a number that divides its heads")
        self.assertEqual(E.gpus_for({"gpu_list": eight[:1]}, 64, 300e9), 1)


class EngineDoorCase(ServeCase):
    """The door with the engine's process (stand-ins inside) and the
    transformers process's stand-in beside it."""

    def setUp(self):
        os.environ.pop("FAKE_ENGINE", None)
        super().setUp()
        self.door.serving.engine = [sys.executable, str(FAKES_DIR / "engine_runner.py")]

    def tearDown(self):
        os.environ.pop("FAKE_ENGINE", None)
        super().tearDown()

    def ask_many(self, n: int, content: str) -> tuple[float, list]:
        got: list = [None] * n

        def ask(i: int) -> None:
            got[i] = self.chat({"messages": [{"role": "user", "content": f"{content} #{i}"}], "max_tokens": 64})

        started = time.time()
        threads = [threading.Thread(target=ask, args=(i,)) for i in range(n)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(30)
        return time.time() - started, got


class EngineDoorTests(EngineDoorCase):
    def test_the_engine_serves_by_default_and_answers_chats_at_once(self):
        status, body = self.post("/serve", {"model": "toy-1b"})
        self.assertEqual(status, 202, body)
        self.assertEqual(body["serving"]["asked"], {"engine": "auto", "eager": False, "context": None})
        s = self.wait_serving()
        self.assertEqual((s["state"], s["engine"], s["slots"], s["engineWhy"]), ("ready", "vllm 0.0-stand-in", 16, None), s)
        took, got = self.ask_many(8, "[slow] BTC?")
        for i, (status, answer) in enumerate(got):
            self.assertEqual(status, 200, answer)
            self.assertEqual(answer["choices"][0]["message"]["content"], f"answer to [slow] BTC? #{i}", "each answer goes to its own chat")
        self.assertLess(took, 3.5, "eight half-second answers at once, not one after another (4 s and more)")
        self.assertEqual(self.door.serving.line.waiting(), 0)
        s = self.serving()
        self.assertEqual(s["answered"], 8)
        self.assertIn("at once 8", self.call("GET", "/serve/logs?from=0&max=1000000")[1]["text"])

    def test_a_chat_whose_caller_left_is_stopped_in_the_engine_and_frees_its_place(self):
        self.post("/serve", {"model": "toy-1b"})
        self.wait_serving()
        conn = self.open_chat({"messages": [{"role": "user", "content": "[long] think"}]})
        self.wait_until(lambda: self.log_count("[stand-in] at once") >= 0 and self.door.serving.line.waiting() == 1, what="the chat's turn")
        time.sleep(0.5)
        conn.close()
        self.wait_until(lambda: self.log_count("[stand-in] aborted") == 1, timeout=8, what="the engine's stop")
        self.wait_until(lambda: self.door.serving.line.waiting() == 0, timeout=5, what="its place handed on")
        self.assertEqual(self.serving()["left"], 1)
        status, answer = self.chat({"messages": [{"role": "user", "content": "still there?"}]})
        self.assertEqual((status, answer["choices"][0]["message"]["content"]), (200, "answer to still there?"))

    def test_a_model_the_engine_cannot_load_is_served_with_transformers_and_says_why(self):
        os.environ["FAKE_ENGINE"] = "fail"
        self.post("/serve", {"model": "toy-1b"})
        s = self.wait_serving()
        self.assertEqual((s["state"], s["slots"]), ("ready", 1), s)
        self.assertTrue(s["engine"].startswith("transformers") or s["engine"] == "transformers", s)
        self.assertIn("a stand-in engine that cannot load this model", s["engineWhy"])
        status, answer = self.chat({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((status, answer["choices"][0]["message"]["content"]), (200, "plain words: hi"))

    def test_the_engine_alone_that_cannot_load_fails_in_words(self):
        os.environ["FAKE_ENGINE"] = "fail"
        status, _ = self.post("/serve", {"model": "toy-1b", "engine": "vllm"})
        self.assertEqual(status, 202)
        s = self.wait_serving()
        self.assertEqual((s["state"], s["code"]), ("failed", "load_failed"), s)
        self.assertIn("a stand-in engine that cannot load this model", s["why"])

    def test_transformers_when_asked(self):
        self.post("/serve", {"model": "toy-1b", "engine": "transformers"})
        s = self.wait_serving()
        self.assertEqual((s["state"], s["slots"], s["engineWhy"]), ("ready", 1, "transformers was asked for"), s)
        self.assertNotIn("[stand-in] args", self.call("GET", "/serve/logs?from=0&max=1000000")[1]["text"])

    def test_engine_settings_are_checked_and_reach_the_engine(self):
        for bad in ({"engine": "tgi"}, {"eager": "yes"}, {"context": 100}, {"context": True}, {"quantize": "int4"}, {"quantize": "fp8", "engine": "transformers"}):
            status, body = self.post("/serve", {"model": "toy-1b", **bad})
            self.assertEqual((status, body["code"]), (400, "bad_engine"), bad)
        self.post("/serve", {"model": "toy-1b", "eager": True, "context": 8192})
        s = self.wait_serving()
        self.assertEqual(s["asked"], {"engine": "auto", "eager": True, "context": 8192})
        logs = self.call("GET", "/serve/logs?from=0&max=1000000")[1]["text"]
        self.assertIn('"enforce_eager": true', logs)
        self.assertIn('"max_model_len": 4096', logs, "never more than the model reads")
        status, body = self.post("/serve", {"model": "toy-1b", "eager": True, "context": 8192})
        self.assertEqual(status, 202, "the same ask again is the same serving")
        status, body = self.post("/serve", {"model": "toy-1b"})
        self.assertEqual((status, body["code"]), (409, "serving"), "another ask while it is served")

    def test_an_adapter_the_engine_does_not_apply_is_served_by_transformers(self):
        os.environ["FAKE_ENGINE"] = "lora_noop"
        job = self.done_job()
        self.post("/serve", {"model": job})
        s = self.wait_serving()
        self.assertEqual((s["state"], s["slots"]), ("ready", 1), s)
        self.assertIn("did not apply the adapter", s["engineWhy"])

    def test_an_adapter_the_engine_applies_is_served_by_it(self):
        job = self.done_job()
        self.post("/serve", {"model": job})
        s = self.wait_serving()
        self.assertEqual((s["state"], s["engine"], s["slots"]), ("ready", "vllm 0.0-stand-in", 16), s)
        status, answer = self.chat({"messages": [{"role": "user", "content": "[tool] now?"}], "tools": [WAIT, OPEN]})
        self.assertEqual(json.loads(answer["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]), {"reason": "adapter"})


class MixtureCase(EngineDoorCase):
    def setUp(self):
        super().setUp()
        catalog = json.loads(self.catalog.read_text())
        catalog["models"][0]["moe"] = True
        self.catalog.write_text(json.dumps(catalog))
        self.door.models.catalog = catalog


class MixtureTests(MixtureCase):
    def test_an_adapter_on_a_mixture_of_experts_is_served_by_the_engine(self):
        # Proven on a GPU (Train your AI session 20, proof 3d): the engine
        # applies the trainer's adapter on a mixture of experts.
        job = self.done_job()
        status, body = self.post("/serve", {"model": job})
        self.assertEqual(status, 202, body)
        s = self.wait_serving()
        self.assertEqual((s["state"], s["slots"], s.get("engineWhy")), ("ready", 16, None), s)

    def test_a_mixture_of_experts_base_is_served_by_the_engine(self):
        self.post("/serve", {"model": "toy-1b"})
        s = self.wait_serving()
        self.assertEqual((s["state"], s["slots"]), ("ready", 16), s)


class QuantizeTests(EngineDoorCase):
    def test_eight_bit_weights_reach_the_engine_and_name_themselves_in_the_fingerprint(self):
        self.post("/serve", {"model": "toy-1b"})
        whole = self.wait_serving()["identity"]
        self.call("DELETE", "/serve")
        status, body = self.post("/serve", {"model": "toy-1b", "quantize": "fp8"})
        self.assertEqual(status, 202, body)
        s = self.wait_serving()
        self.assertEqual((s["state"], s["asked"].get("quantize")), ("ready", "fp8"), s)
        self.assertNotEqual(s["identity"], whole, "a listing sees the weights read at 8 bits")
        self.assertIn('"quantization": "fp8"', self.call("GET", "/serve/logs?from=0&max=1000000")[1]["text"])

    def test_four_bit_weights_are_read_by_the_engine_and_by_transformers_when_asked(self):
        # The engine reads weights at 4 bits through vLLM's own bitsandbytes
        # plugin (train 0.15.0 on), many chats at once; transformers reads
        # them so when asked for, one chat at a time.
        self.post("/serve", {"model": "toy-1b"})
        whole = self.wait_serving()["identity"]
        self.call("DELETE", "/serve")
        for engine in ("auto", "vllm"):
            status, body = self.post("/serve", {"model": "toy-1b", "quantize": "4bit", "engine": engine})
            self.assertEqual(status, 202, body)
            s = self.wait_serving()
            self.assertEqual((s["state"], s["asked"].get("quantize")), ("ready", "4bit"), s)
            self.assertTrue(s["engine"].startswith("vllm") and s["slots"] > 1, s)
            self.assertIsNone(s["engineWhy"], s)
            self.assertNotEqual(s["identity"], whole, "a listing sees the weights read at 4 bits")
            self.assertIn('"quantization": "bitsandbytes"', self.call("GET", "/serve/logs?from=0&max=1000000")[1]["text"])
            self.call("DELETE", "/serve")
        status, body = self.post("/serve", {"model": "toy-1b", "quantize": "4bit", "engine": "transformers"})
        self.assertEqual(status, 202, body)
        s = self.wait_serving()
        self.assertEqual((s["state"], s["slots"], s["asked"].get("quantize")), ("ready", 1, "4bit"), s)
        self.call("DELETE", "/serve")
        # A mixture of experts at 4 bits is transformers' (its experts stay at
        # full width there, which the engine's 4 bits do not keep): said, and
        # the engine alone refused in words before anything loads.
        catalog = json.loads(self.catalog.read_text())
        catalog["models"][0]["moe"] = True
        self.door.models.catalog = catalog
        status, body = self.post("/serve", {"model": "toy-1b", "quantize": "4bit", "engine": "vllm"})
        self.assertEqual((status, body["code"]), (409, "engine_refused"), body)
        self.assertIn("does not read this model at 4 bits", body["error"])
        status, body = self.post("/serve", {"model": "toy-1b", "quantize": "4bit"})
        self.assertEqual(status, 202, body)
        s = self.wait_serving()
        self.assertEqual((s["state"], s["slots"]), ("ready", 1), s)
        self.assertTrue(s["engine"].startswith("transformers") and "does not read this model at 4 bits" in s["engineWhy"], s)
        self.call("DELETE", "/serve")
        # A mixture whose experts the image reads at 4 bits (its type in
        # architectures.json's fourBitExperts, session 28): the engine's,
        # many chats at once.
        catalog["models"][0].update(model_type="qwen3_5_moe", experts=8, expert_width=64, hidden=128)
        self.door.models.catalog = catalog
        status, body = self.post("/serve", {"model": "toy-1b", "quantize": "4bit", "engine": "vllm"})
        self.assertEqual(status, 202, body)
        s = self.wait_serving()
        self.assertTrue(s["engine"].startswith("vllm") and s["slots"] > 1, s)
        self.assertIs(json.loads(self.door.serving.spec_path.read_text())["experts_four"], True, "the door's decision, in the spec")
        self.call("DELETE", "/serve")
        # One whose layer's experts tensor is beyond what bitsandbytes counts
        # in one call: its experts are read at 4 bits in the "block" format
        # (Train your AI session 30), by transformers, which reads them back
        # in runs of whole experts; the engine reads a layer back in one call
        # and is not asked, in words.
        catalog["models"][0].update(experts=256, expert_width=2048, hidden=4096)
        status, body = self.post("/serve", {"model": "toy-1b", "quantize": "4bit"})
        self.assertEqual(status, 202, body)
        s = self.wait_serving()
        spec = json.loads(self.door.serving.spec_path.read_text())
        self.assertEqual((spec["experts_four"], spec["experts_format"], spec["experts_alone"]), (True, "block", False))
        self.assertTrue(s["engine"].startswith("transformers") and "back in one call" in s["engineWhy"], s)
        self.call("DELETE", "/serve")
        # One whose single expert is beyond that count: not at 4 bits.
        catalog["models"][0].update(expert_width=2**18)
        status, body = self.post("/serve", {"model": "toy-1b", "quantize": "4bit"})
        self.assertEqual(status, 202, body)
        s = self.wait_serving()
        self.assertIs(json.loads(self.door.serving.spec_path.read_text())["experts_four"], False)
        self.assertTrue(s["engine"].startswith("transformers"), s)
        self.call("DELETE", "/serve")
        for k in ("model_type", "experts", "expert_width", "hidden"):
            catalog["models"][0].pop(k)
        # A dense model one GPU does not hold at 4 bits: transformers', which
        # reads it across the GPUs.
        catalog["models"][0]["moe"] = False
        catalog["models"][0]["params"] = 27_000_000_000
        self.door.models.catalog = catalog
        self.door.serving.gpus = [{"name": "NVIDIA RTX A2000", "memoryGb": 12}, {"name": "NVIDIA RTX A2000", "memoryGb": 12}]
        status, body = self.post("/serve", {"model": "toy-1b", "quantize": "4bit"})
        self.assertEqual(status, 202, body)
        s = self.wait_serving()
        self.assertTrue(s["engine"].startswith("transformers") and "one GPU" in s["engineWhy"], s)

    def test_a_model_its_gpus_hold_only_at_4_bits_is_read_so_with_nothing_asked(self):
        # 27 billion parameters on one 24 GB card: about 59 GB at full width,
        # about 18 at 4 bits (the second model's review of session 21,
        # finding 6: a model trained at 4 bits is served on its card).
        catalog = json.loads(self.catalog.read_text())
        catalog["models"][0]["params"] = 27_000_000_000
        self.door.models.catalog = catalog
        self.door.serving.gpus = [{"name": "NVIDIA GeForce RTX 4090", "memoryGb": 24}]
        status, body = self.post("/serve", {"model": "toy-1b"})
        self.assertEqual(status, 202, body)
        s = self.wait_serving()
        self.assertEqual((s["state"], s.get("bits")), ("ready", 4), s)
        self.assertTrue(s["engine"].startswith("vllm") and s["slots"] > 1, "read at 4 bits by the engine, many chats at once")
        self.assertNotIn("quantize", s["asked"], "what the owner asked stays as asked")
        # The same ask again is the same serving (rent out asks nothing).
        status, body = self.post("/serve", {"model": "toy-1b"})
        self.assertEqual(status, 202, body)
        # A mixture of experts is never read at 4 bits, but one whose
        # experts the image reads at 4 bits (session 28).
        self.call("DELETE", "/serve")
        catalog["models"][0]["moe"] = True
        self.post("/serve", {"model": "toy-1b"})
        s = self.wait_serving()
        self.assertIsNone(s.get("bits"), s)
        self.call("DELETE", "/serve")
        catalog["models"][0].update(model_type="qwen3_5_moe", experts=8, expert_width=64, hidden=128)
        self.post("/serve", {"model": "toy-1b"})
        s = self.wait_serving()
        self.assertEqual((s["state"], s.get("bits")), ("ready", 4), s)


if __name__ == "__main__":
    unittest.main()
