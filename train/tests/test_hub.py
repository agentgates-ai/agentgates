"""Any open model on Hugging Face (door/hub.py), the fetch of a large file in
pieces (door/models.py), and how a model is spread across GPUs to train.

    python3 -I tests/test_hub.py

No network: Hugging Face's API is a stand-in, and a file in pieces comes from
a server on this computer's loopback.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from door import hub  # noqa: E402
from door import models as M  # noqa: E402

REPO = "acme/Tiny-Chat-8B"
REV = "c" * 40
CONFIG = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "num_hidden_layers": 36}
LICENSE = b"Apache License\n                           Version 2.0, January 2004\n"
WEIGHTS = b"\x02" * 4096


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def api_info(**over) -> dict:
    cfg = json.dumps(CONFIG).encode()
    info = {
        "id": REPO, "sha": REV, "private": False, "gated": False,
        "cardData": {"license": "apache-2.0"},
        "safetensors": {"total": 8_190_735_360},
        "siblings": [
            {"rfilename": "config.json", "size": len(cfg), "blobId": blob(cfg)},
            {"rfilename": "LICENSE", "size": len(LICENSE), "blobId": blob(LICENSE)},
            {"rfilename": "tokenizer.json", "size": 2, "blobId": blob(b"{}")},
            {"rfilename": "model-00001-of-00001.safetensors", "size": len(WEIGHTS), "lfs": {"sha256": hashlib.sha256(WEIGHTS).hexdigest(), "size": len(WEIGHTS)}},
            {"rfilename": "model.safetensors.index.json", "size": 2, "blobId": blob(b"{}")},
            {"rfilename": "original/consolidated.00.pth", "size": 9, "lfs": {"sha256": "0" * 64, "size": 9}},
            {"rfilename": "modeling_tiny.py", "size": 3, "blobId": blob(b"x=1")},
            {"rfilename": "../escape.json", "size": 2, "blobId": blob(b"{}")},
            # The door's own records are hidden files: a repository's are never fetched.
            {"rfilename": ".entry.json", "size": 2, "blobId": blob(b"{}")},
            {"rfilename": ".state.json", "size": 2, "blobId": blob(b"{}")},
            {"rfilename": "notes/a file with spaces.json", "size": 2, "blobId": blob(b"{}")},
        ],
    }
    info.update(over)
    return info


def without_tokenizer(*instead: str) -> dict:
    """The repository with these files in its tokenizer.json's place."""
    kept = [s for s in api_info()["siblings"] if s["rfilename"] != "tokenizer.json"]
    return api_info(siblings=kept + [{"rfilename": name, "size": 2, "blobId": blob(b"{}")} for name in instead])


def hub_get(info: dict | None = None, config: dict | None = None):
    def get(url: str, binary: bool = False):
        if "/api/models/" in url:
            return info if info is not None else api_info()
        if url.endswith("/config.json"):
            return config if config is not None else CONFIG
        if url.endswith("/LICENSE"):
            return LICENSE
        return None
    return get


class HubTests(unittest.TestCase):
    def test_a_name_is_a_repository_and_one_revision(self):
        self.assertEqual(hub.parse_ref(f"{REPO}@{REV}"), (REPO, REV))
        for bad in (REPO, f"{REPO}@main", f"{REPO}@{REV[:12]}", f"../x/y@{REV}", f"a/../b@{REV}", f"/abs@{REV}", f"a/b/c@{REV}", None, 7):
            self.assertIsNone(hub.parse_ref(bad), bad)
        self.assertEqual(hub.folder_name(REPO, REV), f"hf--acme--Tiny-Chat-8B--{REV}")
        for bad in ("../x.safetensors", "a/../b.json", ".entry.json", "sub/.state.json", "a b.json", "café.json", "x\\y.json", ""):
            self.assertFalse(hub.safe_name(bad) and hub.kept(bad), bad)
        self.assertTrue(hub.safe_name("model-00001-of-00004.safetensors") and hub.safe_name("sub/tokenizer.json"))

    def test_its_entry_names_every_file_by_its_hash_and_its_license_as_read(self):
        e = hub.read_entry(REPO, REV, get=hub_get())
        names = [f["name"] for f in e["files"]]
        self.assertEqual(names, ["LICENSE", "config.json", "model-00001-of-00001.safetensors", "model.safetensors.index.json", "tokenizer.json"])
        weights = next(f for f in e["files"] if f["name"].endswith(".safetensors"))
        self.assertEqual(weights["sha256"], hashlib.sha256(WEIGHTS).hexdigest())
        self.assertEqual(e["license"], {"spdx": "apache-2.0", "file": "LICENSE", "first_line": "Apache License"})
        self.assertEqual((e["id"], e["architecture"], e["layers"], e["moe"], e["trains"], e["engine"], e["engineAdapters"]),
                         (f"{REPO}@{REV}", "Qwen3ForCausalLM", 36, False, True, True, True))
        self.assertEqual(hub.train_bytes(e), 8_190_735_360 * 2)

    def test_a_license_is_shown_and_never_refused(self):
        e = hub.read_entry(REPO, REV, get=hub_get(api_info(cardData={"license": "other"})))
        self.assertEqual(e["license"]["spdx"], "other")

    def test_what_a_machine_cannot_fetch_or_train_is_refused_in_words(self):
        cases = [
            (api_info(gated="manual"), None, "gated_model", "accept its terms"),
            (api_info(private=True), None, "private_model", "private"),
            (api_info(sha="d" * 40), None, "hub_mismatch", "revision"),
            (api_info(siblings=[s for s in api_info()["siblings"] if not s["rfilename"].endswith(".safetensors")]), None, "no_safetensors", "safetensors"),
            (None, {"architectures": ["KimiK31ForConditionalGeneration"], "model_type": "kimi_k3"}, "needs_maker_code", "code from the model's own repository"),
            # A class transformers knows and a kind of its maker's own (Kimi K2): the trainer opens a model by its kind.
            (None, {"architectures": ["DeepseekV3ForCausalLM"], "model_type": "kimi_k2"}, "needs_maker_code", "of the kind 'kimi_k2'"),
            (None, {"architectures": ["LongcatFlashForCausalLM"]}, "needs_maker_code", "of the kind 'None'"),
            # A tokenizer in a file the trainer has no reader for (Qwen4 35B-A3B), and none at all.
            (without_tokenizer("tokenizer_config.json", "tiktoken.model"), None, "no_tokenizer", "in tiktoken.model alone"),
            (without_tokenizer("tokenizer_config.json", "tokenizer.model"), None, "no_tokenizer", "in tokenizer.model alone"),
            (without_tokenizer("tokenizer_config.json", "vocab.json"), None, "no_tokenizer", "no tokenizer at its root"),
            (without_tokenizer("tokenizer-compat/tokenizer.json"), None, "no_tokenizer", "no tokenizer at its root"),
            # Weights under names transformers does not look for.
            (api_info(siblings=[s for s in api_info()["siblings"] if s["rfilename"] != "model.safetensors.index.json"]), None, "no_safetensors", "does not look for"),
            # A library the image does not hold (Gemma 3n's image part needs timm; session 22).
            (None, {"architectures": ["Gemma3nForConditionalGeneration"], "model_type": "gemma3n"}, "needs_library", "timm library"),
            # Kept at 4 bits in a form the trainer does not open (no bitsandbytes, AWQ or GPTQ in the image).
            (None, {**CONFIG, "quantization_config": {"quant_method": "bitsandbytes"}}, "quantized_model", "does not open"),
            (None, {**CONFIG, "quantization_config": {"quant_method": "awq"}}, "quantized_model", "does not open"),
            # Packed, and no method named: MLX's, NVIDIA's, and by the Hub's count of number types.
            (None, {**CONFIG, "quantization": {"group_size": 64, "bits": 4}}, "quantized_model", "packed for Apple computers (MLX)"),
            (api_info(siblings=api_info()["siblings"] + [{"rfilename": "hf_quant_config.json", "size": 2, "blobId": blob(b"{}")}]), None, "quantized_model", "NVIDIA's own engine"),
            (api_info(safetensors={"total": 1000, "parameters": {"F32": 1, "BF16": 157, "F8_E4M3": 842}}), None, "quantized_model", "packed as F8_E4M3 numbers"),
            (api_info(safetensors={"total": 1000, "parameters": {"U32": 980, "BF16": 20}}), None, "quantized_model", "packed as U32 numbers"),
            (api_info(safetensors={"total": 1000, "parameters": {"U8": 826, "BF16": 174}}), None, "quantized_model", "packed as U8 numbers"),
            # A weight file under a name the machine does not fetch.
            (api_info(siblings=api_info()["siblings"] + [{"rfilename": "bad name.safetensors", "size": 4, "lfs": {"sha256": "0" * 64, "size": 4}}]), None, "bad_file_name", "does not fetch"),
        ]
        for info, config, code, words in cases:
            with self.assertRaises(hub.HubError) as ctx:
                hub.read_entry(REPO, REV, get=hub_get(info, config))
            self.assertEqual(ctx.exception.code, code)
            self.assertIn(words, str(ctx.exception))
        with self.assertRaises(hub.HubError) as ctx:
            hub.read_entry(REPO, REV, get=lambda url, binary=False: None)
        self.assertEqual(ctx.exception.code, "unknown_base")
        # One whose config names its own weights file (Mistral Large 4).
        self.assertTrue(hub.read_entry(REPO, REV, get=hub_get(api_info(siblings=[s for s in api_info()["siblings"] if s["rfilename"] != "model.safetensors.index.json"]),
                                                             {**CONFIG, "transformers_weights": "consolidated.safetensors.index.json"}))["trains"])
        # Old attention masks kept as bytes, and an 8-bit form its config names, are no packing.
        for types, config in (({"F16": 737, "U8": 263}, None), ({"BF16": 98, "BOOL": 2, "I64": 1}, None), ({"BF16": 6, "F8_E4M3": 994}, {**CONFIG, "quantization_config": {"quant_method": "fp8"}})):
            self.assertTrue(hub.read_entry(REPO, REV, get=hub_get(api_info(safetensors={"total": 1000, "parameters": types}), config))["trains"], types)
        # Word lists transformers builds a tokenizer from by itself.
        for files in (("vocab.json", "merges.txt"), ("vocab.txt",)):
            self.assertTrue(hub.read_entry(REPO, REV, get=hub_get(without_tokenizer(*files)))["trains"])

    def test_the_image_lists_what_its_libraries_train_and_serve(self):
        a = hub.architectures()
        for arch in ("Qwen3ForCausalLM", "Qwen3_5ForConditionalGeneration", "Qwen3MoeForCausalLM", "LlamaForCausalLM", "Glm4MoeForCausalLM"):
            self.assertIn(arch, a["trains"], arch)
            self.assertTrue(a["serves"][arch]["adapters"], arch)
        # Inkling's two dense layers of 66, under its own name for them.
        self.assertEqual(hub.moe_layers_of({"model_type": "inkling_mm_model", "text_config": {"num_hidden_layers": 66, "dense_mlp_idx": 2}}), 64)
        for kind in ("qwen3", "qwen3_5_moe", "deepseek_v3", "deepseek_v4", "glm5_next", "glm_moe_dsa", "gpt_oss", "llama"):
            self.assertIn(kind, a["kinds"])
        # The research's two (2026-12-17): DeepSeek V4.1 serves with adapters
        # and trains with no open tool; Kimi K3.1 neither.
        self.assertNotIn("DeepseekV41ForCausalLM", a["trains"])
        self.assertTrue(a["serves"]["DeepseekV41ForCausalLM"]["adapters"])
        self.assertNotIn("KimiK31ForConditionalGeneration", a["trains"])
        self.assertFalse(a["serves"]["KimiK31ForConditionalGeneration"]["adapters"])

    def test_how_a_model_trains_on_a_machines_gpus(self):
        def entry(billions: float, layers: int = 64, quantized=None, params=True, spreads=True) -> dict:
            n = int(billions * 1e9)
            return {"params": n if params else None, "weights_bytes": n * (1 if quantized else 2), "quantized": quantized, "layers": layers, "spreads": spreads}
        self.assertEqual(hub.plan_for(entry(27), [96])["parallel"], "one")
        self.assertIsNone(hub.plan_for(entry(27), [24, 24], bits=16))
        # Where nothing at full width fits, an adapter on the weights read at
        # 4 bits, on one GPU (Train your AI session 21).
        self.assertEqual(hub.plan_for(entry(27), [24, 24]), {"parallel": "one", "gpus": 1, "bits": 4, "perGpuGb": 20.2, "tokens": 1024})
        # Beside the weights, room for a row of 1,024 tokens at least: Qwen3.8
        # 27B's vocabulary of 248,320 words leaves a 24 GB card about 740
        # (proof 2b ran out of memory on a row of 4,000), a 32 GB one 2,560.
        qwen27 = {"params": 27_781_427_952, "vocab": 248320, "hidden": 5120, "layers": 64}
        self.assertIsNone(hub.plan_for(qwen27, [24]))
        self.assertEqual(hub.plan_for(qwen27, [32])["tokens"], 2560)
        self.assertEqual(hub.token_bytes(qwen27), 12 * 248320 + 4 * 5120 * 64)
        self.assertEqual(hub.plan_for(entry(8), [24, 24])["parallel"], "replica")
        self.assertIsNone(hub.plan_for(entry(70, 80), [80, 80], bits=16))
        self.assertEqual(hub.plan_for(entry(70, 80), [80, 80])["bits"], 4)
        self.assertEqual(hub.plan_for(entry(70, 80), [80] * 4)["parallel"], "shard")
        glm_flash = entry(320, 92)
        self.assertEqual(hub.plan_for(glm_flash, [141] * 8)["parallel"], "shard")
        self.assertEqual(hub.plan_for(glm_flash, [268] * 4)["parallel"], "shard")
        self.assertIsNone(hub.plan_for(glm_flash, [141] * 4))
        # A checkpoint kept at 8 bits trains at full width: twice its files.
        self.assertEqual(hub.train_bytes(entry(10, quantized="fp8", params=False)), 20 * 10**9)
        # Every weight trained needs about eight times the weights.
        self.assertEqual(hub.plan_for(entry(4), [80], "full")["parallel"], "one")
        # Every weight trained: the rows are counted beside the weights, and
        # the preference goal's second copy of the model (Train your AI
        # session 31: Qwen3 4B was planned on 80 GB with room for neither).
        qwen4 = {"params": 4_022_468_096, "architecture": "Qwen3ForCausalLM", "layers": 36, "hidden": 2560, "vocab": 151_936}
        self.assertEqual(hub.plan_for(qwen4, [80], "full"), {"parallel": "one", "gpus": 1, "perGpuGb": 64.4, "tokens": 18176})
        self.assertIsNone(hub.plan_for(qwen4, [80], "full", copy=True))
        self.assertEqual(hub.plan_for(qwen4, [96], "full", copy=True), {"parallel": "one", "gpus": 1, "perGpuGb": 80.4, "tokens": 17920})
        # A token's room there: each layer's input at 32 bits and half as
        # much again, and two bytes a word: TRL works the scores out in
        # tiles, never a row's over the whole vocabulary at once.
        self.assertEqual(hub.full_token_bytes(qwen4), 2 * 151_936 + 6 * 2560 * 36)
        # A copy on each of several GPUs holds every gradient twice; where
        # that is too much and one GPU would hold the job, the first trains it.
        self.assertEqual(hub.plan_for(qwen4, [96] * 4, "full"), {"parallel": "replica", "gpus": 4, "perGpuGb": 80.4, "tokens": 17920})
        self.assertEqual(hub.plan_for(qwen4, [80] * 2, "full"), {"parallel": "one", "gpus": 1, "perGpuGb": 64.4, "tokens": 18176})
        self.assertIsNone(hub.plan_for(qwen4, [80] * 2, "full", copy=True))
        self.assertIsNone(hub.plan_for(qwen4, [], "full"))
        # "gradient_checkpointing": false: every layer's work and each
        # weight's 16-bit copy stay on the GPU. 80 and 96 GB hold no row of
        # 4,096 tokens so; an H200 does, and a small model on a 32 GB card.
        self.assertEqual([hub.plan_for(qwen4, [g], "full", kept=True) for g in (80, 96)], [None, None])
        self.assertEqual(hub.plan_for(qwen4, [141], "full", kept=True), {"parallel": "one", "gpus": 1, "perGpuGb": 72.4, "tokens": 7424})
        small = {"params": 751_632_384, "architecture": "Qwen3ForCausalLM", "layers": 28, "hidden": 1024, "vocab": 151_936}
        self.assertEqual([(hub.plan_for(small, [g], "full", kept=True) or {}).get("tokens") for g in (24, 32)], [None, 5888])
        # Which jobs hold one: TRL's reference model, where every weight trains.
        self.assertEqual([hub.second_copy(g, s) for g, s in (("prefer", {}), ("reward", {}), ("reward", {"beta": 0.04}), ("reward", {"beta": 0}), ("imitate", {"beta": 1}), (None, None))],
                         [True, False, True, False, False, False])
        # Its weights alone fit 65 GB: a row does not.
        self.assertIsNone(hub.plan_for(qwen4, [65], "full"))
        # An adapter's plan is as it was (its reference is the adapter off).
        self.assertEqual(hub.plan_for(qwen4, [80]), {"parallel": "one", "gpus": 1, "perGpuGb": 10.1})
        self.assertIsNone(hub.plan_for(entry(8), [80], "full"))
        # Spread across GPUs: adapters alone, and only an architecture named
        # for it (every weight spread, or one with no layers named, never ran).
        self.assertIsNone(hub.plan_for(entry(27), [80] * 8, "full"))
        self.assertIsNone(hub.plan_for(entry(70, 80, spreads=False), [80] * 4, bits=16))
        self.assertEqual(hub.plan_for({"params": 14_768_307_200, "architecture": "Qwen3ForCausalLM", "layers": 40}, [22, 22])["parallel"], "shard")
        self.assertIsNone(hub.plan_for({"params": 14_768_307_200, "architecture": "LlavaForConditionalGeneration", "layers": 40}, [22, 22], bits=16))
        # 4 bits: asked even where full width fits; never for every weight, a
        # mixture of experts, or a checkpoint kept at 8 bits; one GPU's room.
        self.assertEqual({k: v for k, v in hub.plan_for(entry(8), [80], bits=4).items() if k != "tokens"}, {"parallel": "one", "gpus": 1, "bits": 4, "perGpuGb": 6.0})
        self.assertIsNone(hub.plan_for(entry(8), [80], "full", bits=4))
        self.assertIsNone(hub.plan_for({**entry(27), "moe": True}, [24]))
        self.assertIn("experts", hub.four_bit_problem({**entry(27), "moe": True}))
        # A mixture whose experts the image reads at 4 bits (session 28): its
        # model type in fourBitExperts (transformers holds its experts as one
        # tensor a projection, the adapter leaves them alone). Qwen3.6
        # 35B-A3B on one 48 GB card; not Qwen3 30B-A3B, whose adapter trains
        # its experts, nor gpt-oss, whose experts lie transposed.
        # Its plan counts one layer's experts read back to 16 bits twice over
        # (3 x 256 x 512 x 2048 values, 4 bytes each: 3.2 GB) beside the
        # weights at 4 bits (the review of session 28, finding 5).
        qwen36 = {**entry(35), "moe": True, "model_type": "qwen3_5_moe", "experts": 256, "expert_width": 512, "hidden": 2048}
        self.assertIsNone(hub.four_bit_problem(qwen36))
        self.assertEqual({k: v for k, v in hub.plan_for(qwen36, [48]).items() if k != "tokens"}, {"parallel": "one", "gpus": 1, "bits": 4, "perGpuGb": 29.5})
        # One layer's experts tensor beyond what bitsandbytes counts (a 32-bit
        # number of values) is made 4 bits in runs of whole experts in the
        # "block" format (Train your AI session 30; train-v0.19.0 refused
        # it before money, finding 1 of session 28): one expert beyond that
        # count is refused, and one whose weights are not a whole number of
        # the code's blocks of 64 values. A mixture whose config does not
        # say how large its experts are: refused too.
        mimo = {**entry(310), "moe": True, "model_type": "mimo_v2_flash", "experts": 256, "expert_width": 2048, "hidden": 4096}
        self.assertIsNone(hub.four_bit_problem(mimo))
        self.assertIn("2,147,483,648 values in one tensor", hub.four_bit_problem({**mimo, "expert_width": 2**18}))
        self.assertIn("blocks of 64", hub.four_bit_problem({**mimo, "expert_width": 2047, "hidden": 4095}))
        self.assertIn("how large its experts are", hub.four_bit_problem({**entry(35), "moe": True, "model_type": "qwen3_5_moe"}))
        for kind in ("qwen3_moe", "gpt_oss", "glm4_moe", "mixtral"):
            self.assertNotIn(kind, hub.architectures()["fourBitExperts"])
            self.assertIn("experts", hub.four_bit_problem({**entry(30), "moe": True, "model_type": kind}))
        for kind in ("qwen3_5_moe", "qwen3_5_moe_text", "glm5_next", "gemma4"):
            self.assertIn(kind, hub.architectures()["fourBitExperts"])
        # Qwen4's n-gram table is an embedding, left at full width at 4 bits:
        # the estimate would plan a machine that cannot hold it, so not so.
        self.assertNotIn("qwen4_moe", hub.architectures()["fourBitExperts"])
        self.assertIn("n-gram table", hub.four_bit_problem({**entry(57), "moe": True, "model_type": "qwen4_moe"}))
        self.assertIsNone(hub.plan_for(entry(27, quantized="fp8"), [24]))
        self.assertIsNone(hub.plan_for(entry(40), [24]))
        self.assertEqual(hub.four_bit_bytes(entry(10, params=False)), 6 * 10**9)

    def test_the_door_alone_decides_a_mixtures_experts_at_4_bits(self):
        # One decision, the door's, from the base model's entry: the job
        # carries it to the trainer, the serving spec to both serving
        # processes (the second model's review of Train your AI session 28,
        # third pass: the trainer read it from the model's own config, which
        # parts from the entry for a count written 128.0 or a listed type
        # whose name lacks "moe").
        qwen36 = {"params": 35_951_822_704, "layers": 40, "moe": True, "model_type": "qwen3_5_moe", "experts": 256, "expert_width": 512, "hidden": 2048}
        self.assertTrue(hub.experts_four(qwen36))
        self.assertFalse(hub.experts_four({**qwen36, "moe": False}))
        self.assertFalse(hub.experts_four({**qwen36, "model_type": "qwen3_moe"}))
        self.assertFalse(hub.experts_four({**qwen36, "expert_width": None}))
        self.assertTrue(hub.experts_four({**qwen36, "model_type": "mimo_v2_flash", "expert_width": 2048, "hidden": 4096}))
        self.assertFalse(hub.experts_four({**qwen36, "model_type": "mimo_v2_flash", "expert_width": 2**18, "hidden": 4096}))
        # A mixture whose type's name lacks "moe" and whose config writes its
        # count of experts as 128.0: a mixture to the door.
        gemma = {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
                 "text_config": {"model_type": "gemma4_text", "num_experts": 128.0, "moe_intermediate_size": 704, "hidden_size": 2816,
                                 "num_hidden_layers": 30, "vocab_size": 262144}}
        self.assertEqual((hub.is_moe(gemma), hub.experts_of(gemma), hub.expert_width_of(gemma)), (True, 128, 704))

    @unittest.skipUnless((Path(__file__).resolve().parent.parent / "scripts" / "catalog.py").is_file(), "the image holds no list builder (scripts/)")
    def test_the_list_reads_a_mixture_as_the_door_does(self):
        # scripts/catalog.py takes the door's rules for a mixture (Train your
        # AI session 29): a type whose name lacks "moe", its count of experts
        # written 128.0.
        gemma = {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
                 "text_config": {"model_type": "gemma4_text", "num_experts": 128.0, "moe_intermediate_size": 704, "hidden_size": 2816,
                                 "num_hidden_layers": 30, "vocab_size": 262144}}
        import importlib.util

        loaded = importlib.util.spec_from_file_location("catalog_under_test", Path(__file__).resolve().parent.parent / "scripts" / "catalog.py")
        catalog = importlib.util.module_from_spec(loaded)
        loaded.loader.exec_module(catalog)
        weights = b"\x03" * 4096

        def listed(config: dict) -> dict:
            def get(url: str, binary: bool = False):
                if "/api/models/" in url:
                    return {"sha": REV, "cardData": {"license": "apache-2.0"}, "safetensors": {"total": 26_000_000_000},
                            "siblings": [{"rfilename": "config.json", "size": 2, "blobId": blob(b"{}")},
                                         {"rfilename": "LICENSE", "size": len(LICENSE), "blobId": blob(LICENSE)},
                                         {"rfilename": "tokenizer.json", "size": 2, "blobId": blob(b"{}")},
                                         {"rfilename": "model.safetensors", "size": len(weights), "lfs": {"sha256": hashlib.sha256(weights).hexdigest(), "size": len(weights)}}]}
                if url.endswith("/LICENSE"):
                    return LICENSE
                if url.endswith("/config.json"):
                    return config
                return None
            catalog.get = get
            return catalog.entry_for({"id": "m", "repo": "acme/M", "name": "M", "maker": "Acme", "about": "a test model"})

        e = listed(gemma)
        self.assertEqual((e["moe"], e["experts"], e["expert_width"]), (True, 128, 704))
        self.assertTrue(hub.experts_four({**e, "hidden": 2816}))
        dense = listed(CONFIG)
        self.assertEqual((dense["moe"], dense["experts"], dense["expert_width"]), (False, None, None))
        self.assertFalse(hub.experts_four(dense))

    def test_a_mixture_spread_keeps_its_experts_whole_or_counts_them_gathered(self):
        # Spread across GPUs, a mixture whose experts stay whole on their GPU
        # (its model type keeps them so, its experts divide by the GPUs)
        # holds its share and two layers; one whose experts are gathered (a
        # job that goes on from an adapter that trained them) holds twelve
        # layers' worth beside its share (Train your AI session 22, proof 1a:
        # GLM-4.5 Air on four 80 GB GPUs ran out of memory where two were
        # counted; on four H200s it reserved about eleven layers' worth).
        glm53 = {"params": 321_323_031_390, "layers": 45, "moe": True, "experts": 288, "model_type": "glm5_next",
                 "architecture": "Glm5NextForConditionalGeneration"}
        air = {"params": 110_468_824_832, "layers": 46, "moe": True, "experts": 128, "model_type": "glm4_moe",
               "architecture": "Glm4MoeForCausalLM", "expertsTrained": True}
        qwen36 = {"params": 35_951_822_704, "layers": 40, "moe": True, "experts": 256, "model_type": "qwen3_5_moe",
                  "architecture": "Qwen3_5MoeForConditionalGeneration"}
        self.assertIn("glm5_next", hub.architectures()["expertsWhole"])
        # Not sold spread, with why: Qwen4-Exp's and Qwen4-MoE's n-gram table
        # would be read whole on every GPU (session 22).
        self.assertNotIn("Qwen4MoeForConditionalGeneration", hub.architectures()["spreads"])
        self.assertIn("n-gram table", hub.architectures()["notSpread"]["Qwen4ExpForCausalLM"])
        self.assertNotIn("glm4_moe", hub.architectures()["expertsWhole"])
        self.assertTrue(hub.experts_whole(glm53, 8))
        self.assertFalse(hub.experts_whole(air, 4))
        self.assertFalse(hub.experts_whole({**glm53, "experts": 100}, 8))
        self.assertFalse(hub.experts_whole({**glm53, "experts": None}, 8))
        # GLM-5.3 Flash on 8 H200s: its experts whole, about 129 GB a GPU.
        self.assertEqual({k: v for k, v in hub.plan_for(glm53, [141] * 8).items() if k != "tokens"}, {"parallel": "shard", "gpus": 8, "perGpuGb": 129.0})
        self.assertIsNone(hub.plan_for({**glm53, "experts": 100}, [141] * 8))
        # GLM-4.5 Air, its experts gathered: not on four or eight 80 GB GPUs
        # (proof 1a's first run ran out of memory on four; eight hold a
        # smaller share and the same gathered layers), on four of 141 GB.
        self.assertIsNone(hub.plan_for(air, [80] * 4, bits=16))
        self.assertIsNone(hub.plan_for(air, [80] * 8, bits=16))
        self.assertEqual({k: v for k, v in hub.plan_for(air, [141] * 4).items() if k != "tokens"}, {"parallel": "shard", "gpus": 4, "perGpuGb": 126.7})
        # Qwen3.6 35B-A3B on two 80 GB GPUs: its experts whole.
        self.assertEqual(hub.plan_for(qwen36, [80] * 2)["parallel"], "shard")
        self.assertTrue(hub.experts_whole(qwen36, 2))
        # A listed mixture names its experts.
        listed = {m["id"]: m for m in json.loads((Path(__file__).resolve().parent.parent / "models.json").read_text())["models"]}
        self.assertEqual((listed["qwen3-30b-a3b"]["experts"], listed["qwen3.6-35b-a3b"]["experts"]), (128, 256))

    # The largest mixtures as their repositories' config.json and headers give
    # them (Hugging Face, 2026-12-26).
    GLM53 = {"params": 753_329_940_480, "layers": 78, "moe": True, "experts": 256, "expert_width": 2048, "hidden": 6144, "vocab": 154880, "moe_layers": 75,
             "model_type": "glm_moe_dsa", "architecture": "GlmMoeDsaForCausalLM", "quantized": "fp8", "heads": 64, "index_heads": 32, "streams": 1,
             "weights_bytes": 755_632_050_320}
    V4_PRO = {"params": 1_598_839_674_782, "layers": 61, "moe": True, "experts": 384, "expert_width": 3072, "hidden": 7168, "vocab": 129280, "moe_layers": 61,
              "model_type": "deepseek_v4", "architecture": "DeepseekV4ForCausalLM", "quantized": "fp8", "heads": 128, "index_heads": 64, "streams": 4,
              "weights_bytes": 864_720_000_000}

    def test_the_largest_mixtures_across_a_machine_or_a_cluster(self):
        # Train your AI session 32. GLM-5.3's experts, which one GPU's
        # adapter trains, are left alone spread across GPUs, so each GPU
        # keeps its own whole: on 8 B300s or 16 H200s at 16 bits, where 64
        # B300s were asked for while they were gathered.
        whole = lambda e, n, gb: {k: v for k, v in (hub.plan_for(e, [float(gb)] * n) or {}).items() if k != "tokens"}
        self.assertTrue(hub.experts_left(self.GLM53))
        self.assertEqual(whole(self.GLM53, 8, 268), {"parallel": "shard", "gpus": 8, "perGpuGb": 236.9})
        self.assertEqual(whole(self.GLM53, 16, 141), {"parallel": "shard", "gpus": 16, "perGpuGb": 119.2})
        self.assertEqual(whole(self.GLM53, 8, 96), {"parallel": "shard", "gpus": 8, "bits": 4, "perGpuGb": 78.9})
        # A job that goes on from an adapter that trained them keeps its
        # shape: gathered, and never at 4 bits.
        trained = {**self.GLM53, "expertsTrained": True}
        self.assertFalse(hub.experts_left(trained) or hub.experts_whole(trained, 8))
        self.assertEqual(whole(trained, 8, 268), {})
        self.assertEqual(whole(trained, 64, 268)["perGpuGb"], 261.2)
        self.assertIn("full width", hub.four_bit_problem(trained, opened=True))
        # DeepSeek V4 Pro: every layer holds experts, though its config names
        # none dense; a layer being worked on brings the rest of its weights
        # alone, not its 50 GB of experts.
        self.assertEqual(hub.moe_layers_of({"model_type": "deepseek_v4", "num_hidden_layers": 61, "n_routed_experts": 384}), 61)
        self.assertEqual(whole(self.V4_PRO, 8, 268), {"parallel": "shard", "gpus": 8, "bits": 4, "perGpuGb": 168.1})
        self.assertEqual(whole(self.V4_PRO, 16, 268), {"parallel": "shard", "gpus": 16, "perGpuGb": 253.2})
        self.assertEqual(whole(self.V4_PRO, 32, 141), {"parallel": "shard", "gpus": 32, "perGpuGb": 128.3})
        self.assertEqual(whole(self.V4_PRO, 8, 141), {})
        # Its experts do not divide by 72 GPUs: gathered, and too much.
        self.assertFalse(hub.experts_whole(self.V4_PRO, 72))

    def test_a_row_is_no_longer_than_its_attention_leaves_room_for(self):
        """The second model's review of Train your AI session 32, finding 1:
        DeepSeek V4's attention holds a score a pair of words a head, and
        carries four streams between its layers; a job of 4,096-token rows
        was sold on machines that could not hold one."""
        config = {"model_type": "deepseek_v4", "num_attention_heads": 128, "index_n_heads": 64, "hc_mult": 4}
        self.assertEqual(hub.attention_of(config), {"heads": 128, "index_heads": 64, "streams": 4, "ff": None, "chosen": None})
        self.assertEqual(hub.attention_of({"text_config": {"num_attention_heads": 32, "intermediate_size": 512, "num_experts_per_tok": 8}}),
                         {"heads": 32, "index_heads": None, "streams": 1, "ff": 512, "chosen": 8})
        # Counted on the models themselves (trainer/rowroom.py), a tenth more:
        # fifteen bytes a pair a head and twelve a head of an indexer, which
        # the reviewer had read in their code.
        for entry, pair in ((self.V4_PRO, 15 * 128 + 2), (self.GLM53, 12 * 32)):
            self.assertAlmostEqual(hub.square_bytes(entry), 1.1 * pair)
        self.assertLess(hub.square_bytes({"model_type": "qwen3_moe", "hidden": 2048, "layers": 48, "experts": 128, "heads": 32}), 1)
        # About the reviewer's own count for a row of 4,096 tokens: 48 GB.
        self.assertGreater(hub.row_need(self.V4_PRO, 4096), 48e9)
        for e in (self.V4_PRO, self.GLM53, {"params": 27_781_427_952, "vocab": 248320, "hidden": 5120, "layers": 64}):
            for room in (3e9, 40e9, 200e9):
                n = hub.row_tokens(e, room)
                self.assertLessEqual(hub.row_need(e, n), room)
                self.assertGreater(hub.row_need(e, n + 2), room)
            self.assertEqual(hub.row_tokens(e, -1), 0)
        # Never more than fits, by the reviewer's count of the same machines.
        for e, n, gb, most in ((self.V4_PRO, 16, 268, 5650), (self.V4_PRO, 32, 141, 3950), (self.V4_PRO, 8, 268, 8000), (self.V4_PRO, 16, 141, 5600),
                               (self.GLM53, 8, 268, 14500), (self.GLM53, 16, 141, 10400)):
            tokens = hub.plan_for(e, [float(gb)] * n)["tokens"]
            self.assertTrue(1024 <= tokens <= most, (e["model_type"], n, gb, tokens, most))
        # Its layers whose experts are picked by a table hold experts too.
        self.assertEqual(hub.moe_layers_of({"model_type": "deepseek_v4", "num_hidden_layers": 4, "mlp_layer_types": ["hash_moe", "hash_moe", "moe", "moe"]}), 4)

    def test_what_a_row_costs_is_counted_not_guessed(self):
        """GLM-5.3 Flash ran out of memory on four 96 GB cards on a row the
        plan had promised (Train your AI session 32): a formula of its width
        said 14 GB for 4,096 tokens, the model takes 64, and 15 with its
        linear layers worked out a part at a time (trainer/kda.py)."""
        archs = hub.architectures()
        flash = {"model_type": "glm5_next", "hidden": 4096, "layers": 45, "experts": 288, "vocab": 154_880}
        self.assertEqual(hub.row_key(flash), "glm5_next/4096x45x288")
        self.assertEqual(hub.row_cost(flash)[0], archs["rowCost"]["glm5_next/4096x45x288"][0] * 1.1)
        self.assertTrue(15e9 < 4096 * hub.row_cost(flash)[0] < 18e9)
        # Llama 4's two sizes, alike but for their experts, each its own.
        scout, maverick = ({"model_type": "llama4", "hidden": 5120, "layers": 48, "experts": n} for n in (16, 128))
        self.assertGreater(hub.row_cost(maverick)[0], 5 * hub.row_cost(scout)[0])
        # A size nobody counted: its kind's own distance from its widths; a
        # kind nobody counted: the furthest of all. Neither is on one GPU
        # planned otherwise than before.
        near = {"model_type": "llama", "hidden": 6144, "layers": 48, "ff": 16384, "params": 40 * 10 ** 9, "vocab": 128_256}
        self.assertNotIn(hub.row_key(near), archs["rowCost"])
        token, _ = hub.row_guess(near)
        self.assertAlmostEqual(hub.row_cost(near)[0], token * archs["rowKinds"]["llama"] * 1.1)
        strange = {**near, "model_type": "nobody"}
        self.assertAlmostEqual(hub.row_cost(strange)[0], token * max(archs["rowKinds"].values()) * 1.1)
        self.assertEqual(hub.token_bytes(strange), 12 * 128_256 + 4 * 6144 * 48)
        # Every size counted is given at least what its kind's guess gives none of.
        self.assertGreater(len(archs["rowCost"]), 50)
        self.assertEqual(archs["rowKinds"]["*"], max(archs["rowKinds"].values()))

    def test_a_model_one_gpu_holds_has_a_longest_row_where_its_square_counts(self):
        oss = {"params": 20_914_757_184, "layers": 24, "vocab": 201_088, "moe": True, "model_type": "gpt_oss", "experts": 32, "expert_width": 2880, "hidden": 2880,
               "architecture": "GptOssForCausalLM", "quantized": "mxfp4", "heads": 64, "chosen": 4}
        self.assertEqual(hub.plan_for(oss, [80]), {"parallel": "one", "gpus": 1, "perGpuGb": 52.3, "tokens": 7936})
        self.assertEqual(hub.plan_for(oss, [80, 80])["parallel"], "replica")
        self.assertNotIn("tokens", hub.plan_for({"params": 14_768_307_200, "layers": 40, "hidden": 5120, "vocab": 151_936, "model_type": "qwen3", "architecture": "Qwen3ForCausalLM", "heads": 40}, [80]))

    def test_several_short_rows_hold_more_than_one_long_one(self):
        """The second model's third review of Train your AI session 32: a
        reward step holds eight answers, and the longest single row divided by
        eight left out prompts of 500 tokens where 1,958 fit."""
        oss = {"params": 20_914_757_184, "layers": 24, "vocab": 201_088, "moe": True, "model_type": "gpt_oss", "experts": 32, "expert_width": 2880, "hidden": 2880,
               "architecture": "GptOssForCausalLM", "quantized": "mxfp4", "heads": 64, "chosen": 4}
        prompts = [hub.plan_for(oss, [float(g)], rows=8)["tokens"] // 8 - 512 for g in (80, 96, 141, 180)]
        self.assertEqual(prompts, [1952, 2592, 4032, 4992])
        self.assertTrue(all(got <= fits < got + 64 for got, fits in zip(prompts, (1958, 2611, 4035, 5015))), "by the reviewer's own count")
        # A pair's two answers: each more than half of the longest row.
        for entry, n in ((self.V4_PRO, 16), (self.GLM53, 8)):
            one, two = (hub.plan_for(entry, [268.0] * n, rows=r)["tokens"] for r in (1, 2))
            self.assertGreater(two / 2, 1.2 * one / 2)
            room = 2 * hub.row_need(entry, two // 2, spread=True)
            self.assertLessEqual(room, hub.row_need(entry, one + 256, spread=True))
        # Whether a model fits does not hang on the goal, and where nothing
        # goes by the square a step holds what it held.
        self.assertIsNone(hub.plan_for(oss, [48.0], rows=8))
        plain = {"params": 27_781_427_952, "vocab": 248_320, "hidden": 5120, "layers": 64, "model_type": "qwen3_5"}
        self.assertTrue(abs(hub.plan_for(plain, [96.0], rows=8, bits=4)["tokens"] - hub.plan_for(plain, [96.0], bits=4)["tokens"]) <= 512)

    def test_which_machine_answers_with_what_it_trained(self):
        """GLM-5.3 Flash trained on four 96 GB cards and ran out of memory
        loading to answer (Train your AI session 32): what answering takes
        is counted apart from what training takes."""
        flash = {"params": 321_323_031_390, "vocab": 154_880, "hidden": 4096, "layers": 45, "experts": 288, "expert_width": 2048, "moe": True, "moe_layers": 42,
                 "weights_bytes": 328_337_455_672, "model_type": "glm5_next", "architecture": "Glm5NextForConditionalGeneration", "quantized": "fp8", "heads": 64}
        four, sixteen = {"parallel": "shard", "bits": 4}, {"parallel": "shard"}
        # Its share of the layers at 4 bits, one more, a layer's experts at 16, a chat.
        self.assertEqual([round(hub.answer_need(e, n, 4) / 1e9) for e, n in ((flash, 4), (self.GLM53, 8), (self.V4_PRO, 8))], [81, 95, 212])
        self.assertIsNone(hub.answer_problem(flash, four, [96.0] * 4))
        self.assertIsNone(hub.answer_problem(self.GLM53, four, [96.0] * 8))
        self.assertIsNone(hub.answer_problem(self.V4_PRO, four, [268.0] * 8))
        # Two machines of eight 141 GB cards train DeepSeek V4 Pro; the first alone does not hold it to answer.
        self.assertEqual(hub.plan_for(self.V4_PRO, [141.0] * 16)["bits"], 4)
        self.assertEqual(hub.answer_problem(self.V4_PRO, four, [141.0] * 8), "answering takes about 212 GB on each of its 8 GPUs, which hold 141")
        # At 16 bits the engine reads the files as they are kept, at 8.
        self.assertIsNone(hub.answer_problem(self.GLM53, sixteen, [268.0] * 8))
        self.assertIsNone(hub.answer_problem(self.GLM53, sixteen, [141.0] * 8))
        self.assertEqual(hub.answer_problem(self.GLM53, sixteen, [141.0] * 4), "answering takes about 222 GB on each of its 4 GPUs, which hold 141")
        self.assertEqual(hub.answer_problem(self.GLM53, sixteen, [268.0]), "answering takes about 889 GB on its GPU, which holds 268")
        # Only a model spread is asked: one on one GPU answers where it trained.
        self.assertIsNone(hub.answer_problem(self.V4_PRO, {"parallel": "one", "bits": 4}, [24.0]))
        self.assertIsNone(hub.answer_problem({"params": 10 ** 12, "layers": 10}, four, [24.0] * 2))

    def test_on_one_gpu_nothing_of_that_changes(self):
        # Qwen3 30B-A3B's experts are trained by one GPU's adapter, as before,
        # and it is still not read at 4 bits there.
        qwen3 = {"params": 30_532_122_624, "layers": 48, "moe": True, "experts": 128, "expert_width": 768, "hidden": 2048, "vocab": 151936, "moe_layers": 48,
                 "model_type": "qwen3_moe", "architecture": "Qwen3MoeForCausalLM"}
        self.assertIsNone(hub.plan_for(qwen3, [24.0]))
        self.assertFalse(hub.experts_four(qwen3))
        self.assertTrue(hub.experts_four(qwen3, opened=True))
        self.assertEqual(hub.plan_for(qwen3, [80.0])["parallel"], "one")
        self.assertEqual({k: v for k, v in hub.plan_for(qwen3, [24.0] * 2).items() if k != "tokens"}["bits"], 4)

    def test_a_mixture_at_4_bits_across_gpus_reads_its_experts_alone_at_4_bits(self):
        # Train your AI session 30: a mixture whose experts stay whole on
        # their GPU trains spread across every GPU with its experts alone at 4
        # bits ("block" format, 0.5625 bytes a value) and every other weight
        # at 16, where one GPU does not hold it at 4 bits. Its plan counts its
        # layers that hold experts, from its config.
        glm53_config = {"model_type": "glm5_next", "text_config": {"model_type": "glm5_next_text", "num_hidden_layers": 45, "first_k_dense_replace": 3,
                        "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 42, "num_nextn_predict_layers": 1, "n_routed_experts": 288,
                        "moe_intermediate_size": 2048, "hidden_size": 4096}}
        self.assertEqual(hub.moe_layers_of(glm53_config), 42)
        self.assertEqual(hub.moe_layers_of({"model_type": "glm5_next", "text_config": {"num_hidden_layers": 45}}), 42, "the type's own rule: three dense first")
        self.assertEqual(hub.moe_layers_of({"model_type": "qwen3_5_moe", "text_config": {"num_hidden_layers": 40}}), 40)
        self.assertEqual(hub.moe_layers_of({"model_type": "qwen3_moe", "num_hidden_layers": 48, "decoder_sparse_step": 1, "mlp_only_layers": []}), 48)
        self.assertEqual(hub.moe_layers_of({"model_type": "flint", "num_hidden_layers": 49, "decoder_sparse_step": 1, "mlp_only_layers": [0, 1]}), 47)
        self.assertEqual(hub.moe_layers_of({"model_type": "kimi_linear", "num_hidden_layers": 27, "first_k_dense_replace": 1, "moe_layer_freq": 1}), 26)
        self.assertEqual(hub.moe_layers_of({"model_type": "minimax_m3_vl", "num_hidden_layers": 4, "moe_layer_freq": [0, 1, 1, 1]}), 3)
        self.assertIsNone(hub.moe_layers_of({"model_type": "jamba", "num_hidden_layers": 32}), "a type whose rule the door does not know")
        qwen36 = {"params": 35_951_822_704, "layers": 40, "moe": True, "experts": 256, "expert_width": 512, "hidden": 2048, "vocab": 248320,
                  "model_type": "qwen3_5_moe", "architecture": "Qwen3_5MoeForConditionalGeneration", "moe_layers": 40}
        # Two 24 GB cards: one does not hold it at 4 bits, two do with its
        # experts alone at 4 bits.
        self.assertIsNone(hub.four_bit_plan(qwen36, [24]))
        self.assertEqual(hub.plan_for(qwen36, [24, 24]), {"parallel": "shard", "gpus": 2, "bits": 4, "perGpuGb": 18.0, "tokens": 4352})
        self.assertEqual(hub.plan_for(qwen36, [24, 24], bits=4)["parallel"], "shard")
        self.assertIsNone(hub.plan_for(qwen36, [24, 24], bits=16))
        # Two of 48 GB hold it at 16 bits, its experts never gathered; asked
        # for 4 bits, one GPU that holds it is planned first.
        self.assertEqual(hub.plan_for(qwen36, [48, 48]), {"parallel": "shard", "gpus": 2, "perGpuGb": 45.3, "tokens": 4864})
        self.assertEqual(hub.plan_for(qwen36, [48, 48], bits=4)["parallel"], "one")
        # Its experts' layers unknown, or more than its parameters: no plan.
        self.assertIsNone(hub.plan_for({**qwen36, "moe_layers": None}, [24, 24]))
        self.assertIsNone(hub.plan_for({**qwen36, "moe_layers": 400}, [24, 24]))
        # Its experts divided unevenly across the GPUs, or gathered: no plan.
        self.assertIsNone(hub.plan_for(qwen36, [24, 24, 24]))
        self.assertIsNone(hub.plan_for({**qwen36, "model_type": "qwen3_moe", "expertsTrained": True}, [24, 24]))
        # GLM-5.3 Flash, kept at 8 bits in its files (opened to 16 bits first),
        # on eight 80 GB GPUs: about 37 GB a GPU. Not on one GPU at 4 bits.
        glm53 = {"params": 321_323_031_390, "layers": 45, "moe": True, "experts": 288, "expert_width": 2048, "hidden": 4096, "vocab": 154880,
                 "model_type": "glm5_next", "architecture": "Glm5NextForConditionalGeneration", "quantized": "fp8", "moe_layers": 42}
        self.assertIn("fp8", hub.four_bit_problem(glm53))
        self.assertIsNone(hub.four_bit_problem(glm53, opened=True))
        self.assertEqual({k: v for k, v in hub.plan_for(glm53, [80] * 8).items() if k != "tokens"}, {"parallel": "shard", "gpus": 8, "bits": 4, "perGpuGb": 37.2})
        self.assertTrue(hub.experts_four(glm53, opened=True))
        self.assertFalse(hub.experts_four(glm53))
        # Its size served so: experts at 0.5625 bytes a value, the rest at 2.
        self.assertEqual(hub.alone_bytes(glm53), int(304_405_807_104 * 0.5625 + (321_323_031_390 - 304_405_807_104) * 2))


class RangeHandler(http.server.BaseHTTPRequestHandler):
    body = b""
    ranges = True
    served: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        rng = self.headers.get("Range")
        if not rng or not self.ranges:
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.body)))
            self.end_headers()
            try:
                self.wfile.write(self.body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the fetch closed on a whole answer, as it should
            return
        a, b = rng.split("=", 1)[1].split("-")
        a, b = int(a), min(int(b), len(self.body) - 1)
        type(self).served.append((a, b))
        chunk = self.body[a:b + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{len(self.body)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)


class WideTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        RangeHandler.body = os.urandom(10 * 1024 * 1024 + 123)
        RangeHandler.ranges = True
        RangeHandler.served = []
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/model.safetensors"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def test_a_large_file_comes_in_pieces_at_once_and_whole(self):
        dest = self.dir / "model.safetensors"
        M._download_wide(self.url, dest, len(RangeHandler.body), piece=1 << 20, at_once=4)
        self.assertEqual(dest.read_bytes(), RangeHandler.body)
        self.assertFalse(dest.with_name("." + dest.name + ".pieces.json").exists())
        self.assertEqual(len([r for r in RangeHandler.served if r != (0, 0)]), 11)

    def test_a_fetch_cut_off_goes_on_from_the_pieces_it_has(self):
        dest = self.dir / "model.safetensors"
        size, piece = len(RangeHandler.body), 1 << 20
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(RangeHandler.body[: 3 * piece] + b"\0" * (size - 3 * piece))
        dest.with_name("." + dest.name + ".pieces.json").write_text(json.dumps({"size": size, "piece": piece, "done": [0, 1, 2]}))
        M._download_wide(self.url, dest, size, piece=piece, at_once=4)
        self.assertEqual(dest.read_bytes(), RangeHandler.body)
        asked = sorted(a // piece for a, _ in RangeHandler.served if (a, _) != (0, 0))
        self.assertEqual(asked, list(range(3, 11)))

    def test_a_server_that_ignores_ranges_is_refused(self):
        RangeHandler.ranges = False
        with self.assertRaises(OSError) as ctx:
            M._download_wide(self.url, self.dir / "m.safetensors", len(RangeHandler.body), piece=1 << 20, at_once=2)
        self.assertIn("came back whole", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
