"""Any open model on Hugging Face, named by its repository and one revision.

A model the machine does not list (models.json) is named
`<org>/<name>@<revision>`, the revision a commit's 40 hex characters, so
what is fetched never moves. Its entry is read from Hugging Face's own API at
that revision: every file the machine fetches, with its size and its hash
(sha256 for a weight file, the git blob hash for a small one), the model's
architecture from its config.json, and its license as the model's card names
it and as its license file begins. Every file is then checked against that
hash, as for a listed model.

What this image does with it (architectures.json, read from the image's own
libraries): it trains a model whose architecture transformers loads with no
code from the model's repository, and serves it with the inference engine
when vLLM serves that architecture (with the owner's adapter when vLLM's
class for it takes one), else with transformers. A license is shown, never
refused: the owner reads it.

How much GPU memory training takes, and so which machines a model trains
on, is estimated here (plan_for): one GPU holds the model when its weights
and about a quarter more fit; else the model is spread across every GPU of
the machine (FSDP2), each holding its share of the weights, about a quarter
more, and the layer being worked on in full.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"
UA = {"User-Agent": "agentgates-train"}
REF = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]{0,95})/([A-Za-z0-9][A-Za-z0-9._-]{0,95})@([0-9a-f]{40})$")
ARCHITECTURES = Path(__file__).resolve().parent.parent / "architectures.json"

# The files fetched: weights in safetensors, the config, tokenizer and chat
# template, text; never a copy in another format, images or examples.
KEEP_SUFFIXES = (".safetensors", ".json", ".jinja", ".model", ".tiktoken", ".txt")
DROP_PARTS = ("original/", "gguf", "onnx/", "openvino/", "figures/", "assets/", "images/", "docs/", "examples/", "coreml/", "mlx/")

# Training with adapters holds the weights and about a quarter more on each
# GPU; every weight trained (Adam, bf16) about eight times the weights
# (scripts/catalog.py, measured on one GPU in session 17).
LORA_ROOM = 1.25
FULL_ROOM = 8.0
# Every weight trained takes all of FULL_ROOM (the weights, their gradients
# and Adam's two means, each at 32 bits), so the rows of a step are counted
# beside it (full_token_bytes): until Train your AI session 31 they were not.
# (Autocast's 16-bit copy of the weights is turned off where every weight
# trains, trainer/run.py.) A job that compares its answers with
# the model's as it began (second_copy) also holds a second copy of it at 32
# bits (TRL's reference model, dpo_trainer.py and grpo_trainer.py): twice the
# 16-bit size more. A GPU holds a row of at least FULL_MIN_TOKENS, or the
# model does not fit it.
FULL_COPY = 2.0
FULL_MIN_TOKENS = 1024
# With "gradient_checkpointing": false every layer's work stays on the GPU for
# the way back, where otherwise it is worked out again: about 88 bytes a token
# for each number of Qwen3 4B's width in a step of rows of several lengths
# (its attention's and its feed-forward's, at 16 and 32 bits), counted as 96,
# and the 16-bit copy each weight was read as. Worked out from the libraries'
# sources, never measured. Planned where a GPU holds a row of FULL_KEPT_TOKENS
# so (the goals' own max_length), and never for a mixture of experts, which
# keeps more (door/jobs.py); until Train your AI session 31 it was not
# counted, and such a job ran out of memory at its first step.
FULL_KEPT_TOKENS = 4096
FULL_KEPT_BYTES = 96
# Spread across GPUs, each also holds the layer being worked on, in full,
# and the next one fetched ahead.
LAYERS_HELD = 2
# A mixture of experts whose experts are gathered with their layer (its
# adapter trains them, or its code keeps none whole): each GPU holds that
# many layers' worth beside its share. GLM-4.5 Air on four 80 GB GPUs ran
# out of memory where two were counted; on four H200s it held 98.2 GB and
# reserved 109.5 GB at most beside a 55.2 GB share (4.8 GB a layer), about
# eleven layers' worth (Train your AI session 22, proof 1a).
LAYERS_HELD_GATHERED = 12
# An adapter on weights read at 4 bits (NF4 with its scales, the embeddings
# and the output layer kept at 16 bits): about 0.6 bytes a parameter, with
# the same room as at full width. Dense models, and from train 0.19.0 the
# mixtures of experts whose experts the image reads at 4 bits too
# (fourBitExperts). Train your AI session 21; the first run of each size on
# its card is what proves it.
FOUR_BIT_BYTES = 0.6
# bitsandbytes' GPU calls count a tensor's values in a 32-bit integer
# (backends/cuda/ops.py of 0.50.2): a mixture's experts tensor, made 4 bits
# whole, holds at most this many (the second model's review of Train your
# AI session 28, finding 1).
FOUR_BIT_MAX_VALUES = 2**31 - 1
# The format a mixture's experts are made 4 bits in (trainer/fourbit.py
# FORMATS): "block", each block of 64 values its own 32-bit scale, the same
# bytes however the experts are cut into calls or spread across GPUs, on any
# GPU; or "layer", a layer's tensor in one call, its scales quantized again
# around their mean over the layer (train-v0.19.0). A model trained at 4 bits
# is served in the format it trained in (its model.json; one that names none
# trained on train-v0.19.0, "layer"); anything trained from this image on,
# and a base read at 4 bits, in FORMAT_NEW (the second model's decision of
# Train your AI session 30).
FORMAT_BLOCK = "block"
FORMAT_LAYER = "layer"
FORMATS = (FORMAT_BLOCK, FORMAT_LAYER)
FORMAT_NEW = FORMAT_BLOCK
# bitsandbytes' blocks: an expert's weights a whole number of them, or a
# block would hold two experts' values.
FOUR_BIT_BLOCK = 64
# Bytes a value of a mixture's experts takes in the "block" format: half a
# byte, and its block's scale in 32 bits shared by 64 values.
EXPERT_BLOCK_BYTES = 0.5 + 4 / FOUR_BIT_BLOCK
# Where a config names the width of one expert: its own key for it, else
# the model's intermediate size (Mixtral's way).
EXPERT_WIDTH_KEYS = ("moe_intermediate_size", "expert_intermediate_size", "intermediate_size")
BITS = (4, 16)
# Beside its weights read at 4 bits, a GPU holds a row of at least this many
# tokens, or the model is not said to fit it at 4 bits: proof 2b (session 21,
# Qwen3.8 27B on one 24 GB card) trained rows of 100 tokens at a peak of 19.2
# GB and ran out of memory on one of 4,000.
FOUR_BIT_MIN_TOKENS = 1024
# Beside a spread model's weights and rows: CUDA's own memory, the adapter,
# its gradients and its optimizer; on a small GPU, which holds a small share
# of a smaller model, a tenth of it.
SPREAD_RUNTIME = 4e9
# What a row costs by a model's widths (row_guess): bytes a token for each
# number of a dense layer's inner width, of the model's width, and of its
# width for each expert a word goes to; bytes a pair of words, once for the
# mask, and for each head of a sparse attention's indexer.
DENSE_WORK, WIDTH_WORK, EXPERT_WORK = 32, 52, 40
PAIR_ONCE, INDEX_PAIR = 4, 12
EVERY_EXPERT = ("llama4", "llama4_text")
# For each head of a plain attention, and once more.
# By the kind, on small models of it, where nothing but the pairs is large.
PLAIN_PAIR = {"gpt_oss": (8, 4), "deepseek_v4": (15, 4), "mpt": (12, 1), "gpt_neo": (12, 2), "flint": (12, 5), "bloom": (14, 2), "megatron-bert": (10, 0), "roformer": (10, 0), "rembert": (6, 0), "big_bird": (8, 0)}
PLAIN_PAIR_MOST = (14, 4)
ROW_MARGIN = 1.1
# From this many bytes a pair of words on, a row's length fills a GPU that
# holds the whole model with room to spare: its plan says the longest.
SQUARE_COUNTS = 64
# Checkpoints kept at fewer bits that the trainer opens at full width (TRL
# dequantizes them): any other quantized checkpoint needs a library the image
# does not hold.
OPENED_QUANT = ("fp8", "mxfp4")
# Weights packed in a form their config.json gives no method for: MLX's (its
# own "quantization"), NVIDIA's (hf_quant_config.json beside it), or whatever
# keeps them in one of these number types, by the Hub's count of the
# repository's values. Accepted until Train your AI session 32: 243 of the
# 1,625 open models people use most were MLX's, and none could load.
PACKED_TYPES = ("U32", "U16", "I32", "I16", "I8", "F8_E4M3", "F8_E5M2", "F8_E8M0", "F6_E2M3", "F6_E3M2", "F4")
# A file this large or larger comes in several pieces at once.
WIDE_FILE = 1 << 30
# A GPU's memory in GB by the name the machine's shape gives it, for a
# driver that did not say it (scripts/catalog.py: the smaller of a B300's two
# listed sizes).
GPU_GB = {"h100": 80, "rtxpro6000": 96, "h200": 141, "b200": 180, "b300": 268, "a100": 80, "rtx4090": 24, "rtx5090": 32}


class HubError(Exception):
    def __init__(self, words: str, status: int = 400, code: str = "bad_base"):
        super().__init__(words)
        self.status = status
        self.code = code


def parse_ref(ref) -> tuple[str, str] | None:
    """(repo, revision) for `<org>/<name>@<40 hex>`, else None."""
    if not isinstance(ref, str):
        return None
    m = REF.match(ref)
    if not m or m.group(1).startswith(".") or m.group(2).startswith(".") or ".." in ref:
        return None
    return f"{m.group(1)}/{m.group(2)}", m.group(3)


def folder_name(repo: str, revision: str) -> str:
    """The model's folder on the machine's disk: never two models in one (the
    whole revision, so no two revisions share a folder)."""
    org, name = repo.split("/", 1)
    return f"hf--{org}--{name}--{revision}"


# A file name the machine fetches: letters, digits and a few marks, in
# folders, none hidden. The door keeps its own records in hidden files beside
# the model's (.entry.json, .state.json, .<file>.pieces.json), so a
# repository can never write one; and nothing reaches outside the folder.
SAFE_NAME = re.compile(r"^[A-Za-z0-9_+=@,-][A-Za-z0-9._+=@,-]*$")


def safe_name(name: str) -> bool:
    parts = name.split("/")
    return bool(name) and len(name) <= 300 and all(SAFE_NAME.match(p) and p not in (".", "..") for p in parts)


def kept(name: str) -> bool:
    if any(part.startswith(".") for part in name.split("/")):
        return False
    low = name.lower()
    if any(p in low for p in DROP_PARTS):
        return False
    base = low.rsplit("/", 1)[-1]
    if base.startswith(("license", "licence", "notice")) or base == "readme.md":
        return True
    return low.endswith(KEEP_SUFFIXES) and not low.endswith(".py")


def _get(url: str, binary: bool = False, timeout: float = 60.0):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                data = r.read()
                return data if binary else json.loads(data.decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return None
            time.sleep(2 * (attempt + 1))
        except Exception:  # noqa: BLE001 - tried again, then said
            time.sleep(2 * (attempt + 1))
    raise HubError(f"Hugging Face did not answer for {url.split('?')[0]}", 502, "hub_unreachable")


_ARCH_CACHE: dict | None = None


def architectures() -> dict:
    global _ARCH_CACHE
    if _ARCH_CACHE is None:
        _ARCH_CACHE = json.loads(ARCHITECTURES.read_text("utf-8"))
    return _ARCH_CACHE


def support_of(architecture: str | None, archs: dict | None = None) -> dict:
    """What this image does with a model of this architecture."""
    archs = archs or architectures()
    served = archs["serves"].get(architecture or "")
    return {
        "trains": bool(architecture) and architecture in archs["trains"],
        # Its layers are named for spreading it across GPUs (transformers'
        # _no_split_modules): without them each GPU would gather it whole.
        "spreads": bool(architecture) and architecture in archs.get("spreads", ()),
        "engine": served is not None,
        "engineAdapters": bool(served and served.get("adapters")),
    }


def tokenizer_read(names) -> bool:
    """Whether the trainer opens a model's tokenizer from the files at its
    root: a tokenizer.json, or the word lists transformers builds one from by
    itself. A tiktoken or SentencePiece file alone takes a library this image
    does not hold: until Train your AI session 32 such a model was accepted
    and its job failed once the weights were down (Qwen4 35B-A3B)."""
    return "tokenizer.json" in names or {"vocab.json", "merges.txt"} <= set(names) or "vocab.txt" in names


def packed(config: dict, names, types: dict | None) -> str | None:
    """How a repository's weights are packed where its config.json names no
    method, in words, or None: plain numbers, as far as it says. (Old models
    keep their attention's masks as bytes beside plain weights: bytes count
    where they are most of the values.)"""
    if isinstance(config.get("quantization"), dict):
        return "for Apple computers (MLX)"
    if "hf_quant_config.json" in names:
        return "for NVIDIA's own engine (hf_quant_config.json)"
    types = {k: v for k, v in (types or {}).items() if isinstance(v, int) and v > 0}
    total = sum(types.values())
    if sum(types.get(k, 0) for k in PACKED_TYPES) > 0.01 * total or types.get("U8", 0) > 0.5 * total:
        return "as " + max(types, key=lambda k: types[k] if k in PACKED_TYPES or k == "U8" else 0) + " numbers"
    return None


def text_config(config: dict) -> dict:
    return config.get("text_config") if isinstance(config.get("text_config"), dict) else config


EXPERT_KEYS = ("n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts", "num_routed_experts")


def experts_of(config: dict) -> int | None:
    """How many routed experts each layer has, None for a dense model (the
    trainer reads the same keys, trainer/spread.py)."""
    t = text_config(config)
    for key in EXPERT_KEYS:
        value = t.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value).is_integer() and value > 1:
            return int(value)
    return None


def expert_width_of(config: dict) -> int | None:
    """One expert's width (the rows of its gate, or of its up), for a
    mixture of experts; None when its config names none."""
    t = text_config(config)
    for key in EXPERT_WIDTH_KEYS:
        value = t.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


# Model types whose config names no list of its mixture's layers, by how
# their own code (transformers) places them: how many first layers are dense,
# every other layer a mixture.
DENSE_FIRST_BY_TYPE = {"qwen3_5_moe": 0, "qwen3_5_moe_text": 0, "glm5_next": 3, "glm5_next_text": 3, "deepseek_v4": 0}


def moe_layers_of(config: dict) -> int | None:
    """How many of the model's layers hold routed experts, from its config
    (a list of the layers' kinds, a count of dense first layers, a list of
    dense layers, or its type's own rule), or None when it does not say. A
    layer for predicting further tokens (num_nextn_predict_layers) is not
    loaded to train and not counted."""
    t = text_config(config)
    layers = t.get("num_hidden_layers")
    if not isinstance(layers, int) or isinstance(layers, bool) or layers < 1:
        return None
    kinds = t.get("mlp_layer_types")
    if isinstance(kinds, list) and len(kinds) == layers:
        return sum(1 for k in kinds if str(k).lower() in ("sparse", "moe", "hash_moe"))
    freq = t.get("moe_layer_freq")
    if isinstance(freq, list) and len(freq) == layers:
        return sum(1 for f in freq if f)
    first = t.get("first_k_dense_replace")
    if isinstance(first, int) and not isinstance(first, bool) and first >= 0:
        step = freq if isinstance(freq, int) and not isinstance(freq, bool) and freq > 0 else 1
        return sum(1 for i in range(layers) if i >= first and i % step == 0)
    dense = t.get("dense_mlp_idx")  # Inkling's name for the same count
    if isinstance(dense, int) and not isinstance(dense, bool) and dense >= 0:
        return max(0, layers - dense)
    if "mlp_only_layers" in t or "decoder_sparse_step" in t:
        only = set(t.get("mlp_only_layers") or [])
        step = t.get("decoder_sparse_step") or 1
        if not isinstance(step, int) or step < 1:
            return None
        return sum(1 for i in range(layers) if i not in only and (i + 1) % step == 0)
    for model_type in (config.get("model_type"), t.get("model_type")):
        if model_type in DENSE_FIRST_BY_TYPE:
            return max(0, layers - DENSE_FIRST_BY_TYPE[model_type])
    return None


# How many experts a word goes to, by the names configs give it.
CHOSEN_KEYS = ("num_experts_per_tok", "num_experts_per_token", "moe_topk", "moe_top_k", "moe_k", "top_k_experts")


def attention_of(config: dict) -> dict:
    """What a row's memory hangs on beside the model's width and depth
    (row_cost): its attention heads, the heads of a sparse attention's
    indexer, how many streams run between its layers (hyper-connections:
    DeepSeek V4 and GLM-5.3 Flash carry four, where others carry one), a
    dense layer's inner width, and how many experts a word goes to."""
    t = text_config(config)
    whole = lambda key: t.get(key) if isinstance(t.get(key), int) and not isinstance(t.get(key), bool) and t.get(key) > 0 else None
    chosen = next((whole(k) for k in CHOSEN_KEYS if whole(k)), None)
    return {"heads": whole("num_attention_heads"), "index_heads": whole("index_n_heads"), "streams": whole("hc_mult") or 1, "ff": whole("intermediate_size"), "chosen": chosen}


def is_moe(config: dict) -> bool:
    t = text_config(config)
    if experts_of(config):
        return True
    return "moe" in str(config.get("model_type", "")).lower() or "moe" in str(t.get("model_type", "")).lower()


def read_entry(repo: str, revision: str, get=_get) -> dict:
    """The model's entry at this revision, in models.json's shape, from
    Hugging Face's API; HubError in words when the machine cannot fetch it
    or this image cannot train it."""
    info = get(f"{HUB}/api/models/{repo}/revision/{revision}?blobs=true")
    if info is None:
        raise HubError(f"no model {repo} at revision {revision[:12]} on Hugging Face (or it is private)", 404, "unknown_base")
    if info.get("private"):
        raise HubError(f"{repo} is private: a machine fetches only models open to everyone", 400, "private_model")
    if info.get("gated"):
        raise HubError(f"{repo} asks each person to accept its terms on Hugging Face before downloading it; a machine fetches only models open to everyone", 400, "gated_model")
    if info.get("sha") and info["sha"] != revision:
        raise HubError(f"Hugging Face answered revision {str(info['sha'])[:12]} for {revision[:12]}", 502, "hub_mismatch")
    files, licenses = [], []
    for s in info.get("siblings") or []:
        name = s.get("rfilename") or ""
        if not name or not kept(name):
            continue
        if not safe_name(name):
            if name.endswith(".safetensors") or name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                raise HubError(f"{repo} names a file the machine does not fetch ({name[:80]!r}: letters, digits and . _ - + = @ , only)", 400, "bad_file_name")
            continue
        lfs = s.get("lfs") or {}
        size = s.get("size") if s.get("size") is not None else lfs.get("size")
        if not isinstance(size, int):
            raise HubError(f"{repo}: Hugging Face gives no size for {name}", 502, "hub_mismatch")
        f = {"name": name, "size": size}
        if lfs.get("sha256"):
            f["sha256"] = lfs["sha256"]
        elif s.get("blobId"):
            f["blob"] = s["blobId"]
        else:
            raise HubError(f"{repo}: Hugging Face gives no hash for {name}", 502, "hub_mismatch")
        files.append(f)
        if name.rsplit("/", 1)[-1].upper().startswith(("LICENSE", "LICENCE")):
            licenses.append(name)
    names = {f["name"] for f in files}
    weights = sum(f["size"] for f in files if f["name"].endswith(".safetensors"))
    if not weights:
        raise HubError(f"{repo} has no weights in safetensors, the only form a machine loads", 400, "no_safetensors")
    if "config.json" not in names:
        raise HubError(f"{repo} has no config.json at its root", 400, "no_config")
    config = get(f"{HUB}/{repo}/resolve/{revision}/config.json") or {}
    architecture = (config.get("architectures") or [None])[0]
    support = support_of(architecture)
    needs = architectures().get("needsLibrary", {}).get(architecture or "")
    if needs:
        raise HubError(f"{repo} is a {architecture}: {needs}, so it cannot be trained here yet", 400, "needs_library")
    if not support["trains"]:
        raise HubError(
            f"{repo} is a {architecture or 'model of no named architecture'}, which this image's transformers does not load "
            "without code from the model's own repository, and a machine runs no such code: it cannot be trained here yet",
            400, "needs_maker_code")
    if not names & {"model.safetensors", "model.safetensors.index.json"} and not config.get("transformers_weights"):
        # (Mistral Large 4 names its own file in its config.)
        raise HubError(f"{repo} keeps its weights under names this image's transformers does not look for (model.safetensors, or model.safetensors.index.json, "
                       "at its root): it cannot be trained here yet", 400, "no_safetensors")
    if config.get("model_type") not in architectures()["kinds"]:
        # Its class is known and its kind is its maker's own (Kimi K2: DeepSeek
        # V3's class, "kimi_k2"): the trainer opens a model by its kind.
        raise HubError(
            f"{repo} says it is of the kind {str(config.get('model_type'))[:60]!r}, which this image's transformers does not open "
            "without code from the model's own repository, and a machine runs no such code: it cannot be trained here yet",
            400, "needs_maker_code")
    if not tokenizer_read(names):
        other = sorted(n for n in names if n in ("tiktoken.model", "tokenizer.model", "tekken.json") or n.endswith(".tiktoken"))
        raise HubError(
            f"{repo} keeps its tokenizer in {other[0]} alone, a form this image's trainer does not read: a model with a tokenizer.json at its root trains" if other
            else f"{repo} has no tokenizer at its root", 400, "no_tokenizer")
    card = str((info.get("cardData") or {}).get("license") or "").strip()
    first = ""
    if licenses:
        text = get(f"{HUB}/{repo}/resolve/{revision}/{licenses[0]}", binary=True) or b""
        first = next((l.strip() for l in text.decode("utf-8", "replace").splitlines() if l.strip()), "")[:120]
    quant = (config.get("quantization_config") or {}).get("quant_method") if isinstance(config.get("quantization_config"), dict) else None
    if quant and str(quant).lower() not in OPENED_QUANT:
        raise HubError(f"{repo} keeps its weights as {quant}, a form this image's trainer does not open: the model at full or 8-bit precision trains", 400, "quantized_model")
    how = None if quant else packed(config, names, (info.get("safetensors") or {}).get("parameters"))
    if how:
        raise HubError(f"{repo} keeps its weights packed {how}, a form this image's trainer does not open: the model it was made from trains", 400, "quantized_model")
    t = text_config(config)
    params = (info.get("safetensors") or {}).get("total")
    return {
        "id": f"{repo}@{revision}", "name": repo.split("/", 1)[1], "maker": repo.split("/", 1)[0], "repo": repo, "revision": revision,
        "license": {"spdx": card or "unknown", "file": licenses[0] if licenses else None, "first_line": first},
        "architecture": architecture, "model_type": config.get("model_type"),
        "params": params if isinstance(params, int) else None,
        "bytes": sum(f["size"] for f in files), "weights_bytes": weights,
        "layers": t.get("num_hidden_layers") if isinstance(t.get("num_hidden_layers"), int) else None,
        "vocab": t.get("vocab_size") if isinstance(t.get("vocab_size"), int) else None,
        "hidden": t.get("hidden_size") if isinstance(t.get("hidden_size"), int) else None,
        **attention_of(config),
        "quantized": quant, "moe": is_moe(config), "experts": experts_of(config),
        "expert_width": expert_width_of(config) if is_moe(config) else None,
        "moe_layers": moe_layers_of(config) if is_moe(config) else None, "listed": False, **support,
        "files": sorted(files, key=lambda f: f["name"]),
    }


def experts_whole(entry: dict, gpus: int) -> bool:
    """Whether the trainer keeps this mixture's experts whole on their own
    GPU across `gpus` (trainer/spread.py: its model type keeps them so, and
    its experts divide by the GPUs), so no layer's experts are gathered."""
    experts = entry.get("experts")
    return (isinstance(experts, int) and gpus > 1 and experts % gpus == 0
            and (entry.get("model_type") in architectures().get("expertsWhole", ()) or experts_left(entry)))


# Model types whose adapter trained at 16 bits no serving process of this
# image answers with: vLLM's own class for DeepSeek V4 names its layers as
# its maker does (wq_a, wkv), not as the adapter does (the second model's
# review of Train your AI session 32, finding 3). Trained with its experts at
# 4 bits, transformers serves it.
SERVED_AT_4_BITS_ALONE = ("deepseek_v4",)
# What answering holds on each GPU beside a model's layers (server/serve.py
# alone_device_map): a tenth of the GPU and 2 GiB for chats. The engine
# holds the weights in nine tenths of each GPU with room for chats beside
# them (server/engine.py GPU_SHARE), transformers the whole model and a
# tenth more (door/serving.py SERVE_ROOM).
ANSWER_SHARE, ANSWER_ROOM = 0.9, 2 * 2**30
ENGINE_SHARE, ENGINE_GPUS = 0.85, (1, 2, 4, 8)
WHOLE_ROOM = 1.1


def answer_need(entry: dict, gpus: int, bits: int | None = None) -> float | None:
    """The GPU memory each of one machine's `gpus` GPUs needs to answer with
    this model once it is trained spread. Trained with its experts alone at 4
    bits (`bits` 4, server/serve.py): its share of the layers, one layer more
    where they do not divide evenly, one layer's experts read back to 16 bits
    as they compute, and room for a chat. At 16 bits: the least of the
    engine's, which reads a checkpoint as its files keep it (one kept at 8
    bits stays at 8) across 1, 2, 4 or 8 GPUs, and transformers', at 16 bits
    or at 4. None when the entry does not say enough."""
    if gpus < 1:
        return None
    if bits == 4:
        layer, layers = experts_layer_values(entry), entry.get("layers")
        if layer is None or experts_values(entry) is None or not isinstance(layers, int) or layers < 1:
            return None
        held = alone_bytes(entry)
        return (held / gpus + (held / layers if gpus > 1 else 0) + 2 * layer + ANSWER_ROOM) / ANSWER_SHARE
    needs = [(train_bytes(entry) if four_bit_problem(entry) else four_bit_bytes(entry)) * WHOLE_ROOM / gpus]
    support, files = support_of(entry.get("architecture")), int(entry.get("weights_bytes") or entry.get("bytes") or 0)
    if support["engine"] and support["engineAdapters"] and files:
        heads = entry.get("heads")
        across = max(t for t in ENGINE_GPUS if t <= gpus and (not isinstance(heads, int) or heads < 1 or heads % t == 0))
        needs.append(files / across / ENGINE_SHARE)
    return min(needs) or None


def answer_problem(entry: dict, parallel: dict | None, gpus: list[float]) -> str | None:
    """Why a machine of `gpus` (GB each) does not hold the model to answer
    with it once it is trained spread as `parallel` says, or None. Several
    machines train on all their GPUs, and the first one answers on its own
    alone; a model trained at 4 bits answers with a layer's experts at 16
    bits on one GPU, which training cuts across them all."""
    if not gpus or (parallel or {}).get("parallel") != "shard":
        return None
    n, each = len(gpus), min(gpus)
    need = answer_need(entry, n, parallel.get("bits"))
    if not each or need is None or need <= each * 1e9:
        return None
    return f"answering takes about {need / 1e9:.0f} GB on {'its GPU, which holds' if n == 1 else f'each of its {n} GPUs, which hold'} {each:.0f}"


def experts_left(entry: dict) -> bool:
    """Whether an adapter spread across GPUs leaves this mixture's experts
    alone where one on a single GPU trains them (architectures.json
    expertsLeft: GLM-5.3, DeepSeek V3, Qwen3's mixtures): each GPU then keeps
    its own experts whole, a machine several times smaller holds the model,
    and the engine serves the adapter. Never for a job that goes on from an
    adapter that trained them ("expertsTrained", door/jobs.py): it keeps its
    shape, and its experts are gathered."""
    return entry.get("model_type") in architectures().get("expertsLeft", ()) and not entry.get("expertsTrained")


def entry_spreads(entry: dict) -> bool:
    if "spreads" in entry:
        return bool(entry["spreads"])
    return support_of(entry.get("architecture")).get("spreads", False) if entry.get("architecture") else False


def train_bytes(entry: dict) -> int:
    """The weights' size as the trainer holds them, in bf16: two bytes a
    parameter. A checkpoint kept at 8 bits or fewer is opened at full width
    to train (TRL dequantizes it), so its files' size undercounts."""
    params = entry.get("params")
    if isinstance(params, int) and params > 0:
        return params * 2
    weights = int(entry.get("weights_bytes") or entry.get("bytes") or 0)
    return weights * 2 if entry.get("quantized") else weights


def experts_at_4_bits(entry: dict, spread: bool = False) -> bool:
    """Whether this mixture's experts are read at 4 bits by the trainer and
    both serving processes (trainer/fourbit.py): its model type is listed
    in architectures.json's fourBitExperts (transformers holds its experts
    as one tensor a projection, laid out as the engine keeps them, and the
    adapter leaves them alone), or, `spread` across GPUs, in its
    fourBitSpread (the same layout, its experts left alone there:
    experts_left)."""
    if not entry.get("moe"):
        return False
    kind = entry.get("model_type")
    return kind in architectures().get("fourBitExperts", ()) or bool(spread and experts_left(entry) and kind in architectures().get("fourBitSpread", ()))


def experts_four(entry: dict, opened: bool = False) -> bool:
    """The door's one decision, from the base model's entry: whether a
    mixture's experts are made 4 bits wherever its weights are read at 4
    bits (its type listed, its experts' size known and within what
    bitsandbytes counts). The job carries it to the trainer (door/jobs.py)
    and the serving spec to both serving processes (door/serving.py), so
    none of them reads it from the model's own config, which can name
    experts a dense model has none of, or write their count as 128.0 (the
    second model's review of Train your AI session 28, third pass)."""
    return experts_at_4_bits(entry, opened) and four_bit_problem(entry, opened) is None


def alone_bytes(entry: dict) -> int:
    """The weights' size with a mixture's experts alone at 4 bits (the
    "block" format) and every other weight at 16 bits, as a model trained
    spread at 4 bits is served; four_bit_bytes when the entry does not say
    its experts' size."""
    experts = experts_values(entry)
    if experts is None:
        return four_bit_bytes(entry)
    return int(experts * EXPERT_BLOCK_BYTES + (entry["params"] - experts) * 2)


def experts_layer_values(entry: dict) -> int | None:
    """How many values one layer's experts hold (gate, up and down), or
    None when the entry does not say its experts, their width and the
    model's width."""
    sizes = (entry.get("experts"), entry.get("expert_width"), entry.get("hidden"))
    if all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in sizes):
        return 3 * sizes[0] * sizes[1] * sizes[2]
    return None


def four_bit_problem(entry: dict, opened: bool = False) -> str | None:
    """Why an adapter on this model cannot train on its weights read at 4
    bits, or None. `opened`: its experts alone at 4 bits, spread across GPUs
    (four_bit_spread_plan), where a checkpoint kept at 8 bits (or MXFP4) is
    opened to 16 bits first, as at full width."""
    if entry.get("moe") and not experts_at_4_bits(entry, opened):
        why = architectures().get("notFourBit", {}).get(entry.get("model_type") or "")
        return why or "a mixture of experts of this kind keeps its experts' weights at full width at 4 bits"
    if entry.get("moe"):
        values = experts_layer_values(entry)
        if values is None:
            return "its config does not say how large its experts are, so the room they need at 4 bits is not known"
        # The "block" format (FORMAT_NEW) makes a layer's experts 4 bits in
        # runs of whole experts: one expert's weights (its gate and up
        # together the largest) are a whole number of blocks and fit one
        # call (the second model's decision of Train your AI session 30;
        # train-v0.19.0 took the whole layer in one call).
        width, hidden = entry["expert_width"], entry["hidden"]
        if (width * hidden) % FOUR_BIT_BLOCK:
            return f"one expert's weights are not a whole number of the 4-bit code's blocks of {FOUR_BIT_BLOCK} values"
        if 2 * width * hidden > FOUR_BIT_MAX_VALUES:
            return (f"one expert's weights hold {2 * width * hidden:,} values in one tensor, more than the 4-bit code takes at once "
                    f"({FOUR_BIT_MAX_VALUES:,})")
    if entry.get("quantized") and not (opened and str(entry["quantized"]).lower() in OPENED_QUANT):
        return f"its weights are kept as {entry['quantized']}, which is read at full width, not at 4 bits"
    return None


def experts_values(entry: dict) -> int | None:
    """How many values the model's routed experts hold in all (one layer's
    times the layers that hold experts), or None when the entry does not
    say, or says more than the model's parameters."""
    layer, layers, params = experts_layer_values(entry), entry.get("moe_layers"), entry.get("params")
    if layer is None or not isinstance(layers, int) or isinstance(layers, bool) or layers < 1:
        return None
    total = layer * layers
    if not (isinstance(params, int) and 0 < total <= params):
        return None
    return total


def four_bit_spread_need(entry: dict, gpus: int) -> float | None:
    """The GPU memory each of `gpus` GPUs needs beside its rows to train an
    adapter on a mixture whose experts alone are read at 4 bits, spread
    across them (trainer/spread.py with experts_four): its share of the
    experts at 4 bits (EXPERT_BLOCK_BYTES a value: the "block" format) and of
    every other weight at 16 bits, a quarter more, the layers being worked on
    gathered whole at 16 bits, and one layer's own experts read back to 16
    bits twice over (the layer computing, and its copy for the backward
    pass). None when the entry does not say its experts' size."""
    experts = experts_values(entry)
    if experts is None:
        return None
    rest = entry["params"] - experts
    layers = entry.get("layers") or 32
    share = (experts * EXPERT_BLOCK_BYTES + rest * 2) / gpus * LORA_ROOM
    return share + LAYERS_HELD * rest * 2 / layers + 2 * 2 * experts_layer_values(entry) / gpus


def four_bit_spread_plan(entry: dict, gpus_gb: list[float], rows: int = 1) -> dict | None:
    """An adapter on a mixture spread across every GPU of the machine with
    its routed experts alone read at 4 bits (each GPU its own whole experts,
    the rest at 16 bits spread as at full width), or None: one GPU, a model
    whose experts are not kept whole on their GPUs, or one whose experts'
    size the entry does not say, or no room for a row of
    FOUR_BIT_MIN_TOKENS. `tokens`: about the longest row each GPU holds, or
    the tokens of a step of `rows` (step_tokens)."""
    n = len(gpus_gb)
    if n < 2 or not entry_spreads(entry) or not experts_at_4_bits(entry, True) or not experts_whole(entry, n) or four_bit_problem(entry, opened=True):
        return None
    need = four_bit_spread_need(entry, n)
    if need is None:
        return None
    tokens = step_tokens(entry, min(gpus_gb) * 1e9 - need, rows, spread=True)
    if tokens is None:
        return None
    return {"parallel": "shard", "gpus": n, "bits": 4, "perGpuGb": round(need / 1e9, 1), "tokens": tokens}


def row_key(entry: dict) -> str:
    """A model's kind and size, as architectures.json's "rowCost" names it:
    every model trained further from one keeps them."""
    experts = f"x{entry['experts']}" if isinstance(entry.get("experts"), int) and entry["experts"] > 1 else ""
    return f"{entry.get('model_type')}/{entry.get('hidden')}x{entry.get('layers')}{experts}"


def row_guess(entry: dict) -> tuple[float, float]:
    """The bytes a token and the bytes a pair of words a row takes, by the
    model's widths alone: every layer's input kept, and one layer worked on at
    a time (the largest of a dense layer's work and a mixture's)."""
    whole = lambda key: entry.get(key) if isinstance(entry.get(key), int) and not isinstance(entry.get(key), bool) and entry.get(key) > 0 else 0
    _, layers, hidden = _shape(entry)
    streams = whole("streams") or 1
    beside = WIDTH_WORK * hidden * streams
    # (Llama 4's code runs every expert on every token.)
    chosen = whole("experts") if entry.get("model_type") in EVERY_EXPERT else whole("chosen") or 8
    work = max(DENSE_WORK * (whole("ff") or 4 * hidden), EXPERT_WORK * hidden * chosen if entry.get("moe") else 0) + beside
    a_head, once = PLAIN_PAIR.get(entry.get("model_type"), PLAIN_PAIR_MOST) if entry.get("model_type") in architectures().get("eagerOnly", ()) else (0, PAIR_ONCE)
    return 2 * hidden * streams * layers + work, a_head * (whole("heads") or 64) + once + INDEX_PAIR * whole("index_heads")


def row_cost(entry: dict) -> tuple[float, float]:
    """The bytes a token and the bytes a pair of words of a row take on a GPU
    beside the weights while an adapter trains, its scores over the
    vocabulary apart, with a tenth more. Counted on the model itself
    (architectures.json "rowCost": trainer/rowroom.py on it at its real size,
    scripts/row_table.py). For a size nobody counted, row_guess's, as far over
    or under as its kind's counted sizes stood from it ("rowKinds"), and for a
    kind nobody counted the furthest over of all.

    (A formula of the width alone stood here until Train your AI session 32:
    a row of 4,096 tokens took GLM-5.3 Flash 64 GB where it said 14, and
    Qwen3.6 35B-A3B twice what it said.)"""
    archs = architectures()
    known = (archs.get("rowCost") or {}).get(row_key(entry))
    if known:
        return known[0] * ROW_MARGIN, known[1] * ROW_MARGIN
    token, pair = row_guess(entry)
    kinds = archs.get("rowKinds") or {}
    return token * kinds.get(entry.get("model_type") or "", kinds.get("*", 2.0)) * ROW_MARGIN, pair * ROW_MARGIN


def token_bytes(entry: dict, spread: bool = False) -> int:
    """A row's GPU memory per token while an adapter trains: row_cost's, and
    two bytes a word of the vocabulary for its scores (full_token_bytes says
    why no more). On one GPU at 4 bits never under what those plans were
    proven with: twelve bytes a word, and each layer's input twice over
    (more than a row takes: 0.9 MB a token measured on Qwen3 14B where that
    counts 2.6, Train your AI session 21)."""
    vocab, layers, hidden = _shape(entry)
    counted = 2 * vocab + int(row_cost(entry)[0])
    if spread:
        return counted
    proven = 12 * vocab + 4 * hidden * layers
    # (A kind nobody counted is planned on one GPU as it was.)
    return max(counted, proven) if entry.get("model_type") in (architectures().get("rowKinds") or {}) else proven


def square_bytes(entry: dict) -> float:
    """What a row takes by the square of its length, bytes a pair of words, on
    top of token_bytes: next to nothing with PyTorch's own attention. A model
    transformers runs with its plain attention alone (architectures.json
    `eagerOnly`) holds a score a pair of words a head; a sparse attention's
    indexer scores every pair too. One layer at a time: the others' are
    worked out again on the way back."""
    return row_cost(entry)[1]


def row_need(entry: dict, tokens: int, spread: bool = False) -> float:
    """The GPU memory a row of `tokens` takes while an adapter trains."""
    return token_bytes(entry, spread) * tokens + square_bytes(entry) * tokens * tokens


def row_tokens(entry: dict, room: float, spread: bool = False) -> int:
    """The longest row `room` bytes hold. Several shorter rows of as many
    tokens in all take no more: the square falls faster than the count."""
    if room <= 0:
        return 0
    return _longest(token_bytes(entry, spread), square_bytes(entry), room)


def _longest(token: float, pair: float, room: float) -> int:
    """The most tokens of one row `room` bytes hold, at so many a token and a
    pair of words."""
    if room <= 0:
        return 0
    return int(room // token) if not pair else int((math.sqrt(token * token + 4 * pair * room) - token) / (2 * pair))


def step_tokens(entry: dict, room: float, rows: int = 1, spread: bool = False) -> int | None:
    """About how many tokens a step holds in `room` bytes, `rows` rows at once
    and all of them alike (a pair's two answers, a reward prompt's every one):
    each has its share of the room, and where a row's square counts, several
    short ones hold far more together than one long one. None where the room
    does not hold a row of FOUR_BIT_MIN_TOKENS. In whole rows of 256 tokens,
    or of less for many."""
    if row_tokens(entry, room, spread) < FOUR_BIT_MIN_TOKENS:
        return None
    if rows == 1:
        return row_tokens(entry, room, spread) // 256 * 256
    return row_tokens(entry, room / rows, spread) // 32 * 32 * rows


def full_token_bytes(entry: dict, kept: bool = False) -> int:
    """The same where every weight trains: each layer's kept input at 32 bits
    (the weights are, so what goes from layer to layer is) and half as much
    again for the layer being worked on, and two bytes a word of the
    vocabulary for its scores. TRL 1.19 never holds a row's scores over the
    whole vocabulary, for any goal: it works them out 4,096 tokens by 32,768
    words at a time (trl/kernels/chunked_logprob.py), a room of its own that
    this more than covers from a few thousand tokens on. (The second model's
    review of Train your AI session 31: twelve bytes a word left out rows
    that fit.) `kept`: every layer's work stays on the GPU
    (FULL_KEPT_BYTES)."""
    vocab, layers, hidden = _shape(entry)
    return 2 * vocab + (FULL_KEPT_BYTES if kept else 6) * hidden * layers


def _shape(entry: dict) -> tuple[int, int, int]:
    """A model's vocabulary, layers and width; unknown ones guessed from the
    parameters (a 152,000-word vocabulary, a width from 12 x layers x width
    squared)."""
    vocab = entry.get("vocab") if isinstance(entry.get("vocab"), int) and entry.get("vocab") > 0 else 152_000
    layers = entry.get("layers") if isinstance(entry.get("layers"), int) and entry.get("layers") > 0 else 48
    hidden = entry.get("hidden") if isinstance(entry.get("hidden"), int) and entry.get("hidden") > 0 else None
    if hidden is None:
        params = entry.get("params") if isinstance(entry.get("params"), int) and entry.get("params") > 0 else train_bytes(entry) // 2
        hidden = max(1024, int((params / (12 * layers)) ** 0.5))
    return vocab, layers, hidden


def four_bit_need(entry: dict) -> float:
    """The GPU memory an adapter at 4 bits needs beside its rows: the
    weights at 4 bits with a quarter more, and for a mixture one layer's
    experts read back to 16 bits twice over (the layer computing, and its
    copy for the backward pass; the second model's review of Train your AI
    session 28, finding 5)."""
    need = four_bit_bytes(entry) * LORA_ROOM
    if entry.get("moe"):
        need += 2 * 2 * (experts_layer_values(entry) or 0)
    return need


def four_bit_plan(entry: dict, gpus_gb: list[float], rows: int = 1) -> dict | None:
    """An adapter on the weights read at 4 bits, on one GPU (the first of a
    machine's), or None when it does not fit with room for a row of
    FOUR_BIT_MIN_TOKENS, or the model does not train at 4 bits. `tokens`:
    about the longest row the GPU holds beside the weights, or the tokens of
    a step of `rows` (step_tokens)."""
    if not gpus_gb or four_bit_problem(entry):
        return None
    need = four_bit_need(entry)
    tokens = step_tokens(entry, gpus_gb[0] * 1e9 - need, rows)
    if tokens is None:
        return None
    return {"parallel": "one", "gpus": 1, "bits": 4, "perGpuGb": round(need / 1e9, 1), "tokens": tokens}


def four_bit_bytes(entry: dict) -> int:
    """The weights' size read at 4 bits (FOUR_BIT_BYTES a parameter)."""
    params = entry.get("params")
    if not (isinstance(params, int) and params > 0):
        params = train_bytes(entry) // 2
    return int(params * FOUR_BIT_BYTES)


def second_copy(goal: str | None, settings: dict | None) -> bool:
    """Whether a job that trains every weight holds a second copy of the
    model beside the one it trains: "prefer" always, "reward" when its
    settings give it a "beta" above zero (its default is zero)."""
    return goal == "prefer" or (goal == "reward" and float((settings or {}).get("beta") or 0) > 0)


def full_need(entry: dict, copy: bool = False, gpus: int = 1, kept: bool = False) -> float:
    """The GPU memory every weight trained needs beside its rows, on each
    GPU (`copy`: second_copy). With a copy on each of several, every gradient
    is held twice, at 32 bits: the weight's own, and in the bucket PyTorch
    sends it to the others in (DistributedDataParallel's
    gradient_as_bucket_view, off in accelerate; transformers does not set
    it). `kept`: the 16-bit copy each weight was read as stays too, with
    every layer's work."""
    return train_bytes(entry) * (FULL_ROOM + (FULL_COPY if copy else 0.0) + (FULL_COPY if gpus > 1 else 0.0) + (1.0 if kept else 0.0))


def full_plan(entry: dict, gpus_gb: list[float], copy: bool = False, kept: bool = False, rows: int = 1) -> dict | None:
    """Every weight trained: as a copy on each GPU, else on the first alone
    where one holds it and a copy on each would not (its gradients twice
    over: full_need), or None when no GPU holds it with a row of
    FULL_MIN_TOKENS (FULL_KEPT_TOKENS where every layer's work is `kept`).
    `tokens`: about how many a step holds on each GPU, all its rows
    together."""
    for n in dict.fromkeys((len(gpus_gb), 1)) if gpus_gb else ():
        need = full_need(entry, copy, n, kept)
        # (A plain attention's square stands beside every weight trained too.)
        pair = square_bytes(entry) if square_bytes(entry) >= SQUARE_COUNTS else 0
        tokens = _longest(full_token_bytes(entry, kept), pair, (min(gpus_gb[:n]) * 1e9 - need) / rows) * rows
        if tokens >= (FULL_KEPT_TOKENS if kept else FULL_MIN_TOKENS):
            return {"parallel": "one" if n == 1 else "replica", "gpus": n, "perGpuGb": round(need / 1e9, 1), "tokens": tokens // 256 * 256}
    return None


def plan_for(entry: dict, gpus_gb: list[float], method: str = "lora", bits: int | None = None, copy: bool = False, kept: bool = False, rows: int = 1) -> dict | None:
    """How a model trains on a machine with these GPUs (each one's memory in
    GB), or None when it does not fit:

      one      one GPU holds it;
      replica  each of the machine's GPUs holds a copy, and each trains a share
               of every step;
      shard    the weights are spread across every GPU (FSDP2), each holding
               its share and the layers being worked on;
      bits 4   an adapter on the weights read at 4 bits, on one GPU, where
               none of the above fits (or where the settings ask it); else,
               for a mixture whose experts are kept whole on their GPUs,
               spread across every GPU with its experts alone at 4 bits.

    An estimate (scripts/catalog.py's room for one GPU; for a spread model
    each GPU's share of the weights with the same room, plus two layers in
    full); the first run of each size on its machine is what proves it.
    `bits` 16 never reads the weights at 4 bits, 4 always does, None does
    when nothing at full width fits. `copy`: a job that trains every weight
    and holds a second copy of the model (second_copy); `kept`: one that
    keeps every layer's work on the GPU (FULL_KEPT_TOKENS). `rows`: how many
    rows a step holds at the least, a pair of answers its two and the reward
    goal every answer to a prompt (`tokens` is theirs together)."""
    if method == "full":
        return full_plan(entry, gpus_gb, copy, kept, rows) if bits != 4 else None
    if bits == 4:
        return four_bit_plan(entry, gpus_gb, rows) or four_bit_spread_plan(entry, gpus_gb, rows)
    plan = _plan_full_width(entry, gpus_gb, rows)
    if plan is None and bits is None:
        return four_bit_plan(entry, gpus_gb, rows) or four_bit_spread_plan(entry, gpus_gb, rows)
    return plan


def _plan_full_width(entry: dict, gpus_gb: list[float], rows: int = 1) -> dict | None:
    """An adapter on the weights at 16 bits."""
    if not gpus_gb:
        return None
    n = len(gpus_gb)
    each = min(gpus_gb) * 1e9
    w = train_bytes(entry)
    if w * LORA_ROOM <= each:
        held = {"parallel": "one" if n == 1 else "replica", "gpus": n, "perGpuGb": round(w * LORA_ROOM / 1e9, 1)}
        if square_bytes(entry) < SQUARE_COUNTS:
            return held
        # A row's length is what fills this GPU: gpt-oss 20B on one of 80 GB
        # holds about 7,000 tokens, and chats with tools are longer.
        tokens = step_tokens(entry, each - w - min(SPREAD_RUNTIME, each / 10), rows, spread=True)
        if tokens is not None:
            return {**held, "tokens": tokens}
    # Spread across GPUs: adapters alone (every weight spread was never run),
    # on an architecture whose layers are named for it.
    if n < 2 or not entry_spreads(entry):
        return None
    layers = entry.get("layers") or 0
    layer = w / layers if layers else w / 32
    whole = entry.get("moe") and experts_whole(entry, n)
    held = LAYERS_HELD_GATHERED if entry.get("moe") and not whole else LAYERS_HELD
    if whole and layers:
        # Kept whole on their GPUs, the experts are never gathered: a layer
        # being worked on brings the rest of its weights alone (DeepSeek V4
        # Pro's is 1.7 GB of a layer's 52).
        layer = max(0, w - 2 * (experts_values(entry) or 0)) / layers
    per = w / n * LORA_ROOM + held * layer
    if per > each:
        return None
    # The longest row each GPU holds beside its share of the weights, the
    # layers being worked on, one layer's own experts copied while they work
    # (FSDP2's), and the runtime with the adapter.
    copied = 2 * (experts_layer_values(entry) or 0) / n if whole else 0
    tokens = step_tokens(entry, each - w / n - held * layer - copied - min(SPREAD_RUNTIME, each / 10), rows, spread=True)
    if tokens is None:
        return None
    return {"parallel": "shard", "gpus": n, "perGpuGb": round(per / 1e9, 1), "tokens": tokens}
