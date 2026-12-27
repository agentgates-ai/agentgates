"""Writes architectures.json: which model architectures this image trains and
serves, so a machine (door/hub.py) and the owner's computer (the CLI, before
anything is paid) say the same thing about any model a person names.

    python3 -I scripts/architectures.py <transformers source> <vllm source> <peft source> > architectures.json

Read from the two libraries' own source files, parsed and never run:

- trains: the classes transformers names for a model that writes text
  (MODEL_FOR_CAUSAL_LM_MAPPING_NAMES) or reads images and writes text
  (MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES), the class a model's
  config.json names in "architectures" and the trainer loads with no code
  from the model's repository;
- kinds: every "model_type" a config.json can name that transformers opens
  with no code from the repository (its CONFIG_MAPPING_NAMES): a model can
  name a class of `trains` and a kind of its maker's own (Kimi K2: DeepSeek
  V3's class, "kimi_k2"), and the trainer opens its config by the kind;
- serves: the architectures vLLM serves (its registry's text and multimodal
  models), and whether its class takes an adapter (SupportsLoRA among its
  bases, followed through the classes it builds on);
- fourBitExperts: the model types whose experts the trainer and both
  serving processes read at 4 bits (trainer/fourbit.py): every experts
  class of the model's modeling file is one transformers dispatches, with
  the layout the engine keeps, holding only its gate-and-up (or up) and its
  down tensors, and PEFT's adapter leaves the experts alone;
- expertsWhole: the model types (a config.json's "model_type", which one
  class can serve several of) whose experts the trainer keeps whole on
  their own GPU when it spreads the model (trainer/spread.py): the model's
  config plans its experts so and nothing else (a base_model_ep_plan that
  dispatches the tokens to them, every rule of it on the experts), and
  PEFT's adapter leaves them alone (PEFT trains the fused experts of the
  model types transformers converts the way Mixtral's and Qwen2-MoE's files
  are);
- expertsLeft: the model types that plan their experts so and whose experts
  PEFT would train: on one GPU the trainer's adapter trains them; spread
  across GPUs it leaves them alone (trainer/adapter.py leave_experts_alone),
  so each GPU keeps its own whole, and the engine serves the adapter;
- eagerOnly: the model types transformers runs with its plain attention alone
  (no `_supports_sdpa`): it holds a score a pair of words, so a row's memory
  grows with the square of its length (door/hub.py row_costs);
- fourBitSpread: those of expertsLeft whose experts have the layout read at 4
  bits, once spread so.

The image's build checks the file against the libraries it installed
(tests/test_hub.py inside the image), so it cannot drift from them.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path


def literal_mapping(path: Path, name: str) -> dict:
    """A module-level `name = OrderedDict([...])` or `name = {...}` of
    string literals, as a dict."""
    tree = ast.parse(path.read_text("utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(isinstance(t, ast.Name) and t.id == name for t in targets):
                continue
            value = node.value
            if isinstance(value, ast.Call):  # OrderedDict([...])
                value = value.args[0]
            return dict(ast.literal_eval(value)) if not isinstance(value, ast.Dict) else {
                ast.literal_eval(k): ast.literal_eval(v) for k, v in zip(value.keys, value.values)}
    raise SystemExit(f"{path}: no {name}")


def config_kinds(auto: Path) -> set[str]:
    """Every model_type transformers' AutoConfig opens: its generated
    mapping, and what configuration_auto.py adds to it by hand (an update,
    and a mapping joined from two)."""
    out = set(literal_mapping(auto / "auto_mappings.py", "CONFIG_MAPPING_NAMES"))
    for node in ast.parse((auto / "configuration_auto.py").read_text("utf-8")).body:
        call = node.value if isinstance(node, (ast.Expr, ast.Assign)) and isinstance(node.value, ast.Call) else None
        if call is None:
            continue
        updates = isinstance(call.func, ast.Attribute) and call.func.attr == "update" and isinstance(call.func.value, ast.Name) and call.func.value.id == "CONFIG_MAPPING_NAMES"
        joins = isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CONFIG_MAPPING_NAMES" for t in node.targets)
        if updates or joins:
            for value in [*call.args, *(k.value for k in call.keywords)]:
                out |= set(string_dict(value))
    return out


def class_names(value) -> list[str]:
    """A mapping value: one class name, or a tuple of them."""
    if isinstance(value, str):
        return [value]
    return [v for v in value if isinstance(v, str)]


class Lora:
    """Whether a vLLM model class takes an adapter: SupportsLoRA among its
    bases, or among the bases of a class it builds on, followed through the
    files it imports them from (vLLM's model_executor/models, its newer
    models folder, and its Transformers backend's package)."""

    def __init__(self, vllm_dir: Path):
        self.root = vllm_dir  # the folder that holds vllm's own __init__.py
        self.trees: dict[Path, ast.Module | None] = {}
        # Only a yes is kept: a no found while a class it builds on was still
        # being read could be a yes by another of its bases.
        self.yes: set[tuple[Path, str]] = set()
        self.visiting: set[tuple[Path, str]] = set()

    def file_of(self, module: str, here: Path | None = None, level: int = 0) -> Path | None:
        """The source file of a module named in the registry or an import:
        a name under model_executor/models, `vllm.<path>`, or a relative
        import from the file `here`."""
        if level:
            base = here.parent
            for _ in range(level - 1):
                base = base.parent
            parts = module.split(".") if module else []
        elif module.startswith("vllm."):
            base, parts = self.root, module.split(".")[1:]
        else:
            base, parts = self.root / "model_executor" / "models", module.split(".")
        target = base.joinpath(*parts) if parts else base
        for path in (target.with_suffix(".py"), target / "__init__.py"):
            if path.is_file():
                return path
        return None

    @staticmethod
    def module_level(body):
        for node in body:
            yield node
            if isinstance(node, ast.If):
                yield from Lora.module_level(node.body)
                yield from Lora.module_level(node.orelse)
            elif isinstance(node, ast.Try):
                yield from Lora.module_level(node.body)

    def tree(self, path: Path) -> ast.Module | None:
        if path not in self.trees:
            self.trees[path] = ast.parse(path.read_text("utf-8"))
        return self.trees[path]

    def takes(self, path: Path | None, cls: str, depth: int = 0) -> bool:
        if path is None or depth > 10:
            return False
        key = (path, cls)
        if key in self.yes:
            return True
        if key in self.visiting:
            return False
        tree = self.tree(path)
        self.visiting.add(key)
        # A name as this file knows it: the file it comes from, and its name
        # there (vLLM serves GLM-5.3 with DeepSeek V3.2's class, imported
        # `as GlmMoeDsaForCausalLM`).
        imports: dict[str, tuple[Path | None, str]] = {}
        # Imports at the module's level, those under an `if` too: a package
        # that picks its GPU maker's code binds a name once per maker, and
        # NVIDIA's binding is the one kept (the machines are NVIDIA's).
        others = ("amd", "rocm", "xpu", "cpu", "tpu", "hpu", "neuron")
        rank = lambda where: 0 if where and "nvidia" in where.parts else 2 if where and any(o in where.parts for o in others) else 1
        for node in self.module_level(tree.body):
            if isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").startswith("vllm.")):
                where = self.file_of(node.module or "", path, node.level)
                for a in node.names:
                    name = a.asname or a.name
                    if name not in imports or rank(where) < rank(imports[name][0]):
                        imports[name] = (where, a.name)
        found = False
        if not any(isinstance(n, ast.ClassDef) and n.name == cls for n in tree.body) and cls in imports:
            # A name the file re-exports from another.
            found = self.takes(*imports[cls], depth + 1)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls:
                for b in node.bases:
                    name = b.id if isinstance(b, ast.Name) else b.attr if isinstance(b, ast.Attribute) else None
                    if name is None:
                        continue
                    if name == "SupportsLoRA":
                        found = True
                    elif name in imports and self.takes(*imports[name], depth + 1):
                        found = True
                    elif any(isinstance(n, ast.ClassDef) and n.name == name for n in tree.body) and self.takes(path, name, depth + 1):
                        found = True
                break
        self.visiting.discard(key)
        if found:
            self.yes.add(key)
        return found


# Classes the trainer does not spread across GPUs, and why (the second
# model's review of Train your AI session 22).
QWEN4_TABLE = ("its n-gram table, about 95 GB joined from 512 pieces inside a layer, would be read whole "
               "on every GPU before its share is cut")
NOT_SPREAD = {
    "RobertaPreLayerNormForCausalLM": "its layers are in no numbered list (tests/check_layer_plans.py)",
    "Qwen4ExpForCausalLM": QWEN4_TABLE,
    "Qwen4ExpForConditionalGeneration": QWEN4_TABLE,
    "Qwen4MoeForCausalLM": QWEN4_TABLE,
    "Qwen4MoeForConditionalGeneration": QWEN4_TABLE,
}
# Classes transformers builds only with a library this image does not hold:
# not trained, and said so (the same review).
TIMM = "its image part needs the timm library, which the training image does not hold"
# Listed until Train your AI session 32, when every class and the 1,356 open
# models people use most were each trained one step (tests/check_models_open.py):
# these stop at it, whatever the model.
IMAGES = "each of its examples needs an image, and this machine trains on text alone"
NO_CHECKPOINTS = "it cannot work its layers out again on the way back (gradient checkpointing), which this trainer does to save memory"
MUSIC = "it writes music, and this machine trains on text"
DRAFTS = "it drafts words for a larger Gemma 4 and is not trained alone"
NEEDS_LIBRARY = {
    **{name: IMAGES for name in ("BlipForConditionalGeneration", "Blip2ForConditionalGeneration", "GitForCausalLM", "IdeficsForVisionText2Text",
                                 "InstructBlipForConditionalGeneration", "InstructBlipVideoForConditionalGeneration", "Kosmos2ForConditionalGeneration",
                                 "Pix2StructForConditionalGeneration", "UdopForConditionalGeneration", "VisionEncoderDecoderModel")},
    **{name: NO_CHECKPOINTS for name in ("CTRLLMHeadModel", "CpmAntForCausalLM", "GPTNeoXJapaneseForCausalLM", "JetMoeForCausalLM", "OpenAIGPTLMHeadModel",
                                         "ReformerModelWithLMHead", "XLMWithLMHeadModel", "XLNetLMHeadModel")},
    **{name: MUSIC for name in ("MusicgenForCausalLM", "MusicgenMelodyForCausalLM")},
    **{name: DRAFTS for name in ("Gemma4AssistantForCausalLM", "Gemma4UnifiedAssistantForCausalLM")},
    "BltForCausalLM": "it changes its first layer's numbers in place, which stops an adapter's first step",
    "MossTranscribeDiarizeForConditionalGeneration": "it writes down who said what in a recording, and its repository's settings are in a form this image's transformers refuses",
    "xLSTMForCausalLM": "its repository's settings are in a form this image's transformers refuses",
    "Molmo2ForConditionalGeneration": "it asks at every step which words stand for an image, which this trainer does not say",
    "T5Gemma2ForConditionalGeneration": "it reads with one model and writes with another, which this trainer does not train",
    "XmodForCausalLM": "it asks for the language of every text, which this trainer does not say",
    "Gemma3nForConditionalGeneration": TIMM,
    "FastVlmForConditionalGeneration": TIMM,
    "PerceptionLMForConditionalGeneration": TIMM,
    # The trainer's adapter is refused on these (tests/check_adapters_attach.py,
    # Train your AI session 32): said before a machine is paid for.
    "Florence2ForConditionalGeneration": "it writes captions of images, and most of its repositories keep their tokenizer in a form only their maker's code opens",
    "DiffusionGemmaForBlockDiffusion": "it writes a block of words at a time by diffusion, which this image's trainer does not train",
    "PI0ForConditionalGeneration": "it steers a robot and writes no text, which is what this machine trains",
    "PI05ForConditionalGeneration": "it steers a robot and writes no text, which is what this machine trains",
    "PPFormulaNetForConditionalGeneration": "it reads formulas out of images alone, and the adapter library finds no words' layer in it",
    "Qwen3OmniMoeThinkerForConditionalGeneration": "its sound and image parts number their layers as its text part does, and the adapter library takes the ones for the other",
}


def spreading(tf: Path) -> set[str]:
    """The classes of every modeling file that names its layers for spreading
    the model across GPUs (a non-empty _no_split_modules on a class there,
    which the model's own classes inherit)."""
    out: set[str] = set()
    for path in sorted((tf / "models").glob("*/modeling_*.py")):
        tree = ast.parse(path.read_text("utf-8"))
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        named = False
        for c in classes:
            for node in c.body:
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(t, ast.Name) and t.id == "_no_split_modules" for t in targets) and isinstance(node.value, (ast.List, ast.Tuple)) and node.value.elts:
                        named = True
        if named:
            out.update(c.name for c in classes)
    return out


def string_dict(node) -> dict:
    """A dict literal's string keys and string values (others left out)."""
    out = {}
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Constant) and isinstance(v.value, str):
                out[k.value] = v.value
    return out


def module_dict(path: Path, name: str) -> dict:
    """A module-level `name = {...}` (or `name: ... = {...}`) of strings, and
    `name["key"] = "value"` lines after it."""
    out = {}
    tree = ast.parse(path.read_text("utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id == name and isinstance(node.value, ast.Dict):
                    out.update(string_dict(node.value))
                elif (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == name
                      and isinstance(t.slice, ast.Constant) and isinstance(node.value, ast.Constant)):
                    out[t.slice.value] = node.value.value
    return out


def experts_planned(tf: Path) -> set[str]:
    """The model types a config class of whose folder plans the experts whole
    on their own GPU, and nothing else."""
    planned: set[str] = set()
    for path in sorted((tf / "models").glob("*/configuration_*.py")):
        tree = ast.parse(path.read_text("utf-8"))
        types, plans = set(), False
        for c in (n for n in tree.body if isinstance(n, ast.ClassDef)):
            for node in c.body:
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = {t.id for t in targets if isinstance(t, ast.Name)}
                if "model_type" in names and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    types.add(node.value.value)
                # A plan on the experts alone (trainer/spread.py
                # EXPERT_STYLES): Gemma 4's also cuts its dense MLP as
                # tensor parallelism does, for GPUs that read the same rows.
                styles = set(string_dict(node.value).values()) if "base_model_ep_plan" in names else set()
                if "ep_dispatch_experts" in styles and styles <= {"ep_dispatch_experts", "grouped_gemm"}:
                    plans = True
        if plans:
            planned |= types
    return planned


def peft_leaves_alone(tf: Path, peft: Path, types: set[str]) -> set[str]:
    """Of these model types, those whose experts PEFT's adapter leaves alone:
    PEFT's own map of model types to the family their files convert as, and
    the families whose fused experts it adapts."""
    conversion = peft / "utils" / "transformers_weight_conversion.py"
    family = module_dict(tf / "conversion_mapping.py", "_MODEL_TO_CONVERSION_PATTERN")
    family.update(module_dict(conversion, "_MODEL_TO_CONVERSION_PATTERN"))
    tree = ast.parse(conversion.read_text("utf-8"))
    found: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id in ("_MOE_TARGET_MODULE_MAPPING", "_MOE_FUSED_TARGETS") and isinstance(node.value, ast.Dict):
                    found[t.id] = {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
    adapted = found.get("_MOE_TARGET_MODULE_MAPPING", set()) & found.get("_MOE_FUSED_TARGETS", set())
    if not adapted:
        raise SystemExit(f"{conversion}: no families whose experts PEFT adapts")
    return {t for t in types if family.get(t) not in adapted}


# Model types whose experts would read at 4 bits but which are not trained
# so, and why (Train your AI session 28): Qwen4's n-gram table is an
# embedding, which 4 bits leave at 16 bits, so the 4-bit estimate (0.6 bytes
# a parameter) would plan a machine that cannot hold it.
QWEN4_TABLE_4BIT = "its n-gram table is an embedding, which 4 bits leave at 16 bits: the 4-bit estimate would plan a machine that cannot hold it"
NOT_FOUR_BIT = {t: QWEN4_TABLE_4BIT for t in ("qwen4_exp", "qwen4_exp_text", "qwen4_exp_vision", "qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision")}

# What trainer/fourbit.py and server/fourbit_engine.py read at 4 bits: an
# experts class transformers dispatches (@use_experts_implementation) with
# its own layout, the gate and up of each expert one after the other in one
# tensor (or an up alone), no bias, no norm after each expert, the weights
# not transposed; and holding no other weight.
FOUR_BIT_LAYOUT = {"is_transposed": False, "is_concatenated": True, "has_bias": False, "has_post_expert_norm": False}
FOUR_BIT_PARAMS = {"gate_up_proj", "up_proj", "down_proj"}


def types_of(folder: Path) -> set[str]:
    """The model types the config classes of a model's folder name."""
    out: set[str] = set()
    for path in sorted(folder.glob("configuration_*.py")):
        for c in (n for n in ast.parse(path.read_text("utf-8")).body if isinstance(n, ast.ClassDef)):
            for node in c.body:
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(t, ast.Name) and t.id == "model_type" for t in targets) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        out.add(node.value.value)
    return out


def eager_only(tf: Path, trains: set[str]) -> set[str]:
    """The types of the models trained here whose folder's own base class
    does not say it runs with PyTorch's attention."""
    out: set[str] = set()
    for folder in sorted(p for p in (tf / "models").iterdir() if p.is_dir()):
        runs, ours = False, False
        for path in sorted(folder.glob("modeling_*.py")):
            for c in (n for n in ast.parse(path.read_text("utf-8")).body if isinstance(n, ast.ClassDef)):
                ours = ours or c.name in trains
                for node in c.body:
                    if (c.name.endswith("PreTrainedModel") and isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value is True
                            and any(isinstance(t, ast.Name) and t.id == "_supports_sdpa" for t in node.targets)):
                        runs = True
        if ours and not runs:
            out |= types_of(folder)
    return out


def four_bit_layout(tf: Path) -> set[str]:
    """The model types whose experts have the layout the image reads at 4
    bits: every experts class of the model's modeling file has the layout
    FOUR_BIT_LAYOUT names and the parameters FOUR_BIT_PARAMS."""
    readable: set[str] = set()
    for folder in sorted(p for p in (tf / "models").iterdir() if p.is_dir()):
        classes, bad = 0, False
        for path in sorted(folder.glob("modeling_*.py")):
            tree = ast.parse(path.read_text("utf-8"))
            for c in (n for n in tree.body if isinstance(n, ast.ClassDef)):
                marks = [d for d in c.decorator_list
                         if (isinstance(d, ast.Name) and d.id == "use_experts_implementation")
                         or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "use_experts_implementation")]
                if not marks:
                    continue
                classes += 1
                layout = dict(FOUR_BIT_LAYOUT)
                for d in marks:
                    for kw in getattr(d, "keywords", []):
                        if kw.arg in layout:
                            if not isinstance(kw.value, ast.Constant):
                                bad = True
                            elif kw.value.value != layout[kw.arg]:
                                bad = True
                params = set()
                for node in ast.walk(c):
                    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                        func = node.value.func
                        called = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
                        if called == "Parameter":
                            for t in node.targets:
                                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                                    params.add(t.attr)
                if not params or not params <= FOUR_BIT_PARAMS or "down_proj" not in params:
                    bad = True
        if not classes or bad:
            continue
        for path in sorted(folder.glob("configuration_*.py")):
            tree = ast.parse(path.read_text("utf-8"))
            for c in (n for n in tree.body if isinstance(n, ast.ClassDef)):
                for node in c.body:
                    if isinstance(node, (ast.Assign, ast.AnnAssign)):
                        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                        if any(isinstance(t, ast.Name) and t.id == "model_type" for t in targets) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                            readable.add(node.value.value)
    return readable - NOT_FOUR_BIT.keys()


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: architectures.py <transformers source folder> <vllm source folder> <peft source folder>")
    tf, vl, pf = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    auto = tf / "models" / "auto" / "modeling_auto.py"
    trains: set[str] = set()
    for name in ("MODEL_FOR_CAUSAL_LM_MAPPING_NAMES", "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES"):
        for value in literal_mapping(auto, name).values():
            trains.update(class_names(value))
    registry = vl / "model_executor" / "models" / "registry.py"
    lora = Lora(vl)
    serves: dict[str, dict] = {}
    # Its own models, then the ones it serves through its Transformers
    # backend (Llama among them), as vLLM's own registry joins them.
    for name in ("_TEXT_GENERATION_MODELS", "_MULTIMODAL_MODELS", "_TRANSFORMERS_SUPPORTED_MODELS"):
        for arch, (module, cls) in literal_mapping(registry, name).items():
            where = lora.file_of(module)
            if where is None:
                raise SystemExit(f"{arch}: no source file for {module}")
            serves[arch] = {"adapters": lora.takes(where, cls)}
    version = lambda folder, mod: next((l.split("=", 1)[1].strip().strip('"\'') for l in (folder / mod).read_text("utf-8").splitlines()
                                       if l.startswith("__version__")), None)
    planned = experts_planned(tf)
    alone = peft_leaves_alone(tf, pf, planned)
    four = four_bit_layout(tf)
    out = {
        "about": "Model architectures this training image trains (transformers, no code from the model's repository) and serves (vLLM, and with an adapter): scripts/architectures.py",
        "transformers": version(tf, "__init__.py"),
        "vllm": "0.35.0",
        "trains": sorted(trains - NEEDS_LIBRARY.keys()),
        "kinds": sorted(config_kinds(auto.parent)),
        "needsLibrary": {k: NEEDS_LIBRARY[k] for k in sorted(NEEDS_LIBRARY)},
        "spreads": sorted((trains & spreading(tf)) - NOT_SPREAD.keys() - NEEDS_LIBRARY.keys()),
        "notSpread": {k: NOT_SPREAD[k] for k in sorted(NOT_SPREAD)},
        "expertsWhole": sorted(alone & planned),
        "expertsLeft": sorted(planned - alone),
        "eagerOnly": sorted(eager_only(tf, trains)),
        "fourBitExperts": sorted(peft_leaves_alone(tf, pf, four)),
        "fourBitSpread": sorted((planned - alone) & four),
        "notFourBit": {k: NOT_FOUR_BIT[k] for k in sorted(NOT_FOUR_BIT)},
        "serves": {k: serves[k] for k in sorted(serves)},
        # (Counted on the models themselves: scripts/row_table.py.)
        **{k: json.loads((Path(__file__).resolve().parent.parent / "architectures.json").read_text("utf-8")).get(k, {}) for k in ("rowCost", "rowKinds")},
    }
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
