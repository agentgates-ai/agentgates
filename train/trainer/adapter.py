"""The adapter (LoRA) the trainer attaches, and the CPU checks attach the same
way: every linear layer of the text; the vision parts and the router of a
mixture of experts left alone.
"""

from __future__ import annotations

# Vision and audio parts of a model that reads images or sound, and the
# router of a mixture of experts: LoRA leaves both alone. Text is what is
# trained here, and the engine serves an adapter on text alone: it refused a
# Gemma 4 adapter that held its audio projection (`embed_audio`; Train your
# AI session 24, at Modal). Gemma 4's and Gemma 3n's projections of images
# and sound into the text (`embed_vision`, `embed_audio`) sit outside their
# towers; Gemma 4's router holds a linear layer (`router.proj`). DeepSeek V4's
# first output projection (`o_a_proj`) is a linear layer cut in groups, each
# reading its own part of the attention's output: LoRA takes it for a whole
# one and the first step stops on its shape (Train your AI session 32).
EXCLUDE = (r"(.*\.)?(visual|vision_tower|vision_model|vision_encoder|image_encoder|multi_modal_projector|mm_projector|audio_tower|audio_model"
           r"|audio_encoder|embed_vision|embed_audio)(\..*)?$|.*\.mlp\.gate$|.*\.router(\..*)?$|.*\.self_attn\.o_a_proj$")


# Model types with Mamba layers whose last projection PEFT refuses an adapter
# on: NVIDIA's Nemotron 3 among them, sold and refused only once the job ran
# (Train your AI session 32). Every other linear layer of theirs trains.
MAMBA_TYPES = ("falcon_h1", "falcon_mamba", "mamba", "mamba2", "nemotron_h")
EXCLUDE_MAMBA = EXCLUDE + r"|.*\.out_proj$"


def leave_router_alone() -> None:
    """PEFT 0.22 turns "all-linear", on a model whose mixture of experts is
    written the Mixtral or Qwen2-MoE way (GLM-4.5 Air and Qwen3 30B-A3B among
    27 model types), into the experts' fused weights and the router's weight
    too: its table of names from transformers 4 maps the router `gate` to the
    parameter `gate.weight`, and EXCLUDE leaves out modules, never
    parameters. With `gate` out of that table the router is left alone, as
    on every other model, and the experts are adapted as before. An adapter
    that goes on from one that trained its router keeps its own shape: its
    saved target parameters name the router."""
    from peft.utils import transformers_weight_conversion as conversion

    for mapping in conversion._MOE_TARGET_MODULE_MAPPING.values():
        mapping.pop("gate", None)


def leave_experts_alone(model_type) -> None:
    """In this process, an adapter on a mixture of this type is on its linear
    layers alone. PEFT 0.22 adds the routed experts' fused weights for the
    types it lists (GLM-5.3, DeepSeek V3 and Qwen3's mixtures among them:
    door/hub.py experts_left): an adapter with a part on every expert cannot
    be split across GPUs that each keep their own experts whole, and the
    inference engine serves none such. Called where the adapter is attached
    spread across GPUs, and wherever one that holds no part on the experts is
    gone on from or served: PEFT reads the layers it names (`gate_proj`,
    `up_proj`, `down_proj`, the shared experts' too) as the routed experts'
    as well, and would add parts it never trained."""
    from peft.utils import transformers_weight_conversion as conversion

    conversion._MODEL_TO_CONVERSION_PATTERN.pop(model_type, None)


def experts_untouched(folder) -> bool:
    """Whether a saved adapter holds no part on its mixture's experts: its
    adapter_config.json names no parameters but a router's."""
    import json
    from pathlib import Path

    cfg = json.loads(Path(folder, "adapter_config.json").read_text("utf-8"))
    if any("gate.weight" not in str(p) for p in cfg.get("target_parameters") or []):
        return False
    # An adapter its owner's own code made may name its experts one by one,
    # in its weights alone.
    for f in sorted(Path(folder).glob("adapter_model*.safetensors")):
        with f.open("rb") as h:
            head = json.loads(h.read(int.from_bytes(h.read(8), "little")))
        if any(".experts." in k and ".lora_" in k for k in head):
            return False
    return True


def type_of(model_path) -> str | None:
    """A model's type as PEFT reads it: its config.json's own, the top one of
    a model that reads images too."""
    import json
    from pathlib import Path

    try:
        return json.loads(Path(model_path, "config.json").read_text("utf-8")).get("model_type")
    except (OSError, ValueError):
        return None


def routers_trained(model) -> list[str]:
    """The router weights an attached adapter trains: its target parameters
    that are a router's (`gate.weight`). Empty when the router is left
    alone."""
    found = []
    for config in (getattr(model, "peft_config", None) or {}).values():
        for name in getattr(config, "target_parameters", None) or []:
            if name == "gate.weight" or name.endswith(".gate.weight"):
                found.append(name)
    return sorted(set(found))


def lora_config(r: int, alpha: int, dropout: float = 0.0, kind: str | None = None, **extra):
    """The trainer's adapter: rank `r`, `alpha`, on every linear layer of the
    text, the router left alone. `kind`: the model's type (type_of), for the
    layers PEFT takes no adapter on."""
    from peft import LoraConfig

    leave_router_alone()
    # No dropout by default: PEFT refuses it on the fused experts of a
    # mixture of experts (Qwen3 30B-A3B), and adapters train well without.
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules="all-linear", exclude_modules=EXCLUDE_MAMBA if kind in MAMBA_TYPES else EXCLUDE,
                      task_type="CAUSAL_LM", **extra)
