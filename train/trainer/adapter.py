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
# towers; Gemma 4's router holds a linear layer (`router.proj`).
EXCLUDE = (r"(.*\.)?(visual|vision_tower|vision_model|vision_encoder|image_encoder|multi_modal_projector|mm_projector|audio_tower|audio_model"
           r"|audio_encoder|embed_vision|embed_audio)(\..*)?$|.*\.mlp\.gate$|.*\.router(\..*)?$")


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


def lora_config(r: int, alpha: int, dropout: float = 0.0, **extra):
    """The trainer's adapter: rank `r`, `alpha`, on every linear layer of the
    text, the router left alone."""
    from peft import LoraConfig

    leave_router_alone()
    # No dropout by default: PEFT refuses it on the fused experts of a
    # mixture of experts (Qwen3 30B-A3B), and adapters train well without.
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules="all-linear", exclude_modules=EXCLUDE,
                      task_type="CAUSAL_LM", **extra)
