#!/usr/bin/env python3
"""Shared local model loader supporting dense causal LMs, MoE LMs, and multimodal VLMs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Keep aligned with crates/quant-core/src/quantize.rs DEFAULT_KEEP_PATTERNS.
DEFAULT_KEEP_PATTERNS: tuple[str, ...] = (
    "embed",
    "lm_head",
    "norm",
    "router",
    "wte",
    "wpe",
    "vision",
    "visual",
    "mm_projector",
    "multi_modal",
    "merger",
    "mtp",
    "shared_expert_gate",
)


def classify_architecture(cfg: Any) -> str:
    """Classify a loaded Hugging Face config as dense, MoE, or multimodal VLM."""
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
    if (
        getattr(cfg, "vision_config", None) is not None
        or any("ConditionalGeneration" in a or "ImageTextToText" in a or "VL" in a for a in archs)
    ):
        return "multimodal_vlm"
    text_cfg = getattr(cfg, "text_config", cfg)
    if (
        getattr(text_cfg, "num_local_experts", 0)
        or getattr(text_cfg, "n_routed_experts", 0)
        or getattr(text_cfg, "num_experts", 0)
    ):
        return "moe_causal_lm"
    return "dense_causal_lm"


def load_model_and_tokenizer(model_dir: Path, dtype: Any, device: Any) -> tuple[Any, Any, str]:
    """Load a local HF checkpoint across dense, MoE, and multimodal VLM architectures."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    arch_kind = classify_architecture(cfg)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

    model = None
    if arch_kind == "multimodal_vlm":
        try:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(
                str(model_dir),
                dtype=dtype,
                local_files_only=True,
            )
        except Exception:
            model = None

    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=dtype,
            local_files_only=True,
        )

    model = model.to(device)
    model.eval()
    return model, tokenizer, arch_kind


def extract_logits(output: Any) -> Any:
    """Extract logits tensor cleanly from causal LM or multimodal VLM forward output."""
    if hasattr(output, "logits"):
        return output.logits
    return output[0]


def should_skip_linear(weight_name: str, keep_patterns: tuple[str, ...] = DEFAULT_KEEP_PATTERNS) -> bool:
    lower = weight_name.lower()
    return any(p and p in lower for p in keep_patterns)
