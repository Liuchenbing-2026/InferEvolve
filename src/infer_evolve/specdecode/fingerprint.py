# SPDX-License-Identifier: Apache-2.0
"""Layer 1: Zero-dependency model fingerprint & Speculative Decoding adaptation risk inspector.

Inspects Hugging Face ``config.json`` + safetensors index/header metadata (without loading weights)
or built-in reference model profiles to produce a structured :class:`ModelAdaptationManifest`
covering both training-side (``verl-SpeCo`` / ``Speculators``) and inference-side
(``vLLM`` / ``vLLM-Ascend``) adaptation contracts.
"""

from __future__ import annotations

import json
import os
import struct
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Target model families whose language backbone outputs directly into lm_head without a final RMSNorm.
NO_FINAL_NORM_MODEL_TYPES = frozenset(
    {
        "qwen4",
        "qwen4_text",
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4_moe",
        "qwen4_moe_text",
    }
)

# Auxiliary tower / per-layer / MTP / PLE segments that must never be mistaken for the top-level norm.
EXCLUDED_AUX_SEGMENTS = frozenset(
    {
        "audio",
        "blocks",
        "layers",
        "merger",
        "mm_projector",
        "mtp",
        "multi_modal_projector",
        "ple",
        "vision",
        "visual",
    }
)
EXCLUDED_AUX_PREFIXES: Tuple[str, ...] = (
    "audio_",
    "mtp_",
    "vision_",
    "visual_",
)

_TOP_LEVEL_NORM_EXACT = frozenset(
    {
        "model.norm.weight",
        "model.language_model.norm.weight",
        "language_model.model.norm.weight",
        "language_model.norm.weight",
        "model.text_model.norm.weight",
        "model.llm.norm.weight",
        "llm.norm.weight",
        "backbone.norm_f.weight",
        "norm.weight",
    }
)
_TOP_LEVEL_NORM_SUFFIXES: Tuple[str, ...] = (
    ".norm.weight",
    ".final_layer_norm.weight",
    ".ln_f.weight",
    ".norm_f.weight",
)

_EMBED_CANDIDATES: Tuple[str, ...] = (
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "language_model.embed_tokens.weight",
    "model.text_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed_tokens.weight",
)
_LM_HEAD_CANDIDATES: Tuple[str, ...] = (
    "lm_head.weight",
    "language_model.lm_head.weight",
    "model.language_model.lm_head.weight",
    "output.weight",
    "llm.unembed.weight",
)

SUPPORTED_DRAFTER_FAMILIES: Tuple[str, ...] = (
    "dspark",
    "dflash2",
    "dflash",
    "dspine",
    "xpress",
    "eagle3",
    "mtp",
)

# Static capability matrix grounded in vLLM MRV2 + vLLM-Ascend + verl-SpeCo + Speculators.
DRAFTER_CAPABILITY_MATRIX: Dict[str, Dict[str, Any]] = {
    "dspark": {
        "paradigm": "semi_ar_parallel_block_markov",
        "causal_only": False,
        "has_confidence_head": True,
        "supports_adaptive_verification": True,
        "vllm_ascend_status": "adapted",
        "verl_speco_status": "adapted",
        "speculators_status": "adapted",
        "custom_npu_kernels": 3,
        "default_block_size": 16,
        "default_num_spec_tokens": 15,
        "default_num_aux_layers": 5,
        "requires_bare_selector_codebooks": False,
        "requires_unquantized_lm_head_refine": False,
        "servable_model_type_fallback": "qwen3",
    },
    "dflash2": {
        "paradigm": "parallel_block_conv_bilinear_selector",
        "causal_only": False,
        "has_confidence_head": False,
        "supports_adaptive_verification": True,
        "vllm_ascend_status": "adapted",
        "verl_speco_status": "adapted",
        "speculators_status": "adapted",
        "custom_npu_kernels": 2,
        "default_block_size": 16,
        "default_num_spec_tokens": 15,
        "default_num_aux_layers": 5,
        "requires_bare_selector_codebooks": True,
        "requires_unquantized_lm_head_refine": False,
        "servable_model_type_fallback": "qwen3",
    },
    "dflash": {
        "paradigm": "parallel_block_diffusion",
        "causal_only": False,
        "has_confidence_head": False,
        "supports_adaptive_verification": True,
        "vllm_ascend_status": "adapted",
        "verl_speco_status": "adapted",
        "speculators_status": "adapted",
        "custom_npu_kernels": 1,
        "default_block_size": 16,
        "default_num_spec_tokens": 15,
        "default_num_aux_layers": 5,
        "requires_bare_selector_codebooks": False,
        "requires_unquantized_lm_head_refine": False,
        "servable_model_type_fallback": "qwen3",
    },
    "dspine": {
        "paradigm": "causal_depth_adjacent_injection_fp32_refine",
        "causal_only": True,
        "has_confidence_head": False,
        "supports_adaptive_verification": True,
        "vllm_ascend_status": "gap_p0_high_roi",
        "verl_speco_status": "branch_ready",
        "speculators_status": "gap",
        "custom_npu_kernels": 0,
        "default_block_size": 16,
        "default_num_spec_tokens": 15,
        "default_num_aux_layers": 5,
        "requires_bare_selector_codebooks": False,
        "requires_unquantized_lm_head_refine": True,
        "servable_model_type_fallback": "qwen3",
    },
    "xpress": {
        "paradigm": "parallel_jacobi_refinement",
        "causal_only": False,
        "has_confidence_head": False,
        "supports_adaptive_verification": False,
        "vllm_ascend_status": "gap_p2_kernels",
        "verl_speco_status": "branch_ready",
        "speculators_status": "adapted",
        "custom_npu_kernels": 4,
        "default_block_size": 16,
        "default_num_spec_tokens": 15,
        "default_num_aux_layers": 5,
        "requires_bare_selector_codebooks": False,
        "requires_unquantized_lm_head_refine": False,
        "servable_model_type_fallback": "qwen3",
    },
    "eagle3": {
        "paradigm": "target_dependent_serial_ar",
        "causal_only": True,
        "has_confidence_head": False,
        "supports_adaptive_verification": True,
        "vllm_ascend_status": "adapted",
        "verl_speco_status": "adapted",
        "speculators_status": "adapted",
        "custom_npu_kernels": 0,
        "default_block_size": 4,
        "default_num_spec_tokens": 3,
        "default_num_aux_layers": 3,
        "requires_bare_selector_codebooks": False,
        "requires_unquantized_lm_head_refine": False,
        "servable_model_type_fallback": "llama",
    },
    "mtp": {
        "paradigm": "native_multi_token_prediction",
        "causal_only": True,
        "has_confidence_head": False,
        "supports_adaptive_verification": True,
        "vllm_ascend_status": "adapted",
        "verl_speco_status": "adapted",
        "speculators_status": "adapted",
        "custom_npu_kernels": 0,
        "default_block_size": 4,
        "default_num_spec_tokens": 3,
        "default_num_aux_layers": 1,
        "requires_bare_selector_codebooks": False,
        "requires_unquantized_lm_head_refine": False,
        "servable_model_type_fallback": "deepseek_v3",
    },
}


@dataclass(frozen=True)
class AdaptationGap:
    """Single detected cross-stack adaptation requirement or failure trap."""

    gap_id: str
    side: str  # "train" | "infer" | "bridge"
    severity: str  # "P0" | "P1" | "P2"
    title: str
    root_cause: str
    recommended_fix: str
    target_files: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DrafterFitAssessment:
    """Compatibility & readiness breakdown for one speculative drafter family on a target model."""

    drafter_family: str
    paradigm: str
    causal_only: bool
    vllm_ascend_status: str
    verl_speco_status: str
    custom_npu_kernels: int
    recommended_aux_layers: Tuple[int, ...]
    recommended_block_size: int
    recommended_num_spec_tokens: int
    readiness_score: float
    blocking_notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelAdaptationManifest:
    """Complete Layer-1 fingerprint and adaptation specification for a target LLM."""

    model_id: str
    source: str  # "builtin_profile" | "local_dir" | "config_dict"
    model_types: Tuple[str, ...]
    nested_text_config: bool
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    non_default_head_dim: bool
    intermediate_size: int
    missing_dense_intermediate_size: bool
    vocab_size: int
    recommended_mask_token_id: int
    max_position_embeddings: int
    rope_theta: float
    rope_prealloc_gib_risk: float
    requires_lazy_rope: bool
    uses_final_norm: bool
    final_norm_key: Optional[str]
    decoy_norm_keys_count: int
    decoy_norm_key_samples: Tuple[str, ...]
    embed_tokens_key: Optional[str]
    lm_head_key: Optional[str]
    quantization_scheme: str
    uses_nonstandard_quant_index: bool
    attention_families: Tuple[str, ...]
    requires_kv_bank_isolation: bool
    kv_alignment_risk: str
    supports_eagle3_aux: bool
    aux_layer_index_offset: int
    has_native_mtp: bool
    recommended_drafter: str
    drafter_matrix: Tuple[DrafterFitAssessment, ...] = field(default_factory=tuple)
    gaps: Tuple[AdaptationGap, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def get_drafter_fit(self, drafter_family: str) -> DrafterFitAssessment:
        fam = str(drafter_family or "").strip().lower()
        for item in self.drafter_matrix:
            if item.drafter_family == fam:
                return item
        raise KeyError(f"Unknown drafter family: {drafter_family!r}")


def _has_excluded_aux_segment(prefix: str) -> bool:
    if not prefix:
        return False
    for seg in prefix.split("."):
        if not seg:
            continue
        if seg in EXCLUDED_AUX_SEGMENTS or seg.startswith(EXCLUDED_AUX_PREFIXES):
            return True
    return False


def _is_top_level_norm_key(key: str) -> bool:
    if key in _TOP_LEVEL_NORM_EXACT:
        return True
    for suffix in _TOP_LEVEL_NORM_SUFFIXES:
        if key.endswith(suffix):
            prefix = key[: -len(suffix)]
            if not _has_excluded_aux_segment(prefix):
                return True
    return False


def _is_decoy_norm_key(key: str) -> bool:
    lower = key.lower()
    if not lower.endswith(".weight"):
        return False
    if "norm" not in lower and "ln_f" not in lower:
        return False
    if _is_top_level_norm_key(key):
        return False
    return True


def _extract_text_subconfig(raw_cfg: Mapping[str, Any]) -> Tuple[Dict[str, Any], bool]:
    for key in ("text_config", "language_config", "llm_config"):
        sub = raw_cfg.get(key)
        if isinstance(sub, Mapping) and sub:
            return dict(sub), True
    return dict(raw_cfg), False


def _extract_model_types(raw_cfg: Mapping[str, Any], text_cfg: Mapping[str, Any]) -> Tuple[str, ...]:
    found: List[str] = []
    for container in (raw_cfg, text_cfg):
        mt = container.get("model_type")
        if isinstance(mt, str) and mt.strip():
            norm = mt.strip().lower()
            if norm not in found:
                found.append(norm)
    return tuple(found)


def _extract_rope_theta(text_cfg: Mapping[str, Any]) -> float:
    direct = text_cfg.get("rope_theta")
    if isinstance(direct, (int, float)) and direct > 0:
        return float(direct)
    for nested_key in ("rope_parameters", "rope_scaling"):
        nested = text_cfg.get(nested_key)
        if isinstance(nested, Mapping):
            val = nested.get("rope_theta")
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
    return 10000.0


def _pick_first_matching_key(weight_keys: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    key_set = set(weight_keys)
    for cand in candidates:
        if cand in key_set:
            return cand
    return None


def _detect_attention_families(
    raw_cfg: Mapping[str, Any],
    text_cfg: Mapping[str, Any],
    model_types: Sequence[str],
    weight_keys: Sequence[str],
) -> Tuple[str, ...]:
    families: List[str] = []
    mt_joined = " ".join(model_types)
    layer_types = text_cfg.get("layer_types") or []
    layer_types_str = " ".join(str(x).lower() for x in layer_types) if isinstance(layer_types, Sequence) else ""

    if text_cfg.get("kv_lora_rank") or "mla" in mt_joined or "deepseek" in mt_joined:
        families.append("mla")
    if text_cfg.get("index_topk") or text_cfg.get("compress_ratios") or "dsa" in mt_joined:
        families.append("dsa")
    if (
        "qwen4" in mt_joined
        or "qsa" in layer_types_str
        or any("qsa" in k.lower() for k in weight_keys)
    ):
        families.append("qsa")
    if (
        "linear_attention" in layer_types_str
        or "gated_delta" in layer_types_str
        or "mamba" in layer_types_str
        or any("linear_attn" in k.lower() or "mamba" in k.lower() for k in weight_keys)
    ):
        families.append("gdn_mamba")
    if (
        "sliding_attention" in layer_types_str
        or text_cfg.get("sliding_window")
        or any("swa" in k.lower() for k in weight_keys)
    ):
        families.append("swa")
    if (
        text_cfg.get("ple_vocab_size")
        or text_cfg.get("per_layer_input_dim")
        or any(".ple." in k.lower() or "ple_" in k.lower() for k in weight_keys)
    ):
        families.append("ple")
    if text_cfg.get("attention_k_eq_v") or "gemma4" in mt_joined:
        families.append("k_eq_v")
    if not families or ("gqa" not in families and text_cfg.get("num_key_value_heads")):
        if "mla" not in families:
            families.append("gqa")

    dedup: List[str] = []
    for fam in families:
        if fam not in dedup:
            dedup.append(fam)
    return tuple(dedup)


def recommend_aux_layers(num_hidden_layers: int, num_aux: int = 5) -> Tuple[int, ...]:
    """Compute interior aux hidden-state layer indices avoiding layer 0 and final layer."""
    depth = max(4, int(num_hidden_layers))
    if num_aux <= 1:
        return (depth - 1,)
    if num_aux == 3:
        lo = min(2, depth - 3)
        mid = max(lo + 1, depth // 2)
        hi = max(mid + 1, depth - 3)
        hi = min(hi, depth - 1)
        return tuple(sorted({lo, mid, hi}))
    lo = min(2, max(1, depth // 10))
    hi = max(lo + 1, depth - 3)
    if hi - lo + 1 <= num_aux:
        return tuple(range(lo, min(depth, lo + num_aux)))
    step = float(hi - lo) / float(num_aux - 1)
    picks = sorted({int(round(lo + i * step)) for i in range(num_aux)})
    while len(picks) < num_aux and len(picks) < depth - 1:
        for cand in range(lo, hi + 1):
            if cand not in picks:
                picks.append(cand)
                if len(picks) == num_aux:
                    break
        picks.sort()
    return tuple(picks)


def _read_safetensors_header_keys(path: Path) -> List[str]:
    """Read tensor names from a single .safetensors file header using pure stdlib."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            return []
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len <= 0 or header_len > 64 * 1024 * 1024:
            return []
        header_bytes = fh.read(header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return []
    if not isinstance(header, dict):
        return []
    return sorted(k for k in header.keys() if k != "__metadata__")


def _scan_checkpoint_weight_keys(model_dir: Path) -> Tuple[List[str], bool]:
    """Return ``(sorted_weight_keys, uses_nonstandard_quant_index)`` without loading tensors."""
    indexes = sorted(model_dir.glob("*.safetensors.index.json"))
    if not indexes:
        indexes = sorted(model_dir.glob("*.index.json"))
    if indexes:
        keys: List[str] = []
        nonstandard = all(idx.name != "model.safetensors.index.json" for idx in indexes)
        for idx_path in indexes:
            try:
                data = json.loads(idx_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            weight_map = data.get("weight_map")
            if isinstance(weight_map, Mapping):
                keys.extend(str(k) for k in weight_map.keys())
        return sorted(set(keys)), nonstandard

    st_files = sorted(model_dir.glob("*.safetensors"))
    if st_files:
        keys = []
        nonstandard = all(f.name != "model.safetensors" for f in st_files)
        for st_file in st_files:
            keys.extend(_read_safetensors_header_keys(st_file))
        return sorted(set(keys)), nonstandard

    return [], False


def _detect_quantization_scheme(raw_cfg: Mapping[str, Any], text_cfg: Mapping[str, Any], nonstandard_idx: bool) -> str:
    qcfg = raw_cfg.get("quantization_config") or text_cfg.get("quantization_config")
    if isinstance(qcfg, Mapping):
        method = str(qcfg.get("quant_method") or qcfg.get("format") or "quantized").lower()
        if method in ("ascend", "modelslim", "msmodelslim") or nonstandard_idx:
            return "ascend_w4a8_or_w8a8"
        return method
    if nonstandard_idx:
        return "ascend_quant_nonstandard_index"
    dtype = str(text_cfg.get("torch_dtype") or raw_cfg.get("torch_dtype") or "bfloat16").lower()
    return dtype


def _recommend_mask_token_id(raw_cfg: Mapping[str, Any], text_cfg: Mapping[str, Any], vocab_size: int) -> int:
    for container in (text_cfg, raw_cfg):
        for key in ("mask_token_id", "dflash_mask_token_id"):
            val = container.get(key)
            if isinstance(val, int) and 0 <= val < vocab_size:
                return val
    # Real Qwen4-35B-A3B (vocab=248320) uses first unused special token 248077
    if vocab_size == 248320:
        return 248077
    return max(0, vocab_size - 1)


def _compute_rope_prealloc_gib(max_position_embeddings: int, head_dim: int, num_draft_layers: int = 5) -> float:
    # cos + sin FP32 caches across draft layers: max_pos * head_dim * 2 tensors * 4 bytes * layers
    total_bytes = float(max_position_embeddings) * float(head_dim) * 2.0 * 4.0 * float(num_draft_layers)
    return round(total_bytes / float(1024 ** 3), 3)


def inspect_model_config(
    config: Mapping[str, Any],
    *,
    weight_keys: Optional[Sequence[str]] = None,
    model_id: str = "custom-model",
    source: str = "config_dict",
    uses_nonstandard_quant_index: bool = False,
) -> ModelAdaptationManifest:
    """Build a complete :class:`ModelAdaptationManifest` from a HF config dict + optional weight keys."""
    raw_cfg = deepcopy(dict(config))
    text_cfg, nested = _extract_text_subconfig(raw_cfg)
    model_types = _extract_model_types(raw_cfg, text_cfg)
    keys = list(weight_keys or ())

    num_layers = int(text_cfg.get("num_hidden_layers") or raw_cfg.get("num_hidden_layers") or 32)
    hidden_size = int(text_cfg.get("hidden_size") or raw_cfg.get("hidden_size") or 4096)
    num_heads = int(text_cfg.get("num_attention_heads") or raw_cfg.get("num_attention_heads") or 32)
    num_kv_heads = int(text_cfg.get("num_key_value_heads") or raw_cfg.get("num_key_value_heads") or num_heads)
    default_head_dim = max(1, hidden_size // max(1, num_heads))
    explicit_head_dim = text_cfg.get("head_dim") or raw_cfg.get("head_dim")
    head_dim = int(explicit_head_dim) if isinstance(explicit_head_dim, int) and explicit_head_dim > 0 else default_head_dim
    non_default_head_dim = head_dim != default_head_dim

    raw_inter = text_cfg.get("intermediate_size") or raw_cfg.get("intermediate_size")
    missing_dense_inter = not (isinstance(raw_inter, int) and raw_inter > 0)
    intermediate_size = int(raw_inter) if not missing_dense_inter else hidden_size * 4

    vocab_size = int(text_cfg.get("vocab_size") or raw_cfg.get("vocab_size") or 151936)
    mask_token_id = _recommend_mask_token_id(raw_cfg, text_cfg, vocab_size)
    max_pos = int(text_cfg.get("max_position_embeddings") or raw_cfg.get("max_position_embeddings") or 32768)
    rope_theta = _extract_rope_theta(text_cfg)
    rope_gib = _compute_rope_prealloc_gib(max_pos, head_dim)
    requires_lazy_rope = max_pos >= 131072 or rope_gib >= 0.5

    # Final norm forensics (NO_FINAL_NORM + decoy filtering)
    top_level_norms = [k for k in keys if _is_top_level_norm_key(k)]
    decoy_norms = [k for k in keys if _is_decoy_norm_key(k)]
    is_known_no_norm = any(mt in NO_FINAL_NORM_MODEL_TYPES for mt in model_types)
    if is_known_no_norm:
        uses_final_norm = False
        final_norm_key = None
    elif keys:
        uses_final_norm = len(top_level_norms) > 0
        final_norm_key = top_level_norms[0] if top_level_norms else None
    else:
        uses_final_norm = True
        final_norm_key = "model.language_model.norm.weight" if nested else "model.norm.weight"

    embed_key = _pick_first_matching_key(keys, _EMBED_CANDIDATES)
    lm_head_key = _pick_first_matching_key(keys, _LM_HEAD_CANDIDATES)
    quant_scheme = _detect_quantization_scheme(raw_cfg, text_cfg, uses_nonstandard_quant_index)

    attn_families = _detect_attention_families(raw_cfg, text_cfg, model_types, keys)
    hybrid_kv_tokens = {"qsa", "gdn_mamba", "ple", "mla", "dsa"}
    requires_kv_isolation = len(attn_families) > 1 or any(f in hybrid_kv_tokens for f in attn_families)
    if "qsa" in attn_families and ("gdn_mamba" in attn_families or "ple" in attn_families):
        kv_alignment_risk = "critical_hybrid_qsa_gdn_ple_page_mismatch"
    elif "dsa" in attn_families or "mla" in attn_families:
        kv_alignment_risk = "high_mla_or_swa_draft_group_isolation"
    elif "swa" in attn_families:
        kv_alignment_risk = "medium_swa_window_bucket_isolation"
    else:
        kv_alignment_risk = "low_uniform_gqa"

    mt_joined = " ".join(model_types)
    aux_offset = 0 if "deepseek_v41" in mt_joined else 1
    has_native_mtp = bool(
        text_cfg.get("num_nextn_predict_layers")
        or raw_cfg.get("num_nextn_predict_layers")
        or any(k.startswith("mtp.") or ".mtp." in k for k in keys)
    )

    # Assemble itemized AdaptationGap ledger
    gaps: List[AdaptationGap] = []
    if not uses_final_norm:
        gaps.append(
            AdaptationGap(
                gap_id="GAP_NO_FINAL_NORM",
                side="train",
                severity="P0",
                title="Target backbone omits final RMSNorm (NO_FINAL_NORM)",
                root_cause=(
                    f"Model types {model_types} emit post-mixer hidden states directly to lm_head; "
                    f"detected {len(decoy_norms)} decoy norm keys that break naive suffix matching."
                ),
                recommended_fix=(
                    "Bind verifier_norm to frozen nn.Identity() in target_feature_replay and drafter backends; "
                    "enforce dot-boundary key resolution with auxiliary segment exclusion."
                ),
                target_files=(
                    "verl_speco/producer/target_config.py",
                    "verl_speco/checkpoint_tensor.py",
                    "verl_speco/trainer/target_feature_replay.py",
                ),
            )
        )
    if nested:
        gaps.append(
            AdaptationGap(
                gap_id="GAP_NESTED_TEXT_CONFIG",
                side="train",
                severity="P1",
                title="Multimodal wrapper nests language geometry under text_config",
                root_cause="Older transformers AutoConfig fails on newly introduced model_type or reads top-level depth.",
                recommended_fix=(
                    "Use torch-free LocalTargetConfig + extract_target_text_config() with strict depth resolution."
                ),
                target_files=(
                    "verl_speco/producer/target_config.py",
                    "verl_speco/standalone_tq_training_launcher.py",
                ),
            )
        )
    if non_default_head_dim or missing_dense_inter:
        gaps.append(
            AdaptationGap(
                gap_id="GAP_NONDEFAULT_GEOMETRY",
                side="bridge",
                severity="P0",
                title="Non-default head_dim or missing dense intermediate_size",
                root_cause=(
                    f"head_dim={head_dim} vs hidden_size//heads={default_head_dim}; "
                    f"missing_dense_intermediate_size={missing_dense_inter}."
                ),
                recommended_fix=(
                    "Explicitly forward head_dim and fallback dense intermediate_size=hidden_size*4 into draft "
                    "config construction and save_pretrained() so vLLM AutoConfig does not infer wrong shapes."
                ),
                target_files=(
                    "verl_speco/backends/dflash_trainer_backend.py",
                    "verl_speco/backends/dflash2_trainer_backend.py",
                    "verl_speco/models/dflash2/configuration_dflash2.py",
                ),
            )
        )
    if requires_lazy_rope:
        gaps.append(
            AdaptationGap(
                gap_id="GAP_LONG_ROPE_PREALLOC",
                side="train",
                severity="P0",
                title=f"Long-context RoPE pre-allocation risk (~{rope_gib:.2f} GiB/card)",
                root_cause=(
                    f"max_position_embeddings={max_pos} with head_dim={head_dim} pre-allocates huge FP32 "
                    "cos/sin tables at init before training begins."
                ),
                recommended_fix="Cap initial RoPE cache at min(max_position_embeddings + 20, 32768) with lazy FP32 growth.",
                target_files=("verl_speco/models/dflash/modeling_dflash.py",),
            )
        )
    if uses_nonstandard_quant_index:
        gaps.append(
            AdaptationGap(
                gap_id="GAP_NONSTANDARD_QUANT_INDEX",
                side="train",
                severity="P1",
                title="Non-standard Ascend quantized safetensors index filename",
                root_cause="Checkpoints exported by msmodelslim use quant_model_weights.safetensors.index.json.",
                recommended_fix="Support wildcard *.safetensors.index.json fallback in checkpoint tensor loaders.",
                target_files=("verl_speco/checkpoint_tensor.py", "src/speculators/utils/loading.py"),
            )
        )
    if requires_kv_isolation:
        sev = "P0" if kv_alignment_risk.startswith(("critical", "high")) else "P1"
        gaps.append(
            AdaptationGap(
                gap_id="GAP_HYBRID_KV_ISOLATION",
                side="infer",
                severity=sev,
                title=f"Hybrid KV cache physical bank isolation ({', '.join(attn_families)})",
                root_cause=(
                    "Sharing target GDN/Mamba/PLE/QSA or MLA compressed pages with dense private draft K/V banks "
                    "causes block-size misalignment and KV reshape crashes at initialize_from_config."
                ),
                recommended_fix=(
                    "Place dense draft K/V caches in dedicated unshared backing banks in AscendKVCacheConfigBuilder "
                    "and model cache_config.py; pad FIA/QSA host query_start_loc_np under adaptive verification."
                ),
                target_files=(
                    "vllm_ascend/core/kv_cache_config_builder.py",
                    "vllm_ascend/worker/v2/attn_utils.py",
                    "vllm_ascend/worker/v2/model_runner.py",
                ),
            )
        )
    gaps.append(
        AdaptationGap(
            gap_id="GAP_TRAIN_INFER_EXPORT_CONTRACT",
            side="bridge",
            severity="P0",
            title="Train->Infer save_pretrained & vLLM AutoWeightsLoader key contract",
            root_cause=(
                "Cold-start draft exports can leak internal model_type or nn.Embedding '.weight' suffixes "
                "(e.g. DFlash2 candidate_selector.{predecessor,successor}_codebook) rejected by vLLM."
            ),
            recommended_fix=(
                "Enforce servable runtime model_type export, preserve non-default geometry in config.json, "
                "and serialize bare codebook keys for DFlash2 with L1 synthetic AutoWeightsLoader round-trip gate."
            ),
            target_files=(
                "verl_speco/models/dflash2/modeling_dflash2.py",
                "verl_speco/trainer/draft_training_loop.py",
            ),
        )
    )

    # Assess each drafter family
    fits: List[DrafterFitAssessment] = []
    for fam in SUPPORTED_DRAFTER_FAMILIES:
        cap = DRAFTER_CAPABILITY_MATRIX[fam]
        aux = recommend_aux_layers(num_layers, int(cap["default_num_aux_layers"]))
        notes: List[str] = []
        score = 0.80
        if cap["vllm_ascend_status"] == "adapted":
            score += 0.14
        elif cap["vllm_ascend_status"] == "gap_p0_high_roi":
            score += 0.05
            notes.append("vllm-ascend: needs thin AscendDSpineSpeculator subclass (~60-90 LOC, 0 custom kernels)")
        else:
            score -= 0.18
            notes.append(f"vllm-ascend: {cap['vllm_ascend_status']} ({cap['custom_npu_kernels']} NPU kernels needed)")

        if cap["has_confidence_head"]:
            score += 0.04
        if cap["causal_only"] and "qsa" in attn_families:
            score += 0.03
        if fam == "mtp" and not has_native_mtp:
            score -= 0.35
            notes.append("Target checkpoint has no native MTP layers")
        if fam == "dspine" and "w4a8" in quant_scheme:
            score -= 0.05
            notes.append("DSpine Pass-2 refine requires unquantized FP32-readable lm_head.weight")
        if fam == "dflash2":
            notes.append("Export bare candidate_selector.{predecessor,successor}_codebook keys (no .weight)")
        if not uses_final_norm:
            notes.append("Requires verifier_norm=nn.Identity() for NO_FINAL_NORM target")

        fits.append(
            DrafterFitAssessment(
                drafter_family=fam,
                paradigm=str(cap["paradigm"]),
                causal_only=bool(cap["causal_only"]),
                vllm_ascend_status=str(cap["vllm_ascend_status"]),
                verl_speco_status=str(cap["verl_speco_status"]),
                custom_npu_kernels=int(cap["custom_npu_kernels"]),
                recommended_aux_layers=aux,
                recommended_block_size=int(cap["default_block_size"]),
                recommended_num_spec_tokens=int(cap["default_num_spec_tokens"]),
                readiness_score=round(max(0.0, min(1.0, score)), 4),
                blocking_notes=tuple(notes),
            )
        )

    recommended = max(fits, key=lambda item: (item.readiness_score, item.drafter_family == "dspark")).drafter_family

    return ModelAdaptationManifest(
        model_id=model_id,
        source=source,
        model_types=model_types,
        nested_text_config=nested,
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        non_default_head_dim=non_default_head_dim,
        intermediate_size=intermediate_size,
        missing_dense_intermediate_size=missing_dense_inter,
        vocab_size=vocab_size,
        recommended_mask_token_id=mask_token_id,
        max_position_embeddings=max_pos,
        rope_theta=rope_theta,
        rope_prealloc_gib_risk=rope_gib,
        requires_lazy_rope=requires_lazy_rope,
        uses_final_norm=uses_final_norm,
        final_norm_key=final_norm_key,
        decoy_norm_keys_count=len(decoy_norms),
        decoy_norm_key_samples=tuple(decoy_norms[:8]),
        embed_tokens_key=embed_key,
        lm_head_key=lm_head_key,
        quantization_scheme=quant_scheme,
        uses_nonstandard_quant_index=uses_nonstandard_quant_index,
        attention_families=attn_families,
        requires_kv_bank_isolation=requires_kv_isolation,
        kv_alignment_risk=kv_alignment_risk,
        supports_eagle3_aux=True,
        aux_layer_index_offset=aux_offset,
        has_native_mtp=has_native_mtp,
        recommended_drafter=recommended,
        drafter_matrix=tuple(fits),
        gaps=tuple(gaps),
    )


def inspect_model_dir(model_dir: str | os.PathLike[str], *, model_id: Optional[str] = None) -> ModelAdaptationManifest:
    """Inspect a real local HF checkpoint directory without loading weights into RAM/HBM."""
    root = Path(model_dir)
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in model directory: {root}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, Mapping):
        raise ValueError(f"config.json must contain a JSON object: {cfg_path}")
    keys, nonstandard_idx = _scan_checkpoint_weight_keys(root)
    return inspect_model_config(
        raw_cfg,
        weight_keys=keys,
        model_id=model_id or root.name,
        source="local_dir",
        uses_nonstandard_quant_index=nonstandard_idx,
    )


# 5 built-in production architecture fingerprints (3 train + 2 unseen held-out models).
BUILTIN_MODEL_PROFILES: Dict[str, Dict[str, Any]] = {
    "qwen4_35b_a3b": {
        "model_id": "Qwen4-35B-A3B",
        "heldout": False,
        "config": {
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "moe_intermediate_size": 512,
                "vocab_size": 248320,
                "max_position_embeddings": 1048576,
                "rope_parameters": {"rope_theta": 10000000.0},
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "qsa_attention"] * 10,
                "ple_vocab_size": 248320,
                "torch_dtype": "bfloat16",
            },
        },
        "weight_keys": [
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
            "model.language_model.layers.0.linear_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.qsa_proj.weight",
            "model.language_model.ple.embed_tokens.weight",
            "model.visual.merger.norm.weight",
            "model.visual.blocks.0.norm1.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.39.post_attention_layernorm.weight",
        ],
        "uses_nonstandard_quant_index": False,
    },
    "deepseek_v41": {
        "model_id": "DeepSeek-V4.1",
        "heldout": False,
        "config": {
            "model_type": "deepseek_v41",
            "num_hidden_layers": 61,
            "hidden_size": 7168,
            "num_attention_heads": 128,
            "num_key_value_heads": 128,
            "head_dim": 192,
            "kv_lora_rank": 512,
            "compress_ratios": [4, 8],
            "intermediate_size": 18432,
            "vocab_size": 129280,
            "max_position_embeddings": 131072,
            "rope_theta": 10000.0,
            "num_nextn_predict_layers": 1,
            "quantization_config": {"quant_method": "ascend"},
            "torch_dtype": "bfloat16",
        },
        "weight_keys": [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.input_layernorm.weight",
            "mtp.layers.0.eh_proj.weight",
            "mtp.layers.0.hnorm.weight",
        ],
        "uses_nonstandard_quant_index": True,
    },
    "qwen3_8b": {
        "model_id": "Qwen3-8B",
        "heldout": False,
        "config": {
            "model_type": "qwen3",
            "num_hidden_layers": 36,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 12288,
            "vocab_size": 151936,
            "max_position_embeddings": 40960,
            "rope_theta": 1000000.0,
            "torch_dtype": "bfloat16",
        },
        "weight_keys": [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.35.post_attention_layernorm.weight",
        ],
        "uses_nonstandard_quant_index": False,
    },
    "glm5_dsa": {
        "model_id": "GLM-5-DSA",
        "heldout": True,
        "config": {
            "model_type": "glm_moe_dsa",
            "num_hidden_layers": 78,
            "hidden_size": 6144,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "head_dim": 192,
            "kv_lora_rank": 512,
            "index_topk": 2048,
            "moe_intermediate_size": 2048,
            "vocab_size": 154880,
            "max_position_embeddings": 202752,
            "rope_theta": 1000000.0,
            "num_nextn_predict_layers": 1,
            "quantization_config": {"quant_method": "ascend"},
            "torch_dtype": "bfloat16",
        },
        "weight_keys": [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.input_layernorm.weight",
            "mtp.layers.0.shared_head.norm.weight",
        ],
        "uses_nonstandard_quant_index": True,
    },
    "gemma4_27b": {
        "model_id": "Gemma4-27B",
        "heldout": True,
        "config": {
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "num_hidden_layers": 46,
                "hidden_size": 4608,
                "num_attention_heads": 32,
                "num_key_value_heads": 16,
                "head_dim": 256,
                "intermediate_size": 18432,
                "vocab_size": 262144,
                "max_position_embeddings": 131072,
                "rope_parameters": {"rope_theta": 1000000.0},
                "sliding_window": 1024,
                "attention_k_eq_v": True,
                "layer_types": ["sliding_attention", "sliding_attention", "full_attention"] * 15 + ["full_attention"],
                "torch_dtype": "bfloat16",
            },
        },
        "weight_keys": [
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "lm_head.weight",
            "model.vision_tower.encoder.layers.0.layer_norm1.weight",
            "model.language_model.layers.0.input_layernorm.weight",
        ],
        "uses_nonstandard_quant_index": False,
    },
}


def list_builtin_profiles() -> List[str]:
    return sorted(BUILTIN_MODEL_PROFILES.keys())


def inspect_builtin_profile(profile_name: str) -> ModelAdaptationManifest:
    key = str(profile_name or "").strip().lower()
    if key not in BUILTIN_MODEL_PROFILES:
        avail = ", ".join(list_builtin_profiles())
        raise KeyError(f"Unknown built-in model profile {profile_name!r}; available: {avail}")
    entry = BUILTIN_MODEL_PROFILES[key]
    return inspect_model_config(
        entry["config"],
        weight_keys=entry["weight_keys"],
        model_id=str(entry["model_id"]),
        source="builtin_profile",
        uses_nonstandard_quant_index=bool(entry.get("uses_nonstandard_quant_index", False)),
    )


class ModelFingerprintInspector:
    """High-level facade for Layer-1 model fingerprinting and adaptation gap discovery."""

    def inspect_profile(self, profile_name: str) -> ModelAdaptationManifest:
        return inspect_builtin_profile(profile_name)

    def inspect_dir(self, model_dir: str | os.PathLike[str], *, model_id: Optional[str] = None) -> ModelAdaptationManifest:
        return inspect_model_dir(model_dir, model_id=model_id)

    def inspect_config(
        self,
        config: Mapping[str, Any],
        *,
        weight_keys: Optional[Sequence[str]] = None,
        model_id: str = "custom-model",
    ) -> ModelAdaptationManifest:
        return inspect_model_config(config, weight_keys=weight_keys, model_id=model_id)

    def inspect_all_builtin(self) -> Dict[str, ModelAdaptationManifest]:
        return {name: inspect_builtin_profile(name) for name in list_builtin_profiles()}
