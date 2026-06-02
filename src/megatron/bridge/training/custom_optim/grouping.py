import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


# -----------------------------
# Helpers
# -----------------------------

# Fused QKV patterns we cannot recover head structure from → hard reject.
_FUSED_QKV_RE = re.compile(
    r"(^|\.)(query_key_value|c_attn|w_?qkv|wqkvlinear|in_proj|qkv_proj|qkv)(_proj)?(\.|$)"
)
# MCore packs Q‖K‖V into a single linear_qkv with output dim = (n_q + 2*n_kv)*head_dim.
# We can recover per-head structure, so handle it separately instead of rejecting.
_MCORE_LINEAR_QKV_RE = re.compile(r"(^|\.)linear_qkv(\.|$)")
_MOE_RE = re.compile(r"(^|\.)(block_sparse_moe|moe|experts?)(\.|$)")
_HEAD_RE = re.compile(r"(^|\.)(lm_head|embed_out)(\.|$)")
_EMBED_RE = re.compile(r"(^|\.)(embed_tokens|word_embeddings|embeddings|wte)(\.|$)")

# For "separate Q/K/V" attention modules (Llama/Mistral/Qwen2/T5-style, etc.)
_Q_RE = re.compile(r"(^|\.)(q_proj|w_q|wq|to_q|query|q)(\.|$)")
_K_RE = re.compile(r"(^|\.)(k_proj|w_k|wk|to_k|key|k)(\.|$)")
_V_RE = re.compile(r"(^|\.)(v_proj|w_v|wv|to_v|value|v)(\.|$)")


def _is_linear_like(mod: nn.Module) -> bool:
    if isinstance(mod, nn.Linear):
        return True
    # Catches TE/MCore parallel variants: TERowParallelLinear,
    # TEColumnParallelLinear, TELayerNormColumnParallelLinear, etc.
    return type(mod).__name__.endswith("Linear")


def _is_embedding_like(mod: nn.Module) -> bool:
    if isinstance(mod, nn.Embedding):
        return True
    # Catches VocabParallelEmbedding, TensorParallelEmbedding, etc.
    return "Embedding" in type(mod).__name__


def _unwrap_wrappers(m: nn.Module) -> nn.Module:
    """
    Unwrap only actual wrappers (DDP/FSDP/torch.compile), NOT Hugging Face base_model_prefix (.model).
    """
    changed = True
    while changed:
        changed = False
        for attr in ("module", "_fsdp_wrapped_module", "_orig_mod"):
            if hasattr(m, attr):
                m = getattr(m, attr)
                changed = True
    return m


@dataclass(frozen=True)
class AttnMeta:
    n_q_heads: int
    n_kv_heads: Optional[int]


def _infer_attention_heads(m: nn.Module) -> AttnMeta:
    cfg = getattr(m, "config", None)

    # Query heads
    n_q = None
    if cfg is not None:
        for k in ("num_attention_heads", "n_head", "n_heads", "num_heads"):
            v = getattr(cfg, k, None)
            if isinstance(v, int) and v > 0:
                n_q = int(v)
                break
    if n_q is None:
        for _, mod in m.named_modules():
            for k in ("num_attention_heads", "num_heads", "n_heads", "n_head"):
                v = getattr(mod, k, None)
                if isinstance(v, int) and v > 0:
                    n_q = int(v)
                    break
            if n_q is not None:
                break
    if n_q is None:
        raise ValueError("Could not infer num_attention_heads / n_head from config/modules.")

    # KV heads (optional, for GQA/MQA models).
    # num_query_groups is the MCore name; num_key_value_heads is the HF name.
    n_kv = None
    if cfg is not None:
        for k in ("num_key_value_heads", "num_query_groups", "n_kv_head", "n_kv_heads", "num_kv_heads"):
            v = getattr(cfg, k, None)
            if isinstance(v, int) and v > 0:
                n_kv = int(v)
                break
    if n_kv is None:
        for _, mod in m.named_modules():
            for k in ("num_key_value_heads", "num_query_groups", "n_kv_head", "n_kv_heads", "num_kv_heads"):
                v = getattr(mod, k, None)
                if isinstance(v, int) and v > 0:
                    n_kv = int(v)
                    break
            if n_kv is not None:
                break

    return AttnMeta(n_q_heads=n_q, n_kv_heads=n_kv)


def _format_numel(n: int) -> str:
    # readable sizes
    if n >= 10**9: return f"{n/1e9:.3f}B"
    if n >= 10**6: return f"{n/1e6:.3f}M"
    if n >= 10**3: return f"{n/1e3:.3f}K"
    return str(n)


# -----------------------------
# Main grouping function
# -----------------------------

def group_parameters_llm_2d1d_only(
    model: nn.Module,
    *,
    verbose: bool = False,
    allow_fallback_for_unsupported: bool = False,
) -> List[Dict[str, Any]]:
    """
    Properties:
      - Rejects ANY trainable parameter with ndim not in {1,2}.
      - Rejects legacy fused-QKV attention (query_key_value / c_attn / Wqkv / etc).
      - Handles MCore-style linear_qkv: 2D weight → fused_qkv group with
        n_attention_heads = n_q + 2*n_kv; 1D params (layer_norm_weight) → vec group.
      - If it returns: every unique trainable param is assigned to exactly one group.
      - Unknown/unsupported trainable params cause hard failure.
      - If allow_fallback_for_unsupported=True, unsupported params are put into a fallback group
        (rule='fallback') instead of raising.
      - Biases on nn.Linear are grouped with their owning linear weights (weight then bias order),
        so optimizers that rely on immediate weight->bias updates can do so safely.
      - verbose=True: prints audit log including inferred attention heads (if attention params exist).
    """
    m = _unwrap_wrappers(model)

    # Collect all trainable params (unique by id) for coverage check
    trainable: List[Tuple[str, torch.nn.Parameter]] = []
    seen = set()
    for name, p in m.named_parameters(recurse=True):
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        trainable.append((name, p))

    # Collect parameter aliases (including tied-weight aliases when available).
    aliases_by_id: Dict[int, List[str]] = {}
    try:
        named_for_aliases = m.named_parameters(recurse=True, remove_duplicate=False)
    except TypeError:
        named_for_aliases = m.named_parameters(recurse=True)
    for alias_name, p in named_for_aliases:
        if not p.requires_grad:
            continue
        aliases_by_id.setdefault(id(p), []).append(alias_name)

    tied_head_embedding: List[Tuple[List[str], List[str]]] = []
    for pid, aliases in aliases_by_id.items():
        head_aliases = sorted({a for a in aliases if _HEAD_RE.search(a.lower())})
        embed_aliases = sorted({a for a in aliases if _EMBED_RE.search(a.lower())})
        if head_aliases and embed_aliases:
            tied_head_embedding.append((embed_aliases, head_aliases))

    # Unsupported parameter candidates for optional fallback.
    unsupported = [(n, p) for (n, p) in trainable if p.ndim not in (1, 2)]
    unsupported_ids = {id(p) for _, p in unsupported}
    if unsupported and not allow_fallback_for_unsupported:
        preview = "\n".join([f"  - {n} | shape={tuple(p.shape)} | ndim={p.ndim}" for n, p in unsupported[:50]])
        more = "" if len(unsupported) <= 50 else f"\n  ... (+{len(unsupported)-50} more)"
        raise ValueError(
            "Unsupported parameter dimensionality detected. This optimizer supports only 1D/2D tensors.\n"
            "This commonly happens for MoE models where expert weights are stored as 3D tensors.\n"
            f"First few unsupported params:\n{preview}{more}"
        )

    # Reject MoE/expert models (unsupported structural assumptions for this optimizer)
    moe_hits = [n for (n, _) in trainable if _MOE_RE.search(n.lower())]
    moe_ids = {id(p) for (n, p) in trainable if _MOE_RE.search(n.lower())}
    if moe_hits and not allow_fallback_for_unsupported:
        preview = "\n".join([f"  - {n}" for n in moe_hits[:50]])
        more = "" if len(moe_hits) <= 50 else f"\n  ... (+{len(moe_hits)-50} more)"
        raise ValueError(
            "Detected MoE/expert parameters. This optimizer currently supports dense transformer blocks only.\n"
            "MoE expert tensors (including 3D expert stacks) are unsupported.\n"
            f"First few MoE params:\n{preview}{more}"
        )

    # Buckets: store (name, param)
    g_embed: List[Tuple[str, torch.nn.Parameter]] = []
    g_vec: List[Tuple[str, torch.nn.Parameter]] = []
    g_attn_q: List[Tuple[str, torch.nn.Parameter]] = []
    g_attn_kv: List[Tuple[str, torch.nn.Parameter]] = []
    g_fused_qkv: List[Tuple[str, torch.nn.Parameter]] = []
    g_2d: List[Tuple[str, torch.nn.Parameter]] = []
    g_head: List[Tuple[str, torch.nn.Parameter]] = []
    g_fallback: List[Tuple[str, torch.nn.Parameter]] = []

    handled = set()
    fused_hits: List[str] = []
    unknown_2d_hits: List[Tuple[str, str, Tuple[int, ...]]] = []

    # Walk modules to classify by module type & module name
    fused_qkv_head_overrides: Dict[int, int] = {}
    for mod_name, mod in m.named_modules():
        lname = mod_name.lower()
        module_is_legacy_fused = bool(_FUSED_QKV_RE.search(lname))
        module_is_mcore_qkv = bool(_MCORE_LINEAR_QKV_RE.search(lname))

        # Legacy fused-QKV opt-in: if the module exposes an `adam0_n_attention_heads`
        # attribute, recover the head structure from the hint instead of rejecting.
        # The hint must equal the total head count packed into the fused weight
        # (e.g. n_q + 2*n_kv for GQA). This lets users of Hugging Face checkpoints
        # with c_attn / query_key_value layers opt in to Adam0 without rewriting
        # the model.
        legacy_fused_override = (
            module_is_legacy_fused
            and isinstance(getattr(mod, "adam0_n_attention_heads", None), int)
            and getattr(mod, "adam0_n_attention_heads") > 0
        )

        # Hard reject legacy fused QKV (c_attn, Wqkv, etc.) whose head structure
        # cannot be recovered without additional metadata — UNLESS opted-in above.
        if module_is_legacy_fused and not legacy_fused_override:
            for pn, p in mod.named_parameters(recurse=False):
                if p.requires_grad:
                    full = f"{mod_name}.{pn}" if mod_name else pn
                    fused_hits.append(full)

        for pn, p in mod.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in handled:
                continue
            handled.add(pid)

            full_name = f"{mod_name}.{pn}" if mod_name else pn
            full_lc = full_name.lower()

            if pid in unsupported_ids or pid in moe_ids or (
                module_is_legacy_fused and not legacy_fused_override
            ):
                g_fallback.append((full_name, p))
                continue

            # Opt-in fused-QKV: route the same way as MCore linear_qkv, but
            # record the per-param head override so the post-loop group builder
            # uses it instead of the auto-inferred attn_meta.
            if legacy_fused_override:
                if p.ndim == 1:
                    g_vec.append((full_name, p))
                else:
                    g_fused_qkv.append((full_name, p))
                    fused_qkv_head_overrides[pid] = int(mod.adam0_n_attention_heads)
                continue

            # MCore linear_qkv: weight (2D) → fused_qkv group; 1D scalars → vec.
            if module_is_mcore_qkv:
                if p.ndim == 1:
                    g_vec.append((full_name, p))
                else:
                    g_fused_qkv.append((full_name, p))
                continue

            # Linear params are grouped by owning linear rule.
            # Keep module-local param order (weight then bias) for deterministic weight->bias updates.
            # pn check: TE fuses a LayerNorm into some linears (TELayerNormColumnParallelLinear),
            # adding layer_norm_weight/layer_norm_bias as direct params. Those are norm scalars,
            # not linear weights, so they go to g_vec rather than the linear group.
            if _is_linear_like(mod):
                if pn not in ('weight', 'bias'):
                    g_vec.append((full_name, p))
                    continue
                is_head_linear = bool(_HEAD_RE.search(lname) or _HEAD_RE.search(full_lc))
                is_q_linear = bool(_Q_RE.search(lname))
                is_k_linear = bool(_K_RE.search(lname))
                is_v_linear = bool(_V_RE.search(lname))
                is_attn_linear = bool(is_q_linear or is_k_linear or is_v_linear)

                if is_head_linear:
                    g_head.append((full_name, p))
                elif is_attn_linear:
                    if is_q_linear:
                        g_attn_q.append((full_name, p))
                    else:
                        g_attn_kv.append((full_name, p))
                else:
                    g_2d.append((full_name, p))
                continue

            # 1D always vector group
            if p.ndim == 1:
                g_vec.append((full_name, p))
                continue

            # 2D classification
            if _is_embedding_like(mod):
                g_embed.append((full_name, p))
                continue

            # Head: common HF naming
            if _HEAD_RE.search(full_lc):
                g_head.append((full_name, p))
                continue

            # Non-standard 2D owner -> fail loudly after collection.
            if allow_fallback_for_unsupported:
                g_fallback.append((full_name, p))
            else:
                unknown_2d_hits.append((full_name, mod.__class__.__name__, tuple(p.shape)))

    # Reject fused-QKV models
    if fused_hits and not allow_fallback_for_unsupported:
        preview = "\n".join([f"  - {n}" for n in fused_hits[:50]])
        more = "" if len(fused_hits) <= 50 else f"\n  ... (+{len(fused_hits)-50} more)"
        raise ValueError(
            "Detected fused QKV attention weights (single projection producing Q,K,V together).\n"
            "This optimizer requires *separate* Q/K/V projection layers.\n"
            f"First few fused-QKV params:\n{preview}{more}"
        )

    if unknown_2d_hits:
        preview = "\n".join(
            [
                f"  - {n} | owner={owner} | shape={shape}"
                for (n, owner, shape) in unknown_2d_hits[:50]
            ]
        )
        more = "" if len(unknown_2d_hits) <= 50 else f"\n  ... (+{len(unknown_2d_hits)-50} more)"
        raise ValueError(
            "Strict grouping failed: found trainable 2D parameters with unsupported owning module types.\n"
            "Expected known owners such as nn.Linear / nn.Embedding.\n"
            f"First few unsupported 2D params:\n{preview}{more}"
        )

    # Final safety: ensure perfect coverage (no misses)
    train_ids = {id(p) for _, p in trainable}
    missing = train_ids - handled
    if missing:
        # This should never happen; if it does, print names to debug
        miss_names = [n for (n, p) in trainable if id(p) in missing]
        preview = "\n".join([f"  - {n}" for n in miss_names[:50]])
        more = "" if len(miss_names) <= 50 else f"\n  ... (+{len(miss_names)-50} more)"
        msg = f"BUG: grouping missed trainable params:\n{preview}{more}"
        raise RuntimeError(msg)

    # Infer attention heads if we have any attention params (separate or fused).
    attn_meta: Optional[AttnMeta] = None
    if g_attn_q or g_attn_kv or g_fused_qkv:
        attn_meta = _infer_attention_heads(m)

    # Build optimizer param_groups (strip names)
    groups: List[Dict[str, Any]] = []
    if g_embed:
        groups.append({"params": [p for _, p in g_embed], "rule": "adam0"})
    if g_vec:
        groups.append({"params": [p for _, p in g_vec], "rule": "adam0", "is_vector": True})
    if g_attn_q:
        groups.append(
            {"params": [p for _, p in g_attn_q], "rule": "adam0_att", "n_attention_heads": attn_meta.n_q_heads}
        )
    if g_attn_kv:
        kv_heads = attn_meta.n_kv_heads if attn_meta.n_kv_heads is not None else attn_meta.n_q_heads
        groups.append(
            {"params": [p for _, p in g_attn_kv], "rule": "adam0_att", "n_attention_heads": kv_heads}
        )
    if g_fused_qkv:
        # MCore packs Q‖K‖V: output dim = (n_q + 2*n_kv) * head_dim.
        # Using n_q + 2*n_kv as the head count gives each real head its own
        # 64-row (head_dim) slice in the variance computation.
        # Opt-in legacy fused-QKV layers (with adam0_n_attention_heads hint)
        # may use a different head count than the model-wide auto-inferred one,
        # so we split into per-head-count subgroups to honour per-module hints.
        by_heads: Dict[int, List[torch.nn.Parameter]] = {}
        if attn_meta is not None:
            n_kv = attn_meta.n_kv_heads if attn_meta.n_kv_heads is not None else attn_meta.n_q_heads
            default_total = attn_meta.n_q_heads + 2 * n_kv
        else:
            default_total = None
        for _, p in g_fused_qkv:
            n_heads_p = fused_qkv_head_overrides.get(id(p), default_total)
            assert n_heads_p is not None, (
                "fused_qkv group has params with no head count; either provide a config "
                "with num_attention_heads/num_query_groups, or set "
                "`module.adam0_n_attention_heads` on each legacy fused-QKV module."
            )
            by_heads.setdefault(n_heads_p, []).append(p)
        for n_heads_p, params in sorted(by_heads.items()):
            groups.append({
                "params": params, "rule": "adam0_att",
                "n_attention_heads": n_heads_p,
            })
    if g_2d:
        groups.append({"params": [p for _, p in g_2d], "rule": "adam0"})
    if g_head:
        groups.append({"params": [p for _, p in g_head], "rule": "adam0"})
    if g_fallback:
        groups.append({"params": [p for _, p in g_fallback], "rule": "fallback"})

    # Verbose audit log
    if verbose:
        print("[Adam0 grouping]")
        if attn_meta is None:
            print("  inferred_attention_heads: <none> (no attention params detected)")
        else:
            n_kv_display = attn_meta.n_kv_heads if attn_meta.n_kv_heads is not None else attn_meta.n_q_heads
            print(
                f"  inferred_attention_heads: n_q={attn_meta.n_q_heads}, n_kv={n_kv_display}"
                + (f", n_total_fused={attn_meta.n_q_heads + 2 * n_kv_display}" if g_fused_qkv else "")
            )
        if tied_head_embedding:
            print("  tied_lm_head_embeddings: yes")
            for embed_aliases, head_aliases in tied_head_embedding[:20]:
                print(f"    - embedding={embed_aliases[0]} <-> head={head_aliases[0]}")
            if len(tied_head_embedding) > 20:
                print(f"    ... (+{len(tied_head_embedding)-20} more)")
        else:
            print("  tied_lm_head_embeddings: no")

        def _dump(title: str, bucket: List[Tuple[str, torch.nn.Parameter]]):
            if not bucket:
                return
            total = sum(p.numel() for _, p in bucket)
            print(f"  {title}: {len(bucket)} params | total_numel={_format_numel(total)}")
            for n, p in bucket:
                print(f"    - {n} | shape={tuple(p.shape)} | numel={_format_numel(p.numel())}")

        _dump("EMBED", g_embed)
        _dump("VECTOR(1D)", g_vec)
        _dump("ATTN_Q", g_attn_q)
        _dump("ATTN_KV", g_attn_kv)
        _dump("FUSED_QKV(MCore)", g_fused_qkv)
        _dump("LINEAR_2D", g_2d)
        _dump("HEAD", g_head)
        _dump("FALLBACK", g_fallback)

    return groups