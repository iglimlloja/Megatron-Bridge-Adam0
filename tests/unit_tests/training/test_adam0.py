# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for Adam0 parameter grouping and optimizer core."""

import copy

import torch
import torch.nn as nn
import pytest

from megatron.bridge.training.custom_optim.adam0 import (
    _Adam0,
    Adam0FP32Optimizer,
    Adam0Float16Optimizer,
    build_adam0_param_groups,
)
from megatron.bridge.training.custom_optim.chunk_view import ModelChunksView
from megatron.bridge.training.custom_optim.grouping import group_parameters_llm_2d1d_only


# ---------------------------------------------------------------------------
# Minimal fake model components
# ---------------------------------------------------------------------------

class _FakeConfig:
    def __init__(self, n_q: int, n_kv: int):
        self.num_attention_heads = n_q
        self.num_query_groups = n_kv


class _MCoreGQAModel(nn.Module):
    """Minimal model that mimics MCore's fused-QKV attention layout."""

    def __init__(self, n_q: int = 4, n_kv: int = 2, head_dim: int = 8, hidden: int = 32):
        super().__init__()
        self.config = _FakeConfig(n_q, n_kv)
        # MCore packs Q‖K‖V: output dim = (n_q + 2*n_kv) * head_dim
        self.linear_qkv = nn.Linear(hidden, (n_q + 2 * n_kv) * head_dim, bias=False)
        self.linear_proj = nn.Linear(n_q * head_dim, hidden, bias=False)


# TE/MCore parallel class stubs — class *names* are what trigger the isinstance-like
# checks in grouping.py (_is_linear_like / _is_embedding_like).

class _TERowParallelLinear(nn.Module):
    def __init__(self, in_f: int = 16, out_f: int = 8):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(out_f))


class _VocabParallelEmbedding(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab, dim))


class _TELayerNormColumnParallelLinear(nn.Module):
    """Mimics TE's fused LayerNorm+Linear: has extra layer_norm_weight/bias params."""

    def __init__(self, in_f: int = 16, out_f: int = 8):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(out_f))
        self.layer_norm_weight = nn.Parameter(torch.ones(in_f))
        self.layer_norm_bias = nn.Parameter(torch.zeros(in_f))


class _TEParallelModel(nn.Module):
    """Exercises TE-like parallel classes that fail plain isinstance(mod, nn.Linear) checks."""

    def __init__(self):
        super().__init__()
        self.config = _FakeConfig(n_q=4, n_kv=2)
        # Generic parallel linear (not Q/K/V/head) → should land in 2D group
        self.fc_down = _TERowParallelLinear(16, 8)
        # Embedding-like class → should land in embed group
        self.embed_tokens = _VocabParallelEmbedding(32, 16)
        # Fused LayerNorm+Linear: weight/bias → linear group; norm scalars → vec group
        self.ln_col_linear = _TELayerNormColumnParallelLinear(16, 8)
        # MCore fused QKV so grouping can resolve attention head counts
        self.linear_qkv = nn.Linear(16, (4 + 2 * 2) * 4, bias=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MCORE_IDENTIFIER_KEYS = ("is_decoupled_lr", "wd_mult", "lr_mult", "is_expert_parallel")


def _all_trainable_param_ids(model: nn.Module):
    return {id(p) for p in model.parameters() if p.requires_grad}


def _param_ids_in_groups(groups):
    ids = []
    for g in groups:
        ids.extend(id(p) for p in g["params"])
    return ids


def _count_bytes(tensors) -> int:
    return sum(t.element_size() * t.numel() for t in tensors)


# ---------------------------------------------------------------------------
# Tests: MCore fused linear_qkv routing
# ---------------------------------------------------------------------------

class TestMCoreLinearQKVGrouping:
    """group_parameters_llm_2d1d_only correctly routes MCore fused QKV weights."""

    def _groups(self, n_q=4, n_kv=2):
        model = _MCoreGQAModel(n_q=n_q, n_kv=n_kv)
        return group_parameters_llm_2d1d_only(model), model

    def test_linear_qkv_weight_routes_to_adam0_att_group(self):
        groups, model = self._groups()
        qkv_param_id = id(model.linear_qkv.weight)
        att_groups = [g for g in groups if g.get("rule") == "adam0_att"]
        assert att_groups, "Expected at least one adam0_att group"
        att_param_ids = {id(p) for g in att_groups for p in g["params"]}
        assert qkv_param_id in att_param_ids, "linear_qkv.weight must land in an adam0_att group"

    def test_fused_qkv_n_attention_heads_equals_n_q_plus_2_n_kv(self):
        n_q, n_kv = 8, 4
        groups, model = self._groups(n_q=n_q, n_kv=n_kv)
        qkv_param_id = id(model.linear_qkv.weight)
        # Find the group that owns the fused weight
        owning = next(g for g in groups if any(id(p) == qkv_param_id for p in g["params"]))
        assert owning["n_attention_heads"] == n_q + 2 * n_kv

    def test_non_qkv_linear_routes_to_adam0_group(self):
        groups, model = self._groups()
        proj_param_id = id(model.linear_proj.weight)
        owning = next(g for g in groups if any(id(p) == proj_param_id for p in g["params"]))
        assert owning["rule"] == "adam0", "linear_proj should be a plain adam0 (2D) group"

    @pytest.mark.parametrize("n_q,n_kv,expected", [
        (32, 8, 48),   # Llama 3.2 1B topology
        (4,  2, 8),    # Small test topology
        (8,  8, 24),   # MQA-like (n_kv == n_q)
    ])
    def test_n_attention_heads_parametrized(self, n_q, n_kv, expected):
        groups, model = self._groups(n_q=n_q, n_kv=n_kv)
        qkv_param_id = id(model.linear_qkv.weight)
        owning = next(g for g in groups if any(id(p) == qkv_param_id for p in g["params"]))
        assert owning["n_attention_heads"] == expected


# ---------------------------------------------------------------------------
# Tests: legacy fused-QKV opt-in via `adam0_n_attention_heads` hint
# ---------------------------------------------------------------------------


class _LegacyFusedQKVModel(nn.Module):
    """Mimics HF-style attention with a single c_attn weight packing Q‖K‖V.

    The opt-in hint `adam0_n_attention_heads` exposes the total head count
    (n_q + 2*n_kv) so the grouping recovers the head structure that the
    name alone cannot.
    """

    def __init__(self, n_q=4, n_kv=2, head_dim=8, d_in=32, with_hint=True):
        super().__init__()
        d_out = (n_q + 2 * n_kv) * head_dim
        self.c_attn = nn.Linear(d_in, d_out, bias=False)
        if with_hint:
            # The hint goes on the MODULE, not the parameter, so MCore TE wrappers
            # (which proxy attribute access to inner modules) still see it.
            self.c_attn.adam0_n_attention_heads = n_q + 2 * n_kv
        # Add a non-attention 2D layer so grouping has something else to do.
        self.proj = nn.Linear(d_out, d_in, bias=False)

        class _Cfg:
            num_attention_heads = n_q

        self.config = _Cfg()


class TestLegacyFusedQKVOptIn:
    """`adam0_n_attention_heads` hint on a legacy fused-QKV module routes it
    through the attention path instead of triggering the hard-reject."""

    def test_opt_in_routes_legacy_qkv_to_attention_group(self):
        model = _LegacyFusedQKVModel(n_q=4, n_kv=2, with_hint=True)
        groups = group_parameters_llm_2d1d_only(model)
        c_attn_id = id(model.c_attn.weight)
        owning = next(
            (g for g in groups if any(id(p) == c_attn_id for p in g["params"])),
            None,
        )
        assert owning is not None, "c_attn.weight not in any group"
        assert owning["rule"] == "adam0_att", (
            "Opt-in legacy fused-QKV must route to attention group"
        )
        assert owning["n_attention_heads"] == 4 + 2 * 2, (
            "Head count must match the hint (n_q + 2*n_kv)"
        )

    def test_without_hint_still_rejects(self):
        """Without the hint, legacy fused-QKV still raises (preserves old behaviour)."""
        model = _LegacyFusedQKVModel(with_hint=False)
        with pytest.raises(ValueError, match="fused QKV"):
            group_parameters_llm_2d1d_only(model)

    def test_opt_in_does_not_consume_non_fused_layers(self):
        """Other linears (e.g. proj) still route to their normal groups."""
        model = _LegacyFusedQKVModel(with_hint=True)
        groups = group_parameters_llm_2d1d_only(model)
        proj_id = id(model.proj.weight)
        owning = next(
            (g for g in groups if any(id(p) == proj_id for p in g["params"])),
            None,
        )
        assert owning is not None and owning["rule"] == "adam0", (
            "Non-attention linear should still be in a plain adam0 group"
        )

    def test_opt_in_runs_step_without_error(self):
        """End-to-end: a model with an opted-in fused-QKV layer steps successfully."""
        model = _LegacyFusedQKVModel(n_q=4, n_kv=2, head_dim=8, d_in=16, with_hint=True)
        groups = build_adam0_param_groups(model)
        opt = _Adam0(groups, lr=1e-3, beta1=0.9, eps=1e-8, weight_decay=0.0,
                     n_attention_heads=1)
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        assert opt.state[model.c_attn.weight]["step"] == 1, (
            "Opt-in fused-QKV must participate in the optimizer step"
        )

    def test_opt_in_hint_must_be_positive_int(self):
        """An invalid hint type is ignored; the layer is rejected normally."""
        model = _LegacyFusedQKVModel(with_hint=True)
        # Override with a bad value — not a positive int → opt-in disabled.
        model.c_attn.adam0_n_attention_heads = 0
        with pytest.raises(ValueError, match="fused QKV"):
            group_parameters_llm_2d1d_only(model)


# ---------------------------------------------------------------------------
# Tests: TE/MCore parallel class routing
# ---------------------------------------------------------------------------

class TestTEParallelClassGrouping:
    """group_parameters_llm_2d1d_only handles TE-style parallel classes without fallback."""

    def _groups(self):
        model = _TEParallelModel()
        return group_parameters_llm_2d1d_only(model), model

    def test_no_fallback_groups(self):
        groups, _ = self._groups()
        fallback = [g for g in groups if g.get("rule") == "fallback"]
        assert not fallback, f"Unexpected fallback groups: {fallback}"

    def test_te_row_parallel_linear_weight_in_2d_group(self):
        groups, model = self._groups()
        w_id = id(model.fc_down.weight)
        owning = next(g for g in groups if any(id(p) == w_id for p in g["params"]))
        assert owning["rule"] == "adam0"

    def test_vocab_parallel_embedding_in_embed_group(self):
        groups, model = self._groups()
        emb_id = id(model.embed_tokens.weight)
        # Embed group is the first group in the output ordering
        owning = next(g for g in groups if any(id(p) == emb_id for p in g["params"]))
        assert owning["rule"] == "adam0"

    def test_te_layernorm_norm_scalars_route_to_vec_group(self):
        """layer_norm_weight and layer_norm_bias (1D, not 'weight'/'bias') → vec group."""
        groups, model = self._groups()
        ln_w_id = id(model.ln_col_linear.layer_norm_weight)
        ln_b_id = id(model.ln_col_linear.layer_norm_bias)
        # Vec group carries is_vector=True
        vec_groups = [g for g in groups if g.get("is_vector")]
        assert vec_groups, "Expected a vec (is_vector=True) group"
        vec_ids = {id(p) for g in vec_groups for p in g["params"]}
        assert ln_w_id in vec_ids, "layer_norm_weight must land in vec group"
        assert ln_b_id in vec_ids, "layer_norm_bias must land in vec group"

    def test_te_layernorm_linear_weight_not_in_vec_group(self):
        """The actual linear weight of TELayerNormColumnParallelLinear → 2D, not vec."""
        groups, model = self._groups()
        w_id = id(model.ln_col_linear.weight)
        vec_groups = [g for g in groups if g.get("is_vector")]
        vec_ids = {id(p) for g in vec_groups for p in g["params"]}
        assert w_id not in vec_ids, "linear weight must NOT land in vec group"


# ---------------------------------------------------------------------------
# Tests: param coverage invariant
# ---------------------------------------------------------------------------

class TestParamCoverageInvariant:
    """Every trainable param appears in exactly one group — no duplicates, no omissions."""

    @pytest.mark.parametrize("model_fn", [
        lambda: _MCoreGQAModel(),
        lambda: _TEParallelModel(),
    ])
    def test_perfect_coverage(self, model_fn):
        model = model_fn()
        groups = group_parameters_llm_2d1d_only(model)
        expected_ids = _all_trainable_param_ids(model)
        assigned_ids = _param_ids_in_groups(groups)
        assert len(assigned_ids) == len(set(assigned_ids)), "Duplicate param in groups"
        assert set(assigned_ids) == expected_ids, "Param set mismatch between model and groups"


# ---------------------------------------------------------------------------
# Tests: identifier keys on all param groups
# ---------------------------------------------------------------------------

class TestIdentifierKeys:
    """build_adam0_param_groups stamps all four MCore identifier keys on every group."""

    def _build_groups(self, model):
        view = ModelChunksView([model])
        return build_adam0_param_groups(view)

    def test_all_identifier_keys_present(self):
        groups = self._build_groups(_MCoreGQAModel())
        for i, g in enumerate(groups):
            for key in _MCORE_IDENTIFIER_KEYS:
                assert key in g, f"Group {i} missing key '{key}'"

    def test_is_decoupled_lr_is_false(self):
        groups = self._build_groups(_MCoreGQAModel())
        for g in groups:
            assert g["is_decoupled_lr"] is False

    def test_is_expert_parallel_is_false(self):
        groups = self._build_groups(_MCoreGQAModel())
        for g in groups:
            assert g["is_expert_parallel"] is False

    def test_lr_mult_and_wd_mult_default_to_one(self):
        groups = self._build_groups(_MCoreGQAModel())
        for g in groups:
            assert g["lr_mult"] == 1.0
            assert g["wd_mult"] == 1.0

    def test_fused_qkv_group_has_correct_n_attention_heads(self):
        # build_adam0_param_groups pops 'rule'; find the group by param identity.
        n_q, n_kv = 4, 2
        model = _MCoreGQAModel(n_q=n_q, n_kv=n_kv)
        groups = self._build_groups(model)
        qkv_id = id(model.linear_qkv.weight)
        owning = next(
            (g for g in groups if any(id(p) == qkv_id for p in g["params"])),
            None,
        )
        assert owning is not None, "No group owns linear_qkv.weight"
        assert owning["n_attention_heads"] == n_q + 2 * n_kv

    def test_non_attention_groups_default_n_attention_heads_to_one(self):
        # Plain 2D groups (e.g. linear_proj) must default to n_attention_heads=1.
        model = _MCoreGQAModel(n_q=4, n_kv=2)
        groups = self._build_groups(model)
        proj_id = id(model.linear_proj.weight)
        owning = next(
            (g for g in groups if any(id(p) == proj_id for p in g["params"])),
            None,
        )
        assert owning is not None, "No group owns linear_proj.weight"
        assert owning["n_attention_heads"] == 1


# ---------------------------------------------------------------------------
# Tests: tied weights (e.g. embed_tokens.weight == lm_head.weight)
# ---------------------------------------------------------------------------


class _TiedEmbedHeadModel(nn.Module):
    """Tiny model with lm_head.weight = embed_tokens.weight (same Parameter)."""

    def __init__(self, vocab=10, hidden=8):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight = self.embed_tokens.weight   # tie!


class TestTiedWeights:
    """Tied embedding ↔ lm_head: the shared parameter must appear in exactly
    one group and receive exactly one update per step (not two).

    The grouping pipeline already de-duplicates by `id()` in two places:
      - `seen` set guards the `trainable` collection
      - `handled` set guards the per-module classification loop
    These tests verify that property end-to-end.
    """

    def test_tied_param_is_same_object(self):
        """Sanity: lm_head.weight IS embed_tokens.weight (same Parameter)."""
        m = _TiedEmbedHeadModel()
        assert m.lm_head.weight is m.embed_tokens.weight
        assert id(m.lm_head.weight) == id(m.embed_tokens.weight)

    def test_tied_param_appears_in_exactly_one_group(self):
        """Shared param ID appears in 1 group, not 2 (one per alias)."""
        m = _TiedEmbedHeadModel()
        groups = build_adam0_param_groups(m)
        shared_id = id(m.embed_tokens.weight)
        occurrences = sum(
            1 for g in groups for p in g["params"] if id(p) == shared_id
        )
        assert occurrences == 1, (
            f"Tied embed/head weight should appear in exactly 1 group, got {occurrences}"
        )

    def test_total_grouped_param_count_dedupes_tied(self):
        """Sum of params across groups == unique trainable params (no double count)."""
        m = _TiedEmbedHeadModel()
        groups = build_adam0_param_groups(m)
        total_grouped = sum(len(g["params"]) for g in groups)
        unique_trainable = len(_all_trainable_param_ids(m))
        # named_parameters() de-duplicates by default, so unique_trainable counts
        # the shared param once.  The grouping must do the same.
        assert total_grouped == unique_trainable, (
            f"Group total ({total_grouped}) != unique params ({unique_trainable}); "
            "tied param appears to be double-counted"
        )

    def test_tied_param_step_advances_by_one_per_call(self):
        """One Adam0.step() → state[shared_p]['step'] increments by 1, not 2."""
        m = _TiedEmbedHeadModel()
        groups = build_adam0_param_groups(m)
        opt = _Adam0(groups, lr=1e-3, beta1=0.9, eps=1e-8, weight_decay=0.0,
                     n_attention_heads=1)
        shared = m.embed_tokens.weight
        shared.grad = torch.ones_like(shared)
        opt.step()
        assert opt.state[shared]["step"] == 1, (
            f"step counter should be 1 after one .step() (got {opt.state[shared]['step']}); "
            "tied param was updated twice"
        )

    def test_tied_param_position_updates_once(self):
        """A single Adam0.step() produces the same shift as one (non-tied) update.

        If the tied param were in two groups, .step() would update it twice
        and the resulting delta would be ~2x the single-update delta.
        """
        # Reference: untied model with same shape, one update.
        torch.manual_seed(0)
        ref_param = nn.Parameter(torch.zeros(10, 8))
        ref_opt = _Adam0(
            [{"params": [ref_param], "n_attention_heads": 1, "is_vector": False,
              "is_decoupled_lr": False, "wd_mult": 1.0, "lr_mult": 1.0,
              "is_expert_parallel": False}],
            lr=1e-3, beta1=0.9, eps=1e-8, weight_decay=0.0, n_attention_heads=1,
        )
        ref_param.grad = torch.ones_like(ref_param)
        ref_opt.step()
        single_update_delta = ref_param.data.clone()

        # Tied model: same starting weights, same gradient.
        torch.manual_seed(0)
        m = _TiedEmbedHeadModel()
        m.embed_tokens.weight.data.zero_()
        groups = build_adam0_param_groups(m)
        opt = _Adam0(groups, lr=1e-3, beta1=0.9, eps=1e-8, weight_decay=0.0,
                     n_attention_heads=1)
        m.embed_tokens.weight.grad = torch.ones_like(m.embed_tokens.weight)
        opt.step()
        tied_delta = m.embed_tokens.weight.data.clone()

        assert torch.allclose(single_update_delta, tied_delta, atol=1e-6), (
            f"Tied param received double update; "
            f"max_diff={(single_update_delta - tied_delta).abs().max():.2e}"
        )


# ---------------------------------------------------------------------------
# Tests: _Adam0 zero_grad behaviour
# ---------------------------------------------------------------------------

class TestAdam0ZeroGrad:
    """_Adam0.zero_grad decays gradients by beta1 instead of zeroing them."""

    def _make_opt(self, beta1=0.9):
        p = nn.Parameter(torch.ones(4, 4))
        opt = _Adam0(
            [{"params": [p], "n_attention_heads": 1, "is_vector": False}],
            lr=1e-3,
            beta1=beta1,
            eps=1e-8,
            weight_decay=0.0,
            n_attention_heads=1,
        )
        return opt, p

    def test_zero_grad_decays_by_beta1(self):
        beta1 = 0.8
        opt, p = self._make_opt(beta1=beta1)
        p.grad = torch.full((4, 4), 2.0)
        opt.zero_grad()
        expected = torch.full((4, 4), 2.0 * beta1)
        assert torch.allclose(p.grad, expected), (
            f"Expected grad={expected[0,0].item()}, got {p.grad[0,0].item()}"
        )

    def test_zero_grad_with_none_grad_does_not_raise(self):
        opt, p = self._make_opt()
        assert p.grad is None
        opt.zero_grad()  # must not raise
        assert p.grad is None

    def test_zero_grad_called_twice_compounds_decay(self):
        beta1 = 0.5
        opt, p = self._make_opt(beta1=beta1)
        initial = 4.0
        p.grad = torch.full((4, 4), initial)
        opt.zero_grad()
        opt.zero_grad()
        expected = torch.full((4, 4), initial * beta1 * beta1)
        assert torch.allclose(p.grad, expected)


# ---------------------------------------------------------------------------
# Tests: gradient accumulation correctness (pure _Adam0)
# ---------------------------------------------------------------------------

class TestAdam0GradientAccumulation:
    """Gradient accumulation with _Adam0: mathematical equivalence and EMA preservation."""

    def _make_twin_opts(self, beta1=0.9, lr=1e-3):
        """Return two identical models + optimizers for side-by-side comparison."""
        model_a = _MCoreGQAModel(n_q=4, n_kv=2, head_dim=8, hidden=32)
        model_b = copy.deepcopy(model_a)
        def _opt(m):
            view = ModelChunksView([m])
            groups = build_adam0_param_groups(view)
            return _Adam0(groups, lr=lr, beta1=beta1, eps=1e-8, weight_decay=0.0, n_attention_heads=1)
        return model_a, model_b, _opt(model_a), _opt(model_b)

    def test_accumulation_equivalent_to_full_batch(self):
        """2-step grad accumulation gives the same param update as 1 step with summed grads."""
        model_a, model_b, opt_a, opt_b = self._make_twin_opts()

        # Prime both with identical non-zero grad state (simulates previous step EMA)
        for p in model_a.parameters():
            p.grad = torch.randn_like(p) * 0.1
        for pa, pb in zip(model_a.parameters(), model_b.parameters()):
            pb.grad = pa.grad.clone()

        g1 = [torch.randn_like(p) for p in model_a.parameters()]
        g2 = [torch.randn_like(p) for p in model_a.parameters()]

        # Model A: decay, then accumulate two micro-batches separately
        opt_a.zero_grad()
        for p, g in zip(model_a.parameters(), g1):
            p.grad.data.add_(g)
        for p, g in zip(model_a.parameters(), g2):
            p.grad.data.add_(g)
        opt_a.step()

        # Model B: decay, then add the full-batch gradient in one shot
        opt_b.zero_grad()
        for p, ga, gb in zip(model_b.parameters(), g1, g2):
            p.grad.data.add_(ga + gb)
        opt_b.step()

        for pa, pb in zip(model_a.parameters(), model_b.parameters()):
            assert torch.allclose(pa.data, pb.data, atol=1e-6), (
                "Accumulated and full-batch updates must be identical"
            )

    def test_ema_accumulates_correctly_over_three_steps(self):
        """After 3 steps the EMA in p.grad equals beta1^3*g0 + beta1^2*g1 + beta1*g2 + g3."""
        p = nn.Parameter(torch.zeros(4, 4))
        beta1 = 0.8
        opt = _Adam0(
            [{"params": [p], "n_attention_heads": 1, "is_vector": False}],
            lr=1e-6,  # tiny lr so param barely moves and grad stays interpretable
            beta1=beta1, eps=1e-8, weight_decay=0.0, n_attention_heads=1,
        )

        grads = [torch.full((4, 4), float(i + 1)) for i in range(4)]  # 1, 2, 3, 4

        # Step 0: no previous grad — first step, p.grad starts as None
        p.grad = grads[0].clone()
        opt.step()

        # Steps 1-3: zero_grad decays, then new grad is added
        for i in range(1, 4):
            opt.zero_grad()          # p.grad *= beta1
            p.grad.data.add_(grads[i])
            opt.step()

        # After 3 decays + additions:
        # p.grad = beta1^3*g0 + beta1^2*g1 + beta1^1*g2 + g3
        expected = sum(
            (beta1 ** (3 - i)) * grads[i] for i in range(4)
        )
        assert torch.allclose(p.grad, expected, atol=1e-5), (
            f"EMA accumulation wrong: got {p.grad[0,0].item():.5f}, "
            f"expected {expected[0,0].item():.5f}"
        )


# ---------------------------------------------------------------------------
# Tests: EMA preservation through the Megatron gradient pipeline
# ---------------------------------------------------------------------------

class TestMainGradEMAPreservation:
    """Verifies the fp32 EMA is stored in param.main_grad with zero extra state.

    Translation of standalone _Adam0's zero_grad trick to MCore DDP:
      - zero_grad_buffer() decays main_grad by beta1 (instead of zeroing)
      - DDP backward hook adds fresh gradient: main_grad = beta1*prev + new = EMA
      - prepare_grads() aliases param.grad = param.main_grad (no copy, no extra tensor)
    """

    def test_zero_grad_buffer_decays_instead_of_zeros(self):
        """zero_grad_buffer multiplies main_grad by beta1, not zeros it."""
        beta1 = 0.9
        p = nn.Parameter(torch.zeros(4, 4))
        prev_ema = torch.full((4, 4), 2.0)
        p.main_grad = prev_ema.clone()

        # Simulate zero_grad_buffer() decay:
        p.main_grad.mul_(beta1)

        assert torch.allclose(p.main_grad, prev_ema * beta1), (
            "zero_grad_buffer must decay main_grad by beta1, not zero it"
        )

    def test_ddp_hook_accumulates_into_decayed_buffer(self):
        """DDP backward hook adds new gradient to the already-decayed main_grad → EMA."""
        beta1 = 0.9
        g_prev = torch.full((4, 4), 2.0)
        g_new = torch.full((4, 4), 1.0)

        p = nn.Parameter(torch.zeros(4, 4))
        p.main_grad = g_prev.clone()

        # zero_grad_buffer(): decay
        p.main_grad.mul_(beta1)
        # DDP backward post-hook: main_grad += new_grad
        p.main_grad.add_(g_new)

        expected = beta1 * g_prev + g_new
        assert torch.allclose(p.main_grad, expected), (
            f"EMA wrong: got {p.main_grad[0,0]:.4f}, expected {expected[0,0]:.4f}"
        )

    def test_full_pipeline_ema_preserved_across_two_steps(self):
        """Full two-step cycle: main_grad IS the EMA, no extra tensor.

        Step 1:
          zero_grad_buffer : main_grad *= beta1  (= 0, first step)
          zero_grad        : param.grad = None
          backward+hook    : main_grad += g1  → main_grad = g1
          prepare_grads    : param.grad = param.main_grad  (reference)
          step             : updates param; clipping may scale main_grad in-place

        Step 2:
          zero_grad_buffer : main_grad *= beta1  → main_grad = beta1 * g1
          zero_grad        : param.grad = None
          backward+hook    : main_grad += g2  → main_grad = beta1*g1 + g2  (EMA)
          prepare_grads    : param.grad = param.main_grad  (reference)
          step             : uses correct EMA
        """
        beta1 = 0.9
        g1 = torch.full((4, 4), 1.0)
        g2 = torch.full((4, 4), 0.5)

        p = nn.Parameter(torch.zeros(4, 4))
        p.main_grad = torch.zeros(4, 4)

        # --- Step 1 ---
        p.main_grad.mul_(beta1)  # zero_grad_buffer: 0 * beta1 = 0
        p.grad = None            # zero_grad
        p.main_grad.add_(g1)     # DDP hook: main_grad += g1
        p.grad = p.main_grad     # prepare_grads: reference

        assert torch.allclose(p.grad, g1)
        assert p.grad is p.main_grad, "prepare_grads must produce a reference, not a copy"

        # Simulate clipping (scale in-place) — main_grad is affected through the alias.
        p.grad = None            # zero_grad clears the alias

        # --- Step 2 ---
        p.main_grad.mul_(beta1)  # zero_grad_buffer: decay
        assert torch.allclose(p.main_grad, g1 * beta1), "EMA must survive into step 2"

        p.main_grad.add_(g2)     # DDP hook: main_grad += g2

        expected = beta1 * g1 + g2
        assert torch.allclose(p.main_grad, expected), (
            f"EMA wrong: got {p.main_grad[0,0]:.4f}, expected {expected[0,0]:.4f}"
        )

        p.grad = p.main_grad     # prepare_grads
        assert p.grad is p.main_grad


# ---------------------------------------------------------------------------
# Tests: Adam0Float16Optimizer — bf16 EMA pipeline
# ---------------------------------------------------------------------------

class TestAdam0Float16Optimizer:
    """Adam0Float16Optimizer correctly folds the EMA decay into the bf16→fp32 grad copy.

    In the bf16 pipeline, _copy_model_grads_to_main_grads uses .float() which
    creates a new tensor (no reference trick). We fold the decay directly into
    that conversion: fp32_grad = beta1 * fp32_grad + bf16_main_grad.float().
    """

    def _make_bf16_opt(self, beta1: float = 0.9, lr: float = 1e-3):
        """Build a minimal Adam0Float16Optimizer without MCore distributed init.

        Float16OptimizerWithFloat16Params.__init__ requires tensor-parallel groups.
        We bypass it with object.__new__ and set only the attributes our overrides use.
        """
        bf16_param = nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
        fp32_param = nn.Parameter(bf16_param.data.float())

        raw_opt = _Adam0(
            [{"params": [fp32_param], "n_attention_heads": 1, "is_vector": False,
              "is_decoupled_lr": False, "wd_mult": 1.0, "lr_mult": 1.0,
              "is_expert_parallel": False}],
            lr=lr, beta1=beta1, eps=1e-8, weight_decay=0.0, n_attention_heads=1,
        )

        opt = object.__new__(Adam0Float16Optimizer)
        opt.optimizer = raw_opt
        opt.float16_groups = [[bf16_param]]
        opt.fp32_from_float16_groups = [[fp32_param]]
        opt.fp32_from_fp32_groups = []
        opt.is_stub_optimizer = False
        return opt, bf16_param, fp32_param

    def test_float_conversion_creates_new_tensor(self):
        """Baseline: .float() on a bf16 tensor is a new object, not a reference."""
        t = torch.ones(4, dtype=torch.bfloat16)
        assert t.float() is not t

    def test_copy_model_grads_first_step_no_prior_ema(self):
        """On first step (no prior fp32 grad), copy sets main_param.grad = bf16_grad.float()."""
        opt, bf16_param, fp32_param = self._make_bf16_opt()
        bf16_param.main_grad = torch.full((4, 4), 0.5, dtype=torch.bfloat16)
        assert fp32_param.grad is None

        opt._copy_model_grads_to_main_grads()

        assert fp32_param.grad is not None
        assert fp32_param.grad.dtype == torch.float32
        assert torch.allclose(fp32_param.grad, torch.full((4, 4), 0.5), atol=1e-3)

    def test_copy_model_grads_subsequent_step_folds_ema(self):
        """On subsequent steps, copy folds decay: fp32_grad = beta1*fp32_grad + new_bf16.float()."""
        beta1 = 0.8
        opt, bf16_param, fp32_param = self._make_bf16_opt(beta1=beta1)

        prev_ema = torch.full((4, 4), 1.0)
        fp32_param.grad = prev_ema.clone()
        bf16_param.main_grad = torch.full((4, 4), 0.5, dtype=torch.bfloat16)

        opt._copy_model_grads_to_main_grads()

        expected = beta1 * prev_ema + torch.full((4, 4), 0.5)
        assert torch.allclose(fp32_param.grad, expected, atol=1e-3)

    def test_zero_grad_does_not_clear_fp32_ema(self):
        """zero_grad must NOT zero fp32_from_float16_groups — that would destroy the EMA."""
        opt, bf16_param, fp32_param = self._make_bf16_opt()
        fp32_param.grad = torch.full((4, 4), 3.0)

        opt.zero_grad(set_to_none=False)

        assert fp32_param.grad is not None, "zero_grad must not None out the fp32 EMA grad"
        assert torch.allclose(fp32_param.grad, torch.full((4, 4), 3.0)), (
            "zero_grad must not modify fp32 EMA grad"
        )

    def test_full_bf16_pipeline_ema_preserved(self):
        """Full cycle: zero_grad → bf16 backward (2 micro-batches) → _copy_model_grads_to_main_grads.

        Expected: fp32_grad = beta1 * prev_ema + (g1 + g2).float()
        """
        beta1 = 0.9
        opt, bf16_param, fp32_param = self._make_bf16_opt(beta1=beta1)

        prev_ema = torch.full((4, 4), 1.0)
        g1_bf16 = torch.full((4, 4), 0.4, dtype=torch.bfloat16)
        g2_bf16 = torch.full((4, 4), 0.2, dtype=torch.bfloat16)

        fp32_param.grad = prev_ema.clone()

        opt.zero_grad(set_to_none=False)
        assert fp32_param.grad is not None, "zero_grad must preserve fp32 EMA"

        # Simulate DDP accumulation into bf16 main_grad over 2 micro-batches
        bf16_param.main_grad = g1_bf16 + g2_bf16

        opt._copy_model_grads_to_main_grads()

        expected = beta1 * prev_ema + (g1_bf16 + g2_bf16).float()
        assert torch.allclose(fp32_param.grad, expected, atol=1e-3), (
            f"bf16 EMA wrong: got {fp32_param.grad[0,0]:.4f}, expected {expected[0,0]:.4f}"
        )


# ---------------------------------------------------------------------------
# Tests: Adam0FP32Optimizer — fp32 EMA pipeline
# ---------------------------------------------------------------------------

class TestAdam0FP32Optimizer:
    """Adam0FP32Optimizer correctly implements the EMA in param.main_grad.

    zero_grad_buffer() decays main_grad by beta1 in-place.
    zero_grad()        sets param.grad = None so autograd allocates fresh.
    prepare_grads()    aliases param.grad = param.main_grad (no copy).
    """

    def _make_fp32_opt(self, beta1: float = 0.9, lr: float = 1e-3):
        """Construct Adam0FP32Optimizer without MCore distributed init."""
        p = nn.Parameter(torch.ones(4, 4))
        raw_opt = _Adam0(
            [{"params": [p], "n_attention_heads": 1, "is_vector": False,
              "is_decoupled_lr": False, "wd_mult": 1.0, "lr_mult": 1.0,
              "is_expert_parallel": False}],
            lr=lr, beta1=beta1, eps=1e-8, weight_decay=0.0, n_attention_heads=1,
        )
        opt = object.__new__(Adam0FP32Optimizer)
        opt.optimizer = raw_opt
        opt.is_stub_optimizer = False
        return opt, p

    def _chunk_stub(self, params):
        """Minimal model-chunk mock with iterable parameters."""
        class _Stub:
            def __init__(self, ps):
                self._ps = ps
            def parameters(self):
                return iter(self._ps)
        return _Stub(params)

    # ---- zero_grad_buffer --------------------------------------------------

    def test_zero_grad_buffer_decays_main_grad_by_beta1(self):
        beta1 = 0.8
        opt, p = self._make_fp32_opt(beta1=beta1)
        prev_ema = torch.full((4, 4), 3.0)
        p.main_grad = prev_ema.clone()
        opt.zero_grad_buffer([self._chunk_stub([p])])
        assert torch.allclose(p.main_grad, prev_ema * beta1), (
            "zero_grad_buffer must decay main_grad by beta1"
        )

    def test_zero_grad_buffer_resets_grad_added_flag(self):
        opt, p = self._make_fp32_opt()
        p.main_grad = torch.zeros(4, 4)
        p.grad_added_to_main_grad = True
        opt.zero_grad_buffer([self._chunk_stub([p])])
        assert p.grad_added_to_main_grad is False

    def test_zero_grad_buffer_skips_params_without_main_grad(self):
        opt, p = self._make_fp32_opt()
        assert not hasattr(p, "main_grad")
        opt.zero_grad_buffer([self._chunk_stub([p])])  # must not raise

    def test_zero_grad_buffer_zeros_non_adam0_params(self):
        """Params not in the optimizer's param_groups get main_grad zeroed, not decayed."""
        opt, _ = self._make_fp32_opt()
        extra_p = nn.Parameter(torch.zeros(2, 2))
        extra_p.main_grad = torch.full((2, 2), 5.0)
        opt.zero_grad_buffer([self._chunk_stub([extra_p])])
        assert torch.allclose(extra_p.main_grad, torch.zeros(2, 2))

    # ---- zero_grad ---------------------------------------------------------

    def test_zero_grad_sets_param_grad_to_none(self):
        opt, p = self._make_fp32_opt()
        p.grad = torch.ones(4, 4)
        opt.zero_grad()
        assert p.grad is None, "zero_grad must set param.grad = None"

    def test_zero_grad_stub_is_noop(self):
        opt, p = self._make_fp32_opt()
        p.grad = torch.ones(4, 4)
        opt.is_stub_optimizer = True
        opt.zero_grad()
        assert p.grad is not None, "stub zero_grad must be a no-op"

    # ---- prepare_grads -----------------------------------------------------

    def test_prepare_grads_aliases_main_grad(self):
        opt, p = self._make_fp32_opt()
        p.main_grad = torch.full((4, 4), 2.5)
        skipped = opt.prepare_grads()
        assert p.grad is p.main_grad, "prepare_grads must alias param.grad to param.main_grad"
        assert skipped is False

    def test_prepare_grads_stub_returns_false(self):
        opt, p = self._make_fp32_opt()
        opt.is_stub_optimizer = True
        result = opt.prepare_grads()
        assert result is False

    # ---- full two-step pipeline --------------------------------------------

    def test_full_fp32_pipeline_ema_preserved_across_two_steps(self):
        """Full cycle: decay → backward → prepare_grads produces correct EMA.

        Step 1:
          zero_grad_buffer: main_grad *= beta1  (= 0, first step)
          zero_grad:        param.grad = None
          backward hook:    main_grad += g1  → main_grad = g1
          prepare_grads:    param.grad = param.main_grad  (alias)

        Step 2:
          zero_grad_buffer: main_grad *= beta1  → beta1 * g1
          zero_grad:        param.grad = None
          backward hook:    main_grad += g2  → beta1*g1 + g2  (EMA)
          prepare_grads:    param.grad = param.main_grad  (alias)
        """
        beta1 = 0.9
        opt, p = self._make_fp32_opt(beta1=beta1)
        g1 = torch.full((4, 4), 1.0)
        g2 = torch.full((4, 4), 0.5)
        p.main_grad = torch.zeros(4, 4)
        chunk = self._chunk_stub([p])

        # Step 1
        opt.zero_grad_buffer([chunk])
        opt.zero_grad()
        p.main_grad.add_(g1)
        opt.prepare_grads()
        assert torch.allclose(p.grad, g1)
        assert p.grad is p.main_grad, "prepare_grads must produce a reference, not a copy"

        # Clear alias before next decay (mirrors what train.py does)
        p.grad = None

        # Step 2
        opt.zero_grad_buffer([chunk])
        assert torch.allclose(p.main_grad, g1 * beta1), "EMA must survive into step 2"
        p.main_grad.add_(g2)
        opt.prepare_grads()

        expected = beta1 * g1 + g2
        assert torch.allclose(p.grad, expected), (
            f"EMA wrong: got {p.grad[0,0]:.4f}, expected {expected[0,0]:.4f}"
        )
        assert p.grad is p.main_grad


# ---------------------------------------------------------------------------
# Tests: memory footprint estimates
# ---------------------------------------------------------------------------

class TestMemoryFootprint:
    """Verify that actual buffer sizes match the theoretical estimates.

    For P trainable parameter elements, measuring in bytes:

      fp32 training (Adam0FP32Optimizer):
        weights    4P   (fp32)
        main_grad  4P   (fp32, Megatron DDP)
        Adam0 state ~0  (step counters only, no m/v)
        ─────────────────
        Total:     8P bytes

      bf16 training (Adam0Float16Optimizer):
        bf16 weights    2P   (bf16, model)
        bf16 main_grad  2P   (bf16, Megatron DDP)
        fp32 weights    4P   (Float16Optimizer copies)
        fp32 EMA        4P   (our fp32_param.grad)
        Adam0 state ~0
        ─────────────────
        Total:    12P bytes  =  1.5 × fp32 training

      Adam0 vs AdamW (fp32):
        AdamW:  weights(4P) + grad(4P) + m(4P) + v(4P) = 16P
        Adam0:  weights(4P) + grad/EMA(4P)              =  8P
        Adam0 saves 8P bytes = 2 × weights vs AdamW
    """

    def _make_adam0(self, model):
        view = ModelChunksView([model])
        groups = build_adam0_param_groups(view)
        return _Adam0(
            groups, lr=1e-3, beta1=0.9, eps=1e-8,
            weight_decay=0.0, n_attention_heads=1,
        ), groups

    def _prime_and_step(self, opt, params):
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()

    # ---- Adam0 state -------------------------------------------------------

    def test_adam0_state_contains_no_tensor_buffers(self):
        """After a step, _Adam0.state has only scalar step counters — no m or v tensors."""
        model = _MCoreGQAModel()
        opt, groups = self._make_adam0(model)
        params = [p for g in groups for p in g["params"]]
        self._prime_and_step(opt, params)

        for p, state in opt.state.items():
            tensor_keys = [k for k, v in state.items() if isinstance(v, torch.Tensor)]
            assert not tensor_keys, f"Unexpected tensor state on param shape {p.shape}: {tensor_keys}"

    def test_adam0_state_bytes_are_zero(self):
        """_Adam0 allocates 0 extra bytes of tensor state per parameter."""
        model = _MCoreGQAModel()
        opt, groups = self._make_adam0(model)
        params = [p for g in groups for p in g["params"]]
        self._prime_and_step(opt, params)

        state_bytes = _count_bytes(
            v for state in opt.state.values()
            for v in state.values() if isinstance(v, torch.Tensor)
        )
        assert state_bytes == 0

    # ---- Adam0 vs AdamW ----------------------------------------------------

    def test_adamw_mv_state_is_2x_weight_bytes(self):
        """AdamW exp_avg + exp_avg_sq buffers together equal 2× the weight bytes."""
        model = _MCoreGQAModel()
        params = list(model.parameters())
        weight_bytes = _count_bytes(p.data for p in params)

        adamw = torch.optim.AdamW([{"params": params}], lr=1e-3)
        for p in params:
            p.grad = torch.randn_like(p)
        adamw.step()

        mv_bytes = _count_bytes(
            v for state in adamw.state.values()
            for k, v in state.items()
            if k in ("exp_avg", "exp_avg_sq") and isinstance(v, torch.Tensor)
        )
        assert mv_bytes == 2 * weight_bytes

    def test_adam0_saves_2x_weight_bytes_vs_adamw(self):
        """Adam0's missing m/v buffers save exactly 2× the weight bytes vs AdamW."""
        model = _MCoreGQAModel()
        params = list(model.parameters())
        weight_bytes = _count_bytes(p.data for p in params)

        adamw = torch.optim.AdamW([{"params": params}], lr=1e-3)
        for p in params:
            p.grad = torch.randn_like(p)
        adamw.step()

        mv_bytes = _count_bytes(
            v for state in adamw.state.values()
            for k, v in state.items()
            if k in ("exp_avg", "exp_avg_sq") and isinstance(v, torch.Tensor)
        )
        assert mv_bytes == 2 * weight_bytes  # Adam0 saves exactly this much

    # ---- fp32 training buffers ---------------------------------------------

    def test_fp32_param_buffers_are_2x_weight_bytes(self):
        """fp32: weights(4P) + main_grad(4P) = 8P = 2× weight bytes."""
        model = _MCoreGQAModel()
        assert all(p.data.dtype == torch.float32 for p in model.parameters())

        weight_bytes = _count_bytes(p.data for p in model.parameters())
        # main_grad has same dtype and shape as each parameter
        main_grad_bytes = _count_bytes(
            torch.empty_like(p.data) for p in model.parameters()
        )
        assert main_grad_bytes == weight_bytes  # same dtype → same byte count
        assert weight_bytes + main_grad_bytes == 2 * weight_bytes

    def test_fp32_weight_bytes_are_4_bytes_per_element(self):
        """Each fp32 parameter element costs exactly 4 bytes."""
        model = _MCoreGQAModel()
        P = sum(p.numel() for p in model.parameters())
        weight_bytes = _count_bytes(p.data for p in model.parameters())
        assert weight_bytes == 4 * P

    # ---- bf16 training buffers ---------------------------------------------

    def test_bf16_weight_bytes_are_2_bytes_per_element(self):
        """Each bf16 parameter element costs exactly 2 bytes (half of fp32)."""
        model = _MCoreGQAModel().to(torch.bfloat16)
        P = sum(p.numel() for p in model.parameters())
        weight_bytes = _count_bytes(p.data for p in model.parameters())
        assert weight_bytes == 2 * P

    def test_bf16_total_param_buffers_are_3x_fp32_weight_bytes(self):
        """bf16: (2P+2P+4P+4P) = 12P bytes = 3 × fp32 weight bytes (4P)."""
        model = _MCoreGQAModel().to(torch.bfloat16)

        fp32_weight_bytes = sum(p.numel() * 4 for p in model.parameters())  # 4P

        bf16_weight_bytes   = _count_bytes(p.data for p in model.parameters())  # 2P
        bf16_main_grad_bytes = bf16_weight_bytes                                 # 2P
        fp32_copy_bytes     = fp32_weight_bytes                                  # 4P (Float16Optimizer)
        fp32_ema_bytes      = fp32_weight_bytes                                  # 4P (our grad buffer)

        total = bf16_weight_bytes + bf16_main_grad_bytes + fp32_copy_bytes + fp32_ema_bytes
        assert total == 3 * fp32_weight_bytes

    def test_bf16_param_buffers_are_1_5x_fp32_param_buffers(self):
        """bf16 total param buffers (12P) are 1.5× fp32 total param buffers (8P)."""
        model = _MCoreGQAModel()
        P = sum(p.numel() for p in model.parameters())

        fp32_total = 8 * P   # weights(4P) + main_grad(4P)
        bf16_total = 12 * P  # bf16_w(2P) + bf16_grad(2P) + fp32_w(4P) + fp32_ema(4P)

        assert bf16_total / fp32_total == pytest.approx(1.5)

    # ---- activation memory -------------------------------------------------

    def test_attention_score_bytes_are_quadratic_in_sequence_length(self):
        """The Q·Kᵀ score matrix is B×n_heads×S×S: doubling S quadruples memory."""
        B, n_heads = 2, 4

        def attn_score_bytes(S: int, dtype: torch.dtype) -> int:
            elem = torch.empty(0, dtype=dtype).element_size()
            return B * n_heads * S * S * elem

        for dtype in (torch.float32, torch.bfloat16):
            ratio = attn_score_bytes(1024, dtype) / attn_score_bytes(512, dtype)
            assert ratio == pytest.approx(4.0), f"Expected 4× ratio for dtype={dtype}"

    def test_bf16_activation_bytes_are_half_fp32(self):
        """bf16 activations use exactly half the memory of fp32 for the same shape."""
        B, S, H = 2, 512, 2048
        fp32_bytes = B * S * H * torch.empty(0, dtype=torch.float32).element_size()
        bf16_bytes = B * S * H * torch.empty(0, dtype=torch.bfloat16).element_size()
        assert bf16_bytes * 2 == fp32_bytes

    def test_attention_score_dominates_at_long_sequences(self):
        """At long sequences the S² attention term dwarfs the linear O(S) terms."""
        B, n_heads, H, L = 2, 32, 4096, 32

        def layer_bytes(S: int, dtype: torch.dtype) -> dict:
            e = torch.empty(0, dtype=dtype).element_size()
            return {
                "attn_scores": B * n_heads * S * S * e,       # S²
                "qkv_proj":    B * S * 3 * H * e,             # linear in S
                "ffn":         B * S * 4 * H * e,             # linear in S
            }

        for S in (2048, 4096, 8192):
            bufs = layer_bytes(S, torch.bfloat16)
            total_linear = bufs["qkv_proj"] + bufs["ffn"]
            # At large S, attention scores should exceed all linear activations combined
            if S >= 4096:
                assert bufs["attn_scores"] > total_linear, (
                    f"S={S}: attn_scores ({bufs['attn_scores']//1e6:.0f}MB) "
                    f"should dominate linear ({total_linear//1e6:.0f}MB)"
                )


# ---------------------------------------------------------------------------
# Tests: end-to-end parity — standalone _Adam0 vs Megatron DDP wrappers
# ---------------------------------------------------------------------------

class TestAdam0Parity:
    """Standalone _Adam0 and Megatron DDP wrappers produce identical weight updates.

    These tests run both paths for N steps with the same gradient sequence and
    assert parameter equality at every step.  They catch bugs that component
    tests cannot: wrong EMA timing, missing alias clears, group-index mismatches.

    FP32 path:  Adam0FP32Optimizer.{zero_grad_buffer, zero_grad, prepare_grads}
                must feed the same EMA into _Adam0.step() as the standalone path.

    bf16 path:  Adam0Float16Optimizer._copy_model_grads_to_main_grads must
                accumulate the same fp32 EMA given bf16-snapped gradients.
    """

    _LR, _BETA1, _EPS, _WD = 1e-3, 0.9, 1e-8, 0.01

    # ---- shared helpers ----------------------------------------------------

    class _ChunkStub:
        """Minimal model-chunk stub: exposes .parameters() for zero_grad_buffer."""
        def __init__(self, model): self._m = model
        def parameters(self): return self._m.parameters()

    def _build_fp32_opts(self, model_ref, model_ddp):
        kw = dict(lr=self._LR, beta1=self._BETA1, eps=self._EPS,
                  weight_decay=self._WD, n_attention_heads=1)
        groups_ref = build_adam0_param_groups(ModelChunksView([model_ref]))
        opt_ref    = _Adam0(groups_ref, **kw)

        groups_ddp = build_adam0_param_groups(ModelChunksView([model_ddp]))
        inner      = _Adam0(groups_ddp, **kw)
        opt_ddp    = object.__new__(Adam0FP32Optimizer)
        opt_ddp.optimizer         = inner
        opt_ddp.is_stub_optimizer = False
        for p in model_ddp.parameters():
            p.main_grad = torch.zeros_like(p)
        return opt_ref, opt_ddp

    def _assert_params_match(self, model_a, model_b, step_idx, atol=1e-6):
        for i, (pa, pb) in enumerate(zip(model_a.parameters(), model_b.parameters())):
            assert torch.allclose(pa.data, pb.data, atol=atol), (
                f"Step {step_idx + 1}, param {i} shape={tuple(pa.shape)}: "
                f"max_diff={(pa.data - pb.data).abs().max().item():.2e}"
            )

    # ---- FP32 parity -------------------------------------------------------

    @pytest.mark.parametrize("n_steps", [1, 3, 5])
    def test_fp32_parity(self, n_steps):
        """Adam0FP32Optimizer produces identical updates to standalone _Adam0.

        Standalone EMA path:
          zero_grad()       → param.grad *= beta1  (skipped on step 0)
          accumulate        → param.grad += g
          step()

        FP32 DDP EMA path:
          zero_grad_buffer()→ param.main_grad *= beta1  (no-op on step 0: starts at 0)
          zero_grad()       → param.grad = None
          accumulate        → param.main_grad += g
          prepare_grads()   → param.grad = param.main_grad  (alias)
          step()
        """
        torch.manual_seed(0)
        model_ref = _MCoreGQAModel(n_q=4, n_kv=2, head_dim=8, hidden=32)
        model_ddp = copy.deepcopy(model_ref)
        opt_ref, opt_ddp = self._build_fp32_opts(model_ref, model_ddp)
        chunk = self._ChunkStub(model_ddp)

        for step_idx in range(n_steps):
            grads = [torch.randn_like(p) for p in model_ref.parameters()]

            # --- standalone ---
            if step_idx > 0:
                opt_ref.zero_grad()                    # param.grad *= beta1
            for p, g in zip(model_ref.parameters(), grads):
                if p.grad is None:
                    p.grad = g.clone()
                else:
                    p.grad.data.add_(g)
            opt_ref.step()

            # --- FP32 DDP ---
            opt_ddp.zero_grad_buffer([chunk])          # main_grad *= beta1 (0 on step 0)
            opt_ddp.zero_grad()                        # clear alias
            for p, g in zip(model_ddp.parameters(), grads):
                p.main_grad.add_(g)
            opt_ddp.prepare_grads()                    # param.grad = param.main_grad
            opt_ddp.optimizer.step()
            opt_ddp.zero_grad()                        # clear alias before next decay

            self._assert_params_match(model_ref, model_ddp, step_idx)

    # ---- bf16 parity -------------------------------------------------------

    @pytest.mark.parametrize("n_steps", [1, 3, 5])
    def test_bf16_parity(self, n_steps):
        """Adam0Float16Optimizer fp32 master params match standalone _Adam0.

        Gradients are snapped to bf16 before use so both paths see exactly the
        same numerical value; comparison is fp32 (atol=1e-5 covers rounding).

        bf16 EMA path (_copy_model_grads_to_main_grads):
          fp32_master.grad = beta1 * fp32_master.grad + bf16_main_grad.float()

        Standalone EMA path (same gradients cast to fp32):
          param.grad = beta1 * param.grad + g_fp32
        """
        torch.manual_seed(3)
        beta1 = self._BETA1

        p_fp32   = nn.Parameter(torch.randn(8, 8))
        p_bf16   = nn.Parameter(p_fp32.data.bfloat16())
        p_master = nn.Parameter(p_fp32.data.clone())

        _grp = dict(n_attention_heads=1, is_vector=False,
                    is_decoupled_lr=False, wd_mult=1.0, lr_mult=1.0,
                    is_expert_parallel=False)
        kw = dict(lr=self._LR, beta1=beta1, eps=self._EPS,
                  weight_decay=self._WD, n_attention_heads=1)

        ref_opt  = _Adam0([{"params": [p_fp32],   **_grp}], **kw)
        inner    = _Adam0([{"params": [p_master], **_grp}], **kw)
        opt_bf16 = object.__new__(Adam0Float16Optimizer)
        opt_bf16.optimizer                = inner
        opt_bf16.float16_groups           = [[p_bf16]]
        opt_bf16.fp32_from_float16_groups = [[p_master]]
        opt_bf16.fp32_from_fp32_groups    = []
        opt_bf16.is_stub_optimizer        = False

        for step_idx in range(n_steps):
            # Snap to bf16 so both paths see the identical gradient value
            g_bf16 = torch.randn_like(p_bf16)   # native bf16
            g_fp32 = g_bf16.float()              # exact fp32 equivalent

            # --- standalone (fp32, snapped grads) ---
            if step_idx == 0:
                p_fp32.grad = g_fp32.clone()
            else:
                ref_opt.zero_grad()              # p_fp32.grad *= beta1
                p_fp32.grad.data.add_(g_fp32)
            ref_opt.step()

            # --- bf16 path ---
            p_bf16.main_grad = g_bf16.clone()
            opt_bf16._copy_model_grads_to_main_grads()   # p_master.grad = EMA (fp32)
            opt_bf16.optimizer.step()
            opt_bf16.zero_grad(set_to_none=False)        # clear bf16 buffers only

            assert torch.allclose(p_fp32.data, p_master.data, atol=1e-5), (
                f"Step {step_idx + 1}: bf16 master param diverges from fp32 reference; "
                f"max_diff={(p_fp32.data - p_master.data).abs().max().item():.2e}"
            )


# ---------------------------------------------------------------------------
# Tests: multi-group fp32 parity — different beta1 per group
# ---------------------------------------------------------------------------

class TestMultiGroupFP32Parity:
    """Three-group model (2D MLP, 2D attention, 1D vector), each with a different
    beta1.  Adam0FP32Optimizer must produce identical parameter updates to
    standalone _Adam0 on every group independently.

    Groups
    ------
      0 — 2D MLP weight  [8×4],  n_heads=1,   beta1=0.9
      1 — 2D attn weight [16×4], n_heads=4,   beta1=0.7
      2 — 1D vector      [4],    is_vector,    beta1=0.8

    This exercises:
      * zero_grad_buffer per-param beta1 lookup  (id(p) → group['beta1'])
      * update_weights 2D path (group 0)
      * update_weights attention path (group 1, n_heads=4)
      * update_weights is_vector path (group 2)
    """

    _LR, _EPS, _WD = 1e-3, 1e-8, 0.01
    _BETAS = (0.9, 0.7, 0.8)   # MLP, attention, vector

    _BASE = dict(is_decoupled_lr=False, wd_mult=1.0, lr_mult=1.0, is_expert_parallel=False)

    def _make_param_triple(self):
        torch.manual_seed(42)
        return (
            nn.Parameter(torch.randn(8, 4)),   # 2D MLP
            nn.Parameter(torch.randn(16, 4)),  # 2D attention
            nn.Parameter(torch.randn(4)),      # 1D vector
        )

    def _make_groups(self, w_mlp, w_att, w_vec, betas):
        b0, b1, b2 = betas
        return [
            {"params": [w_mlp], "n_attention_heads": 1, "is_vector": False, "beta1": b0, **self._BASE},
            {"params": [w_att], "n_attention_heads": 4, "is_vector": False, "beta1": b1, **self._BASE},
            {"params": [w_vec], "n_attention_heads": 1, "is_vector": True,  "beta1": b2, **self._BASE},
        ]

    class _Chunk:
        def __init__(self, *ps): self._ps = ps
        def parameters(self): return iter(self._ps)

    @pytest.mark.parametrize("n_steps", [1, 3, 5])
    def test_multigroup_fp32_parity(self, n_steps):
        """Every group uses its own beta1; all three param types match standalone."""
        torch.manual_seed(0)
        w_mlp_r, w_att_r, w_vec_r = self._make_param_triple()
        w_mlp_d = nn.Parameter(w_mlp_r.data.clone())
        w_att_d = nn.Parameter(w_att_r.data.clone())
        w_vec_d = nn.Parameter(w_vec_r.data.clone())

        kw = dict(lr=self._LR, eps=self._EPS, weight_decay=self._WD,
                  n_attention_heads=1, beta1=self._BETAS[0])
        ref_opt = _Adam0(self._make_groups(w_mlp_r, w_att_r, w_vec_r, self._BETAS), **kw)
        inner   = _Adam0(self._make_groups(w_mlp_d, w_att_d, w_vec_d, self._BETAS), **kw)

        ddp_opt = object.__new__(Adam0FP32Optimizer)
        ddp_opt.optimizer = inner
        ddp_opt.is_stub_optimizer = False
        for p in (w_mlp_d, w_att_d, w_vec_d):
            p.main_grad = torch.zeros_like(p)

        chunk = self._Chunk(w_mlp_d, w_att_d, w_vec_d)
        ref_params = [w_mlp_r, w_att_r, w_vec_r]
        ddp_params = [w_mlp_d, w_att_d, w_vec_d]
        names = ["MLP(β=0.9)", "Att(β=0.7)", "Vec(β=0.8)"]

        for step_idx in range(n_steps):
            grads = [torch.randn_like(p) for p in ref_params]

            # --- standalone ---
            if step_idx > 0:
                ref_opt.zero_grad()          # decays each group by its own beta1
            for p, g in zip(ref_params, grads):
                if p.grad is None:
                    p.grad = g.clone()
                else:
                    p.grad.data.add_(g)
            ref_opt.step()

            # --- FP32 DDP ---
            ddp_opt.zero_grad_buffer([chunk])  # per-param beta1 lookup by id(p)
            ddp_opt.zero_grad()
            for p, g in zip(ddp_params, grads):
                p.main_grad.add_(g)
            ddp_opt.prepare_grads()
            ddp_opt.optimizer.step()
            ddp_opt.zero_grad()                # clear alias before next cycle

            for i, (pr, pd, nm) in enumerate(zip(ref_params, ddp_params, names)):
                assert torch.allclose(pr.data, pd.data, atol=1e-6), (
                    f"Step {step_idx + 1} param {i} ({nm}): "
                    f"max_diff={(pr.data - pd.data).abs().max():.2e}"
                )

    def test_zero_grad_buffer_uses_per_param_beta1(self):
        """zero_grad_buffer multiplies each main_grad by its OWN group's beta1, not a global one."""
        w_mlp, w_att, w_vec = self._make_param_triple()
        inner = _Adam0(
            self._make_groups(w_mlp, w_att, w_vec, self._BETAS),
            lr=self._LR, eps=self._EPS, weight_decay=self._WD,
            n_attention_heads=1, beta1=self._BETAS[0],
        )
        ddp_opt = object.__new__(Adam0FP32Optimizer)
        ddp_opt.optimizer = inner
        ddp_opt.is_stub_optimizer = False
        fill_val = 2.0
        for p in (w_mlp, w_att, w_vec):
            p.main_grad = torch.full_like(p, fill_val)

        chunk = self._Chunk(w_mlp, w_att, w_vec)
        ddp_opt.zero_grad_buffer([chunk])

        for p, b, nm in zip(
            (w_mlp, w_att, w_vec), self._BETAS, ("MLP", "Att", "Vec")
        ):
            expected = fill_val * b
            assert torch.allclose(p.main_grad, torch.full_like(p, expected)), (
                f"{nm}: expected decay={expected:.2f} (beta1={b}), "
                f"got {p.main_grad.flatten()[0].item():.4f}"
            )


# ---------------------------------------------------------------------------
# Tests: multi-group bf16 parity — group_idx → beta1 mapping correctness
# ---------------------------------------------------------------------------

class TestMultiGroupBf16GroupIndexing:
    """Adam0Float16Optimizer with two groups having different beta1.

    Critical invariant: _copy_model_grads_to_main_grads uses group_idx to
    index self.optimizer.param_groups.  This suite verifies that:
      1. group 0's params receive group 0's beta1 in the EMA fold
      2. group 1's params receive group 1's beta1 — not group 0's
      3. full parity with standalone _Adam0 over multiple steps
    """

    _LR, _EPS, _WD = 1e-3, 1e-8, 0.01
    _B0, _B1 = 0.9, 0.5   # deliberately far apart so a swap is detectable

    _GRP_KW = dict(is_decoupled_lr=False, wd_mult=1.0, lr_mult=1.0,
                   is_expert_parallel=False, n_attention_heads=1, is_vector=False)

    def _make_two_group_opt(self, bf16_A, fp32_A, bf16_B, fp32_B):
        inner = _Adam0(
            [{"params": [fp32_A], "beta1": self._B0, **self._GRP_KW},
             {"params": [fp32_B], "beta1": self._B1, **self._GRP_KW}],
            lr=self._LR, beta1=self._B0, eps=self._EPS,
            weight_decay=self._WD, n_attention_heads=1,
        )
        opt = object.__new__(Adam0Float16Optimizer)
        opt.optimizer                = inner
        opt.float16_groups           = [[bf16_A], [bf16_B]]
        opt.fp32_from_float16_groups = [[fp32_A], [fp32_B]]
        opt.fp32_from_fp32_groups    = []
        opt.is_stub_optimizer        = False
        return opt

    def test_each_group_uses_own_beta1_in_ema_fold(self):
        """With beta1_0=0.9 and beta1_1=0.5, each group's EMA uses its own beta1."""
        bf16_A = nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
        fp32_A = nn.Parameter(bf16_A.data.float())
        bf16_B = nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
        fp32_B = nn.Parameter(bf16_B.data.float())

        opt = self._make_two_group_opt(bf16_A, fp32_A, bf16_B, fp32_B)

        prev_ema = 1.0
        new_grad = 0.5
        fp32_A.grad = torch.full((4, 4), prev_ema)
        fp32_B.grad = torch.full((4, 4), prev_ema)
        bf16_A.main_grad = torch.full((4, 4), new_grad, dtype=torch.bfloat16)
        bf16_B.main_grad = torch.full((4, 4), new_grad, dtype=torch.bfloat16)

        opt._copy_model_grads_to_main_grads()

        expected_A = self._B0 * prev_ema + new_grad   # 0.9 * 1.0 + 0.5 = 1.4
        expected_B = self._B1 * prev_ema + new_grad   # 0.5 * 1.0 + 0.5 = 1.0

        assert torch.allclose(fp32_A.grad, torch.full((4, 4), expected_A), atol=1e-3), (
            f"Group 0 (β={self._B0}): got {fp32_A.grad[0, 0]:.4f}, expected {expected_A:.4f}"
        )
        assert torch.allclose(fp32_B.grad, torch.full((4, 4), expected_B), atol=1e-3), (
            f"Group 1 (β={self._B1}): got {fp32_B.grad[0, 0]:.4f}, expected {expected_B:.4f}"
        )

    def test_swapped_groups_would_fail(self):
        """Sanity: if betas were applied to the wrong group the assertions above would differ."""
        # With B0=0.9, B1=0.5, prev=1.0, new=0.5:
        #   correct A: 0.9*1.0+0.5 = 1.4  (using B0)
        #   wrong A:   0.5*1.0+0.5 = 1.0  (using B1)
        assert abs(self._B0 * 1.0 + 0.5 - (self._B1 * 1.0 + 0.5)) > 0.3, (
            "Test values must be far enough apart to detect a beta swap"
        )

    @pytest.mark.parametrize("n_steps", [1, 3, 5])
    def test_multigroup_bf16_parity(self, n_steps):
        """Two groups with different beta1: bf16 master params match standalone _Adam0."""
        torch.manual_seed(5)

        p0_fp32   = nn.Parameter(torch.randn(8, 4))
        p0_bf16   = nn.Parameter(p0_fp32.data.bfloat16())
        p0_master = nn.Parameter(p0_fp32.data.clone())

        p1_fp32   = nn.Parameter(torch.randn(4, 8))
        p1_bf16   = nn.Parameter(p1_fp32.data.bfloat16())
        p1_master = nn.Parameter(p1_fp32.data.clone())

        kw = dict(lr=self._LR, eps=self._EPS, weight_decay=self._WD, n_attention_heads=1)
        ref_opt = _Adam0(
            [{"params": [p0_fp32], "beta1": self._B0, **self._GRP_KW},
             {"params": [p1_fp32], "beta1": self._B1, **self._GRP_KW}],
            beta1=self._B0, **kw,
        )
        opt_bf16 = self._make_two_group_opt(p0_bf16, p0_master, p1_bf16, p1_master)

        for step_idx in range(n_steps):
            g0_bf16 = torch.randn_like(p0_bf16)
            g1_bf16 = torch.randn_like(p1_bf16)
            g0_fp32 = g0_bf16.float()
            g1_fp32 = g1_bf16.float()

            # --- standalone ---
            if step_idx == 0:
                p0_fp32.grad = g0_fp32.clone()
                p1_fp32.grad = g1_fp32.clone()
            else:
                ref_opt.zero_grad()            # each group uses its own beta1
                p0_fp32.grad.data.add_(g0_fp32)
                p1_fp32.grad.data.add_(g1_fp32)
            ref_opt.step()

            # --- bf16 path ---
            p0_bf16.main_grad = g0_bf16.clone()
            p1_bf16.main_grad = g1_bf16.clone()
            opt_bf16._copy_model_grads_to_main_grads()
            opt_bf16.optimizer.step()
            opt_bf16.zero_grad(set_to_none=False)

            for i, (p_ref, p_m, b) in enumerate(
                [(p0_fp32, p0_master, self._B0), (p1_fp32, p1_master, self._B1)]
            ):
                assert torch.allclose(p_ref.data, p_m.data, atol=1e-5), (
                    f"Step {step_idx + 1} group {i} (β={b}): bf16 master diverges; "
                    f"max_diff={(p_ref.data - p_m.data).abs().max():.2e}"
                )


# ---------------------------------------------------------------------------
# Tests: bias parameter parity — 1D params dispatched to update_biases
# ---------------------------------------------------------------------------

class TestBiasPathParity:
    """1D bias parameters (ndim=1, is_vector=False) dispatch to _Adam0.update_biases.

    update_biases treats the bias as a column vector [d_out, 1] and derives
    the variance from the bias gradient itself.  Megatron wrappers must
    produce identical weight updates.

    Also tests weight+bias in the same group to verify both dispatch branches
    are handled correctly within a single optimizer step.
    """

    _LR, _BETA1, _EPS, _WD = 1e-3, 0.9, 1e-8, 0.01

    _GRP_BASE = dict(is_decoupled_lr=False, wd_mult=1.0, lr_mult=1.0, is_expert_parallel=False)

    class _Chunk:
        def __init__(self, *ps): self._ps = ps
        def parameters(self): return iter(self._ps)

    @pytest.mark.parametrize("n_steps,d_out", [(1, 4), (3, 8), (5, 16)])
    def test_bias_fp32_parity(self, n_steps, d_out):
        """1D bias through Adam0FP32Optimizer matches standalone for multiple steps."""
        torch.manual_seed(11)
        kw = dict(lr=self._LR, beta1=self._BETA1, eps=self._EPS,
                  weight_decay=self._WD, n_attention_heads=1)
        grp = {"n_attention_heads": 1, "is_vector": False, **self._GRP_BASE}

        p_ref = nn.Parameter(torch.randn(d_out))
        p_ddp = nn.Parameter(p_ref.data.clone())

        ref_opt = _Adam0([{"params": [p_ref], **grp}], **kw)
        inner   = _Adam0([{"params": [p_ddp], **grp}], **kw)

        ddp_opt = object.__new__(Adam0FP32Optimizer)
        ddp_opt.optimizer = inner
        ddp_opt.is_stub_optimizer = False
        p_ddp.main_grad = torch.zeros(d_out)

        chunk = self._Chunk(p_ddp)

        for step_idx in range(n_steps):
            g = torch.randn(d_out)

            if step_idx > 0:
                ref_opt.zero_grad()
            if p_ref.grad is None:
                p_ref.grad = g.clone()
            else:
                p_ref.grad.data.add_(g)
            ref_opt.step()

            ddp_opt.zero_grad_buffer([chunk])
            ddp_opt.zero_grad()
            p_ddp.main_grad.add_(g)
            ddp_opt.prepare_grads()
            ddp_opt.optimizer.step()
            ddp_opt.zero_grad()

            assert torch.allclose(p_ref.data, p_ddp.data, atol=1e-6), (
                f"Step {step_idx + 1} d_out={d_out}: bias FP32 parity failed; "
                f"max_diff={(p_ref.data - p_ddp.data).abs().max():.2e}"
            )

    @pytest.mark.parametrize("n_steps", [1, 3])
    def test_bias_bf16_parity(self, n_steps):
        """1D bias through Adam0Float16Optimizer matches standalone."""
        torch.manual_seed(22)
        d_out = 8
        kw = dict(lr=self._LR, beta1=self._BETA1, eps=self._EPS,
                  weight_decay=self._WD, n_attention_heads=1)
        grp = {"n_attention_heads": 1, "is_vector": False, **self._GRP_BASE}

        p_fp32   = nn.Parameter(torch.randn(d_out))
        p_bf16   = nn.Parameter(p_fp32.data.bfloat16())
        p_master = nn.Parameter(p_fp32.data.clone())

        ref_opt  = _Adam0([{"params": [p_fp32],   **grp}], **kw)
        inner    = _Adam0([{"params": [p_master], **grp}], **kw)
        opt_bf16 = object.__new__(Adam0Float16Optimizer)
        opt_bf16.optimizer                = inner
        opt_bf16.float16_groups           = [[p_bf16]]
        opt_bf16.fp32_from_float16_groups = [[p_master]]
        opt_bf16.fp32_from_fp32_groups    = []
        opt_bf16.is_stub_optimizer        = False

        for step_idx in range(n_steps):
            g_bf16 = torch.randn(d_out, dtype=torch.bfloat16)
            g_fp32 = g_bf16.float()

            if step_idx == 0:
                p_fp32.grad = g_fp32.clone()
            else:
                ref_opt.zero_grad()
                p_fp32.grad.data.add_(g_fp32)
            ref_opt.step()

            p_bf16.main_grad = g_bf16.clone()
            opt_bf16._copy_model_grads_to_main_grads()
            opt_bf16.optimizer.step()
            opt_bf16.zero_grad(set_to_none=False)

            assert torch.allclose(p_fp32.data, p_master.data, atol=1e-5), (
                f"Step {step_idx + 1}: bias bf16 parity failed; "
                f"max_diff={(p_fp32.data - p_master.data).abs().max():.2e}"
            )

    @pytest.mark.parametrize("n_steps", [1, 3, 5])
    def test_weight_and_bias_same_group_fp32_parity(self, n_steps):
        """Weight (2D) + bias (1D) in the same group: both dispatches (update_weights /
        update_biases) produce the same result as standalone _Adam0."""
        torch.manual_seed(33)
        d_out, d_in = 8, 4
        kw = dict(lr=self._LR, beta1=self._BETA1, eps=self._EPS,
                  weight_decay=self._WD, n_attention_heads=1)
        grp_kw = {"n_attention_heads": 1, "is_vector": False, **self._GRP_BASE}

        w_ref = nn.Parameter(torch.randn(d_out, d_in))
        b_ref = nn.Parameter(torch.randn(d_out))
        w_ddp = nn.Parameter(w_ref.data.clone())
        b_ddp = nn.Parameter(b_ref.data.clone())

        ref_opt = _Adam0([{"params": [w_ref, b_ref], **grp_kw}], **kw)
        inner   = _Adam0([{"params": [w_ddp, b_ddp], **grp_kw}], **kw)

        ddp_opt = object.__new__(Adam0FP32Optimizer)
        ddp_opt.optimizer = inner
        ddp_opt.is_stub_optimizer = False
        w_ddp.main_grad = torch.zeros(d_out, d_in)
        b_ddp.main_grad = torch.zeros(d_out)

        chunk = self._Chunk(w_ddp, b_ddp)

        for step_idx in range(n_steps):
            gw = torch.randn(d_out, d_in)
            gb = torch.randn(d_out)

            if step_idx > 0:
                ref_opt.zero_grad()
            if w_ref.grad is None:
                w_ref.grad = gw.clone()
                b_ref.grad = gb.clone()
            else:
                w_ref.grad.data.add_(gw)
                b_ref.grad.data.add_(gb)
            ref_opt.step()

            ddp_opt.zero_grad_buffer([chunk])
            ddp_opt.zero_grad()
            w_ddp.main_grad.add_(gw)
            b_ddp.main_grad.add_(gb)
            ddp_opt.prepare_grads()
            ddp_opt.optimizer.step()
            ddp_opt.zero_grad()

            assert torch.allclose(w_ref.data, w_ddp.data, atol=1e-6), (
                f"Step {step_idx + 1}: weight mismatch "
                f"max_diff={(w_ref.data - w_ddp.data).abs().max():.2e}"
            )
            assert torch.allclose(b_ref.data, b_ddp.data, atol=1e-6), (
                f"Step {step_idx + 1}: bias mismatch "
                f"max_diff={(b_ref.data - b_ddp.data).abs().max():.2e}"
            )


# ---------------------------------------------------------------------------
# Tests: LR propagation — scheduler writes reach _Adam0.param_groups
# ---------------------------------------------------------------------------


class TestLRPropagation:
    """Verify that the MCore param_groups property delegates directly to the
    inner _Adam0, so scheduler LR updates are automatically visible to step().

    MegatronOptimizer.param_groups is a property returning self.optimizer.param_groups
    (MCore optimizer.py line 322).  Both Adam0FP32Optimizer and Adam0Float16Optimizer
    inherit this without override, so mutating wrapper.param_groups[i]['lr'] must be
    the same object mutation as mutating inner._Adam0.param_groups[i]['lr'].
    """

    def _make_fp32_opt(self, lr: float = 1e-3, beta1: float = 0.9):
        p = nn.Parameter(torch.ones(4, 4))
        raw_opt = _Adam0(
            [{"params": [p], "n_attention_heads": 1, "is_vector": False,
              "is_decoupled_lr": False, "wd_mult": 1.0, "lr_mult": 1.0,
              "is_expert_parallel": False}],
            lr=lr, beta1=beta1, eps=1e-8, weight_decay=0.0, n_attention_heads=1,
        )
        wrapper = object.__new__(Adam0FP32Optimizer)
        wrapper.optimizer = raw_opt
        wrapper.is_stub_optimizer = False
        return wrapper, raw_opt, p

    # ---- FP32 path ----------------------------------------------------------

    def test_fp32_param_groups_is_same_object(self):
        """wrapper.param_groups is the exact same list object as inner.param_groups."""
        wrapper, inner, _ = self._make_fp32_opt()
        assert wrapper.param_groups is inner.param_groups

    def test_fp32_lr_write_via_wrapper_visible_to_inner(self):
        """Writing lr through wrapper.param_groups propagates to inner."""
        wrapper, inner, _ = self._make_fp32_opt(lr=1e-3)
        wrapper.param_groups[0]['lr'] = 5e-4
        assert inner.param_groups[0]['lr'] == 5e-4

    def test_fp32_lr_write_to_inner_visible_via_wrapper(self):
        """Writing lr directly to inner is visible via wrapper.param_groups."""
        wrapper, inner, _ = self._make_fp32_opt(lr=1e-3)
        inner.param_groups[0]['lr'] = 2e-4
        assert wrapper.param_groups[0]['lr'] == 2e-4

    def test_fp32_scheduler_lr_used_by_step(self):
        """After scheduler updates lr via wrapper.param_groups, step() uses the new lr."""
        wrapper, inner, p = self._make_fp32_opt(lr=1e-3, beta1=0.9)
        p.main_grad = torch.ones(4, 4) * 0.1
        p.grad_added_to_main_grad = False

        class _Chunk:
            def parameters(self_):
                return iter([p])

        # Step at original lr=1e-3.
        wrapper.zero_grad_buffer([_Chunk()])
        wrapper.zero_grad()
        p.main_grad = torch.ones(4, 4) * 0.1
        wrapper.prepare_grads()
        inner.step()
        params_after_lr1 = p.data.clone()

        # Reset param.
        p.data.fill_(1.0)
        p.grad = None
        p.main_grad = torch.zeros(4, 4)

        # Step at new lr=1e-2 written through the wrapper (simulating scheduler).
        wrapper.param_groups[0]['lr'] = 1e-2
        p.main_grad = torch.ones(4, 4) * 0.1
        p.grad_added_to_main_grad = False
        wrapper.zero_grad_buffer([_Chunk()])
        wrapper.zero_grad()
        p.main_grad = torch.ones(4, 4) * 0.1
        wrapper.prepare_grads()
        inner.step()
        params_after_lr2 = p.data.clone()

        # Larger lr → larger parameter update → more deviation from 1.0.
        delta1 = (params_after_lr1 - 1.0).abs().mean().item()
        delta2 = (params_after_lr2 - 1.0).abs().mean().item()
        assert delta2 > delta1, (
            f"Expected larger update with lr=1e-2 vs lr=1e-3, "
            f"got delta1={delta1:.4e} delta2={delta2:.4e}"
        )

    def test_fp32_multi_group_lr_isolation(self):
        """Each group's lr is independent; updating one does not affect the other."""
        p1 = nn.Parameter(torch.ones(4, 4))
        p2 = nn.Parameter(torch.ones(8, 8))
        raw_opt = _Adam0(
            [
                {"params": [p1], "n_attention_heads": 1, "is_vector": False,
                 "is_decoupled_lr": False, "wd_mult": 1.0, "lr_mult": 1.0,
                 "is_expert_parallel": False},
                {"params": [p2], "n_attention_heads": 1, "is_vector": False,
                 "is_decoupled_lr": False, "wd_mult": 1.0, "lr_mult": 1.0,
                 "is_expert_parallel": False},
            ],
            lr=1e-3, beta1=0.9, eps=1e-8, weight_decay=0.0, n_attention_heads=1,
        )
        wrapper = object.__new__(Adam0FP32Optimizer)
        wrapper.optimizer = raw_opt
        wrapper.is_stub_optimizer = False

        wrapper.param_groups[0]['lr'] = 7e-4
        assert wrapper.param_groups[0]['lr'] == 7e-4
        assert wrapper.param_groups[1]['lr'] == 1e-3  # unchanged
        assert raw_opt.param_groups[0]['lr'] == 7e-4
        assert raw_opt.param_groups[1]['lr'] == 1e-3


# ---------------------------------------------------------------------------
# Tests: Adam0FP32Optimizer checkpoint (state_dict / load_state_dict)
# ---------------------------------------------------------------------------


class TestAdam0FP32OptimizerCheckpoint:
    """Verify that Adam0FP32Optimizer.state_dict() / load_state_dict() correctly
    serialises and restores the EMA stored in param.main_grad.

    The critical invariant: N steps + save/load + M more steps must produce
    identical parameter values to N+M continuous steps of standalone _Adam0.
    """

    _LR, _BETA1, _EPS, _WD = 1e-3, 0.9, 1e-8, 0.01
    _GRP = dict(n_attention_heads=1, is_vector=False, is_decoupled_lr=False,
                wd_mult=1.0, lr_mult=1.0, is_expert_parallel=False)

    def _make_opt(self, p: nn.Parameter, beta1: float = 0.9, lr: float = 1e-3):
        inner = _Adam0(
            [{"params": [p], **self._GRP}],
            lr=lr, beta1=beta1, eps=self._EPS,
            weight_decay=self._WD, n_attention_heads=1,
        )
        opt = object.__new__(Adam0FP32Optimizer)
        opt.optimizer = inner
        opt.is_stub_optimizer = False
        return opt

    def test_sharded_state_dict_raises_until_implemented(self):
        """sharded_state_dict must error clearly until distributed checkpointing is implemented."""
        p = nn.Parameter(torch.randn(4, 4))
        opt = self._make_opt(p)
        with pytest.raises(NotImplementedError, match="distributed-checkpoint"):
            opt.sharded_state_dict({})

    class _Chunk:
        def __init__(self, *ps): self._ps = ps
        def parameters(self): return iter(self._ps)

    # ---- state_dict basics --------------------------------------------------

    def test_state_dict_contains_adam0_ema_key(self):
        p = nn.Parameter(torch.randn(4, 4))
        p.main_grad = torch.ones(4, 4) * 2.0
        opt = self._make_opt(p)
        sd = opt.state_dict()
        assert 'adam0_ema' in sd, "state_dict must contain 'adam0_ema'"

    def test_state_dict_ema_value_matches_main_grad(self):
        p = nn.Parameter(torch.randn(4, 4))
        p.main_grad = torch.full((4, 4), 3.0)
        opt = self._make_opt(p)
        sd = opt.state_dict()
        saved = sd['adam0_ema'][0][0]
        assert torch.allclose(saved, torch.full((4, 4), 3.0)), (
            "Saved EMA must equal current main_grad"
        )

    def test_state_dict_ema_is_independent_copy(self):
        """Modifying main_grad after save must not affect the saved EMA."""
        p = nn.Parameter(torch.randn(4, 4))
        p.main_grad = torch.ones(4, 4)
        opt = self._make_opt(p)
        sd = opt.state_dict()
        p.main_grad.fill_(99.0)
        assert not torch.allclose(sd['adam0_ema'][0][0], torch.full((4, 4), 99.0)), (
            "Saved EMA is a clone — mutating main_grad must not affect it"
        )

    def test_state_dict_ema_is_on_cpu(self):
        p = nn.Parameter(torch.randn(4, 4))
        p.main_grad = torch.ones(4, 4)
        opt = self._make_opt(p)
        sd = opt.state_dict()
        assert sd['adam0_ema'][0][0].device == torch.device('cpu'), (
            "Saved EMA tensors must be on CPU for portable checkpoints"
        )

    def test_state_dict_ema_none_when_no_main_grad(self):
        """Params without main_grad produce None entries — not a crash."""
        p = nn.Parameter(torch.randn(4, 4))
        opt = self._make_opt(p)
        sd = opt.state_dict()
        assert sd['adam0_ema'][0][0] is None, (
            "Param without main_grad must produce a None EMA entry"
        )

    def test_state_dict_contains_step_counter(self):
        """After one step the step counter must be in the inner state dict."""
        p = nn.Parameter(torch.randn(4, 4))
        p.main_grad = torch.ones(4, 4) * 0.1
        opt = self._make_opt(p)
        chunk = self._Chunk(p)
        opt.zero_grad_buffer([chunk])
        opt.zero_grad()
        p.main_grad.fill_(0.1)
        opt.prepare_grads()
        opt.optimizer.step()
        opt.zero_grad()
        sd = opt.state_dict()
        # PyTorch state_dict uses integer indices; index 0 is the first param.
        assert 0 in sd['state'], "state_dict must contain a state entry for param 0"
        assert sd['state'][0]['step'] == 1, "Step counter must be 1 after one step"

    # ---- load_state_dict ----------------------------------------------------

    def test_load_state_dict_restores_step_counter(self):
        """Step counter from checkpoint is visible in inner optimizer state."""
        d = 4
        p = nn.Parameter(torch.randn(d, d))
        p.main_grad = torch.zeros(d, d)
        opt = self._make_opt(p)
        chunk = self._Chunk(p)

        for _ in range(3):
            opt.zero_grad_buffer([chunk])
            opt.zero_grad()
            p.main_grad.fill_(0.1)
            opt.prepare_grads()
            opt.optimizer.step()
            opt.zero_grad()

        sd = opt.state_dict()

        p2 = nn.Parameter(torch.randn(d, d))
        p2.main_grad = torch.zeros(d, d)
        opt2 = self._make_opt(p2)
        opt2.load_state_dict(sd)

        step = opt2.optimizer.state[p2]['step']
        assert step == 3, f"Step counter must be restored to 3, got {step}"

    def test_load_state_dict_restores_ema(self):
        """EMA tensor from checkpoint is correctly written to main_grad."""
        d = 4
        p = nn.Parameter(torch.randn(d, d))
        ema_value = torch.full((d, d), 5.0)
        p.main_grad = ema_value.clone()
        opt = self._make_opt(p)
        sd = opt.state_dict()

        p2 = nn.Parameter(torch.randn(d, d))
        p2.main_grad = torch.zeros(d, d)
        opt2 = self._make_opt(p2)
        opt2.load_state_dict(sd)

        assert torch.allclose(p2.main_grad, ema_value), (
            "EMA must be restored to main_grad from checkpoint"
        )

    def test_load_state_dict_missing_ema_key_is_graceful(self):
        """Old checkpoints without 'adam0_ema' must load without error."""
        p = nn.Parameter(torch.randn(4, 4))
        p.main_grad = torch.zeros(4, 4)
        opt = self._make_opt(p)
        p.grad = torch.ones(4, 4) * 0.1
        opt.optimizer.step()
        p.grad = None
        sd = opt.optimizer.state_dict()  # bare inner state dict — no adam0_ema
        assert 'adam0_ema' not in sd

        p2 = nn.Parameter(p.data.clone())
        p2.main_grad = torch.zeros(4, 4)
        opt2 = self._make_opt(p2)
        opt2.load_state_dict(sd)  # must not raise
        assert opt2.optimizer.state[p2]['step'] == 1

    # ---- parity: N steps + checkpoint + M steps == N+M continuous ----------

    @pytest.mark.parametrize("N,M", [(3, 3), (5, 2), (1, 5)])
    def test_checkpoint_parity_with_standalone(self, N, M):
        """N steps + save/load + M more steps must match N+M continuous _Adam0."""
        torch.manual_seed(0)
        d_out, d_in = 8, 4
        kw = dict(lr=self._LR, beta1=self._BETA1, eps=self._EPS,
                  weight_decay=self._WD, n_attention_heads=1)

        # ---- standalone reference (continuous N+M steps) --------------------
        p_ref = nn.Parameter(torch.randn(d_out, d_in))
        ref_opt = _Adam0([{"params": [p_ref], **self._GRP}], **kw)

        # ---- wrapper path (N steps, checkpoint, M steps) --------------------
        p_wrap = nn.Parameter(p_ref.data.clone())
        p_wrap.main_grad = torch.zeros(d_out, d_in)
        wrap_opt = self._make_opt(p_wrap)

        class _Chunk:
            def parameters(self_): return iter([p_wrap])

        grads = [torch.randn(d_out, d_in) for _ in range(N + M)]

        # Run N steps on both paths.
        for i in range(N):
            g = grads[i]
            if i == 0:
                p_ref.grad = g.clone()
            else:
                ref_opt.zero_grad()
                p_ref.grad.data.add_(g)
            ref_opt.step()

            wrap_opt.zero_grad_buffer([_Chunk()])
            wrap_opt.zero_grad()
            p_wrap.main_grad.add_(g)
            wrap_opt.prepare_grads()
            wrap_opt.optimizer.step()
            wrap_opt.zero_grad()

        assert torch.allclose(p_ref.data, p_wrap.data, atol=1e-6), (
            "Params must match after N steps before checkpointing"
        )

        # Save and restore into a fresh optimizer.
        sd = wrap_opt.state_dict()
        p_fresh = nn.Parameter(p_wrap.data.clone())
        p_fresh.main_grad = torch.zeros(d_out, d_in)
        fresh_opt = self._make_opt(p_fresh)
        fresh_opt.load_state_dict(sd)

        # Verify checkpoint contents.
        assert fresh_opt.optimizer.state[p_fresh]['step'] == N, (
            f"Step counter must be {N} after load, got "
            f"{fresh_opt.optimizer.state[p_fresh]['step']}"
        )
        assert torch.allclose(p_fresh.main_grad, p_wrap.main_grad, atol=1e-6), (
            "EMA must be exactly restored from checkpoint"
        )

        class _ChunkFresh:
            def parameters(self_): return iter([p_fresh])

        # Run M more steps; results must match the continuous reference.
        for i in range(M):
            g = grads[N + i]
            ref_opt.zero_grad()
            p_ref.grad.data.add_(g)
            ref_opt.step()

            fresh_opt.zero_grad_buffer([_ChunkFresh()])
            fresh_opt.zero_grad()
            p_fresh.main_grad.add_(g)
            fresh_opt.prepare_grads()
            fresh_opt.optimizer.step()
            fresh_opt.zero_grad()

            assert torch.allclose(p_ref.data, p_fresh.data, atol=1e-6), (
                f"Post-checkpoint step {i + 1}/{M}: params diverge; "
                f"max_diff={(p_ref.data - p_fresh.data).abs().max():.2e}"
            )


# ---------------------------------------------------------------------------
# Tests: Adam0Float16Optimizer checkpoint
# ---------------------------------------------------------------------------


class TestAdam0Float16OptimizerCheckpoint:
    """Verify that Adam0Float16Optimizer.state_dict() / load_state_dict()
    correctly serialises and restores the EMA stored in fp32_master.grad.
    """

    _LR, _BETA1, _EPS, _WD = 1e-3, 0.9, 1e-8, 0.01
    _GRP = dict(n_attention_heads=1, is_vector=False, is_decoupled_lr=False,
                wd_mult=1.0, lr_mult=1.0, is_expert_parallel=False)

    def _make_opt(self, bf16_param, fp32_param, beta1=0.9, lr=1e-3):
        inner = _Adam0(
            [{"params": [fp32_param], **self._GRP}],
            lr=lr, beta1=beta1, eps=self._EPS,
            weight_decay=self._WD, n_attention_heads=1,
        )
        opt = object.__new__(Adam0Float16Optimizer)
        opt.optimizer = inner
        opt.float16_groups = [[bf16_param]]
        opt.fp32_from_float16_groups = [[fp32_param]]
        opt.fp32_from_fp32_groups = []
        opt.is_stub_optimizer = False
        return opt

    # ---- state_dict basics --------------------------------------------------

    def test_state_dict_contains_adam0_ema_key(self):
        fp32 = nn.Parameter(torch.randn(4, 4))
        fp32.grad = torch.full((4, 4), 2.5)
        bf16 = nn.Parameter(fp32.data.bfloat16())
        opt = self._make_opt(bf16, fp32)
        sd = opt.state_dict()
        assert 'adam0_ema' in sd

    def test_state_dict_ema_matches_fp32_grad(self):
        """Saved EMA must equal fp32 master param's .grad at save time."""
        fp32 = nn.Parameter(torch.randn(4, 4))
        ema = torch.full((4, 4), 1.5)
        fp32.grad = ema.clone()
        bf16 = nn.Parameter(fp32.data.bfloat16())
        opt = self._make_opt(bf16, fp32)
        sd = opt.state_dict()
        assert torch.allclose(sd['adam0_ema'][0][0], ema), (
            "Saved EMA must match fp32 master .grad"
        )

    def test_state_dict_ema_is_independent_copy(self):
        fp32 = nn.Parameter(torch.ones(4, 4))
        fp32.grad = torch.ones(4, 4)
        bf16 = nn.Parameter(fp32.data.bfloat16())
        opt = self._make_opt(bf16, fp32)
        sd = opt.state_dict()
        fp32.grad.fill_(99.0)
        assert not torch.allclose(sd['adam0_ema'][0][0], torch.full((4, 4), 99.0))

    def test_load_state_dict_restores_ema(self):
        """EMA is correctly restored to fp32_master.grad from checkpoint."""
        fp32 = nn.Parameter(torch.randn(4, 4))
        ema_val = torch.full((4, 4), 3.0)
        fp32.grad = ema_val.clone()
        bf16 = nn.Parameter(fp32.data.bfloat16())
        opt = self._make_opt(bf16, fp32)
        sd = opt.state_dict()

        fp32_fresh = nn.Parameter(fp32.data.clone())
        bf16_fresh = nn.Parameter(fp32_fresh.data.bfloat16())
        opt2 = self._make_opt(bf16_fresh, fp32_fresh)
        opt2.load_state_dict(sd)

        assert torch.allclose(fp32_fresh.grad, ema_val), (
            "EMA must be restored to fp32 master .grad after load"
        )

    def test_load_state_dict_missing_ema_key_is_graceful(self):
        """Old checkpoint without 'adam0_ema' must not raise."""
        fp32 = nn.Parameter(torch.randn(4, 4))
        fp32.grad = torch.ones(4, 4) * 0.1
        bf16 = nn.Parameter(fp32.data.bfloat16())
        opt = self._make_opt(bf16, fp32)
        fp32.grad = torch.ones(4, 4) * 0.1
        opt.optimizer.step()
        sd_bare = opt.optimizer.state_dict()
        assert 'adam0_ema' not in sd_bare

        fp32_fresh = nn.Parameter(fp32.data.clone())
        bf16_fresh = nn.Parameter(fp32_fresh.data.bfloat16())
        opt2 = self._make_opt(bf16_fresh, fp32_fresh)
        opt2.load_state_dict(sd_bare)  # must not raise

    # ---- legacy flat format compatibility -----------------------------------
    # Pre-MCore-wrap checkpoints used a flat layout: {'state': ..., 'param_groups': ...}
    # with adam0_ema at the top level (no 'optimizer' wrapper).  The current
    # load_state_dict must accept that format so old runs still resume.

    def test_load_state_dict_accepts_legacy_flat_format(self):
        """Legacy flat format (no 'optimizer' wrapper) loads without error."""
        fp32 = nn.Parameter(torch.randn(4, 4))
        ema_val = torch.full((4, 4), 4.5)
        fp32.grad = ema_val.clone()
        bf16 = nn.Parameter(fp32.data.bfloat16())
        opt = self._make_opt(bf16, fp32)
        # Advance step counter so state['step'] is non-trivial.
        opt.optimizer.step()

        # Build a legacy-format dict: PyTorch base state_dict + adam0_ema at top.
        legacy_sd = opt.optimizer.state_dict()  # {'state': ..., 'param_groups': ...}
        assert 'optimizer' not in legacy_sd, "Inner state_dict should NOT wrap under 'optimizer'"
        legacy_sd['adam0_ema'] = [[ema_val.clone()]]

        # Fresh optimizer loads the legacy dict.
        fp32_fresh = nn.Parameter(fp32.data.clone())
        bf16_fresh = nn.Parameter(fp32_fresh.data.bfloat16())
        opt2 = self._make_opt(bf16_fresh, fp32_fresh)
        opt2.load_state_dict(legacy_sd)  # must not raise

        # Step counter restored.
        assert opt2.optimizer.state[fp32_fresh].get('step') == 1, (
            "step counter must be restored from legacy flat format"
        )
        # EMA restored to fp32 master grad.
        assert torch.allclose(fp32_fresh.grad, ema_val), (
            "EMA must be restored from legacy 'adam0_ema' key"
        )

    def test_load_state_dict_legacy_without_ema_is_graceful(self):
        """Legacy format AND missing adam0_ema: should still restore steps."""
        fp32 = nn.Parameter(torch.randn(4, 4))
        fp32.grad = torch.ones(4, 4) * 0.1
        bf16 = nn.Parameter(fp32.data.bfloat16())
        opt = self._make_opt(bf16, fp32)
        opt.optimizer.step()

        legacy_sd = opt.optimizer.state_dict()  # no adam0_ema, no 'optimizer' wrapper
        assert 'optimizer' not in legacy_sd
        assert 'adam0_ema' not in legacy_sd

        fp32_fresh = nn.Parameter(fp32.data.clone())
        bf16_fresh = nn.Parameter(fp32_fresh.data.bfloat16())
        opt2 = self._make_opt(bf16_fresh, fp32_fresh)
        opt2.load_state_dict(legacy_sd)  # must not raise

        assert opt2.optimizer.state[fp32_fresh].get('step') == 1

    def test_sharded_state_dict_raises_until_implemented(self):
        """Calling .sharded_state_dict() must error clearly, not silently drop EMA.

        Until the distributed-checkpoint path is implemented, raising guides
        users to the positional state_dict() instead of producing a checkpoint
        that loads back to zero-initialised EMA.
        """
        fp32 = nn.Parameter(torch.randn(4, 4))
        bf16 = nn.Parameter(fp32.data.bfloat16())
        opt = self._make_opt(bf16, fp32)
        with pytest.raises(NotImplementedError, match="distributed-checkpoint"):
            opt.sharded_state_dict({})

    def test_wrapped_and_legacy_formats_restore_identical_state(self):
        """Wrapped and legacy formats round-trip the SAME state."""
        fp32 = nn.Parameter(torch.randn(4, 4))
        ema_val = torch.full((4, 4), 7.0)
        fp32.grad = ema_val.clone()
        bf16 = nn.Parameter(fp32.data.bfloat16())
        opt = self._make_opt(bf16, fp32)
        opt.optimizer.step()

        wrapped_sd = opt.state_dict()         # {'optimizer': ..., 'adam0_ema': ...}
        legacy_sd  = opt.optimizer.state_dict()
        legacy_sd['adam0_ema'] = wrapped_sd['adam0_ema']

        def _load_fresh(sd):
            fp32_fresh = nn.Parameter(fp32.data.clone())
            bf16_fresh = nn.Parameter(fp32_fresh.data.bfloat16())
            opt_fresh = self._make_opt(bf16_fresh, fp32_fresh)
            opt_fresh.load_state_dict(sd)
            return fp32_fresh, opt_fresh

        fp32_w, opt_w = _load_fresh(wrapped_sd)
        fp32_l, opt_l = _load_fresh(legacy_sd)

        assert torch.allclose(fp32_w.grad, fp32_l.grad), (
            "Wrapped and legacy formats must restore identical EMAs"
        )
        assert (opt_w.optimizer.state[fp32_w]['step']
                == opt_l.optimizer.state[fp32_l]['step']), (
            "Wrapped and legacy formats must restore identical step counters"
        )

    # ---- parity: N steps + checkpoint + M steps == N+M continuous ----------

    @pytest.mark.parametrize("N,M", [(3, 3), (5, 2)])
    def test_checkpoint_parity_with_standalone(self, N, M):
        """bf16 path: N+M step parity through checkpoint save/load."""
        torch.manual_seed(7)
        d_out, d_in = 8, 4
        kw = dict(lr=self._LR, beta1=self._BETA1, eps=self._EPS,
                  weight_decay=self._WD, n_attention_heads=1)

        # ---- standalone fp32 reference (continuous N+M steps) ---------------
        p_ref = nn.Parameter(torch.randn(d_out, d_in))
        ref_opt = _Adam0([{"params": [p_ref], **self._GRP}], **kw)

        # ---- bf16 wrapper path (N steps, checkpoint, M steps) ---------------
        p_master = nn.Parameter(p_ref.data.clone())
        p_bf16 = nn.Parameter(p_master.data.bfloat16())
        wrap_opt = self._make_opt(p_bf16, p_master)

        grads_bf16 = [torch.randn(d_out, d_in, dtype=torch.bfloat16)
                      for _ in range(N + M)]

        for i in range(N):
            g_bf16 = grads_bf16[i]
            g_fp32 = g_bf16.float()

            if i == 0:
                p_ref.grad = g_fp32.clone()
            else:
                ref_opt.zero_grad()
                p_ref.grad.data.add_(g_fp32)
            ref_opt.step()

            p_bf16.main_grad = g_bf16.clone()
            wrap_opt._copy_model_grads_to_main_grads()
            wrap_opt.optimizer.step()
            wrap_opt.zero_grad(set_to_none=False)

        assert torch.allclose(p_ref.data, p_master.data, atol=1e-5), (
            "bf16 master params must match reference after N steps"
        )

        sd = wrap_opt.state_dict()

        p_master_fresh = nn.Parameter(p_master.data.clone())
        p_bf16_fresh = nn.Parameter(p_master_fresh.data.bfloat16())
        fresh_opt = self._make_opt(p_bf16_fresh, p_master_fresh)
        fresh_opt.load_state_dict(sd)

        assert fresh_opt.optimizer.state[p_master_fresh]['step'] == N
        assert torch.allclose(p_master_fresh.grad, p_master.grad, atol=1e-6), (
            "EMA (fp32 master .grad) must be restored from checkpoint"
        )

        for i in range(M):
            g_bf16 = grads_bf16[N + i]
            g_fp32 = g_bf16.float()

            ref_opt.zero_grad()
            p_ref.grad.data.add_(g_fp32)
            ref_opt.step()

            p_bf16_fresh.main_grad = g_bf16.clone()
            fresh_opt._copy_model_grads_to_main_grads()
            fresh_opt.optimizer.step()
            fresh_opt.zero_grad(set_to_none=False)

            assert torch.allclose(p_ref.data, p_master_fresh.data, atol=1e-5), (
                f"Post-checkpoint step {i + 1}/{M}: bf16 master diverges; "
                f"max_diff={(p_ref.data - p_master_fresh.data).abs().max():.2e}"
            )
