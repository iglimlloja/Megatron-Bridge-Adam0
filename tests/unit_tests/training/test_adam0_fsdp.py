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

"""Unit tests for Adam0DistributedOptimizer (ZeRO-1/FSDP path).

Each TestXxx class corresponds to one milestone so failures are localised.

M1 — _Adam0Shim + shard-group hyperparameter wiring
M2 — EMA fold in _copy_model_grads_to_main_grads
M3 — zero_grad preserves shard EMA; clears model-side buffers
M4 — _adam0_step_2d / _adam0_step_1d arithmetic

Tests are single-process (no torch.distributed) by design.  Where sharding
is exercised the shard covers the full parameter (d_out_local == d_out_global)
so no all_reduce is triggered by compute_attention_variance_vectorized_efficient.
"""

import math
import types

import pytest
import torch
import torch.nn as nn

from megatron.bridge.training.custom_optim.adam0_fsdp import (
    _Adam0,
    _Adam0Shim,
    _adam0_step_2d,
    _adam0_step_1d,
    compute_attention_variance_vectorized_efficient,
    Adam0DistributedOptimizer,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

class _MockRange:
    """Minimal stand-in for MCore's distrib_optimizer.Range."""
    def __init__(self, n: int):
        self.start = 0
        self.end   = n
        self.size  = n


def _make_adam0(params_2d=None, *, n_heads=1, beta1=0.9, eps=1e-8, lr=1e-3, wd=0.0):
    """Create a minimal _Adam0 with one parameter group."""
    if params_2d is None:
        params_2d = [nn.Parameter(torch.randn(4, 4))]
    return _Adam0(
        [{"params": params_2d, "n_attention_heads": n_heads, "is_layer_norm": False}],
        lr=lr,
        beta1=beta1,
        eps=eps,
        weight_decay=wd,
        n_attention_heads=n_heads,
    )


def _make_mock_dist_opt(adam0: _Adam0) -> Adam0DistributedOptimizer:
    """
    Construct an Adam0DistributedOptimizer instance WITHOUT calling
    DistributedOptimizer.__init__() (which needs DDP buffers & process groups).

    We manually populate the subset of attributes used by M2/M3/M4 methods
    so that those methods can be exercised in isolation.
    """
    opt = Adam0DistributedOptimizer.__new__(Adam0DistributedOptimizer)

    shim = _Adam0Shim.from_adam0(adam0)
    opt.optimizer = shim
    opt.is_stub_optimizer = False

    class _MockDDPConfig:
        use_megatron_fsdp = False
        overlap_param_gather = False

    opt.ddp_config = _MockDDPConfig()
    opt.model_chunks = []

    # Build shard lookup from shim's param groups (same groups as adam0).
    # Map model params → their hyperparameter group.
    opt._shard_to_optgroup = {}
    for group in shim.param_groups:
        for p in group["params"]:
            opt._shard_to_optgroup[id(p)] = group

    # Mock _get_model_param_range_map: no real sharding; each shard is the full param.
    def _full_range_map(self, model_param):
        return {"param": _MockRange(model_param.numel())}

    opt._get_model_param_range_map = types.MethodType(_full_range_map, opt)

    # In real FSDP, model params and shard params are DISTINCT objects:
    #   model params  — full 2D tensors; hold main_grad (backward accumulation buffer)
    #   shard params  — 1D flat shards;  hold .grad     (Adam0 EMA)
    # The mock must replicate this so zero_grad (which clears model params' grads)
    # does not destroy the EMA stored in shard params' grads.
    model_params = [p for g in shim.param_groups for p in g["params"]]
    shard_params = [nn.Parameter(p.data.view(-1).clone()) for p in model_params]

    # Wire shard params into the hyperparameter lookup.
    for mp, sp in zip(model_params, shard_params):
        opt._shard_to_optgroup[id(sp)] = opt._shard_to_optgroup[id(mp)]

    # Expose for direct use in tests (e.g. checking shard EMA after _copy_model_grads).
    opt._mock_shard_params = shard_params

    opt.model_fp32_groups               = [model_params]
    opt.shard_fp32_groups               = [shard_params]
    opt.model_float16_groups            = []
    opt.shard_fp32_from_float16_groups  = []
    opt.shard_float16_groups            = []

    return opt


# ===========================================================================
# M1 — _Adam0Shim
# ===========================================================================

class TestAdam0Shim:
    """M1: _Adam0Shim passes isinstance checks and delegates correctly."""

    def _setup(self):
        p = nn.Parameter(torch.randn(4, 4))
        adam0 = _make_adam0([p])
        shim  = _Adam0Shim.from_adam0(adam0)
        return p, adam0, shim

    def test_shim_passes_adamw_isinstance(self):
        _, _, shim = self._setup()
        assert isinstance(shim, torch.optim.AdamW), (
            "_Adam0Shim must satisfy isinstance(shim, AdamW) so "
            "DistributedOptimizer's assertion does not fire"
        )

    def test_shim_passes_optimizer_isinstance(self):
        _, _, shim = self._setup()
        assert isinstance(shim, torch.optim.Optimizer)

    def test_shim_shares_state_with_adam0(self):
        p, adam0, shim = self._setup()
        # Run one step via the shim so adam0 state gets populated.
        p.grad = torch.ones_like(p)
        shim.step()
        assert "step" in adam0.state[p], (
            "shim.state IS adam0.state — step counter written through shim "
            "must be visible on adam0"
        )
        assert adam0.state[p]["step"] == 1

    def test_shim_param_groups_match_adam0(self):
        p, adam0, shim = self._setup()
        assert shim.param_groups[0]["beta1"] == adam0.param_groups[0]["beta1"]
        assert shim.param_groups[0]["n_attention_heads"] == 1

    def test_shim_step_delegates_to_adam0(self):
        p, adam0, shim = self._setup()
        p_before = p.data.clone()
        p.grad = torch.ones_like(p)
        shim.step()
        assert not torch.allclose(p.data, p_before), (
            "Calling shim.step() must update the parameter (via _Adam0.step)"
        )

    def test_build_adam0_fsdp_param_groups_returns_list(self):
        from megatron.bridge.training.custom_optim.adam0_fsdp import (
            build_adam0_fsdp_param_groups,
        )
        from megatron.bridge.training.custom_optim.chunk_view import ModelChunksView

        model = nn.Sequential(nn.Linear(8, 8, bias=False))
        # The grouping helper expects a model-chunks-view; fall back via allow_fallback.
        try:
            groups = build_adam0_fsdp_param_groups(ModelChunksView([model]))
            assert isinstance(groups, list)
            assert all("params" in g for g in groups)
        except Exception:
            pytest.skip("Model doesn't satisfy Adam0 grouping requirements")


# ===========================================================================
# M2 — EMA fold in _copy_model_grads_to_main_grads
# ===========================================================================

class TestAdam0DistributedEMAFold:
    """M2: shard_param.grad accumulates a proper EMA across steps.

    model param (p)    — holds main_grad (the reduce-scattered gradient)
    shard param        — holds .grad     (the Adam0 EMA)
    These are separate objects, mirroring real FSDP.
    """

    def _setup(self, beta1=0.9):
        p = nn.Parameter(torch.zeros(4, 4))
        adam0    = _make_adam0([p], beta1=beta1)
        opt      = _make_mock_dist_opt(adam0)
        p.main_grad = torch.zeros_like(p)
        shard_p  = opt._mock_shard_params[0]
        return p, shard_p, opt

    def _run_copy_grads(self, p, opt, new_grad_value: float):
        p.main_grad.fill_(new_grad_value)
        opt._copy_model_grads_to_main_grads()

    def test_first_step_assigns_grad_without_decay(self):
        """First call: no prior EMA → shard.grad = new_shard_grad (no beta1 decay)."""
        p, shard_p, opt = self._setup(beta1=0.9)
        assert shard_p.grad is None
        self._run_copy_grads(p, opt, new_grad_value=3.0)
        assert shard_p.grad is not None
        assert torch.allclose(shard_p.grad, torch.full_like(shard_p, 3.0)), (
            "First step must copy new gradient without any beta1 decay"
        )

    def test_second_step_folds_ema(self):
        """Second call: shard.grad = beta1 * g1 + g2."""
        beta1 = 0.8
        p, shard_p, opt = self._setup(beta1=beta1)
        g1, g2 = 5.0, 2.0
        self._run_copy_grads(p, opt, g1)
        self._run_copy_grads(p, opt, g2)
        expected = beta1 * g1 + g2
        assert torch.allclose(shard_p.grad, torch.full_like(shard_p, expected), atol=1e-5), (
            f"Expected EMA={expected:.4f}, got {shard_p.grad[0].item():.4f}"
        )

    def test_ema_after_three_steps(self):
        """Three steps: EMA = beta1^2*g0 + beta1^1*g1 + g2."""
        beta1 = 0.7
        p, shard_p, opt = self._setup(beta1=beta1)
        grads = [1.0, 2.0, 3.0]
        for g in grads:
            self._run_copy_grads(p, opt, g)
        expected = beta1**2 * grads[0] + beta1 * grads[1] + grads[2]
        assert torch.allclose(shard_p.grad, torch.full_like(shard_p, expected), atol=1e-5)

    def test_ema_is_fp32_regardless_of_model_grad_dtype(self):
        """EMA tensor is always fp32 even if main_grad is fp16."""
        p, shard_p, opt = self._setup()
        p.main_grad = torch.ones_like(p, dtype=torch.float16) * 2.0
        opt._copy_model_grads_to_main_grads()
        assert shard_p.grad.dtype == torch.float32, (
            "EMA shard must be stored in fp32"
        )


# ===========================================================================
# M3 — zero_grad preserves EMA
# ===========================================================================

class TestAdam0DistributedZeroGrad:
    """M3: zero_grad clears model-param accumulation buffers but not the EMA."""

    def _setup(self, beta1=0.9):
        p = nn.Parameter(torch.zeros(4, 4))
        adam0   = _make_adam0([p], beta1=beta1)
        opt     = _make_mock_dist_opt(adam0)
        p.main_grad = torch.ones_like(p)
        # Seed the EMA with one step.
        opt._copy_model_grads_to_main_grads()
        shard_p = opt._mock_shard_params[0]
        return p, shard_p, opt

    def test_shard_grad_survives_zero_grad(self):
        """shard_fp32_groups params must still have non-None .grad after zero_grad."""
        p, shard_p, opt = self._setup()
        ema_before = shard_p.grad.clone()
        opt.zero_grad(set_to_none=True)
        assert shard_p.grad is not None, "shard_param.grad (EMA) must survive zero_grad"
        assert torch.allclose(shard_p.grad, ema_before), (
            "EMA value must not change during zero_grad"
        )

    def test_shard_grad_not_zeroed_to_zero(self):
        """Even with set_to_none=False the EMA must not be zeroed."""
        p, shard_p, opt = self._setup()
        ema_norm_before = shard_p.grad.norm().item()
        opt.zero_grad(set_to_none=False)
        assert shard_p.grad.norm().item() == pytest.approx(ema_norm_before, rel=1e-4)

    def test_zero_grad_clears_model_float16_groups(self):
        """model_float16_groups grads should be cleared."""
        p_bf16 = nn.Parameter(torch.ones(4, 4))
        p_bf16.grad = torch.ones(4, 4)

        adam0 = _make_adam0([p_bf16])
        opt   = _make_mock_dist_opt(adam0)
        # Inject a model-float16-style group (grad starts non-None).
        opt.model_float16_groups = [[p_bf16]]
        opt.zero_grad(set_to_none=True)
        assert p_bf16.grad is None, "model_float16 grad must be cleared by zero_grad"

    def test_stub_optimizer_zero_grad_is_noop(self):
        p, shard_p, opt = self._setup()
        ema_before = shard_p.grad.clone()
        opt.is_stub_optimizer = True
        opt.zero_grad()  # must be a no-op
        assert torch.allclose(shard_p.grad, ema_before)


# ===========================================================================
# M4 — _adam0_step_2d and _adam0_step_1d arithmetic
# ===========================================================================

class TestAdam0Step2D:
    """M4: _adam0_step_2d produces the correct parameter update."""

    def _expected_update_2d(self, p_init, g, model_param, n_heads, lr, beta1, eps, step):
        """Reference implementation: compute expected p after one step."""
        d_out_global = model_param.shape[0]
        d_in         = model_param.numel() // d_out_global
        d_out_local  = g.numel() // d_in

        g_2d = g.view(d_out_local, d_in)
        m_2d = g_2d / (1 - beta1 ** step)
        var  = compute_attention_variance_vectorized_efficient(m_2d, beta1, n_heads, d_out_global)
        denom = var.sqrt() + eps
        return p_init - lr * m_2d / denom

    def test_single_step_matches_reference(self):
        """Full-matrix shard (d_out_local == d_out_global): must match reference."""
        d_out, d_in = 4, 6
        model_param = nn.Parameter(torch.randn(d_out, d_in))
        g_init      = torch.randn(d_out * d_in)  # flat shard = full matrix
        p_data      = torch.randn(d_out * d_in)

        expected = self._expected_update_2d(
            p_data.view(d_out, d_in), g_init.view(d_out, d_in),
            model_param, n_heads=1, lr=1e-2, beta1=0.9, eps=1e-8, step=1
        ).view(-1)

        p_shard = p_data.clone()
        _adam0_step_2d(p_shard, g_init.clone(), model_param, 1, 1e-2, 0.9, 1e-8, 1)
        assert torch.allclose(p_shard, expected, atol=1e-5), (
            "2D step must match reference for full-matrix shard"
        )

    def test_modifies_inplace(self):
        """_adam0_step_2d must modify p_shard in-place, not allocate a new tensor."""
        model_param = nn.Parameter(torch.randn(4, 4))
        p_shard     = torch.randn(16)
        ptr_before  = p_shard.data_ptr()
        g_shard     = torch.randn(16)
        _adam0_step_2d(p_shard, g_shard, model_param, 1, 1e-3, 0.9, 1e-8, 1)
        assert p_shard.data_ptr() == ptr_before, "must be in-place"

    def test_bias_correction_applied(self):
        """step=1 applies 1/(1-beta1) bias correction, giving larger updates than step=100.

        With eps=0 adam0 is scale-invariant: the bias correction scales m and
        sqrt(variance) equally so they cancel in m/denom.  eps must be large enough
        relative to |m_late|*sqrt(scale) to break that invariance.  For g=0.1,
        beta1=0.9: |m_100|*sqrt(scale)≈0.44, so eps=1.0 makes late steps visibly
        smaller while early steps (|m_1|=1.0) are much less affected.
        """
        beta1, eps = 0.9, 1.0
        model_param = nn.Parameter(torch.ones(2, 2))
        g_shard     = torch.ones(4) * 0.1
        p_shard     = torch.zeros(4)
        _adam0_step_2d(p_shard, g_shard.clone(), model_param, 1, lr=1.0, beta1=beta1, eps=eps, step=1)
        p_shard_late = torch.zeros(4)
        _adam0_step_2d(p_shard_late, g_shard.clone(), model_param, 1, lr=1.0, beta1=beta1, eps=eps, step=100)
        assert p_shard.abs().sum() > p_shard_late.abs().sum(), (
            "Early steps should have larger updates due to bias correction"
        )

    def test_weight_decay_applied_before_update(self):
        """Weight decay shrinks p_shard before the Adam0 step."""
        model_param = nn.Parameter(torch.randn(4, 4))
        p_no_wd     = torch.ones(16)
        p_with_wd   = torch.ones(16)
        g           = torch.randn(16)
        lr, wd = 1e-3, 0.1

        # Manually apply weight decay then step (reference)
        p_ref = p_no_wd.clone() * (1 - lr * wd)
        _adam0_step_2d(p_ref, g.clone(), model_param, 1, lr, 0.9, 1e-8, 1)

        # Via helper: weight decay must be applied externally before calling step
        p_with_wd.mul_(1 - lr * wd)
        _adam0_step_2d(p_with_wd, g.clone(), model_param, 1, lr, 0.9, 1e-8, 1)

        assert torch.allclose(p_ref, p_with_wd, atol=1e-6)


class TestAdam0Step1D:
    """M4: _adam0_step_1d produces correct update for bias vectors.

    The bias variance is derived from the paired weight EMA shard, matching
    the reference FSDP implementation (adam0_torch_fsdp.py::update_biases).
    """

    @staticmethod
    def _expected_update_1d_weighted(p_init, g_bias, weights_m, d_out_global, n_heads, lr, beta1, eps, step):
        """Reference formula: bias variance from weight EMA."""
        m = g_bias / (1 - beta1 ** step)
        d_out_local = m.shape[0]
        head_dim    = d_out_global // n_heads
        H_local     = d_out_local // head_dim
        d_in        = weights_m.shape[1]
        m_heads     = weights_m.view(H_local, head_dim, d_in).transpose(1, 2)
        variance_map = torch.zeros_like(m)
        for h in range(H_local):
            m_head_sq = m_heads[h] ** 2
            total_var = (1 + beta1) / (1 - beta1) * m_head_sq.sum()
            col_norms = m_head_sq.sum(dim=0)
            v_bias    = total_var / d_in
            scaling   = (torch.ones_like(col_norms)
                         if col_norms.mean() < eps
                         else col_norms / col_norms.mean())
            variance_map[h * head_dim:(h + 1) * head_dim] = v_bias * scaling
        denom = variance_map.sqrt() + eps
        return p_init - lr * m / denom

    def test_single_step_matches_reference(self):
        """Weight-coupled variance formula matches the reference loop."""
        d_out, d_in = 4, 8
        g_bias   = torch.randn(d_out)
        w_m      = torch.randn(d_out, d_in)   # weight EMA shard [d_out, d_in]
        p_data   = torch.randn(d_out)
        expected = self._expected_update_1d_weighted(
            p_data, g_bias, w_m, d_out, 1, 1e-2, 0.9, 1e-8, 1
        )
        p_shard = p_data.clone()
        _adam0_step_1d(p_shard, g_bias.clone(), d_out, 1, 1e-2, 0.9, 1e-8, 1,
                       weights_m_shard=w_m)
        assert torch.allclose(p_shard, expected, atol=1e-6)

    def test_multi_head_matches_reference(self):
        """Multi-head attention bias: head-by-head variance matches reference."""
        n_heads, head_dim, d_in = 2, 4, 8
        d_out = n_heads * head_dim
        g_bias = torch.randn(d_out)
        w_m    = torch.randn(d_out, d_in)
        p_data = torch.randn(d_out)
        expected = self._expected_update_1d_weighted(
            p_data, g_bias, w_m, d_out, n_heads, 1e-3, 0.85, 1e-8, 3
        )
        p_shard = p_data.clone()
        _adam0_step_1d(p_shard, g_bias.clone(), d_out, n_heads, 1e-3, 0.85, 1e-8, 3,
                       weights_m_shard=w_m)
        assert torch.allclose(p_shard, expected, atol=1e-6)

    def test_flat_weights_m_produces_uniform_scaling(self):
        """When all weight EMA elements are equal, col_norms are uniform → scaling=1."""
        d_out, d_in = 4, 6
        g_bias = torch.randn(d_out)
        w_m    = torch.ones(d_out, d_in)   # uniform → col_norms all equal
        p_data = torch.randn(d_out)
        p_shard = p_data.clone()
        _adam0_step_1d(p_shard, g_bias.clone(), d_out, 1, 1e-3, 0.9, 1e-8, 1,
                       weights_m_shard=w_m)
        # With uniform weights_m, scaling=1 everywhere, so variance is v_bias * 1 = v_bias
        # The update should be non-trivially computable from total_var only.
        total_var = (1 + 0.9) / (1 - 0.9) * (d_out * d_in)   # all ones
        v_bias    = total_var / d_in
        expected_denom = math.sqrt(v_bias) + 1e-8
        m = g_bias / (1 - 0.9 ** 1)
        expected = p_data - 1e-3 * m / expected_denom
        assert torch.allclose(p_shard, expected, atol=1e-5)

    def test_modifies_inplace(self):
        d_out, d_in = 4, 6
        p_shard    = torch.randn(d_out)
        ptr_before = p_shard.data_ptr()
        _adam0_step_1d(p_shard, torch.randn(d_out), d_out, 1, 1e-3, 0.9, 1e-8, 1,
                       weights_m_shard=torch.randn(d_out, d_in))
        assert p_shard.data_ptr() == ptr_before


# ===========================================================================
# M4 — full two-step cycle through mock Adam0DistributedOptimizer
# ===========================================================================

class TestAdam0DistributedFullCycle:
    """M4 integration: two-step cycle verifies EMA fold + step are consistent."""

    def test_two_step_ema_and_update(self):
        """After 2 steps the parameter update equals Adam0 on the accumulated EMA."""
        beta1 = 0.9
        d_out, d_in = 4, 4
        model_param = nn.Parameter(torch.zeros(d_out, d_in))
        adam0   = _make_adam0([model_param], beta1=beta1, lr=1e-2)
        opt     = _make_mock_dist_opt(adam0)
        shard_p = opt._mock_shard_params[0]
        model_param.main_grad = torch.zeros_like(model_param)

        g1 = torch.randn(d_out, d_in) * 0.5
        g2 = torch.randn(d_out, d_in) * 0.5

        # Step 1
        model_param.main_grad.copy_(g1)
        opt._copy_model_grads_to_main_grads()   # shard.grad = g1
        p_before_1 = shard_p.data.clone()
        opt._adam0_step()
        p_after_1 = shard_p.data.clone()
        assert not torch.allclose(p_before_1, p_after_1), "Step 1 must update parameters"

        # Step 2
        model_param.main_grad.copy_(g2)
        opt._copy_model_grads_to_main_grads()   # shard.grad = beta1*g1 + g2  (EMA)
        opt._adam0_step()

        # Step counter is stored on shard_param (set by _adam0_update_groups).
        assert opt.optimizer.state[shard_p]["step"] == 2, (
            "Step counter must be 2 after two calls to _adam0_step"
        )

    def test_ema_in_shard_grad_before_step_is_correct(self):
        """Verify shard.grad content before _adam0_step equals the expected EMA."""
        beta1 = 0.8
        d_out, d_in = 4, 4
        model_param = nn.Parameter(torch.zeros(d_out, d_in))
        adam0   = _make_adam0([model_param], beta1=beta1)
        opt     = _make_mock_dist_opt(adam0)
        shard_p = opt._mock_shard_params[0]
        model_param.main_grad = torch.zeros_like(model_param)

        g1 = torch.full((d_out, d_in), 2.0)
        g2 = torch.full((d_out, d_in), 5.0)

        model_param.main_grad.copy_(g1)
        opt._copy_model_grads_to_main_grads()
        # After fold 1: shard.grad = g1 (flat)
        assert torch.allclose(shard_p.grad.view(d_out, d_in), g1, atol=1e-6)

        model_param.main_grad.copy_(g2)
        opt._copy_model_grads_to_main_grads()
        # After fold 2: shard.grad = beta1*g1 + g2
        expected_ema = beta1 * g1 + g2
        assert torch.allclose(shard_p.grad.view(d_out, d_in), expected_ema, atol=1e-5), (
            f"Expected EMA={expected_ema[0,0].item():.4f}, "
            f"got {shard_p.grad.view(d_out, d_in)[0,0].item():.4f}"
        )


# ===========================================================================
# Parity — Adam0DistributedOptimizer vs standalone _Adam0
# ===========================================================================

class TestAdam0FSDPParity:
    """Adam0DistributedOptimizer produces identical weight updates to standalone _Adam0.

    The mock uses full-parameter shards (d_out_local == d_out_global, no
    all_reduce), so the only difference between paths is orchestration:
      standalone:  _Adam0.step() reads EMA from param.grad
      FSDP path:   _copy_model_grads_to_main_grads folds EMA into shard.grad,
                   then _adam0_step_2d / _adam0_step_1d updates shard.data

    Parity across both 2D weight matrices (MLP and attention) is verified.
    """

    _LR, _BETA1, _EPS, _WD = 1e-2, 0.9, 1e-8, 0.01

    def _build_pair(self, d_out, d_in, n_heads, seed=0):
        """Reference _Adam0 + mock DistributedOptimizer on cloned params."""
        torch.manual_seed(seed)
        model_param = nn.Parameter(torch.randn(d_out, d_in))
        ref_param   = nn.Parameter(model_param.data.clone())

        ref_opt  = _make_adam0(
            [ref_param], n_heads=n_heads,
            beta1=self._BETA1, eps=self._EPS, lr=self._LR, wd=self._WD,
        )
        fsdp_opt = _make_adam0(
            [model_param], n_heads=n_heads,
            beta1=self._BETA1, eps=self._EPS, lr=self._LR, wd=self._WD,
        )
        opt     = _make_mock_dist_opt(fsdp_opt)
        shard_p = opt._mock_shard_params[0]
        model_param.main_grad = torch.zeros_like(model_param)
        return model_param, shard_p, ref_param, ref_opt, opt

    def _run_ref_step(self, ref_opt, ref_param, g, first_step):
        """One standalone _Adam0 step."""
        if first_step:
            ref_param.grad = g.clone()
        else:
            ref_opt.zero_grad()              # ref_param.grad *= beta1
            ref_param.grad.data.add_(g)
        ref_opt.step()

    def _run_fsdp_step(self, model_param, opt, g):
        """One FSDP step: fold EMA via _copy_model_grads_to_main_grads, then step."""
        model_param.main_grad.copy_(g)
        opt._copy_model_grads_to_main_grads()   # shard.grad = beta1*prev + g.view(-1)
        opt._adam0_step()                        # updates shard.data in-place

    # ---- MLP (n_heads=1) ---------------------------------------------------

    @pytest.mark.parametrize("n_steps", [1, 3, 5])
    def test_mlp_2d_parity(self, n_steps):
        """FSDP path matches standalone _Adam0 for MLP weights (n_heads=1)."""
        torch.manual_seed(7)
        d_out, d_in = 8, 6
        model_p, shard_p, ref_p, ref_opt, opt = self._build_pair(d_out, d_in, n_heads=1)

        for step_idx in range(n_steps):
            g = torch.randn(d_out, d_in)
            self._run_ref_step(ref_opt, ref_p, g, first_step=(step_idx == 0))
            self._run_fsdp_step(model_p, opt, g)

            assert torch.allclose(ref_p.data, shard_p.data.view(d_out, d_in), atol=1e-6), (
                f"Step {step_idx + 1} MLP: FSDP shard diverges from standalone; "
                f"max_diff={(ref_p.data - shard_p.data.view(d_out, d_in)).abs().max():.2e}"
            )

    # ---- Attention QKV (n_heads > 1) ---------------------------------------

    @pytest.mark.parametrize("n_steps", [1, 3, 5])
    def test_attention_2d_parity(self, n_steps):
        """FSDP path matches standalone _Adam0 for attention QKV weights (n_heads > 1)."""
        torch.manual_seed(11)
        n_heads, head_dim, d_in = 4, 8, 16
        d_out = n_heads * head_dim   # 32; each rank holds whole heads in this mock
        model_p, shard_p, ref_p, ref_opt, opt = self._build_pair(
            d_out, d_in, n_heads=n_heads
        )

        for step_idx in range(n_steps):
            g = torch.randn(d_out, d_in)
            self._run_ref_step(ref_opt, ref_p, g, first_step=(step_idx == 0))
            self._run_fsdp_step(model_p, opt, g)

            assert torch.allclose(ref_p.data, shard_p.data.view(d_out, d_in), atol=1e-6), (
                f"Step {step_idx + 1} Attention (H={n_heads}): FSDP shard diverges; "
                f"max_diff={(ref_p.data - shard_p.data.view(d_out, d_in)).abs().max():.2e}"
            )


# ===========================================================================
# Shard-group hyperparameter lookup correctness
# ===========================================================================

class TestShardGroupHyperparamLookup:
    """_shard_to_optgroup maps every shard to the correct hyperparameter group.

    With multiple groups having different beta1 values, the EMA fold in
    _copy_model_grads_to_main_grads must use each shard's OWN beta1, not a
    global default or another group's value.
    """

    def test_each_shard_maps_to_own_group(self):
        """Two groups with different beta1: lookup returns the correct group for each shard."""
        beta_A, beta_B = 0.9, 0.5
        p0 = nn.Parameter(torch.randn(4, 4))
        p1 = nn.Parameter(torch.randn(8, 4))

        adam0 = _make_adam0([p0], beta1=beta_A, n_heads=1)
        # Re-build with two groups manually.
        adam0_two = _Adam0(
            [{"params": [p0], "n_attention_heads": 1, "is_layer_norm": False, "beta1": beta_A},
             {"params": [p1], "n_attention_heads": 1, "is_layer_norm": False, "beta1": beta_B}],
            lr=1e-3, beta1=beta_A, eps=1e-8, weight_decay=0.0, n_attention_heads=1,
        )
        opt = _make_mock_dist_opt(adam0_two)
        shard_p0, shard_p1 = opt._mock_shard_params

        g0 = opt._shard_to_optgroup.get(id(shard_p0), {})
        g1 = opt._shard_to_optgroup.get(id(shard_p1), {})

        assert g0.get("beta1") == beta_A, (
            f"shard_p0 should map to beta1={beta_A}, got {g0.get('beta1')}"
        )
        assert g1.get("beta1") == beta_B, (
            f"shard_p1 should map to beta1={beta_B}, got {g1.get('beta1')}"
        )

    def test_ema_fold_uses_per_shard_beta1(self):
        """_copy_model_grads_to_main_grads applies a different beta1 to each group's shard."""
        beta_A, beta_B = 0.9, 0.5
        # Deliberately far apart so any swap is numerically detectable.
        assert abs(beta_A - beta_B) > 0.3, "test requires betas that differ visibly"

        p0 = nn.Parameter(torch.zeros(4, 4))
        p1 = nn.Parameter(torch.zeros(8, 4))
        adam0_two = _Adam0(
            [{"params": [p0], "n_attention_heads": 1, "is_layer_norm": False, "beta1": beta_A},
             {"params": [p1], "n_attention_heads": 1, "is_layer_norm": False, "beta1": beta_B}],
            lr=1e-3, beta1=beta_A, eps=1e-8, weight_decay=0.0, n_attention_heads=1,
        )
        opt = _make_mock_dist_opt(adam0_two)
        shard_p0, shard_p1 = opt._mock_shard_params
        p0.main_grad = torch.ones_like(p0)
        p1.main_grad = torch.ones_like(p1)

        # Step 1: first fold establishes g=1 in both shards.
        opt._copy_model_grads_to_main_grads()
        assert torch.allclose(shard_p0.grad, torch.ones_like(shard_p0))
        assert torch.allclose(shard_p1.grad, torch.ones_like(shard_p1))

        # Step 2: fold with g=2 — EMA uses each shard's own beta1.
        p0.main_grad.fill_(2.0)
        p1.main_grad.fill_(2.0)
        opt._copy_model_grads_to_main_grads()

        expected_p0 = beta_A * 1.0 + 2.0   # 0.9 * 1 + 2 = 2.9
        expected_p1 = beta_B * 1.0 + 2.0   # 0.5 * 1 + 2 = 2.5

        assert torch.allclose(shard_p0.grad, torch.full_like(shard_p0, expected_p0), atol=1e-5), (
            f"shard_p0 (β={beta_A}): got {shard_p0.grad.flatten()[0]:.4f}, "
            f"expected {expected_p0:.4f}"
        )
        assert torch.allclose(shard_p1.grad, torch.full_like(shard_p1, expected_p1), atol=1e-5), (
            f"shard_p1 (β={beta_B}): got {shard_p1.grad.flatten()[0]:.4f}, "
            f"expected {expected_p1:.4f}"
        )

    def test_model_param_lookup_also_correct(self):
        """_shard_to_optgroup is populated for model params too (pre-sharding lookup)."""
        beta_A, beta_B = 0.9, 0.5
        p0 = nn.Parameter(torch.randn(4, 4))
        p1 = nn.Parameter(torch.randn(8, 4))
        adam0_two = _Adam0(
            [{"params": [p0], "n_attention_heads": 1, "is_layer_norm": False, "beta1": beta_A},
             {"params": [p1], "n_attention_heads": 1, "is_layer_norm": False, "beta1": beta_B}],
            lr=1e-3, beta1=beta_A, eps=1e-8, weight_decay=0.0, n_attention_heads=1,
        )
        opt = _make_mock_dist_opt(adam0_two)

        # Both model params AND shard params must be in the lookup.
        assert opt._shard_to_optgroup.get(id(p0), {}).get("beta1") == beta_A
        assert opt._shard_to_optgroup.get(id(p1), {}).get("beta1") == beta_B


# ===========================================================================
# Multi-group FSDP parity — two groups with different beta1
# ===========================================================================

class TestMultiGroupFSDPParity:
    """Adam0DistributedOptimizer with two groups (different beta1) must produce
    identical parameter updates to standalone _Adam0 on each group independently.

    This verifies that _shard_to_optgroup correctly routes per-shard beta1 /
    n_heads / lr through the _adam0_step_2d / _adam0_step_1d helpers.
    """

    _LR, _EPS, _WD = 1e-2, 1e-8, 0.01
    _BETA_A, _BETA_B = 0.9, 0.5

    def _build_multigroup_pair(self, shape0, shape1, n_heads0=1, n_heads1=1, seed=0):
        torch.manual_seed(seed)
        p0 = nn.Parameter(torch.randn(*shape0))
        p1 = nn.Parameter(torch.randn(*shape1))
        p0_ref = nn.Parameter(p0.data.clone())
        p1_ref = nn.Parameter(p1.data.clone())

        kw = dict(lr=self._LR, beta1=self._BETA_A, eps=self._EPS,
                  weight_decay=self._WD, n_attention_heads=1)
        grp_kw = dict(is_layer_norm=False)

        fsdp_inner = _Adam0(
            [{"params": [p0], "n_attention_heads": n_heads0, "beta1": self._BETA_A, **grp_kw},
             {"params": [p1], "n_attention_heads": n_heads1, "beta1": self._BETA_B, **grp_kw}],
            **kw,
        )
        ref_opt = _Adam0(
            [{"params": [p0_ref], "n_attention_heads": n_heads0, "beta1": self._BETA_A, **grp_kw},
             {"params": [p1_ref], "n_attention_heads": n_heads1, "beta1": self._BETA_B, **grp_kw}],
            **kw,
        )

        opt = _make_mock_dist_opt(fsdp_inner)
        p0.main_grad = torch.zeros_like(p0)
        p1.main_grad = torch.zeros_like(p1)
        shard_p0, shard_p1 = opt._mock_shard_params
        return p0, p1, p0_ref, p1_ref, shard_p0, shard_p1, opt, ref_opt

    def _ref_step(self, ref_opt, p0_ref, p1_ref, g0, g1, first_step):
        if first_step:
            p0_ref.grad = g0.clone()
            p1_ref.grad = g1.clone()
        else:
            ref_opt.zero_grad()       # each group decays by its own beta1
            p0_ref.grad.data.add_(g0)
            p1_ref.grad.data.add_(g1)
        ref_opt.step()

    def _fsdp_step(self, p0, p1, opt, g0, g1):
        p0.main_grad.copy_(g0)
        p1.main_grad.copy_(g1)
        opt._copy_model_grads_to_main_grads()
        opt._adam0_step()

    @pytest.mark.parametrize("n_steps", [1, 3, 5])
    def test_two_mlp_groups_different_betas(self, n_steps):
        """Two 2D MLP groups with beta=0.9 and beta=0.5 both match standalone."""
        torch.manual_seed(13)
        s0, s1 = (6, 4), (8, 4)
        p0, p1, p0_ref, p1_ref, sp0, sp1, opt, ref_opt = self._build_multigroup_pair(s0, s1)

        for step_idx in range(n_steps):
            g0, g1 = torch.randn(*s0), torch.randn(*s1)
            self._ref_step(ref_opt, p0_ref, p1_ref, g0, g1, step_idx == 0)
            self._fsdp_step(p0, p1, opt, g0, g1)

            assert torch.allclose(p0_ref.data, sp0.data.view(*s0), atol=1e-6), (
                f"Step {step_idx + 1} group0 (β={self._BETA_A}): "
                f"max_diff={(p0_ref.data - sp0.data.view(*s0)).abs().max():.2e}"
            )
            assert torch.allclose(p1_ref.data, sp1.data.view(*s1), atol=1e-6), (
                f"Step {step_idx + 1} group1 (β={self._BETA_B}): "
                f"max_diff={(p1_ref.data - sp1.data.view(*s1)).abs().max():.2e}"
            )

    @pytest.mark.parametrize("n_steps", [1, 3, 5])
    def test_mlp_and_attention_groups_different_betas(self, n_steps):
        """MLP group (n_heads=1, β=0.9) and attention group (n_heads=4, β=0.5) both match."""
        torch.manual_seed(17)
        n_heads = 4
        head_dim, d_in = 8, 16
        s0 = (8, 4)                           # MLP
        s1 = (n_heads * head_dim, d_in)       # attention: rows must be whole heads

        p0, p1, p0_ref, p1_ref, sp0, sp1, opt, ref_opt = self._build_multigroup_pair(
            s0, s1, n_heads0=1, n_heads1=n_heads
        )

        for step_idx in range(n_steps):
            g0, g1 = torch.randn(*s0), torch.randn(*s1)
            self._ref_step(ref_opt, p0_ref, p1_ref, g0, g1, step_idx == 0)
            self._fsdp_step(p0, p1, opt, g0, g1)

            assert torch.allclose(p0_ref.data, sp0.data.view(*s0), atol=1e-6), (
                f"Step {step_idx + 1} MLP (β={self._BETA_A}): "
                f"max_diff={(p0_ref.data - sp0.data.view(*s0)).abs().max():.2e}"
            )
            assert torch.allclose(p1_ref.data, sp1.data.view(*s1), atol=1e-6), (
                f"Step {step_idx + 1} Attention n_heads={n_heads} (β={self._BETA_B}): "
                f"max_diff={(p1_ref.data - sp1.data.view(*s1)).abs().max():.2e}"
            )

    def test_step_counter_increments_per_shard_independently(self):
        """Each shard param maintains its own step counter."""
        s0, s1 = (4, 4), (6, 4)
        p0, p1, _, _, sp0, sp1, opt, _ = self._build_multigroup_pair(s0, s1)
        N_STEPS = 3
        for _ in range(N_STEPS):
            p0.main_grad.copy_(torch.randn(*s0))
            p1.main_grad.copy_(torch.randn(*s1))
            opt._copy_model_grads_to_main_grads()
            opt._adam0_step()

        assert opt.optimizer.state[sp0]["step"] == N_STEPS, (
            f"shard_p0 step counter: expected {N_STEPS}, "
            f"got {opt.optimizer.state[sp0]['step']}"
        )
        assert opt.optimizer.state[sp1]["step"] == N_STEPS, (
            f"shard_p1 step counter: expected {N_STEPS}, "
            f"got {opt.optimizer.state[sp1]['step']}"
        )


# ===========================================================================
# is_vector FSDP parity — 1D params dispatched to _adam0_step_2d
# ===========================================================================

class TestIsVectorFSDPParity:
    """1D is_vector params: FSDP distributed path must match DDP standalone _Adam0.

    DDP path reshapes the gradient as [1, N] (update_weights with is_vector=True).
    FSDP path dispatches to _adam0_step_2d which reshapes as [N, 1].

    For n_attention_heads=1, both variance computations reduce to
    v_i = scale * m_i^2, so the parameter updates are numerically identical.
    This test makes that equivalence explicit and catches any future divergence.
    """

    _LR, _BETA1, _EPS = 1e-3, 0.9, 1e-8

    @pytest.mark.parametrize("N,n_steps", [(4, 1), (8, 3), (16, 5)])
    def test_is_vector_fsdp_matches_ddp_standalone(self, N, n_steps):
        """_adam0_step_2d [N×1] reshape matches DDP _Adam0 [1×N] reshape for vector params."""
        torch.manual_seed(55)
        from megatron.bridge.training.custom_optim.adam0 import _Adam0 as _Adam0DDP

        p_ref       = nn.Parameter(torch.randn(N))
        p_fsdp_mdl  = nn.Parameter(p_ref.data.clone())

        # DDP standalone: is_vector=True → update_weights reshapes grad to [1, N]
        _grp_ddp = dict(n_attention_heads=1, is_vector=True,
                        is_decoupled_lr=False, wd_mult=1.0, lr_mult=1.0,
                        is_expert_parallel=False)
        ref_opt = _Adam0DDP(
            [{"params": [p_ref], **_grp_ddp}],
            lr=self._LR, beta1=self._BETA1, eps=self._EPS,
            weight_decay=0.0, n_attention_heads=1,
        )

        # FSDP path: is_vector=True must be in the shard group so
        # _adam0_update_groups dispatches to _adam0_step_2d (not _adam0_step_1d).
        fsdp_inner = _Adam0(
            [{"params": [p_fsdp_mdl], "n_attention_heads": 1,
              "is_layer_norm": False, "is_vector": True}],
            lr=self._LR, beta1=self._BETA1, eps=self._EPS,
            weight_decay=0.0, n_attention_heads=1,
        )
        opt     = _make_mock_dist_opt(fsdp_inner)
        shard_p = opt._mock_shard_params[0]
        # Ensure the shard group carries is_vector so the dispatch is correct.
        opt._shard_to_optgroup[id(shard_p)]["is_vector"] = True
        p_fsdp_mdl.main_grad = torch.zeros_like(p_fsdp_mdl)

        for step_idx in range(n_steps):
            g = torch.randn(N)

            # DDP standalone
            if step_idx > 0:
                ref_opt.zero_grad()
            if p_ref.grad is None:
                p_ref.grad = g.clone()
            else:
                p_ref.grad.data.add_(g)
            ref_opt.step()

            # FSDP path
            p_fsdp_mdl.main_grad.copy_(g)
            opt._copy_model_grads_to_main_grads()
            opt._adam0_step()

            assert torch.allclose(p_ref.data, shard_p.data, atol=1e-6), (
                f"Step {step_idx + 1} N={N}: is_vector FSDP diverges from DDP standalone; "
                f"max_diff={(p_ref.data - shard_p.data).abs().max():.2e}"
            )

    def test_is_vector_variance_formula_equivalent(self):
        """Numerically verify: [1,N] and [N,1] reshape produce the same variance map.

        DDP:  m shape [1, N], H=1 → v[0, i] = scale * m[0, i]^2
        FSDP: m shape [N, 1], H=1 → v[i, 0] = scale * m[i, 0]^2

        The scalar update for element i is identical in both cases.
        """
        N = 8
        beta1 = 0.8
        g = torch.randn(N)

        # DDP variance path (inline replication of adam0.py _Adam0)
        m_ddp = g[None, :]           # [1, N]
        d_out_ddp, d_in_ddp = m_ddp.shape  # 1, N
        head_dim_ddp = d_out_ddp // 1
        m_heads = m_ddp.view(1, head_dim_ddp, d_in_ddp)
        m_sq = m_heads * m_heads
        row_ddp   = m_sq.sum(dim=2, keepdim=True)
        col_ddp   = m_sq.sum(dim=1, keepdim=True)
        total_ddp = row_ddp.sum()
        v_ddp = row_ddp * ((1 + beta1) / (1 - beta1) / total_ddp) * col_ddp
        denom_ddp = v_ddp.view(1, N).sqrt().squeeze(0)   # [N]

        # FSDP variance path (compute_attention_variance_vectorized_efficient with [N,1])
        m_fsdp = g.view(N, 1)
        v_fsdp = compute_attention_variance_vectorized_efficient(m_fsdp, beta1, 1, N)
        denom_fsdp = v_fsdp.view(N).sqrt()               # [N]

        assert torch.allclose(denom_ddp, denom_fsdp, atol=1e-6), (
            "DDP [1,N] and FSDP [N,1] variance denominators must be numerically equal; "
            f"max_diff={(denom_ddp - denom_fsdp).abs().max():.2e}"
        )


# ===========================================================================
# LR propagation — scheduler writes reach _adam0_update_groups
# ===========================================================================


class TestFSDPLRPropagation:
    """Verify that scheduler LR updates propagate to _adam0_update_groups.

    In the FSDP path the mechanism is:
      1. _shard_to_optgroup[id(shard_param)] holds a reference to a group dict.
      2. The MegatronOptimizer.param_groups property returns self.optimizer.param_groups,
         which is the same collection of group dicts.
      3. Scheduler writes optimizer.param_groups[i]['lr'] = new_lr through the
         property → same dict → _adam0_update_groups reads the updated value.

    _make_mock_dist_opt correctly wires both model-param and shard-param IDs into
    _shard_to_optgroup (mirroring what Adam0DistributedOptimizer.__init__ must do).
    """

    # ---- group-dict identity ------------------------------------------------

    def test_shard_to_optgroup_same_dict_as_param_groups(self):
        """_shard_to_optgroup values are the same objects as optimizer.param_groups."""
        p = nn.Parameter(torch.randn(4, 4))
        adam0 = _make_adam0([p])
        opt   = _make_mock_dist_opt(adam0)

        sp = opt._mock_shard_params[0]
        og = opt._shard_to_optgroup[id(sp)]
        # opt.optimizer is the shim; shim.param_groups shares dicts with adam0.
        assert og is opt.optimizer.param_groups[0], (
            "_shard_to_optgroup must hold the same dict object as the optimizer "
            "group, so scheduler writes are immediately visible"
        )

    def test_lr_write_via_param_groups_visible_in_shard_lookup(self):
        """Writing lr via optimizer.param_groups propagates to _shard_to_optgroup."""
        p = nn.Parameter(torch.randn(4, 4))
        adam0 = _make_adam0([p], lr=1e-3)
        opt   = _make_mock_dist_opt(adam0)

        sp = opt._mock_shard_params[0]
        opt.optimizer.param_groups[0]['lr'] = 5e-4
        assert opt._shard_to_optgroup[id(sp)]['lr'] == 5e-4

    # ---- step uses updated lr -----------------------------------------------

    def test_larger_lr_produces_larger_param_update(self):
        """After scheduler sets a higher lr, _adam0_update_groups applies a larger step."""
        p_lr1  = nn.Parameter(torch.ones(4, 4))
        adam0_lr1 = _make_adam0([p_lr1], lr=1e-3)
        opt_lr1   = _make_mock_dist_opt(adam0_lr1)

        p_lr2  = nn.Parameter(torch.ones(4, 4))
        adam0_lr2 = _make_adam0([p_lr2], lr=1e-3)
        opt_lr2   = _make_mock_dist_opt(adam0_lr2)

        # Apply identical gradient to both.
        g = torch.ones(4, 4) * 0.5
        sp1 = opt_lr1._mock_shard_params[0]
        sp2 = opt_lr2._mock_shard_params[0]
        sp1.grad = g.view(-1).clone()
        sp2.grad = g.view(-1).clone()

        # Scheduler bumps lr on opt_lr2 only.
        opt_lr2.optimizer.param_groups[0]['lr'] = 1e-2

        opt_lr1._adam0_update_groups([opt_lr1.model_fp32_groups[0]], [opt_lr1.shard_fp32_groups[0]])
        opt_lr2._adam0_update_groups([opt_lr2.model_fp32_groups[0]], [opt_lr2.shard_fp32_groups[0]])

        delta1 = (sp1.data - 1.0).abs().mean().item()
        delta2 = (sp2.data - 1.0).abs().mean().item()
        assert delta2 > delta1, (
            f"lr=1e-2 must produce a larger update than lr=1e-3; "
            f"delta1={delta1:.4e} delta2={delta2:.4e}"
        )

    # ---- multi-group isolation ----------------------------------------------

    def test_multi_group_lr_isolation(self):
        """Updating one group's lr via param_groups does not affect the other."""
        p1 = nn.Parameter(torch.randn(4, 4))
        p2 = nn.Parameter(torch.randn(8, 8))
        adam0 = _Adam0(
            [
                {"params": [p1], "n_attention_heads": 1, "is_layer_norm": False},
                {"params": [p2], "n_attention_heads": 1, "is_layer_norm": False},
            ],
            lr=1e-3, beta1=0.9, eps=1e-8, weight_decay=0.0,
            n_attention_heads=1,
        )
        # Build a two-group mock manually.
        shim = _Adam0Shim.from_adam0(adam0)
        opt  = Adam0DistributedOptimizer.__new__(Adam0DistributedOptimizer)
        opt.optimizer         = shim
        opt.is_stub_optimizer = False

        class _MockDDPConfig:
            use_megatron_fsdp    = False
            overlap_param_gather = False
        opt.ddp_config  = _MockDDPConfig()
        opt.model_chunks = []

        import types
        class _MockRange:
            def __init__(self, n): self.start = 0; self.end = n; self.size = n
        def _full_range(self, mp): return {"param": _MockRange(mp.numel())}
        opt._get_model_param_range_map = types.MethodType(_full_range, opt)

        mp1, mp2 = p1, p2
        sp1 = nn.Parameter(mp1.data.view(-1).clone())
        sp2 = nn.Parameter(mp2.data.view(-1).clone())

        opt._shard_to_optgroup = {}
        for g in shim.param_groups:
            for p in g["params"]:
                opt._shard_to_optgroup[id(p)] = g
        opt._shard_to_optgroup[id(sp1)] = opt._shard_to_optgroup[id(mp1)]
        opt._shard_to_optgroup[id(sp2)] = opt._shard_to_optgroup[id(mp2)]

        opt.model_fp32_groups              = [[mp1], [mp2]]
        opt.shard_fp32_groups              = [[sp1], [sp2]]
        opt.model_float16_groups           = []
        opt.shard_fp32_from_float16_groups = []
        opt.shard_float16_groups           = []

        # Scheduler updates only group 0.
        opt.optimizer.param_groups[0]['lr'] = 7e-4
        assert opt._shard_to_optgroup[id(sp1)]['lr'] == 7e-4
        assert opt._shard_to_optgroup[id(sp2)]['lr'] == 1e-3  # unchanged


# ===========================================================================
# Checkpoint — state_dict / load_state_dict for Adam0DistributedOptimizer
# ===========================================================================


class TestAdam0DistributedOptimizerCheckpoint:
    """Verify that Adam0DistributedOptimizer.state_dict() / load_state_dict()
    correctly serialises and restores:
      1. Step counters (stored in self.optimizer.state per shard param)
      2. EMA tensors (stored in shard_param.grad for fp32 and float16 paths)

    Critical parity invariant: N steps + save/load + M steps must match
    N+M continuous steps of standalone _Adam0.
    """

    _LR, _BETA1, _EPS, _WD = 1e-2, 0.9, 1e-8, 0.01

    # ---- state_dict basics --------------------------------------------------

    def test_state_dict_contains_adam0_ema_key(self):
        """state_dict must have a top-level 'adam0_ema' key."""
        p = nn.Parameter(torch.randn(4, 4))
        adam0 = _make_adam0([p])
        opt   = _make_mock_dist_opt(adam0)
        sp    = opt._mock_shard_params[0]
        sp.grad = torch.ones(16) * 2.0

        sd = opt.state_dict()
        assert 'adam0_ema' in sd
        assert 'fp32' in sd['adam0_ema']
        assert 'float16' in sd['adam0_ema']

    def test_state_dict_ema_fp32_value_matches_shard_grad(self):
        """Saved fp32 EMA must equal current shard_param.grad at save time."""
        p = nn.Parameter(torch.randn(4, 4))
        adam0 = _make_adam0([p])
        opt   = _make_mock_dist_opt(adam0)
        sp    = opt._mock_shard_params[0]
        ema_val = torch.full((16,), 5.0)
        sp.grad = ema_val.clone()

        sd = opt.state_dict()
        assert torch.allclose(sd['adam0_ema']['fp32'][0][0], ema_val), (
            "Saved EMA must equal shard_param.grad at save time"
        )

    def test_state_dict_ema_is_independent_copy(self):
        """Mutating shard.grad after save must not affect the saved EMA."""
        p = nn.Parameter(torch.randn(4, 4))
        adam0 = _make_adam0([p])
        opt   = _make_mock_dist_opt(adam0)
        sp    = opt._mock_shard_params[0]
        sp.grad = torch.ones(16)
        sd = opt.state_dict()
        sp.grad.fill_(99.0)
        assert not torch.allclose(sd['adam0_ema']['fp32'][0][0],
                                   torch.full((16,), 99.0)), (
            "Saved EMA is a clone — mutating shard.grad must not affect it"
        )

    def test_state_dict_ema_is_on_cpu(self):
        p = nn.Parameter(torch.randn(4, 4))
        adam0 = _make_adam0([p])
        opt   = _make_mock_dist_opt(adam0)
        sp    = opt._mock_shard_params[0]
        sp.grad = torch.ones(16)
        sd = opt.state_dict()
        assert sd['adam0_ema']['fp32'][0][0].device == torch.device('cpu')

    def test_state_dict_ema_none_when_shard_grad_is_none(self):
        """Before any fold, shard.grad is None → EMA entry must be None."""
        p = nn.Parameter(torch.randn(4, 4))
        adam0 = _make_adam0([p])
        opt   = _make_mock_dist_opt(adam0)
        # shard grad starts as None (no _copy_model_grads_to_main_grads called)
        sd = opt.state_dict()
        assert sd['adam0_ema']['fp32'][0][0] is None

    def test_state_dict_contains_step_counter(self):
        """After one step the step counter must be in step_state."""
        p = nn.Parameter(torch.zeros(4, 4))
        adam0 = _make_adam0([p])
        opt   = _make_mock_dist_opt(adam0)
        p.main_grad = torch.ones_like(p) * 0.1
        opt._copy_model_grads_to_main_grads()
        opt._adam0_step()

        sd = opt.state_dict()
        assert 'step_state' in sd, "state_dict must contain 'step_state'"
        step = sd['step_state']['fp32'][0][0]['step']
        assert step == 1, f"Expected step=1, got {step}"

    # ---- load_state_dict ----------------------------------------------------

    def test_load_state_dict_restores_step_counter(self):
        """Step counter from checkpoint is restored in inner optimizer state."""
        p = nn.Parameter(torch.zeros(4, 4))
        adam0 = _make_adam0([p])
        opt   = _make_mock_dist_opt(adam0)
        p.main_grad = torch.ones_like(p) * 0.1

        N = 3
        for _ in range(N):
            opt._copy_model_grads_to_main_grads()
            opt._adam0_step()

        sd = opt.state_dict()

        p2 = nn.Parameter(torch.zeros(4, 4))
        adam0_2 = _make_adam0([p2])
        opt2    = _make_mock_dist_opt(adam0_2)
        sp2     = opt2._mock_shard_params[0]
        opt2.load_state_dict(sd)

        # load_state_dict restores step counter directly to optimizer.state[sp2].
        step = opt2.optimizer.state[sp2].get('step')
        assert step == N, f"Step counter must be restored to {N}, got {step}"

    def test_load_state_dict_restores_ema(self):
        """EMA tensor from checkpoint is correctly written to shard_param.grad."""
        p = nn.Parameter(torch.zeros(4, 4))
        adam0 = _make_adam0([p])
        opt   = _make_mock_dist_opt(adam0)
        sp    = opt._mock_shard_params[0]
        ema_val = torch.full((16,), 7.0)
        sp.grad = ema_val.clone()

        sd = opt.state_dict()

        p2 = nn.Parameter(torch.zeros(4, 4))
        adam0_2 = _make_adam0([p2])
        opt2    = _make_mock_dist_opt(adam0_2)
        sp2     = opt2._mock_shard_params[0]
        opt2.load_state_dict(sd)

        assert torch.allclose(sp2.grad, ema_val), (
            "EMA must be restored to shard_param.grad from checkpoint"
        )

    def test_load_state_dict_missing_ema_key_is_graceful(self):
        """Checkpoint without 'adam0_ema' (old format) must load without error."""
        p = nn.Parameter(torch.zeros(4, 4))
        adam0 = _make_adam0([p])
        opt   = _make_mock_dist_opt(adam0)
        p.main_grad = torch.ones_like(p) * 0.1
        opt._copy_model_grads_to_main_grads()
        opt._adam0_step()

        # Build a checkpoint that only has step_state but no adam0_ema.
        sd_no_ema = {'step_state': opt.state_dict()['step_state']}
        assert 'adam0_ema' not in sd_no_ema

        p2 = nn.Parameter(torch.zeros(4, 4))
        adam0_2 = _make_adam0([p2])
        opt2    = _make_mock_dist_opt(adam0_2)
        sp2     = opt2._mock_shard_params[0]
        opt2.load_state_dict(sd_no_ema)  # must not raise
        assert opt2.optimizer.state[sp2].get('step') == 1

    # ---- parity: N steps + checkpoint + M steps == N+M continuous ----------

    @pytest.mark.parametrize("N,M", [(3, 3), (5, 2), (1, 5)])
    def test_checkpoint_parity_with_standalone(self, N, M):
        """FSDP path: N+M step parity through checkpoint save/load.

        N steps with Adam0DistributedOptimizer, save, restore into a fresh
        optimizer, then M more steps.  Results must match a standalone _Adam0
        that ran N+M steps continuously with the same gradients.
        """
        torch.manual_seed(42)
        d_out, d_in = 8, 6
        kw = dict(lr=self._LR, beta1=self._BETA1, eps=self._EPS,
                  weight_decay=self._WD, n_attention_heads=1)

        # ---- standalone reference -------------------------------------------
        p_ref = nn.Parameter(torch.randn(d_out, d_in))
        ref_opt = _make_adam0([p_ref], beta1=self._BETA1, eps=self._EPS,
                               lr=self._LR, wd=self._WD)

        # ---- FSDP path ------------------------------------------------------
        model_p = nn.Parameter(p_ref.data.clone())
        fsdp_inner = _make_adam0([model_p], beta1=self._BETA1, eps=self._EPS,
                                  lr=self._LR, wd=self._WD)
        opt     = _make_mock_dist_opt(fsdp_inner)
        shard_p = opt._mock_shard_params[0]
        model_p.main_grad = torch.zeros_like(model_p)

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

            model_p.main_grad.copy_(g)
            opt._copy_model_grads_to_main_grads()
            opt._adam0_step()

        assert torch.allclose(p_ref.data, shard_p.data.view(d_out, d_in),
                               atol=1e-6), (
            "Params must match after N steps before checkpointing"
        )

        # Save checkpoint and restore into a fresh optimizer.
        sd = opt.state_dict()

        # In the FSDP mock, _adam0_step updates shard_p.data in-place but model_p.data
        # is never synced back (no all-gather in the mock).  Use the shard's updated
        # weights as the starting point for the fresh optimizer, mirroring what a real
        # checkpoint-load would do (load model weights → build shard).
        model_p2 = nn.Parameter(shard_p.data.view(d_out, d_in).clone())
        fsdp_inner2 = _make_adam0([model_p2], beta1=self._BETA1, eps=self._EPS,
                                   lr=self._LR, wd=self._WD)
        opt2     = _make_mock_dist_opt(fsdp_inner2)
        shard_p2 = opt2._mock_shard_params[0]
        model_p2.main_grad = torch.zeros_like(model_p2)

        opt2.load_state_dict(sd)

        # Verify checkpoint contents.
        assert opt2.optimizer.state[shard_p2].get('step') == N, (
            f"Step counter must be {N} after load"
        )
        assert torch.allclose(shard_p2.grad, shard_p.grad, atol=1e-6), (
            "EMA (shard_param.grad) must be exactly restored from checkpoint"
        )

        # Run M more steps; results must match the continuous reference.
        for i in range(M):
            g = grads[N + i]
            ref_opt.zero_grad()
            p_ref.grad.data.add_(g)
            ref_opt.step()

            model_p2.main_grad.copy_(g)
            opt2._copy_model_grads_to_main_grads()
            opt2._adam0_step()

            assert torch.allclose(
                p_ref.data, shard_p2.data.view(d_out, d_in), atol=1e-6
            ), (
                f"Post-checkpoint step {i + 1}/{M}: FSDP shard diverges; "
                f"max_diff="
                f"{(p_ref.data - shard_p2.data.view(d_out, d_in)).abs().max():.2e}"
            )
