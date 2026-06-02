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

"""FSDP-aware Adam0 optimizer for Megatron-Bridge.

Standalone FSDP2 classes (_Adam0, AdamW0) are kept for research use.
Megatron-Bridge classes (_Adam0Shim, Adam0DistributedOptimizer) wire Adam0
into Megatron's DistributedOptimizer (ZeRO-1) infrastructure.

EMA translation (mirrors adam0.py's DDP approach):

  DDP path (Adam0FP32Optimizer):
    zero_grad_buffer()  → param.main_grad  *= beta1  (decay in-place)
    backward()          → DDP hook adds new grad to main_grad
    prepare_grads()     → param.grad = param.main_grad   (alias, no copy)
    _Adam0.step()       → operates on full 2D param.grad

  FSDP/DistributedOptimizer path (Adam0DistributedOptimizer):
    model_chunk.zero_grad_buffer()  → param.main_grad zeroed (standard DDP)
    backward() + reduce-scatter     → shard of averaged grad in main_grad
    _copy_model_grads_to_main_grads → shard_param.grad = beta1*prev + new_shard
    step_with_ready_grads()         → _adam0_step() reshapes shard to 2D, updates

The EMA lives in shard_param.grad (fp32, same size as the parameter shard).
No extra tensors: exp_avg and exp_avg_sq are eliminated entirely.
"""

import copy
import torch
import torch.distributed as dist

try:
    from torch.distributed.tensor import DTensor
    _DTENSOR_AVAILABLE = True
except ImportError:
    _DTENSOR_AVAILABLE = False

from .grouping import group_parameters_llm_2d1d_only


# ---------------------------------------------------------------------------
# Helper: local-tensor extraction (for standalone FSDP2 / DTensor use)
# ---------------------------------------------------------------------------

def _local(x: torch.Tensor) -> torch.Tensor:
    if _DTENSOR_AVAILABLE and isinstance(x, DTensor):
        return x.to_local()
    return x


# ---------------------------------------------------------------------------
# FSDP-aware variance map
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_attention_variance_vectorized_efficient(
    m_local: torch.Tensor,
    beta: float,
    n_attention_heads: int,
    d_out_global: int,
) -> torch.Tensor:
    """Variance map that is correct under both DDP (full matrix) and FSDP (row shard).

    Args:
        m_local:         Bias-corrected EMA, shape [d_out_local, d_in].
        beta:            beta1 value.
        n_attention_heads: Number of attention heads (1 for MLP).
        d_out_global:    Total number of output rows of the weight matrix.

    Returns:
        Variance map with the same shape as m_local.
    """
    assert m_local.ndim == 2, f"expected 2D, got {m_local.ndim}D"
    d_out_local, d_in = m_local.shape
    assert d_out_global is not None, "d_out_global cannot be None"

    H = int(n_attention_heads)
    assert d_out_global % H == 0, (
        f"d_out_global={d_out_global} must be divisible by H={H}"
    )
    head_dim = d_out_global // H
    scale = (1 + beta) / (1 - beta)
    is_sharded_rows = (d_out_local != d_out_global)

    # MLP path: H == 1.  col and total must cover ALL rows → all_reduce when sharded.
    if H == 1:
        m_sq = m_local * m_local
        row   = m_sq.sum(dim=1, keepdim=True)
        col   = m_sq.sum(dim=0, keepdim=True)
        total = row.sum()

        if (
            is_sharded_rows
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            col_fp   = col.float()
            total_fp = total.float()
            dist.all_reduce(col_fp,   op=dist.ReduceOp.SUM)
            dist.all_reduce(total_fp, op=dist.ReduceOp.SUM)
            col   = col_fp.to(m_local.dtype)
            total = total_fp.to(m_local.dtype)

        return row * (scale / total) * col

    # Attention path: H > 1.  Requires each rank to hold whole heads.
    assert d_out_local % head_dim == 0, (
        f"Local rows={d_out_local} not a multiple of head_dim={head_dim}. "
        "Heads split across ranks; DDP equivalence requires per-head comm."
    )
    H_local = d_out_local // head_dim
    m_heads = m_local.reshape(H_local, head_dim, d_in)
    m_sq    = m_heads * m_heads
    row     = m_sq.sum(dim=2, keepdim=True)
    col     = m_sq.sum(dim=1, keepdim=True)
    total   = row.sum(dim=1, keepdim=True)
    v       = row * (scale / total) * col
    return v.reshape(d_out_local, d_in)


# ---------------------------------------------------------------------------
# Raw FSDP-aware optimizer (standalone / DTensor use)
# ---------------------------------------------------------------------------

class _Adam0(torch.optim.Optimizer):
    """FSDP2-aware Adam0: step operates on local shards of DTensor parameters."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        beta1: float = 0.9,
        eps: float = 1e-8,
        weight_decay: float = 0,
        n_attention_heads: int | None = None,
        is_layer_norm: bool = False,
    ):
        assert n_attention_heads is not None
        defaults = dict(
            lr=lr,
            beta1=beta1,
            eps=eps,
            weight_decay=weight_decay,
            n_attention_heads=n_attention_heads,
            is_layer_norm=is_layer_norm,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = False) -> None:  # type: ignore[override]
        self.decay_grad()

    @torch.no_grad()
    def decay_grad(self) -> None:
        for group in self.param_groups:
            beta1 = group["beta1"]
            for p in group["params"]:
                g = _local(p.grad)
                if g is None:
                    continue
                if g.is_sparse:
                    raise RuntimeError("Sparse gradients not supported")
                g.mul_(beta1)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1           = group["beta1"]
            weight_decay    = group["weight_decay"]
            lr              = group["lr"]
            eps             = group["eps"]
            n_heads         = group["n_attention_heads"]
            is_layer_norm   = group["is_layer_norm"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                state["step"] += 1
                step = state["step"]

                p_local = _local(p)
                g_local = _local(p.grad)

                if weight_decay != 0:
                    p_local.mul_(1 - lr * weight_decay)

                if g_local.ndim > 1 or is_layer_norm:
                    self._update_weights(
                        p_local, g_local, p,
                        lr, beta1, eps, step, n_heads, is_layer_norm,
                    )
                else:
                    self._update_biases(
                        p_local, g_local, p,
                        lr, beta1, eps, step, n_heads,
                    )
        return loss

    @torch.no_grad()
    def _update_weights(
        self, p_local, g_local, p_global,
        lr, beta1, eps, step, n_attention_heads, is_layer_norm,
    ) -> None:
        if is_layer_norm:
            m_local = g_local[None, :] / (1 - beta1 ** step)
        else:
            m_local = g_local / (1 - beta1 ** step)

        d_out_global = p_global.shape[0]
        variance_map = compute_attention_variance_vectorized_efficient(
            m_local, beta1, n_attention_heads, d_out_global
        )
        denom = variance_map.sqrt() + eps
        if is_layer_norm:
            p_local.addcdiv_(m_local[0], denom[0], value=-lr)
        else:
            p_local.addcdiv_(m_local, denom, value=-lr)

    @torch.no_grad()
    def _update_biases(
        self, p_local, g_local, p_global,
        lr, beta1, eps, step, n_attention_heads,
    ) -> None:
        """Bias-self variance: treat the 1D bias EMA as a [d_out_local, 1] matrix
        and reuse the same per-head variance helper as the weight path.

        For an attention bias (H>1) with whole-head shards, the per-head row/col
        computation is local: no all_reduce is dispatched. For an MLP bias (H=1)
        the helper all_reduces col/total when sharded — though col == total in
        the d_in==1 case, so the variance reduces analytically to `scale * m_i^2`.
        This matches the DDP bias path (adam0.py::update_biases) bit-for-bit.
        """
        m_local = g_local[:, None] / (1 - beta1 ** step)  # [d_out_local, 1]
        d_out_global = p_global.shape[0]
        variance_map = compute_attention_variance_vectorized_efficient(
            m_local, beta1, n_attention_heads, d_out_global,
        )
        denom = variance_map.sqrt() + eps
        p_local.addcdiv_(m_local[:, 0], denom[:, 0], value=-lr)


# ---------------------------------------------------------------------------
# Standalone FSDP2 wrapper (kept for research / non-Megatron use)
# ---------------------------------------------------------------------------

class AdamW0(torch.optim.Optimizer):
    """Multi-group Adam0 wrapper for standalone PyTorch FSDP2 use."""

    def __init__(
        self,
        model,
        lr: float,
        beta1: float,
        eps: float,
        weight_decay: float,
        grouping_verbose: bool = False,
        use_fallback_optim: bool = False,
        fallback_optim_kwargs: dict | None = None,
    ):
        self.optimizers: list[torch.optim.Optimizer] = []
        self._group_metadata: list[dict] = []
        self._param_to_child: dict = {}
        self._use_fallback_optim = bool(use_fallback_optim)

        if fallback_optim_kwargs is None:
            fallback_optim_kwargs = {}
        self._fallback_optim_kwargs = copy.deepcopy(fallback_optim_kwargs)
        if not self._use_fallback_optim and self._fallback_optim_kwargs:
            raise ValueError("fallback_optim_kwargs provided but use_fallback_optim=False")

        param_groups = group_parameters_llm_2d1d_only(
            model,
            verbose=grouping_verbose,
            allow_fallback_for_unsupported=self._use_fallback_optim,
        )
        parent_groups = []

        for group in param_groups:
            group_copy = dict(group)
            rule   = group_copy.pop("rule").lower()
            params = list(group_copy.pop("params"))
            sync_lr = True
            if rule == "fallback":
                sync_lr = "lr" not in self._fallback_optim_kwargs

            parent_groups.append({"params": params})
            child = self._create_child_optimizer(rule, params, lr, beta1, eps, weight_decay, group_copy)
            child_index = len(self.optimizers)
            self.optimizers.append(child)

            meta: dict = {
                "rule": rule,
                "config": copy.deepcopy(group_copy),
                "child_index": child_index,
                "sync_lr_from_parent": sync_lr,
            }
            if child.param_groups:
                meta["child_param_group"] = {
                    k: copy.deepcopy(v)
                    for k, v in child.param_groups[0].items()
                    if k != "params"
                }
            self._group_metadata.append(meta)
            for param in params:
                self._param_to_child[param] = child_index

        defaults = dict(lr=lr, beta1=beta1, eps=eps, weight_decay=weight_decay)
        super().__init__(parent_groups, defaults)
        self._build_param_index()

    def _create_child_optimizer(self, rule, params, lr, beta1, eps, weight_decay, extra):
        kw = dict(extra)
        if rule in ("adam0", "adam0_att"):
            kw.setdefault("n_attention_heads", 1)
            return _Adam0(params=params, lr=lr, beta1=beta1, eps=eps,
                         weight_decay=weight_decay, **kw)
        elif rule == "fallback":
            return self._create_fallback_optimizer(params, lr, beta1, eps, weight_decay)
        raise ValueError(f"Unknown rule: {rule}")

    def _create_fallback_optimizer(self, params, lr, beta1, eps, weight_decay):
        if not self._use_fallback_optim:
            raise ValueError("Received fallback group but use_fallback_optim=False")
        kw = copy.deepcopy(self._fallback_optim_kwargs)
        kw.setdefault("lr", lr)
        kw.setdefault("betas", (beta1, 0.99))
        kw.setdefault("eps", eps)
        kw.setdefault("weight_decay", weight_decay)
        return torch.optim.AdamW(params=params, **kw)

    def _build_param_index(self) -> None:
        self._param_list: list = []
        self._param_index: dict = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p not in self._param_index:
                    self._param_index[p] = len(self._param_list)
                    self._param_list.append(p)

    def _sync_lr_to_children(self) -> None:
        for idx, parent_group in enumerate(self.param_groups):
            if idx >= len(self._group_metadata):
                continue
            meta = self._group_metadata[idx]
            if not meta.get("sync_lr_from_parent", True):
                continue
            child = self.optimizers[meta["child_index"]]
            if child.param_groups:
                child.param_groups[0]["lr"] = parent_group.get("lr")

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._sync_lr_to_children()
        for opt in self.optimizers:
            opt.step()
        return loss

    def zero_grad(self, set_to_none: bool = False) -> None:
        for opt in self.optimizers:
            opt.zero_grad()


class Adam0(AdamW0):
    """Alias for AdamW0 (no L2 weight decay semantics)."""
    pass


# =============================================================================
# Megatron-Bridge: DistributedOptimizer (ZeRO-1 / FSDP) wrapper
# =============================================================================

from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import _zero_grad_group_helper


# ---------------------------------------------------------------------------
# M1 helpers
# ---------------------------------------------------------------------------

def build_adam0_fsdp_param_groups(model, verbose: bool = False):
    """Build Adam0 param groups for use with DistributedOptimizer.

    Reuses the DDP grouping logic — the groups are identical; the only
    difference is which wrapper class consumes them.
    """
    from .adam0 import build_adam0_param_groups
    return build_adam0_param_groups(model, verbose=verbose)


class _Adam0Shim(torch.optim.AdamW):
    """Satisfies DistributedOptimizer's isinstance(opt, (Adam, AdamW)) assertion.

    DistributedOptimizer guards against unsupported base optimizers because
    its checkpointing code makes assumptions about state structure.  We
    inherit from AdamW to pass that guard, but delegate all computation to
    the wrapped _Adam0 instance.

    Sharing *state* with the wrapped _Adam0 means the step counter written
    by Adam0DistributedOptimizer._adam0_step() is visible in both objects,
    which keeps state_dict() serialisation consistent.
    """

    @classmethod
    def from_adam0(cls, adam0: _Adam0) -> "_Adam0Shim":
        obj = cls.__new__(cls)
        torch.optim.Optimizer.__init__(obj, adam0.param_groups, adam0.defaults)
        obj._adam0 = adam0
        obj.state  = adam0.state  # shared — step counters visible in both
        return obj

    def step(self, closure=None):
        # Called by MixedPrecisionOptimizer.step_with_ready_grads().
        # Adam0DistributedOptimizer overrides step_with_ready_grads() so this
        # is never reached during normal training, but kept for safety.
        return self._adam0.step(closure)


# ---------------------------------------------------------------------------
# M4 step helpers (pure functions — independently unit-testable)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _adam0_step_2d(
    p_shard: torch.Tensor,
    g_shard: torch.Tensor,
    model_param: torch.Tensor,
    n_attention_heads: int,
    lr: float,
    beta1: float,
    eps: float,
    step: int,
) -> None:
    """Adam0 in-place update on a 1D flat shard of a 2D weight matrix.

    Reshapes the shard to [d_out_local, d_in], computes the FSDP-aware
    variance map (with all_reduce for MLP; local for attention), and applies
    the parameter update.  p_shard is modified in-place.
    """
    d_out_global = model_param.shape[0]
    d_in         = model_param.numel() // d_out_global
    d_out_local  = g_shard.numel() // d_in

    g_2d = g_shard.view(d_out_local, d_in)
    m_2d = g_2d / (1 - beta1 ** step)

    variance_map = compute_attention_variance_vectorized_efficient(
        m_2d, beta1, n_attention_heads, d_out_global
    )
    denom = variance_map.sqrt() + eps
    p_shard.view(d_out_local, d_in).addcdiv_(m_2d, denom, value=-lr)


@torch.no_grad()
def _adam0_step_1d(
    p_shard: torch.Tensor,
    g_shard: torch.Tensor,
    d_out_global: int,
    n_attention_heads: int,
    lr: float,
    beta1: float,
    eps: float,
    step: int,
) -> None:
    """Adam0 in-place update on a shard of a 1D bias vector.

    Uses bias-self variance: the bias EMA is reshaped to [d_out_local, 1] and
    fed through the same per-head variance helper as 2D weights.  This matches
    the DDP path (adam0.py::update_biases) bit-for-bit and removes the previous
    dependency on a paired weight-EMA shard.

    For attention biases (H>1) with whole-head shards, the per-head computation
    is purely local.  For MLP biases (H=1) the helper all_reduces col/total —
    though col == total in the d_in==1 case, so the variance always reduces to
    `scale * m_i^2`.  p_shard is modified in-place.
    """
    m_local = g_shard[:, None] / (1 - beta1 ** step)  # [d_out_local, 1]
    variance_map = compute_attention_variance_vectorized_efficient(
        m_local, beta1, n_attention_heads, d_out_global,
    )
    denom = variance_map.sqrt() + eps
    p_shard.addcdiv_(m_local[:, 0], denom[:, 0], value=-lr)


# ---------------------------------------------------------------------------
# M1-M4: DistributedOptimizer subclass
# ---------------------------------------------------------------------------

class Adam0DistributedOptimizer(DistributedOptimizer):
    """Megatron DistributedOptimizer (ZeRO-1) that stores the Adam0 EMA in
    shard_main_param.grad instead of separate exp_avg / exp_avg_sq tensors.

    Memory footprint vs AdamW:
      AdamW FSDP:  bf16_param + fp32_master + exp_avg + exp_avg_sq  = 3.5× fp32
      Adam0 FSDP:  bf16_param + fp32_master + EMA (shard.grad)      = 2.5× fp32
      AdamW FP32:  fp32_param + main_grad + exp_avg + exp_avg_sq    = 4× fp32
      Adam0 FP32:  fp32_param + main_grad (= EMA, no extra alloc)   = 2× fp32

    Milestones
    ----------
    M1 (_Adam0Shim + __init__):
        Bypass the isinstance(Adam/AdamW) assertion; build per-shard
        hyperparameter lookup table.

    M2 (_copy_model_grads_to_main_grads):
        After reduce-scatter, fold the new gradient shard into the running
        EMA:  shard.grad = beta1 * prev_ema + new_shard_grad

    M3 (zero_grad):
        Zero model-side accumulation buffers and shard_float16_groups (unused)
        but skip shard_fp32_groups / shard_fp32_from_float16_groups — those
        carry the EMA and must survive across iterations.

    M4 (step_with_ready_grads + _adam0_step):
        Apply the Adam0 update on 2D-reshaped shard parameters, then copy
        back to model params and all-gather.
    """

    def __init__(
        self,
        optimizer: _Adam0,
        config,
        grad_scaler,
        init_state_fn,
        *,
        model_chunks,
        per_model_buffers,
        data_parallel_group,
        data_parallel_group_gloo,
        data_parallel_group_idx: int,
        distributed_optimizer_instance_id: int,
    ):
        # M1 ── wrap _Adam0 so DistributedOptimizer's assertion passes ─────────
        shim = _Adam0Shim.from_adam0(optimizer)
        super().__init__(
            shim,
            config,
            grad_scaler,
            init_state_fn,
            model_chunks=model_chunks,
            per_model_buffers=per_model_buffers,
            data_parallel_group=data_parallel_group,
            data_parallel_group_gloo=data_parallel_group_gloo,
            data_parallel_group_idx=data_parallel_group_idx,
            distributed_optimizer_instance_id=distributed_optimizer_instance_id,
        )
        # Build shard-param → Adam0 hyperparameter-group lookup.
        # MCore's _get_param_groups_and_buffers merges all params into one flat
        # group without Adam0-specific fields (is_vector, n_attention_heads).
        # We therefore derive Adam0 metadata directly from build_adam0_param_groups
        # (keyed on model param id), then map shard params via the
        # model_fp32_groups / model_float16_groups ↔ shard_* correspondence that
        # _build_model_and_main_param_groups sets up after super().__init__().
        from megatron.bridge.training.custom_optim.adam0 import build_adam0_param_groups
        from megatron.bridge.training.custom_optim.chunk_view import ModelChunksView

        adam0_groups = build_adam0_param_groups(ModelChunksView(model_chunks))
        _model_to_adam0_meta: dict[int, dict] = {
            id(p): g
            for g in adam0_groups
            for p in g["params"]
        }
        self._shard_to_optgroup: dict[int, dict] = {}
        for model_groups, shard_groups in [
            (self.model_fp32_groups,    self.shard_fp32_groups),
            (self.model_float16_groups, self.shard_fp32_from_float16_groups),
        ]:
            for model_group, shard_group in zip(model_groups, shard_groups):
                for mp, sp in zip(model_group, shard_group):
                    if id(mp) in _model_to_adam0_meta:
                        self._shard_to_optgroup[id(sp)] = _model_to_adam0_meta[id(mp)]

        # Store static Adam0 hyperparameters from the raw optimizer defaults.
        # These are NOT in _shard_to_optgroup (which only carries structural
        # metadata: n_attention_heads, is_vector).  lr is intentionally excluded
        # here: it is read from self.optimizer.param_groups each step so that
        # LR-scheduler updates are reflected correctly.
        self._adam0_beta1: float = optimizer.defaults.get('beta1', 0.9)
        self._adam0_eps: float   = optimizer.defaults.get('eps', 1e-8)
        self._adam0_wd: float    = optimizer.defaults.get('weight_decay', 0.0)
        self._adam0_init_lr: float = optimizer.defaults.get('lr', 1e-3)

    # ── M2: EMA fold ──────────────────────────────────────────────────────────

    def _copy_model_grads_to_main_grads(self) -> None:
        """Fold new reduced gradient shard into running EMA.

        Called by prepare_grads() after reduce-scatter.  At this point
        param.main_grad[shard_range] holds the DP-averaged new gradient.

          shard_param.grad = beta1 * shard_param.grad + new_shard_grad

        First step (shard_param.grad is None): plain assignment, no decay.
        """
        if self.is_stub_optimizer or self.ddp_config.use_megatron_fsdp:
            return

        def fold_ema(model_groups, shard_main_groups) -> None:
            for model_group, shard_main_group in zip(model_groups, shard_main_groups):
                for model_param, shard_main_param in zip(model_group, shard_main_group):
                    param_range_map = self._get_model_param_range_map(model_param)
                    param_range     = param_range_map["param"]
                    assert param_range.size == shard_main_param.nelement()

                    new_grad = (
                        model_param.main_grad
                        .view(-1)[param_range.start : param_range.end]
                        .float()
                        .reshape(shard_main_param.shape)
                    )
                    beta1 = self._shard_to_optgroup.get(id(shard_main_param), {}).get("beta1", self._adam0_beta1)

                    if shard_main_param.grad is not None:
                        shard_main_param.grad.data.mul_(beta1).add_(new_grad)
                    else:
                        shard_main_param.grad = new_grad.clone()

        fold_ema(self.model_fp32_groups,      self.shard_fp32_groups)
        fold_ema(self.model_float16_groups,   self.shard_fp32_from_float16_groups)

    # ── M3: preserve EMA through zero_grad ───────────────────────────────────

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Zero model-side accumulation buffers; leave shard grads (EMA) intact.

        model_float16_groups  — bf16 model params: clear grad for next backward
        model_fp32_groups     — fp32 model params: clear grad for next backward
        shard_float16_groups  — unused (comment in base class says "grad empty")
        shard_fp32_groups          } carry the Adam0 EMA — must NOT be zeroed
        shard_fp32_from_float16_groups }
        """
        if self.is_stub_optimizer:
            return
        if self.ddp_config.use_megatron_fsdp:
            for model_chunk in self.model_chunks:
                model_chunk.zero_grad_buffer()
            return
        for groups in [
            self.model_float16_groups,
            self.model_fp32_groups,
            self.shard_float16_groups,
        ]:
            for group in groups:
                _zero_grad_group_helper(group, set_to_none)

    # ── M4: Adam0-aware step ──────────────────────────────────────────────────

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Apply Adam0 update on shards, copy back to model params, all-gather.

        start_param_sync is called unconditionally; the bucket-group's
        implementation reads ddp_config.overlap_param_gather and chooses sync vs
        async dispatch internally.  Skipping the call when overlap_param_gather=True
        would leave no handle for the forward pre-hook to wait on, and the next
        iteration would consume stale (un-gathered) sharded params.
        """
        if not self.is_stub_optimizer:
            self._adam0_step()
            self._copy_main_params_to_model_params()

        for model_chunk in self.model_chunks:
            model_chunk.start_param_sync()

        return True

    @torch.no_grad()
    def _adam0_step(self) -> None:
        self._adam0_update_groups(self.model_fp32_groups,    self.shard_fp32_groups)
        self._adam0_update_groups(self.model_float16_groups, self.shard_fp32_from_float16_groups)

    # ── Checkpoint: save/restore EMA from shard .grad ────────────────────────

    def state_dict(self) -> dict:
        """Return optimizer state as a shard-indexed checkpoint dict.

        PyTorch's Optimizer.state_dict() cannot be used here because step
        counters live in self.optimizer.state[shard_param] but the shim's
        param_groups reference model params — the two sets are disjoint.
        We therefore iterate shard_fp32_groups / shard_fp32_from_float16_groups
        directly and build both the step-counter list and the EMA list in the
        same positional order so they can be restored by load_state_dict.

        Format::
            {
              'adam0_ema':   {'fp32':    [[tensor|None, ...], ...],
                              'float16': [[tensor|None, ...], ...]},
              'step_state':  {'fp32':    [[{'step': int}, ...], ...],
                              'float16': [[{'step': int}, ...], ...]},
            }
        """
        if self.is_stub_optimizer:
            return {}

        def _collect(shard_groups):
            ema_out, step_out = [], []
            for group in shard_groups:
                g_ema, g_step = [], []
                for sp in group:
                    g_ema.append(
                        sp.grad.detach().clone().cpu() if sp.grad is not None else None
                    )
                    g_step.append({'step': self.optimizer.state.get(sp, {}).get('step', 0)})
                ema_out.append(g_ema)
                step_out.append(g_step)
            return ema_out, step_out

        fp32_ema, fp32_steps = _collect(self.shard_fp32_groups)
        f16_ema,  f16_steps  = _collect(self.shard_fp32_from_float16_groups)
        return {
            'adam0_ema':  {'fp32': fp32_ema,  'float16': f16_ema},
            'step_state': {'fp32': fp32_steps, 'float16': f16_steps},
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore step counters and EMA tensors from a checkpoint.

        Iterates shard groups in the same positional order used by state_dict().
        Missing keys ('adam0_ema', 'step_state') are handled gracefully so
        old checkpoints that predate checkpoint support load without error.
        """
        if self.is_stub_optimizer:
            return

        ema        = state_dict.get('adam0_ema',  None)
        step_state = state_dict.get('step_state', None)

        def _restore_steps(shard_groups, group_steps_list):
            for group, group_steps in zip(shard_groups, group_steps_list):
                for param, param_step in zip(group, group_steps):
                    self.optimizer.state.setdefault(param, {})['step'] = (
                        param_step.get('step', 0)
                    )

        def _restore_ema(shard_groups, group_emas_list):
            for group, group_emas in zip(shard_groups, group_emas_list):
                for param, saved_ema in zip(group, group_emas):
                    if saved_ema is None:
                        continue
                    t = saved_ema.to(dtype=param.data.dtype, device=param.data.device)
                    if param.grad is not None:
                        param.grad.data.copy_(t)
                    else:
                        param.grad = t.clone()

        if step_state is not None:
            _restore_steps(self.shard_fp32_groups,
                           step_state.get('fp32', []))
            _restore_steps(self.shard_fp32_from_float16_groups,
                           step_state.get('float16', []))

        if ema is not None:
            _restore_ema(self.shard_fp32_groups,
                         ema.get('fp32', []))
            _restore_ema(self.shard_fp32_from_float16_groups,
                         ema.get('float16', []))

    def sharded_state_dict(self, *args, **kwargs):
        """Distributed-checkpoint format is not yet supported for Adam0 FSDP.

        MCore's DistributedOptimizer.sharded_state_dict offers 4+ sharding
        formats (`dp_reshardable`, `fully_reshardable`, `fully_sharded_model_space`,
        `fsdp_dtensor`), each requiring careful integration with the Adam0
        EMA-in-shard-grad layout.  The positional state_dict() this class
        already provides supports resume within the same DP/TP/PP layout; for
        layout changes (resharding), see item #4 in docs/ADAM0_INTEGRATION.md.
        """
        raise NotImplementedError(
            "Adam0DistributedOptimizer does not yet support MCore distributed-checkpoint "
            "format. Use state_dict()/load_state_dict() with a matching DP/TP/PP "
            "layout; see docs/ADAM0_INTEGRATION.md item #4 for the implementation "
            "path."
        )

    @torch.no_grad()
    def _adam0_update_groups(self, model_groups, shard_groups) -> None:
        # Build shard_param → param_group lookup once per call so we can read
        # the LR that the scheduler has already written into param_groups['lr'].
        _sp_to_pg: dict[int, dict] = {
            id(p): pg
            for pg in self.optimizer.param_groups
            for p in pg['params']
        }
        for model_group, shard_group in zip(model_groups, shard_groups):
            last_weight_d_out_local: int | None = None
            for model_param, shard_param in zip(model_group, shard_group):
                if shard_param.grad is None:
                    continue

                # Structural metadata (n_attention_heads, is_vector) and optional per-group
                # overrides from Adam0 groups.  In real training, build_adam0_param_groups
                # does NOT add lr/beta1/eps/weight_decay to these dicts, so og.get() falls
                # back to the stored defaults.  In unit tests the mock injects full group
                # dicts (including beta1), so per-group overrides are honoured.
                og      = self._shard_to_optgroup.get(id(shard_param), {})
                n_heads = og.get("n_attention_heads", 1)
                is_vec  = og.get("is_vector", False)
                beta1   = og.get("beta1",        self._adam0_beta1)
                eps     = og.get("eps",          self._adam0_eps)
                wd      = og.get("weight_decay", self._adam0_wd)

                # lr: read from optimizer.param_groups so LR-scheduler updates are
                # reflected.  Falls back to the stored init lr if the shard param
                # is not in param_groups (e.g. in unit-test mocks without real sharding).
                pg  = _sp_to_pg.get(id(shard_param))
                lr  = pg['lr'] if pg is not None else og.get("lr", self._adam0_init_lr)

                state = self.optimizer.state.setdefault(shard_param, {})
                state["step"] = state.get("step", 0) + 1
                step = state["step"]

                if wd != 0:
                    shard_param.data.mul_(1 - lr * wd)

                if model_param.ndim > 1 or is_vec:
                    d_out_global = model_param.shape[0]
                    d_in         = model_param.numel() // d_out_global
                    # Trim any gradient-buffer alignment padding so numel is
                    # divisible by d_in before reshaping to [d_out_local, d_in].
                    n_valid     = (shard_param.grad.numel() // d_in) * d_in
                    g_shard     = shard_param.grad.view(-1)[:n_valid]
                    p_shard     = shard_param.data.view(-1)[:n_valid]
                    d_out_local = n_valid // d_in
                    # Remember the trimmed d_out_local so a following bias param
                    # (which is paired with this weight) inherits the same size.
                    last_weight_d_out_local = d_out_local
                    _adam0_step_2d(p_shard, g_shard, model_param, n_heads, lr, beta1, eps, step)
                else:
                    # Trim 1D shard to match the paired weight's d_out_local
                    # (strips MCore bucket-alignment padding).
                    n_valid_1d = (
                        last_weight_d_out_local
                        if last_weight_d_out_local is not None
                        else shard_param.grad.numel()
                    )
                    g_1d = shard_param.grad.view(-1)[:n_valid_1d]
                    p_1d = shard_param.data.view(-1)[:n_valid_1d]
                    _adam0_step_1d(
                        p_1d, g_1d,
                        model_param.numel(), n_heads, lr, beta1, eps, step,
                    )
