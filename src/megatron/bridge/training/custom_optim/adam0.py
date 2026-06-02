'''
    This module contains the final version of the vanilla "Stateless Adam" optimizer. 
    While the performance of this optimizer matches that of AdamW, the best learning rate doesn't match to that of AdamW.
    This compatibility will be addressed in another variant of this optimizer.
'''

import copy
import torch
from typing import Literal
from .grouping import group_parameters_llm_2d1d_only

from megatron.core.optimizer import FP32Optimizer
from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params

def build_adam0_param_groups(model, verbose: bool = False):
    raw_groups = group_parameters_llm_2d1d_only(
        model,
        verbose=verbose,
        allow_fallback_for_unsupported=False,
    )

    param_groups = []
    for group in raw_groups:
        g = dict(group)
        rule = g.pop("rule").lower()

        if rule == "fallback":
            raise ValueError("adam0 v1 does not allow fallback groups")

        if rule == "adam0":
            g.setdefault("n_attention_heads", 1)

        elif rule == "adam0_att":
            if "n_attention_heads" not in g:
                raise ValueError("adam0_att group is missing n_attention_heads")

        else:
            raise ValueError(f"Unknown Adam0 rule: {rule}")

        g.setdefault("is_decoupled_lr", False)
        g.setdefault("is_expert_parallel", False)
        g.setdefault("lr_mult", 1.0)
        g.setdefault("wd_mult", 1.0)
        param_groups.append(g)

    return param_groups

class _Adam0(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, beta1=0.9, eps=1e-8, weight_decay=0, n_attention_heads=None, is_vector=False):
        defaults = dict(
            lr=lr, beta1=beta1, eps=eps, weight_decay=weight_decay,
            n_attention_heads=n_attention_heads, is_vector=is_vector
        )
        assert n_attention_heads != None 
        super().__init__(params, defaults)

    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = False):
        # decaying gradients instead of zeroing them
        self.decay_grad()

    @torch.no_grad()
    def decay_grad(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError("This optimizer does not support sparse gradients")
                grad.mul_(group['beta1'])  # decay the gradient by beta1
    
    @torch.no_grad()
    def compute_attention_variance_vectorized_efficient(self, m, beta, n_attention_heads):
        d_out, d_in = m.shape
        head_dim = d_out // n_attention_heads
        m_heads = m.view(n_attention_heads, head_dim, d_in)           # [H, Hd, Din]
        m_sq = m_heads * m_heads                            # [H, Hd, Din]
        row = m_sq.sum(dim=2, keepdim=True)                 # [H, Hd, 1]
        col = m_sq.sum(dim=1, keepdim=True)                 # [H, 1, Din]
        total = torch.sum(row, dim=1, keepdim=True)         # [H, 1, 1]
        v = row * ((1+beta)/(1-beta)/total) * col
        return v.view(d_out, d_in)


    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1 = group['beta1']
            weight_decay = group['weight_decay']
            lr = group['lr']
            eps = group['eps']
            n_attention_heads = group['n_attention_heads']
            is_vector = group['is_vector']
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError("This optimizer does not support sparse gradients")

                state = self.state[p]

                # Initialize state
                if not 'step' in state:
                    state['step'] = 0

                step = state['step'] = state['step'] + 1  # increment in-place

                if weight_decay != 0:
                    p.data.mul_(1 - lr * weight_decay)
                
                if grad.ndim > 1 or is_vector:           # if grad is assocaited with the linear layer's weights
                    self.weights_m = grad
                    self.update_weights(p, lr, beta1, eps, step, n_attention_heads, is_vector=is_vector)
                else:                       # if grad is associated with the linear layer's bias
                    self.update_biases(p, lr, beta1, eps, step, n_attention_heads, is_vector=is_vector)

        return loss

    @torch.no_grad()
    def update_weights(self, p, lr, beta1, eps, step, n_attention_heads, is_vector):
        if is_vector:
            m = p.grad.data[None, :] / (1 - beta1 ** step)
        else:
            m = p.grad.data / (1 - beta1 ** step)
        # Reshape into [n_attention_heads, d1, head_dim] without copying
        variance_map = self.compute_attention_variance_vectorized_efficient(m, beta1, n_attention_heads)
        denom = variance_map.sqrt() + eps
        if is_vector:
            p.data.addcdiv_(m[0], denom[0], value=-lr)
        else:
            p.data.addcdiv_(m, denom, value=-lr)  # no need to divide by beta1_sq

    @torch.no_grad()
    def update_biases(self, p, lr, beta1, eps, step, n_attention_heads, is_vector):
        if is_vector:
            raise NotImplementedError("Layer norm biases are not implemented")
        m = p.grad.data[:, None] / (1 - beta1 ** step)
        variance_map = self.compute_attention_variance_vectorized_efficient(m, beta1, n_attention_heads)
        denom = variance_map.sqrt() + eps        
        p.data.addcdiv_(m[:, 0], denom[:, 0], value=-lr)


class Adam0FP32Optimizer(FP32Optimizer):
    """FP32Optimizer that achieves zero extra optimizer state for Adam0.

    Translation of standalone _Adam0's zero_grad trick to MCore DDP:

      Standalone _Adam0:
        zero_grad()  → param.grad  *= beta1       (decay in-place)
        backward()   → param.grad  += new_grad    (PyTorch accumulates)
        step()       → uses param.grad  = EMA

      MCore DDP (this class):
        zero_grad_buffer() → param.main_grad *= beta1    (decay in-place)
        backward()         → DDP hook: main_grad += new_grad
        prepare_grads()    → param.grad = param.main_grad  (reference, no copy)
        step()             → uses param.grad = EMA

    param.main_grad is the DDP gradient bucket that already exists — no extra tensor
    is allocated.  The optimizer state dict (_Adam0.state) holds only a step counter.
    """

    def zero_grad_buffer(self, model_chunks: list) -> None:
        """Decay main_grad by beta1 instead of zeroing — this is the EMA decay step.

        Called by train.py in place of model_chunk.zero_grad_buffer().  After this,
        DDP's backward post-hook adds the fresh gradient on top:
            main_grad = beta1 * prev_main_grad + new_grad  →  EMA
        """
        adam0_beta1 = {
            id(p): g['beta1']
            for g in self.optimizer.param_groups
            for p in g['params']
        }

        chunks = model_chunks if isinstance(model_chunks, list) else [model_chunks]
        for chunk in chunks:
            for param in chunk.parameters():
                if not hasattr(param, 'main_grad'):
                    continue
                # Reset so the backward hook adds the fresh gradient to main_grad.
                if hasattr(param, 'grad_added_to_main_grad'):
                    param.grad_added_to_main_grad = False
                if id(param) in adam0_beta1:
                    param.main_grad.mul_(adam0_beta1[id(param)])
                else:
                    param.main_grad.zero_()

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear param.grad so autograd allocates a fresh gradient tensor each backward.

        Without this, if param.grad aliases main_grad from the previous prepare_grads(),
        autograd would accumulate the new gradient directly into main_grad — which has
        already been correctly decayed by zero_grad_buffer().  That double-accumulation
        would then cause DDP's post-hook to add param.grad (= main_grad) to main_grad
        again, doubling the gradient.  Setting param.grad = None avoids this.
        """
        if self.is_stub_optimizer:
            return
        for group in self.optimizer.param_groups:
            for param in group['params']:
                param.grad = None

    def prepare_grads(self) -> bool:
        """Alias param.grad to param.main_grad — which now holds the EMA.

        At this point backward() has already run, so:
            main_grad = beta1 * prev_main_grad + new_grad  (via decay + DDP hook)
        We just expose it as param.grad for clip_grad_norm() and _Adam0.step().
        This is identical to FP32Optimizer.prepare_grads() — no extra allocation.
        """
        if self.is_stub_optimizer:
            return False
        for group in self.optimizer.param_groups:
            for param in group['params']:
                if hasattr(param, 'main_grad'):
                    param.grad = param.main_grad
        return False

    def state_dict(self) -> dict:
        """Return inner optimizer state dict augmented with EMA tensors.

        The EMA lives in param.main_grad (not in optimizer.state), so we add
        an 'adam0_ema' key — a list-of-lists mirroring param_groups structure —
        alongside the standard PyTorch state dict (step counters only).
        """
        if self.is_stub_optimizer:
            return {}
        sd = self.optimizer.state_dict()
        ema = [
            [
                param.main_grad.detach().clone().cpu()
                if hasattr(param, 'main_grad') and param.main_grad is not None
                else None
                for param in group['params']
            ]
            for group in self.optimizer.param_groups
        ]
        sd['adam0_ema'] = ema
        return sd

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore inner optimizer state and EMA tensors.

        Pops 'adam0_ema' before passing the remaining dict to the inner
        optimizer so PyTorch's standard load path sees a clean state dict.
        Missing 'adam0_ema' (old checkpoints) is handled gracefully — EMA
        is left at whatever it was (typically zero-init).
        """
        if self.is_stub_optimizer:
            return
        sd = dict(state_dict)
        ema = sd.pop('adam0_ema', None)
        self.optimizer.load_state_dict(sd)
        if ema is None:
            return
        for group, group_emas in zip(self.optimizer.param_groups, ema):
            for param, saved_ema in zip(group['params'], group_emas):
                if saved_ema is None:
                    continue
                t = saved_ema.to(dtype=param.data.dtype, device=param.data.device)
                if hasattr(param, 'main_grad') and param.main_grad is not None:
                    param.main_grad.copy_(t)
                else:
                    param.main_grad = t.clone()

    def sharded_state_dict(self, *args, **kwargs):
        """Distributed checkpoint format is not yet supported for Adam0.

        The inherited FP32Optimizer.sharded_state_dict() would call
        optim_state_to_sharding_state on the result of self.state_dict(),
        but our 'adam0_ema' key lives at the top level (not inside
        state_dict['state'][pid]), so the EMA would be silently dropped.

        Until a proper override is implemented (see ADAM0_INTEGRATION.md item #4),
        callers must use the positional state_dict() / load_state_dict() pair,
        which works within the same DP/TP/PP layout.
        """
        raise NotImplementedError(
            "Adam0FP32Optimizer does not yet support MCore distributed-checkpoint "
            "format. Use state_dict()/load_state_dict() with a matching DP/TP/PP "
            "layout; see docs/ADAM0_INTEGRATION.md item #4 for the implementation "
            "path."
        )


class Adam0Float16Optimizer(Float16OptimizerWithFloat16Params):
    """Float16Optimizer that folds the Adam0 EMA decay into the bf16→fp32 grad copy.

    In the bf16 pipeline, _copy_model_grads_to_main_grads creates a *new* fp32 tensor
    via .float(), so the reference trick used in the fp32 path does not apply.
    Instead we move the EMA decay here:
      fp32_grad = beta1 * fp32_grad + bf16_main_grad.float()
    and zero_grad only clears the bf16 model-param gradient buffers.
    """

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.is_stub_optimizer:
            return
        # Clear bf16 model-param grad buffers — these are temporary backward scratch.
        # Do NOT touch fp32_from_float16_groups: they carry the fp32 EMA state.
        from megatron.core.optimizer.optimizer import _zero_grad_group_helper
        for group in self.float16_groups:
            _zero_grad_group_helper(group, set_to_none)
        for group in self.fp32_from_fp32_groups:
            _zero_grad_group_helper(group, set_to_none)

    def _copy_model_grads_to_main_grads(self) -> None:
        # bf16 params: fold EMA decay into the copy rather than overwriting.
        for group_idx, (model_group, main_group) in enumerate(
            zip(self.float16_groups, self.fp32_from_float16_groups)
        ):
            beta1 = self.optimizer.param_groups[group_idx]['beta1']
            for model_param, main_param in zip(model_group, main_group):
                if hasattr(model_param, 'main_grad'):
                    new_fp32 = model_param.main_grad.float()
                elif model_param.grad is not None:
                    new_fp32 = model_param.grad.float()
                else:
                    model_param.grad = None
                    continue

                if main_param.grad is not None:
                    # EMA update: g_t = beta1 * g_{t-1} + new_grad
                    main_param.grad.data.mul_(beta1).add_(new_fp32)
                else:
                    main_param.grad = new_fp32  # first step, no prior EMA

                model_param.grad = None

        # fp32 params: standard reference assignment (same as base class).
        for model_group in self.fp32_from_fp32_groups:
            for model_param in model_group:
                model_param.grad = model_param.main_grad

    def state_dict(self) -> dict:
        """Return state dict in MCore Float16Optimizer format + adam0_ema.

        MCore's Float16OptimizerWithFloat16Params.sharded_state_dict() calls
        self.state_dict() and expects the keys 'optimizer', 'fp32_from_fp16_params'
        (and optionally 'grad_scaler').  We match that layout and append 'adam0_ema'.

        EMA lives in fp32_from_float16_groups[g][p].grad.  Saved as a
        list-of-lists indexed by (group_idx, param_idx) for stable round-trips.
        """
        if self.is_stub_optimizer:
            return {}
        sd: dict = {}
        sd['optimizer'] = self.optimizer.state_dict()
        grad_scaler = getattr(self, 'grad_scaler', None)
        if grad_scaler:
            sd['grad_scaler'] = grad_scaler.state_dict()
        sd['fp32_from_fp16_params'] = self.fp32_from_float16_groups
        sd['adam0_ema'] = [
            [
                param.grad.detach().clone().cpu() if param.grad is not None else None
                for param in group
            ]
            for group in self.fp32_from_float16_groups
        ]
        return sd

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore inner optimizer state and EMA tensors.

        Handles both the MCore-wrapped format {'optimizer': {...}, ...} produced
        by the current state_dict() and the legacy flat format {'state': ...,
        'param_groups': ...} used in older checkpoints and unit tests.
        Missing 'adam0_ema' (old checkpoints) is handled gracefully.
        """
        if self.is_stub_optimizer:
            return
        sd = dict(state_dict)
        ema = sd.pop('adam0_ema', None)
        # MCore-wrapped format stores the inner optimizer state under 'optimizer'.
        # Fall back to the dict itself for the legacy flat format.
        inner_sd = sd.get('optimizer', sd)
        self.optimizer.load_state_dict(inner_sd)
        if ema is None:
            return
        for group, group_emas in zip(self.fp32_from_float16_groups, ema):
            for param, saved_ema in zip(group, group_emas):
                if saved_ema is None:
                    continue
                t = saved_ema.to(dtype=param.data.dtype, device=param.data.device)
                if param.grad is not None:
                    param.grad.data.copy_(t)
                else:
                    param.grad = t.clone()

    def sharded_state_dict(self, *args, **kwargs):
        """Distributed checkpoint format is not yet supported for Adam0.

        Like Adam0FP32Optimizer, the EMA lives outside state_dict['state']
        (in fp32_from_float16_groups[g][p].grad), so the parent class's
        sharding helper would silently drop it.  See item #4 in
        docs/ADAM0_INTEGRATION.md for the implementation path.
        """
        raise NotImplementedError(
            "Adam0Float16Optimizer does not yet support MCore distributed-checkpoint "
            "format. Use state_dict()/load_state_dict() with a matching DP/TP/PP "
            "layout; see docs/ADAM0_INTEGRATION.md item #4 for the implementation "
            "path."
        )


class AdamW0(torch.optim.Optimizer):
    def __init__(
        self,
        model,
        lr,
        beta1,
        eps,
        weight_decay,
        grouping_verbose=False,
        use_fallback_optim=False,
        fallback_optim_kwargs=None,
    ):
        self.optimizers = []
        self._group_metadata = []
        self._param_to_child = {}
        self._use_fallback_optim = bool(use_fallback_optim)

        if fallback_optim_kwargs is None:
            fallback_optim_kwargs = {}
        if not isinstance(fallback_optim_kwargs, dict):
            raise TypeError("fallback_optim_kwargs must be a dict.")
        self._fallback_optim_kwargs = copy.deepcopy(fallback_optim_kwargs)
        if (not self._use_fallback_optim) and self._fallback_optim_kwargs:
            raise ValueError("fallback_optim_kwargs was provided but use_fallback_optim=False.")

        param_groups = group_parameters_llm_2d1d_only(
            model,
            verbose=grouping_verbose,
            allow_fallback_for_unsupported=self._use_fallback_optim,
        )

        parent_groups = []

        for group in param_groups:
            group_copy = dict(group)
            rule = group_copy.pop("rule").lower()
            params = list(group_copy.pop("params"))
            sync_lr_from_parent = True
            if rule == "fallback":
                sync_lr_from_parent = "lr" not in self._fallback_optim_kwargs

            parent_groups.append({"params": params})

            child = self._create_child_optimizer(
                rule=rule,
                params=params,
                lr=lr,
                beta1=beta1,
                eps=eps,
                weight_decay=weight_decay,
                extra_kwargs=group_copy,
            )

            child_index = len(self.optimizers)
            self.optimizers.append(child)

            metadata = {
                "rule": rule,
                "config": copy.deepcopy(group_copy),
                "child_index": child_index,
                "sync_lr_from_parent": sync_lr_from_parent,
            }

            if child.param_groups:
                child_group = {
                    key: copy.deepcopy(value)
                    for key, value in child.param_groups[0].items()
                    if key != "params"
                }
                if child_group:
                    metadata["child_param_group"] = child_group

            self._group_metadata.append(metadata)

            for param in params:
                self._param_to_child[param] = child_index

        defaults = {
            "lr": lr,
            "beta1": beta1,
            "eps": eps,
            "weight_decay": weight_decay,
        }

        super().__init__(parent_groups, defaults)

        self._build_param_index()

    def _create_child_optimizer(self, rule, params, lr, beta1, eps, weight_decay, extra_kwargs):
        child_kwargs = dict(extra_kwargs)
        if rule == "adam0":
            child_kwargs["n_attention_heads"] = 1
            child_kwargs["lr"] = lr
            child_kwargs["beta1"] = beta1
            child_kwargs["eps"] = eps
            child_kwargs["weight_decay"] = weight_decay
            return _Adam0(params=params, **child_kwargs)
        elif rule == "adam0_att":
            # n_attention_heads already in extra_kwargs from group_parameters_for_llama
            child_kwargs["lr"] = lr
            child_kwargs["beta1"] = beta1
            child_kwargs["eps"] = eps
            child_kwargs["weight_decay"] = weight_decay
            return _Adam0(params=params, **child_kwargs)        # n_attention_heads is included in the child_kwargs
        elif rule == "fallback":
            return self._create_fallback_optimizer(
                params=params,
                lr=lr,
                beta1=beta1,
                eps=eps,
                weight_decay=weight_decay,
            )
        raise ValueError(f"Unknown rule: {rule}")

    def _create_fallback_optimizer(self, params, lr, beta1, eps, weight_decay):
        if not self._use_fallback_optim:
            raise ValueError("Received fallback group but use_fallback_optim=False.")
        kwargs = copy.deepcopy(self._fallback_optim_kwargs)
        if "lr" not in kwargs:
            kwargs["lr"] = lr
        if "betas" not in kwargs:
            kwargs["betas"] = (beta1, 0.99)
        if "eps" not in kwargs:
            kwargs["eps"] = eps
        if "weight_decay" not in kwargs:
            kwargs["weight_decay"] = weight_decay        
        return torch.optim.AdamW(params=params, **kwargs)

    def _build_param_index(self):
        self._param_list = []
        self._param_index = {}

        for group in self.param_groups:
            for param in group["params"]:
                if param not in self._param_index:
                    index = len(self._param_list)
                    self._param_index[param] = index
                    self._param_list.append(param)

    def _sync_parent_state_from_children(self):
        for param in self._param_list:
            child_idx = self._param_to_child.get(param)
            if child_idx is None:
                continue

            child = self.optimizers[child_idx]
            if param in child.state:
                self.state[param] = child.state[param]
            else:
                self.state[param] = {}

    def _sync_children_from_parent(self):
        for param in self._param_list:
            child_idx = self._param_to_child.get(param)
            if child_idx is None:
                continue

            child = self.optimizers[child_idx]
            source_state = self.state.get(param, {})
            target_state = child.state.setdefault(param, {})
            target_state.clear()
            if source_state:
                target_state.update(source_state)

    def _clear_parent_state(self):
        # Parent state is only a transient mirror for serialization/deserialization.
        # Child optimizers remain the source of truth for runtime state.
        self.state.clear()

    def _sync_lr_to_children(self):
        """Sync learning rate from parent param_groups to child optimizers.
        
        When the scheduler updates parent_group['lr'], this method propagates
        the change to the child optimizers. 
        """
        for idx, parent_group in enumerate(self.param_groups):
            if idx >= len(self._group_metadata):
                continue
            
            metadata = self._group_metadata[idx]
            child_idx = metadata["child_index"]
            child = self.optimizers[child_idx]
            
            if not child.param_groups:
                continue
            
            parent_lr = parent_group.get("lr")
            if parent_lr is None:
                continue
            if not metadata.get("sync_lr_from_parent", True):
                continue
                
            child_group = child.param_groups[0]
            child_group["lr"] = parent_lr

    def state_dict(self):
        self._sync_parent_state_from_children()
        try:
            base_state = super().state_dict()
        finally:
            self._clear_parent_state()

        for idx, group in enumerate(base_state["param_groups"]):
            parent_group = self.param_groups[idx]

            if "lr" not in group:
                group["lr"] = parent_group.get("lr", self.defaults.get("lr"))
            
            if "initial_lr" not in group and "initial_lr" in parent_group:
                group["initial_lr"] = parent_group["initial_lr"]

            if "weight_decay" not in group:
                group["weight_decay"] = parent_group.get("weight_decay", self.defaults.get("weight_decay"))

            if "beta1" not in group:
                group["beta1"] = parent_group.get("beta1", self.defaults.get("beta1"))

            if "eps" not in group:
                group["eps"] = parent_group.get("eps", self.defaults.get("eps"))

            metadata = self._group_metadata[idx]
            nsadam_meta = {
                "rule": metadata["rule"],
                "config": copy.deepcopy(metadata.get("config", {})),
                "sync_lr_from_parent": metadata.get("sync_lr_from_parent", True),
            }
            child_pg = metadata.get("child_param_group")
            if child_pg:
                nsadam_meta["child_param_group"] = copy.deepcopy(child_pg)
            group["nsadam_meta"] = nsadam_meta

        return base_state

    def load_state_dict(self, state_dict):
        base_state = copy.deepcopy(state_dict)
        saved_groups = base_state.get("param_groups", [])

        metadata_payloads = []
        for group in saved_groups:
            metadata_payloads.append(group.pop("nsadam_meta", None))

        super().load_state_dict(base_state)
        self._build_param_index()

        if len(metadata_payloads) != len(self.param_groups):
            metadata_payloads.extend([None] * (len(self.param_groups) - len(metadata_payloads)))

        for idx, meta in enumerate(metadata_payloads):
            metadata = self._group_metadata[idx]
            if meta is None:
                meta = {
                    "rule": metadata["rule"],
                    "config": copy.deepcopy(metadata.get("config", {})),
                }
                if "child_param_group" in metadata:
                    meta["child_param_group"] = copy.deepcopy(metadata["child_param_group"])

            meta_rule = meta.get("rule", metadata["rule"])
            if meta_rule != metadata["rule"]:
                raise ValueError(f"Rule mismatch for parameter group {idx}")

            metadata["config"] = copy.deepcopy(meta.get("config", {}))
            metadata["sync_lr_from_parent"] = bool(meta.get("sync_lr_from_parent", True))

            child_pg = meta.get("child_param_group")
            metadata.pop("child_param_group", None)

            child_idx = metadata["child_index"]
            child = self.optimizers[child_idx]
            if child_pg:
                if child.param_groups:
                    target_group = child.param_groups[0]
                    for key, value in child_pg.items():
                        target_group[key] = value
                metadata["child_param_group"] = copy.deepcopy(child_pg)

            self.param_groups[idx]["nsadam_meta"] = copy.deepcopy(meta)

        self._sync_children_from_parent()
        self._sync_lr_to_children()
        self._clear_parent_state()

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._sync_lr_to_children()
        for opt in self.optimizers:
            opt.step()
        return loss

    def zero_grad(self, set_to_none=False):
        for opt in self.optimizers:
            opt.zero_grad()

# Just for the sake of consistency with torch interface, otherwise we don't really implement Adam0 with L2 weight decay
class Adam0(AdamW0):
    pass