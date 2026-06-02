# Adam0 ↔ Megatron-Bridge Integration: Status & Open Items

This note summarises the state of the Adam0 (stateless AdamW) integration into
Megatron-Bridge after debugging the FSDP loss-divergence bug and bringing the
DDP and FSDP curves into agreement.

---

## 1. Adapted code vs reference (`original_*.py`)

### `adam0.py` (DDP path) vs `original_adam0.py`

`_Adam0` and `AdamW0` are **algorithm-equivalent** to the reference. The only
deltas are:

- `zero_grad(set_to_none=False)` accepts the kwarg (ignored) so MCore can call
  it via the standard PyTorch optimizer API.
- New wrapper classes added on top:
  - `Adam0FP32Optimizer(FP32Optimizer)` — FP32 DDP, EMA stored in `param.main_grad`.
  - `Adam0Float16Optimizer(Float16OptimizerWithFloat16Params)` — bf16 DDP, EMA
    stored in `fp32_from_float16_groups[g][p].grad`.
  - `build_adam0_param_groups(...)` — applies grouping rules and adds the MCore
    identifier keys (`is_decoupled_lr`, `is_expert_parallel`, `lr_mult`, `wd_mult`).

The bias path uses **bias-self variance**: `m = bias.grad[:, None]` is treated
as a `[d_out, 1]` matrix and passed through the same per-head variance helper.

### `adam0_fsdp.py` (FSDP path) vs `original_adam0_fsdp.py`

`_Adam0`, `compute_attention_variance_vectorized_efficient`, and `AdamW0` are
**algorithm-equivalent** to the reference. Differences:

- `update_weights` / `update_biases` renamed to `_update_weights` /
  `_update_biases` (Python convention; behaviour unchanged).
- `_update_biases` uses `H_local = d_out_local // head_dim` instead of
  `n_attention_heads`, so it works on row-sharded inputs. When unsharded
  (`d_out_local == d_out_global`) it reduces to the original formula.
- The instrumentation lines in `decay_grad` (the `'sum'` debug write) are
  removed — they were a diagnostic, not part of the algorithm.

The bias path here uses **weight-EMA variance**: `weights_m` (the matching weight
shard's gradient EMA, captured during the preceding 2D step) drives a per-head
column-norm scaling. This **differs** from the DDP bias formula by design — see
"Algorithmic divergences" below.

New code (Megatron integration) layered on top:

| Symbol | Role |
|---|---|
| `_Adam0Shim(AdamW)` | satisfies MCore's `isinstance(opt, (Adam, AdamW))` guard |
| `_adam0_step_2d` / `_adam0_step_1d` | pure functions for shard-level updates |
| `Adam0DistributedOptimizer(DistributedOptimizer)` | M1–M4 milestones: shim init, EMA fold, EMA-preserving zero_grad, step |

---

## 2. Test coverage assessment

| Layer | What is tested | Where | Pass |
|---|---|---|---|
| Standalone `_Adam0` (DDP) ↔ MCore `Adam0FP32Optimizer` | Multi-step update parity, EMA preservation | `test_adam0.py::TestAdam0Parity`, `TestAdam0FP32Optimizer` | ✅ |
| Standalone `_Adam0` (DDP) ↔ MCore `Adam0Float16Optimizer` | bf16 EMA fold, fp32 master, parity | `TestAdam0Float16Optimizer`, `test_bf16_parity` | ✅ |
| Standalone `_Adam0` (FSDP) ↔ `Adam0DistributedOptimizer` (mocked) | 2D weights and 1D biases, MLP and attention, parity over 1/3/5 steps | `test_adam0_fsdp.py::TestAdam0FSDPParity` | ✅ |
| Multi-group with per-group β₁ (FSDP) | `_shard_to_optgroup` correctly routes per-shard β₁; EMA fold uses per-shard β₁ | `TestShardGroupHyperparamLookup`, `TestMultiGroupFSDPParity` | ✅ |
| `is_vector` (1D `[1×N]` vs `[N×1]` reshape) | DDP and FSDP variance formulas are **mathematically equal** (analytically verified and numerically asserted) | `TestIsVectorFSDPParity` | ✅ |
| Tensor parallelism transparency | `cat(rank_0, rank_1) == full_reference` per step; rank independence | `TestTensorParallelAttentionParity`, `TestTensorParallelFSDPParity`, `TestTensorParallelReplicatedParams` | ✅ |
| Checkpoint round-trip | N-steps + save/load + M-steps == N+M steps continuous | `TestAdam0FP32OptimizerCheckpoint`, `TestAdam0Float16OptimizerCheckpoint`, `TestAdam0DistributedOptimizerCheckpoint` | ✅ |
| LR-scheduler propagation | Writes to `optimizer.param_groups[i]['lr']` reach `_adam0_update_groups`; multi-group isolation | `TestLRPropagation`, `TestFSDPLRPropagation` | ✅ |
| Hyperparameter wiring (regression) | `lr` and `weight_decay` from stored defaults are used when `og` lacks those keys | `TestHyperparamFromStoredDefaults` | ✅ |
| Memory footprint | Adam0 has zero tensor optimizer state | `TestMemoryFootprint` | ✅ |
| MCore grouping (linear_qkv, TE, embedding) | Param classification produces correct groups, perfect coverage | `TestMCoreLinearQKVGrouping`, `TestTEParallelClassGrouping`, `TestParamCoverageInvariant`, `TestIdentifierKeys` | ✅ |

**Total**: 162 unit tests across `test_adam0.py` (104) and `test_adam0_fsdp.py` (58).

### Gaps still in the test surface

- ~~DDP ↔ FSDP cross-parity~~ ✅ Done — `TestDDPFSDPBiasParity` (6 tests, after
  bias unification) covers weight+bias parity, and
  `TestDDPFSDPWeightOnlyParity` (12 tests) covers weight-only parity for MLP
  (H=1), attention (H>1), is_vector layer-norm scales, and multi-group
  combinations. Both standalone `_Adam0DDP` and the mock `Adam0DistributedOptimizer`
  produce byte-identical updates across 1–5 steps.
- ~~**No real-distributed test**~~ — covered by
  `test_adam0_fsdp_distributed.py`, which spawns 2 gloo-backend ranks via
  `mp.spawn` and asserts the all_reduce path of
  `compute_attention_variance_vectorized_efficient` matches the full-matrix
  reference for MLP, attention, and is_vector inputs.
- ~~Pipeline-parallelism unit coverage~~ — covered by
  `TestMultiChunkOptimizer` (4 tests) which verifies the grouping, EMA
  preservation, and step path on multi-chunk model lists. End-to-end loss
  convergence under PP=2 still requires a manual 2-GPU run.

---

## 3. Algorithmic unification (DDP ↔ FSDP)

Both paths now use **bias-self variance**: the 1D bias EMA is reshaped to
`[d_out_local, 1]` and fed through the same per-head variance helper as the
weight path. For attention biases (H>1) with whole-head shards the per-head
computation is purely local; for MLP biases (H=1) the helper all_reduces
col/total but the analytical result is `v_i = scale * m_i^2` regardless,
matching DDP bit-for-bit.

Verified by `TestDDPFSDPBiasParity` (6 tests, 1-5 step parity for attention
and MLP weight+bias groups) and `TestAdam0Step1D::test_matches_ddp_path`.

---

## 4. What remains to be implemented

Roughly ordered by priority:

1. ~~Bias path unification.~~ ✅ Done — FSDP now uses the DDP bias-self formula
   via `compute_attention_variance_vectorized_efficient` with the bias EMA
   reshaped as `[d_out_local, 1]`. The paired-weight-EMA dependency is gone;
   `_adam0_step_1d` no longer takes a `weights_m_shard` argument. Covered by
   `TestDDPFSDPBiasParity` (6 tests) and `TestAdam0Step1D` (5 tests).

2. ~~Real-distributed test fixture.~~ ✅ Done — see
   `tests/unit_tests/training/test_adam0_fsdp_distributed.py` (gloo, 2 ranks
   via `mp.spawn`).

3. **MCore distributed checkpoint format.** *Partially addressed.*
   - All three wrappers (`Adam0FP32Optimizer`, `Adam0Float16Optimizer`,
     `Adam0DistributedOptimizer`) now override `sharded_state_dict()` to raise
     a clear `NotImplementedError` rather than silently dropping the EMA via
     the parent class's helper (which only sharded entries under
     `state_dict['state'][pid]` — but our EMA lives at the top level under
     `'adam0_ema'`).
   - **Implementation path** for a future PR:
     1. Restructure `state_dict()` so the EMA is nested under
        `state_dict['state'][param_id]['adam0_ema']`, matching the layout
        `optim_state_to_sharding_state` expects.
     2. For `Adam0FP32Optimizer` / `Adam0Float16Optimizer`: the EMA tensor is
        param-shaped, so a straightforward call to
        `get_param_id_to_sharded_param_map` + `optim_state_to_sharding_state`
        on the restructured dict produces a correct `ShardedTensor` per
        param.
     3. For `Adam0DistributedOptimizer`: pick one of MCore's
        `DistributedOptimizer` sharding formats — `fully_reshardable` is the
        natural fit because Adam0's EMA-in-shard-grad lays out as one tensor
        per model param after a DP gather. Re-use
        `sharded_param_state_fully_reshardable` with custom buffer wiring
        that targets `shard_*_groups[g][p].grad` instead of the standard
        `exp_avg`/`exp_avg_sq`.
     4. `load_state_dict()` already accepts the legacy flat format; the
        sharded path needs an additional branch that detects `ShardedTensor`
        values and unwraps them.
   - Until done, users must save+resume within the same DP/TP/PP layout via
     the existing positional `state_dict()` / `load_state_dict()`.

4. **MoE support.** The grouping currently rejects `block_sparse_moe`/
   `experts*` via `_MOE_RE`. Implementation path:
   1. Add an `adam0_moe` rule in `group_parameters_llm_2d1d_only` that
      collects expert weights into a single 3D group with metadata
      `n_experts`, `n_attention_heads=1`, plus the expert-parallel group id.
   2. In `_Adam0.step` (DDP) and `_adam0_step_2d` (FSDP), reshape 3D expert
      tensors `[n_experts, d_out, d_in]` and compute the variance helper
      per-expert in a vectorised pass (`m.reshape(n_experts * d_out, d_in)`
      with the per-expert head count, then reshape back).
   3. Sharding: experts can be partitioned across an expert-parallel group;
      `_shard_to_optgroup` already supports per-param overrides so the same
      shard lookup mechanism extends, but `n_experts_local` needs to be
      threaded from the EP rank.
   4. ~~Fused-QKV (legacy).~~ ✅ Done — see `TestLegacyFusedQKVOptIn`:
      modules can opt in by setting `module.adam0_n_attention_heads = N`,
      which routes them through the same path as MCore's `linear_qkv`.

5. **PP=2 end-to-end loss convergence.** Unit-level multi-chunk handling is
   covered (`TestMultiChunkOptimizer`, 4 tests) but real PP convergence needs
   a 2-GPU run. Use `RUN=bf16_fsdp_pp2 uv run python -m torch.distributed.run
   --nproc_per_node=2 tutorials/recipes/llama/igli_train.py` and compare loss
   curves against `RUN=bf16_fsdp` (PP=1).

6. ~~Overlapped communication.~~ ✅ Done.
   - `overlap_grad_reduce=True` enabled in `igli_train.py`. The EMA fold in
     `_copy_model_grads_to_main_grads` runs inside `prepare_grads()`, which
     fires *after* `finalize_model_grads()` has already awaited every
     reduce-scatter handle, so the timing is identical to the non-overlapped
     path. Verified by `TestOverlapGradReduceCompat` (5 unit tests).
   - `overlap_param_gather=True` enabled. `step_with_ready_grads` now
     unconditionally calls `model_chunk.start_param_sync()`, letting the
     bucket-group decide sync vs async internally. Verified by
     `TestOverlapParamGatherCompat` (3 unit tests).

7. ~~Tied-weight handling.~~ ✅ Verified — the grouping pipeline de-duplicates
   shared parameters by `id()` in both `seen` (trainable list) and `handled`
   (per-module classification), so a tied `embed_tokens.weight == lm_head.weight`
   appears in exactly one optimizer group and receives exactly one update per
   step. Covered by `TestTiedWeights` (5 tests) including an explicit
   single-update-vs-double-update parity assertion.

8. ~~Checkpoint compatibility for `Adam0Float16Optimizer`.~~ ✅ Done — both the
   wrapped (`{'optimizer': ..., 'fp32_from_fp16_params': ..., 'adam0_ema': ...}`)
   and the legacy flat (`{'state': ..., 'param_groups': ..., 'adam0_ema': ...}`)
   formats are accepted by `load_state_dict`. Covered by 3 new tests in
   `TestAdam0Float16OptimizerCheckpoint` that build a legacy dict explicitly
   (no `'optimizer'` wrapper) and assert both step counter and EMA round-trip,
   plus a parity test that wrapped and legacy formats restore identical state.

---

## 5. Challenges faced & how they were circumvented

### 5.1 `_shard_to_optgroup` was built from a flattened MCore param-group list

After `super().__init__()` the MCore `DistributedOptimizer` calls
`_get_param_groups_and_buffers`, which **collapses all parameter groups into
one flat group** stripped of Adam0-specific keys (`is_vector`,
`n_attention_heads`). Building `_shard_to_optgroup` from
`self.optimizer.param_groups` therefore produced a single bucket where every
param looked like an MLP weight (`n_heads=1`, `is_vector=False`).

**Fix**: derive the lookup directly from
`build_adam0_param_groups(ModelChunksView(model_chunks))`, keyed on **model
param `id`**, then map onto shard params via the
`model_*_groups`/`shard_*_groups` correspondence MCore sets up after
`super().__init__()`.

### 5.2 Hyperparameters silently defaulting (the FSDP-loss bug)

`build_adam0_param_groups` only adds *structural* keys to its group dicts
(`n_attention_heads`, `is_vector`, MCore identifier keys). It does **not** add
`lr`, `beta1`, `eps`, or `weight_decay`. So
`og.get("lr", 1e-3)` always returned `1e-3` regardless of the configured
`3e-4`, and LR scheduling never reached the step function. `weight_decay`
defaulted to `0.0` instead of `0.1`.

**Fix**: store `_adam0_beta1`, `_adam0_eps`, `_adam0_wd`, `_adam0_init_lr` on
the optimizer at `__init__` (from `optimizer.defaults`). In
`_adam0_update_groups`, build a `shard_param → param_group` lookup from
`self.optimizer.param_groups` and read `pg['lr']` (the value the LR scheduler
actually writes to). For `beta1`/`eps`/`wd` use the
`og.get(key, self._adam0_*)` pattern so per-group overrides in unit-test mocks
still win, but real-training group dicts (which lack the key) cleanly fall
back to the captured defaults.

### 5.3 Gradient-buffer alignment padding broke 2D reshapes

MCore pads each shard buffer to a rounded element count for nccl alignment.
Reshaping `shard_param.grad.numel()` to `[d_out_local, d_in]` then crashes
because the count is not a multiple of `d_in`.

**Fix**: trim to a valid prefix before reshaping —
`n_valid = (numel // d_in) * d_in; g.view(-1)[:n_valid].view(d_out_local, d_in)`.

### 5.4 1D bias shards inheriting wrong `d_out_local` from padding

After the trim above, the *next* 1D param (a bias) needs to know the trimmed
`d_out_local` of the immediately-preceding weight, not its own padded shard
size, otherwise the per-head loop walks past the end of the variance map.

**Fix**: track `last_weight_grad_shard.shape[0]` and use it to truncate the
1D param shard before the bias step.

### 5.5 Step counter visible in two places

MCore's optimizer keeps state on `self.optimizer.state[shard_param]`, but the
`_Adam0Shim` is a separate object whose `state` is also queried by
`state_dict()` machinery.

**Fix**: in `_Adam0Shim.from_adam0`, alias `obj.state = adam0.state` so a
write through either object is visible in both.

### 5.6 EMA destroyed by default `zero_grad`

The default `MixedPrecisionOptimizer.zero_grad` clears grads on
`shard_fp32_groups` and `shard_fp32_from_float16_groups` — but those are
exactly the tensors that carry the Adam0 EMA between iterations.

**Fix**: override `zero_grad` to clear only `model_*_groups` (next backward
needs clean accumulation buffers) and `shard_float16_groups` (unused), leaving
`shard_fp32_*` intact.

### 5.7 bf16 path: EMA decay must fold into the fp32 grad copy

`Float16OptimizerWithFloat16Params._copy_model_grads_to_main_grads` allocates
a *new* fp32 tensor via `.float()`. The reference-aliasing trick used in the
fp32 DDP path — set `param.grad = param.main_grad` so backward accumulates
straight into the EMA buffer — does not work because that new fp32 tensor
overwrites the EMA.

**Fix**: in `Adam0Float16Optimizer._copy_model_grads_to_main_grads`,
explicitly compute `main_param.grad.mul_(beta1).add_(new_fp32)` — the EMA fold
is moved from `zero_grad_buffer` (which the fp32 path uses) into the grad-copy
itself.

### 5.8 Disabled overlapped grad-reduce / param-gather

MCore's overlap pipeline triggers callbacks per bucket as reduce-scatter
finishes; the EMA fold needs a single, ordered pass over all
`(model_param, shard_param)` pairs.

**Fix (workaround)**: `igli_train.py` sets
`cfg.ddp.overlap_grad_reduce = False` and
`cfg.ddp.overlap_param_gather = False`. Re-integrating the overlap pipeline
is item #6 in the open-items list.

---

## Summary

After these fixes the FSDP path produces matching loss curves to DDP and to
the AdamW baseline. The integration is functionally complete for dense
transformer pre-training in the four supported configurations
(`fp32_ddp`, `bf16_ddp`, `fp32_fsdp`, `bf16_fsdp`). Remaining work is mostly
around production-grade features (distributed checkpoints, MoE, overlap) and
a real distributed test fixture rather than algorithmic correctness.
