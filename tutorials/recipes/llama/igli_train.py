import os
from dataclasses import dataclass

import torch
from megatron.bridge.recipes.llama import llama32_1b_pretrain_config
from megatron.bridge.training.config import OptimizerConfig
from megatron.bridge.training.custom_optim.adam0 import (
    _Adam0,
    Adam0FP32Optimizer,
    Adam0Float16Optimizer,
    build_adam0_param_groups,
)
from megatron.bridge.training.custom_optim.adam0_fsdp import Adam0DistributedOptimizer
from megatron.bridge.training.custom_optim.chunk_view import ModelChunksView
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain


@dataclass(kw_only=True)
class MyOptimizerConfig(OptimizerConfig):
    beta1: float
    eps: float
    weight_decay: float
    optimizer: str = "adam0_custom"

    def provide(self, model_chunks, config_overrides=None, use_gloo_process_groups=True, pg_collection=None):
        chunks = model_chunks if isinstance(model_chunks, list) else [model_chunks]

        if self.use_distributed_optimizer:
            return self._provide_fsdp(chunks, config_overrides, use_gloo_process_groups, pg_collection)

        param_groups = build_adam0_param_groups(ModelChunksView(chunks))
        raw_opt = _Adam0(
            param_groups,
            lr=self.lr,
            beta1=self.beta1,
            eps=self.eps,
            weight_decay=self.weight_decay,
            # n_attention_heads=1 is the fallback default; per-group values
            # from build_adam0_param_groups override this where needed.
            n_attention_heads=1,
        )
        if self.bf16 or self.fp16:
            return Adam0Float16Optimizer(
                raw_opt, self, grad_scaler=None, init_state_fn=lambda opt, cfg: None
            )
        return Adam0FP32Optimizer(raw_opt, self, init_state_fn=lambda opt, cfg: None)

    def _provide_fsdp(self, chunks, config_overrides, use_gloo_process_groups, pg_collection):
        from megatron.core.optimizer import _get_param_groups_and_buffers
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.utils import get_pg_rank, get_pg_size

        process_groups_dict = ProcessGroupCollection.setup_process_groups_for_optimizer(
            pg_collection, chunks, use_gloo_process_groups
        )
        dp_cp_group          = process_groups_dict['dp_cp_group']
        intra_dp_cp_group    = process_groups_dict['intra_dp_cp_group']
        intra_dp_cp_group_gloo = process_groups_dict['intra_dp_cp_group_gloo']
        mp_group             = process_groups_dict['mp_group']
        inter_dist_opt_group = process_groups_dict.get('inter_dist_opt_group')

        model_parallel_rank = get_pg_rank(mp_group)
        if inter_dist_opt_group is not None and get_pg_size(dp_cp_group) > get_pg_size(intra_dp_cp_group):
            distributed_optimizer_instance_id = get_pg_rank(inter_dist_opt_group)
        else:
            distributed_optimizer_instance_id = 0

        # Only need buffers from _get_param_groups_and_buffers; discard the generic
        # MCore param groups (they lack Adam0 metadata like is_vector/n_attention_heads).
        _, buffers = _get_param_groups_and_buffers(
            chunks,
            model_chunk_offset=0,
            config=self,
            config_overrides=config_overrides,
            filter_fn=lambda g: True,
            buffer_name='buffers',
        )

        # Build Adam0-specific param groups so that _adam0_update_groups gets
        # is_vector and n_attention_heads per group, preventing the 1D-before-2D
        # crash when layer-norm params appear before their paired weights.
        adam0_groups = build_adam0_param_groups(ModelChunksView(chunks))
        raw_opt = _Adam0(
            adam0_groups,
            lr=self.lr,
            beta1=self.beta1,
            eps=self.eps,
            weight_decay=self.weight_decay,
            n_attention_heads=1,
        )

        grad_scaler = None
        if self.fp16:
            from megatron.core.optimizer.grad_scaler import DynamicGradScaler
            grad_scaler = DynamicGradScaler(
                initial_scale=self.initial_loss_scale,
                min_scale=self.min_loss_scale,
                growth_factor=2.0,
                backoff_factor=0.5,
                growth_interval=self.loss_scale_window,
                hysteresis=self.hysteresis,
            )

        return Adam0DistributedOptimizer(
            raw_opt,
            self,
            grad_scaler,
            init_state_fn=lambda opt, cfg: None,
            model_chunks=chunks,
            per_model_buffers=buffers,
            data_parallel_group=dp_cp_group,
            data_parallel_group_gloo=intra_dp_cp_group_gloo,
            data_parallel_group_idx=model_parallel_rank,
            distributed_optimizer_instance_id=distributed_optimizer_instance_id,
        )


# ── run selector ─────────────────────────────────────────────────────────────
# Set RUN env-var to one of: fp32_ddp | bf16_ddp | fp32_fsdp | bf16_fsdp |
#                            bf16_fsdp_pp2 | bf16_ddp_pp2 | adamw_bf16 | adamw_fp32
# PP modes require WORLD_SIZE >= pp_size (default pp_size=2).
RUN = os.environ.get("RUN", "bf16_ddp")

_RUN_CONFIGS = {
    "fp32_ddp":      dict(bf16=False, fp16=False, use_distributed_optimizer=False, mixed_precision=None,        pp=1),
    "bf16_ddp":      dict(bf16=True,  fp16=False, use_distributed_optimizer=False, mixed_precision="bf16_mixed", pp=1),
    "fp32_fsdp":     dict(bf16=False, fp16=False, use_distributed_optimizer=True,  mixed_precision=None,        pp=1),
    "bf16_fsdp":     dict(bf16=True,  fp16=False, use_distributed_optimizer=True,  mixed_precision="bf16_mixed", pp=1),
    # Pipeline-parallel smoke modes (require >= pp ranks).
    "bf16_fsdp_pp2": dict(bf16=True,  fp16=False, use_distributed_optimizer=True,  mixed_precision="bf16_mixed", pp=2),
    "bf16_ddp_pp2":  dict(bf16=True,  fp16=False, use_distributed_optimizer=False, mixed_precision="bf16_mixed", pp=2),
    # Vanilla AdamW baselines (MCore fused distributed Adam, no custom optimizer)
    "adamw_bf16":    dict(bf16=True,  fp16=False, use_distributed_optimizer=True,  mixed_precision="bf16_mixed", pp=1),
    "adamw_fp32":    dict(bf16=False, fp16=False, use_distributed_optimizer=True,  mixed_precision=None,        pp=1),
}

_ADAM0_RUNS = {"fp32_ddp", "bf16_ddp", "fp32_fsdp", "bf16_fsdp", "bf16_fsdp_pp2", "bf16_ddp_pp2"}

def main():
    n_gpus = int(os.environ.get("WORLD_SIZE", 1))
    if RUN not in _RUN_CONFIGS:
        raise ValueError(f"Unknown RUN={RUN!r}. Choose from: {list(_RUN_CONFIGS)}")

    rcfg = _RUN_CONFIGS[RUN]
    cfg = llama32_1b_pretrain_config()

    TRAIN_ITERS = 100

    # ── model (small seq for fast iteration) ─────────────────────────────────
    cfg.model.seq_length        = 512
    cfg.dataset.sequence_length = 512

    # ── training schedule ────────────────────────────────────────────────────
    cfg.train.train_iters           = TRAIN_ITERS
    cfg.train.global_batch_size     = 8
    cfg.train.micro_batch_size      = 1
    cfg.scheduler.lr_warmup_iters   = 5
    cfg.scheduler.lr_decay_iters    = TRAIN_ITERS
    cfg.scheduler.lr_decay_style    = "cosine"

    # ── optimizer ────────────────────────────────────────────────────────────
    if RUN in _ADAM0_RUNS:
        cfg.optimizer = MyOptimizerConfig(
            lr=3e-4,
            min_lr=3e-5,
            beta1=0.9,
            eps=1e-8,
            weight_decay=0.1,
            bf16=rcfg['bf16'],
            fp16=rcfg['fp16'],
            use_distributed_optimizer=rcfg['use_distributed_optimizer'],
        )
    else:
        # AdamW baseline: use the default MCore fused distributed Adam that
        # llama32_1b_pretrain_config() already sets up; just override lr/wd to
        # match the Adam0 runs for a fair comparison.
        cfg.optimizer.lr           = 3e-4
        cfg.optimizer.min_lr       = 3e-5
        cfg.optimizer.weight_decay = 0.1
        cfg.optimizer.bf16         = rcfg['bf16']
        cfg.optimizer.fp16         = rcfg['fp16']
        cfg.optimizer.use_distributed_optimizer = True

    # ── precision ────────────────────────────────────────────────────────────
    if rcfg['mixed_precision']:
        cfg.mixed_precision    = rcfg['mixed_precision']
        cfg.model.bf16         = rcfg['bf16']
        cfg.model.params_dtype = torch.bfloat16 if rcfg['bf16'] else torch.float32
    else:
        cfg.mixed_precision    = None
        cfg.model.bf16         = False
        cfg.model.params_dtype = torch.float32

    # ── pipeline parallelism (smoke test for Adam0 with multi-chunk models) ──
    pp = int(rcfg.get('pp', 1))
    if pp > 1:
        cfg.model.pipeline_model_parallel_size = pp
        # llama32_1b has 16 transformer layers — even split across PP=2 ranks.
        # virtual_pipeline_model_parallel_size left at default (None).
        if pp > int(os.environ.get("WORLD_SIZE", 1)):
            raise ValueError(
                f"RUN={RUN!r} requires WORLD_SIZE>={pp}, got {os.environ.get('WORLD_SIZE', 1)}"
            )

    # ── logging ──────────────────────────────────────────────────────────────
    cfg.logger.log_interval              = 1
    cfg.logger.tensorboard_dir           = f"logs/tb_{RUN}_{n_gpus}gpu_eps1e-8"
    cfg.logger.tensorboard_log_interval  = 1

    # ── checkpointing (disabled for this comparison run) ─────────────────────
    cfg.checkpoint.save_interval = 0

    # ── DDP / FSDP routing ───────────────────────────────────────────────────
    # config.py's _validate_and_sync_distributed_optimizer_settings() forces
    # use_distributed_optimizer=True on BOTH cfg.ddp and cfg.optimizer if
    # either is True. The recipe default is cfg.ddp.use_distributed_optimizer=True,
    # so we must explicitly set it False for DDP runs to keep DDP path.
    if not rcfg['use_distributed_optimizer']:
        cfg.ddp.use_distributed_optimizer = False

    # Overlapped grad-reduce IS compatible with Adam0DistributedOptimizer:
    # finalize_model_grads() waits on all reduce-scatter handles before
    # prepare_grads() runs the EMA fold, so the timing is identical to the
    # non-overlapped path. Overlap only changes WHEN reduce-scatter happens
    # (per-bucket during backward vs. one-shot after backward).
    cfg.ddp.overlap_grad_reduce  = True
    # Overlap param-gather: step_with_ready_grads now unconditionally calls
    # start_param_sync (matching upstream MCore behaviour); the bucket layer
    # chooses sync vs async dispatch based on this flag.
    cfg.ddp.overlap_param_gather = True

    # ── misc ─────────────────────────────────────────────────────────────────
    cfg.dataset.num_workers = 0

    pretrain(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
