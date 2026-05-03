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
from megatron.bridge.training.custom_optim.chunk_view import ModelChunksView
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain


@dataclass(kw_only=True)
class MyOptimizerConfig(OptimizerConfig):
    beta1: float
    eps: float
    weight_decay: float
    optimizer: str = "adam0_custom"

    def provide(self, model_chunks, **_kwargs):
        chunks = model_chunks if isinstance(model_chunks, list) else [model_chunks]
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


def main():
    cfg = llama32_1b_pretrain_config()

    # cfg.model.num_layers = 2
    # cfg.model.hidden_size = 256
    # cfg.model.num_attention_heads = 4
    # cfg.model.ffn_hidden_size = 1024
    # cfg.model.seq_length = 512
    # cfg.dataset.sequence_length = 512

    cfg.train.train_iters = 10
    cfg.scheduler.lr_warmup_iters = 2

    cfg.train.global_batch_size = 8
    cfg.train.micro_batch_size = 1

    USE_BF16 = True  # flip to True to test bf16 path

    cfg.optimizer = MyOptimizerConfig(
        lr=3e-4,
        min_lr=3e-5,
        beta1=0.9,
        eps=0.001,
        weight_decay=0.1,
        bf16=USE_BF16,
        fp16=False,
        use_distributed_optimizer=False,
    )

    if USE_BF16:
        cfg.mixed_precision = "bf16_mixed"
        cfg.model.bf16 = True
        cfg.model.params_dtype = torch.bfloat16
    else:
        cfg.mixed_precision = None
        cfg.model.bf16 = False
        cfg.model.params_dtype = torch.float32

    cfg.scheduler.lr_warmup_iters = 1
    cfg.scheduler.lr_decay_iters = 10
    cfg.logger.log_interval = 1
    cfg.checkpoint.save_interval = 0
    cfg.optimizer.use_distributed_optimizer = False
    cfg.dataset.num_workers = 0
    cfg.model.seq_length = 512
    cfg.dataset.sequence_length = 512

    pretrain(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
