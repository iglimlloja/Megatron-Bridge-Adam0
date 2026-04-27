from dataclasses import dataclass

import torch
from megatron.bridge.recipes.llama import llama32_1b_pretrain_config
from megatron.bridge.training.config import OptimizerConfig
from megatron.bridge.training.custom_optim.adam0 import _Adam0, build_adam0_param_groups
from megatron.bridge.training.custom_optim.chunk_view import ModelChunksView
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain
from megatron.core.optimizer import FP32Optimizer


class _Adam0FP32Optimizer(FP32Optimizer):
    """FP32Optimizer that delegates zero_grad to the inner _Adam0.

    FP32Optimizer.zero_grad directly iterates over param_groups and nulls
    gradients, bypassing _Adam0.zero_grad which decays them by beta1.
    That decay is the core mechanism of the stateless-moment algorithm, so
    we must delegate rather than re-implement.
    """

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad()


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
            # n_attention_heads=1 is the fallback default; attention groups
            # produced by build_adam0_param_groups carry their own value
            # which PyTorch merges in per-group, overriding this default.
            n_attention_heads=1,
        )
        return _Adam0FP32Optimizer(raw_opt, self, init_state_fn=lambda opt, cfg: None)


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

    cfg.optimizer = MyOptimizerConfig(
        lr=3e-4,
        min_lr=3e-5,
        beta1 = 0.1, 
        eps = 0.1, 
        weight_decay = 0.1,
        bf16=False,
        fp16=False,
        use_distributed_optimizer=False,
    )
    cfg.mixed_precision = None
    # GPTModelProvider extends TransformerConfig directly (no .transformer_config sub-object).
    # Force fp32 here so FP32Optimizer gets fp32 params and fp32 main_grad buffers.
    cfg.model.bf16 = False
    cfg.model.params_dtype = torch.float32
    cfg.scheduler.lr_warmup_iters = 1
    cfg.scheduler.lr_decay_iters = 10
    cfg.logger.log_interval = 1
    cfg.checkpoint.save_interval = 1000000
    cfg.optimizer.use_distributed_optimizer = False
    cfg.dataset.num_workers = 0
    cfg.model.seq_length = 512
    cfg.dataset.sequence_length = 512

    pretrain(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
