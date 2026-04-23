# custom_optim/config.py
from dataclasses import dataclass, field
from megatron.bridge.training.config import OptimizerConfig as BridgeOptimizerConfig

@dataclass
class Adam0OptimizerConfig(BridgeOptimizerConfig):
    optimizer: str = "adam0_meta"
    grouping_verbose: bool = False
    use_fallback_optim: bool = False
    fallback_optim_kwargs: dict = field(default_factory=dict)