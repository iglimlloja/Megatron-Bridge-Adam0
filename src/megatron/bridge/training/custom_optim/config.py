from dataclasses import dataclass
from megatron.bridge.training.config import OptimizerConfig as BridgeOptimizerConfig

@dataclass
class Adam0OptimizerConfig(BridgeOptimizerConfig):
    optimizer: str = "adam0_custom"
    grouping_verbose: bool = False