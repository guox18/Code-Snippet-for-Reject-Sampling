"""
公共代码模块

包含项目中可复用的核心组件
"""

from .api_agent import SimpleAPIAgent
from .base_judge import BaseJudge, normalize_judge_result
from .checkpoint_manager import CheckpointManager, SimpleCheckpointManager
from .data_processor_adapter import DataProcessorAdapter
from .judge_adapter import JudgeAdapter
from .multiprocess_handler import MultiProcessHandlerWithCheckpoint

__all__ = [
    "SimpleAPIAgent",
    "JudgeAdapter",
    "DataProcessorAdapter",
    "CheckpointManager",
    "SimpleCheckpointManager",
    "MultiProcessHandlerWithCheckpoint",
    "BaseJudge",
    "normalize_judge_result",
]
