"""
配置管理模块

提供统一的配置管理接口
"""

from .model_config import MODEL_CONFIG, INFERENCE_CONFIG, JUDGE_MODEL_CONFIG

__all__ = ["MODEL_CONFIG", "INFERENCE_CONFIG", "JUDGE_MODEL_CONFIG"]

