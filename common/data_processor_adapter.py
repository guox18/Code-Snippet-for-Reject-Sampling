"""
数据处理器适配器 - 动态加载和适配不同的数据处理函数
"""

import importlib
from typing import Any, Callable, Dict, Tuple


class DataProcessorAdapter:
    """数据处理器适配器，支持动态加载提取 prompt 和 ground_truth 的函数"""

    def __init__(
        self,
        module_name: str,
        prompt_extractor_name: str,
        ground_truth_extractor_name: str,
    ):
        """
        初始化 DataProcessorAdapter

        Args:
            module_name: 数据处理函数所在模块的完整路径（如 "tools.data_extractors"）
            prompt_extractor_name: 提取 prompt 的函数名称（如 "extract_prompt_from_messages"）
            ground_truth_extractor_name: 提取 ground_truth 的函数名称（如 "extract_ground_truth_dict"）
        """
        self.module_name = module_name
        self.prompt_extractor_name = prompt_extractor_name
        self.ground_truth_extractor_name = ground_truth_extractor_name

        self.prompt_extractor = self._load_function(prompt_extractor_name)
        self.ground_truth_extractor = self._load_function(ground_truth_extractor_name)

    def _load_function(self, function_name: str) -> Callable:
        """动态加载函数"""
        try:
            module = importlib.import_module(self.module_name)
            func = getattr(module, function_name)
            return func
        except ImportError as e:
            raise ImportError(f"无法导入模块 '{self.module_name}': {e}")
        except AttributeError as e:
            raise AttributeError(
                f"模块 '{self.module_name}' 中没有函数 '{function_name}': {e}"
            )

    def extract_prompt(self, item: Dict[str, Any]) -> str:
        """
        从输入数据中提取 prompt

        Args:
            item: 输入数据项

        Returns:
            提取的 prompt 字符串
        """
        try:
            return self.prompt_extractor(item)
        except Exception as e:
            raise ValueError(f"提取 prompt 失败: {e}")

    def extract_ground_truth(self, item: Dict[str, Any]) -> Any:
        """
        从输入数据中提取 ground_truth

        Args:
            item: 输入数据项

        Returns:
            提取的 ground_truth（类型取决于具体的提取函数）
        """
        try:
            return self.ground_truth_extractor(item)
        except Exception as e:
            raise ValueError(f"提取 ground_truth 失败: {e}")

    def extract_all(self, item: Dict[str, Any]) -> Tuple[str, Any]:
        """
        一次性提取 prompt 和 ground_truth

        Args:
            item: 输入数据项

        Returns:
            (prompt, ground_truth) 元组
        """
        prompt = self.extract_prompt(item)
        ground_truth = self.extract_ground_truth(item)
        return prompt, ground_truth

    def __repr__(self) -> str:
        return (
            f"DataProcessorAdapter(\n"
            f"  module='{self.module_name}',\n"
            f"  prompt_extractor='{self.prompt_extractor_name}',\n"
            f"  ground_truth_extractor='{self.ground_truth_extractor_name}'\n"
            f")"
        )
