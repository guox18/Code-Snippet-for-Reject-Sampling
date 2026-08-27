"""
Judge Adapter - 动态加载和适配不同的 Judge 函数
"""

import importlib
from typing import Any, Callable, Dict, Tuple

from .base_judge import normalize_judge_result


class JudgeAdapter:
    """Judge 函数适配器，支持动态加载和适配不同签名的 judge 函数"""

    def __init__(self, module_name: str, function_name: str):
        """
        初始化 JudgeAdapter

        Args:
            module_name: judge 函数所在模块的完整路径（如 "judge.llm_judge_snippet"）
            function_name: judge 函数名称（如 "llm_as_judge_function"）
        """
        self.module_name = module_name
        self.function_name = function_name
        self.judge_fn = self._load_judge_function()

    def _load_judge_function(self) -> Callable:
        """动态加载 judge 函数"""
        try:
            module = importlib.import_module(self.module_name)
            judge_fn = getattr(module, self.function_name)
            print(f"✅ 成功加载 judge 函数: {self.module_name}.{self.function_name}")
            return judge_fn
        except ImportError as e:
            raise ImportError(f"无法导入模块 '{self.module_name}': {e}")
        except AttributeError as e:
            raise AttributeError(
                f"模块 '{self.module_name}' 中没有函数 '{self.function_name}': {e}"
            )

    def judge(self, model_output: str, ground_truth: Any) -> bool:
        """
        调用 judge 函数判断模型输出是否正确

        支持多种 judge 函数签名和返回值格式，自动适配

        Args:
            model_output: 模型的输出字符串
            ground_truth: 参考答案/ground truth（类型由具体 judge 决定）

        Returns:
            bool: True 表示正确，False 表示错误
        """
        try:
            result = self.judge_fn(model_output, ground_truth)
            is_correct, _ = normalize_judge_result(result)
            return is_correct

        except Exception as e:
            print(f"⚠️  judge 函数执行出错: {e}")
            return False

    def judge_with_info(
        self, model_output: str, ground_truth: Any
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        调用 judge 函数并返回完整信息

        Args:
            model_output: 模型的输出字符串
            ground_truth: 参考答案/ground truth

        Returns:
            (is_correct, extra_info): 判断结果和额外信息
        """
        try:
            result = self.judge_fn(model_output, ground_truth)
            return normalize_judge_result(result)

        except Exception as e:
            print(f"⚠️  judge 函数执行出错: {e}")
            return False, {"error": str(e)}
