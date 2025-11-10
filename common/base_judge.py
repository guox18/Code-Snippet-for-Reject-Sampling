"""
Judge 基类 - 定义统一的 Judge 接口

所有 Judge 函数都应该遵循统一的接口规范
"""

from abc import ABC, abstractmethod
from typing import Any, Tuple, Dict


class BaseJudge(ABC):
    """
    Judge 基类，定义统一的接口

    所有 Judge 实现都应该继承此类或遵循相同的接口规范
    """

    @abstractmethod
    def judge(
        self, model_output: str, ground_truth: Any
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        判断模型输出是否正确

        Args:
            model_output: 模型的输出字符串
            ground_truth: Ground truth 数据，可以是任何类型（字符串、字典等）
                         具体类型由 judge 实现决定

        Returns:
            (is_correct, extra_info):
                - is_correct: True 表示正确，False 表示错误
                - extra_info: 包含额外信息的字典（如提取的答案、错误原因等）
        """
        pass


def normalize_judge_result(result: Any) -> Tuple[bool, Dict[str, Any]]:
    """
    标准化 judge 函数的返回值

    支持多种返回格式：
    1. bool: 直接返回正确/错误
    2. (bool, dict): 标准格式
    3. (float, dict): reward 格式，转换为 bool（> 0.5 为正确）
    4. float: 单独的 reward 值

    Args:
        result: judge 函数的原始返回值

    Returns:
        (is_correct, extra_info): 标准化后的结果
    """
    # 情况 1: 直接返回 bool
    if isinstance(result, bool):
        return result, {}

    # 情况 2: 返回元组或列表
    if isinstance(result, (tuple, list)) and len(result) >= 2:
        value, info = result[0], result[1]

        # 如果第一个值是 float (reward)，转换为 bool
        if isinstance(value, (int, float)):
            is_correct = float(value) > 0.5
            return is_correct, info if isinstance(info, dict) else {"reward": value}

        # 如果第一个值是 bool，直接返回
        if isinstance(value, bool):
            return value, info if isinstance(info, dict) else {}

    # 情况 3: 单独的数值 (reward)
    if isinstance(result, (int, float)):
        is_correct = float(result) > 0.5
        return is_correct, {"reward": result}

    # 未知格式，默认返回 False
    print(f"⚠️  无法解析 judge 结果: {type(result)}, 值: {result}")
    return False, {"error": "unknown_format", "raw_result": str(result)}
