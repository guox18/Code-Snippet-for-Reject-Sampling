"""
选择题答案验证模块

使用 \\boxed{} 解析模型输出，验证答案是否正确

统一接口：支持字符串或字典格式的 ground_truth
"""

import sys
import os
from typing import Any, Tuple, Dict

# 添加父目录到 path 以便导入
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tools.utils import grade_answer_verl, extract_answer
from common.base_judge import BaseJudge


class MCQVerifier(BaseJudge):
    """选择题验证器 - 实现统一的 Judge 接口"""

    def judge(
        self, model_output: str, ground_truth: Any
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        验证选择题答案是否正确

        Args:
            model_output: 模型的输出字符串（可能包含 \\boxed{答案}）
            ground_truth: 正确答案，支持两种格式：
                - 字符串: "E", "A" 等
                - 字典: {"gold_target": "E", ...}

        Returns:
            (is_correct, extra_info):
                - is_correct: True 表示正确，False 表示错误
                - extra_info: 包含解析详情的字典
        """
        # 规范化 ground_truth：提取答案字符串
        if isinstance(ground_truth, dict):
            # 如果是字典，尝试提取 gold_target 或 answer 字段
            answer = ground_truth.get("gold_target") or ground_truth.get("answer")
            if answer is None:
                return False, {
                    "error": "invalid_ground_truth",
                    "reason": "字典格式的 ground_truth 必须包含 'gold_target' 或 'answer' 字段",
                }
        elif isinstance(ground_truth, str):
            answer = ground_truth
        else:
            return False, {
                "error": "invalid_ground_truth",
                "reason": f"不支持的 ground_truth 类型: {type(ground_truth)}",
            }

        # 验证答案
        is_correct = grade_answer_verl(model_output, answer)

        return is_correct, {
            "extracted_answer": extract_answer(model_output),
            "ground_truth": answer,
            "is_match": is_correct,
        }


# 为了向后兼容，保留原有函数（但使用新的实现）
def verify_mcq_answer(
    model_output: str, ground_truth_answer: Any
) -> Tuple[bool, Dict[str, Any]]:
    """
    验证选择题答案是否正确（向后兼容函数）

    Args:
        model_output: 模型的输出字符串（可能包含 \\boxed{答案}）
        ground_truth_answer: 正确答案，支持字符串或字典格式

    Returns:
        (is_correct, extra_info):
            - is_correct: True 表示正确，False 表示错误
            - extra_info: 包含解析详情的字典
    """
    verifier = MCQVerifier()
    
    return verifier.judge(model_output, ground_truth_answer)

def test():
    response = "</think>The answer is B</think> \\boxed{B}"
    ground_truth = "B"
    is_correct, info = verify_mcq_answer(response, ground_truth)
    print(f"输入: {response}")
    print(f"结果: is_correct={is_correct}, info={info}")

    response = "</think>The answer is C</think> \\boxed{C}"
    ground_truth = "B"
    is_correct, info = verify_mcq_answer(response, ground_truth)
    print(f"输入: {response}")
    print(f"结果: is_correct={is_correct}, info={info}")

    response = "</think>The answer is B</think> \\boxed{\\text{B}}"
    ground_truth = "B"
    is_correct, info = verify_mcq_answer(response, ground_truth)
    print(f"输入: {response}")
    print(f"结果: is_correct={is_correct}, info={info}")

    response = "</think>The answer is B</think> \\boxed{\\text{B}}"
    ground_truth = "B"
    is_correct, info = verify_mcq_answer(response, ground_truth)
    print(f"输入: {response}")
    print(f"结果: is_correct={is_correct}, info={info}")

    response = "</think>The answer is B</think> \\boxed{\text{B}}"
    ground_truth = "B"
    is_correct, info = verify_mcq_answer(response, ground_truth)
    print(f"输入: {response}")
    print(f"结果: is_correct={is_correct}, info={info}")

    response = "</think>The answer is B</think> \\boxed{\\text{B}}"
    ground_truth = "B"
    is_correct, info = verify_mcq_answer(response, ground_truth)
    print(f"输入: {response}")
    print(f"结果: is_correct={is_correct}, info={info}")



if __name__ == "__main__":
    test()