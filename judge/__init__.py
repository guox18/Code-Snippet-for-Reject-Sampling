"""
Judge 模块 - 用于判断模型输出的正确性

使用方法:
    from judge.llm_judge_snippet import llm_as_judge_function

    reward, info = llm_as_judge_function(model_output, ground_truth)
"""

from .llm_judge_snippet import (
    llm_as_judge_function,
    LLMJudge,
    JudgeTemplate,
)

__all__ = [
    "llm_as_judge_function",
    "LLMJudge",
    "JudgeTemplate",
]
