"""
数据提取器 - 从不同格式的输入中提取 prompt 和 ground_truth

提供多种常见的数据提取模式
"""

from typing import Any, Dict


def extract_prompt_from_messages(item: Dict[str, Any]) -> str:
    """
    从 messages 字段中提取 prompt, for nemo2 like data

    适用于格式：{"messages": [{"role": "user", "content": "..."}]}

    Args:
        item: 输入数据项

    Returns:
        提取的 prompt 字符串
    """
    if "messages" in item:
        for message in item["messages"]:
            if message.get("role") == "user":
                return message.get("content", "")
    raise ValueError(f"无法从 messages 字段中提取 prompt: {item}")


def extract_prompt_from_prompt_field(item: Dict[str, Any]) -> str:
    """
    从 prompt 字段中提取 prompt, for verl like data

    适用于多种格式：
    - {"prompt": "..."}
    - {"prompt": [{"content": "..."}]}

    Args:
        item: 输入数据项

    Returns:
        提取的 prompt 字符串
    """
    if "prompt" in item:
        prompt = item["prompt"]

        # 如果 prompt 是字符串，直接返回
        if isinstance(prompt, str):
            return prompt

        # 如果 prompt 是列表，尝试提取第一项的 content
        if isinstance(prompt, list) and len(prompt) > 0:
            if isinstance(prompt[0], dict) and "content" in prompt[0]:
                return prompt[0]["content"]
            # 如果列表第一项是字符串
            if isinstance(prompt[0], str):
                return prompt[0]

    raise ValueError(f"无法从 prompt 字段中提取 prompt: {item}")


def extract_ground_truth_dict(item: Dict[str, Any]) -> Dict[str, str]:
    """
    提取字典格式的 ground_truth, for verl or nemo2 like data

    Args:
        item: 输入数据项

    Returns:
        包含 gold_target, 不一定包含 origin_question. 当传递给 llm_judge 时, 应当包括 origin_question.
    """
    # 这是 verl like 的数据
    if "reward_model" in item and "ground_truth" in item["reward_model"]:
        gt = item["reward_model"]["ground_truth"]
        if isinstance(gt, dict):
            return gt
        else:
            raise ValueError(f"unknown format: {item}")

    # 这是 nemo2 like 的数据
    origin_question = ""
    gold_target = ""

    if "messages" in item:
        origin_question = extract_prompt_from_messages(item)
    if "answer" in item:
        gold_target = item["answer"]
    return {"origin_question": origin_question, "gold_target": gold_target}
