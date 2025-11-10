"""
工具函数 - 答案提取和验证

提供 MCQ 答案验证和通用工具函数
"""

import os
import json
import re
from typing import List, Dict, Optional


def extract_answer(model_output: str) -> Optional[str]:
    """
    从模型输出中提取答案（支持 \\boxed{} 格式）

    Args:
        model_output: 模型输出字符串

    Returns:
        提取的答案，如果未找到返回 None
    """
    if not model_output:
        return None

    # 尝试匹配 \\boxed{答案} 格式
    # 支持多种变体：\boxed{A}, \\boxed{A}, $\boxed{A}$, etc.
    patterns = [
        r"\\boxed\{([^}]+)\}",  # \boxed{A} 或 \boxed{\text{A}}
        r"\$\\boxed\{([^}]+)\}\$",  # $\boxed{A}$
        r"\\text\{Answer:\s*([A-Z])\}",  # \text{Answer: A}
        r"答案[是为]?\s*[:：]?\s*([A-Z])",  # 中文：答案是 A
        r"选项?\s*([A-Z])\s*是?正确",  # 选项 A 正确
    ]

    for pattern in patterns:
        match = re.search(pattern, model_output, re.IGNORECASE)
        if match:
            answer = match.group(1).strip()

            # 处理 LaTeX 格式：\text{X}, \mathrm{X}, \mathbf{X} 等
            latex_match = re.search(
                r"\\(?:text|mathrm|mathbf|textbf)\s*\{\s*([A-Z])\s*\}",
                answer,
                re.IGNORECASE,
            )
            if latex_match:
                return latex_match.group(1).upper()

            # 去除空格和特殊字符后再处理
            answer = answer.upper().strip()

            # 如果提取的答案是单个字母，直接返回
            if len(answer) == 1 and answer.isalpha():
                return answer

            # 尝试从字符串中提取单个大写字母
            # 匹配独立的大写字母（前后可能有空格或特殊字符）
            letter_match = re.search(r"\b([A-Z])\b", answer)
            if letter_match:
                return letter_match.group(1)

    # 如果没有找到 boxed 格式，尝试在末尾查找单独的字母
    # 查找类似 "Therefore, the answer is A." 的模式
    match = re.search(r"\b([A-Z])\s*[.。]?\s*$", model_output.strip())
    if match:
        return match.group(1)

    return None


def grade_answer_verl(model_output: str, ground_truth: str) -> bool:
    """
    验证选择题答案是否正确（VERL 风格）

    Args:
        model_output: 模型的输出字符串
        ground_truth: 正确答案（如 "A", "B", "C" 等）

    Returns:
        True 表示正确，False 表示错误
    """
    extracted = extract_answer(model_output)

    if extracted is None:
        return False

    # 标准化比较（都转为大写）
    return extracted.upper() == ground_truth.upper()


def readjsonl(filepath: str) -> List[Dict]:
    """读取 JSONL 文件"""
    print(f"📖 读取文件: {filepath}")
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"⚠️  第 {line_num} 行 JSON 解析错误: {e}")
                continue
    return data


def writejsonl(data: List[Dict], filepath: str):
    """写入 JSONL 文件"""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    print(f"💾 保存文件: {filepath}")
    with open(filepath, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def writeparquet(data: List[Dict], filepath: str):
    """写入 Parquet 文件"""
    try:
        import pandas as pd

        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        print(f"💾 保存 Parquet 文件: {filepath}")

        # 转换为 DataFrame
        df = pd.DataFrame(data)

        # 保存为 parquet
        df.to_parquet(filepath, engine="pyarrow", index=False)
        print(f"✅ Parquet 文件保存成功 (共 {len(data)} 行)")

    except ImportError:
        print("⚠️  无法导入 pandas 或 pyarrow，跳过 Parquet 保存")
        print("   请安装: pip install pandas pyarrow")
    except Exception as e:
        print(f"⚠️  Parquet 保存失败: {e}")
