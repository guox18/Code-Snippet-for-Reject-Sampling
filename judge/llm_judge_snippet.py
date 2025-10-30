"""
LLM as Judge - 使用 LLM 判断模型输出正确性

**用户需修改**: (搜索: 修改)
1. Judge 模型配置（JUDGE_MODEL_CONFIG）
2. Judge 模板路径（TEMPLATE_PATH）
3. 判断逻辑（llm_as_judge_function）
"""

import os
from typing import Dict, Any, Tuple
from openai import OpenAI


# ============================================================================
# 配置区域 - 根据实际需求修改
# ============================================================================

# Judge 模型配置
JUDGE_MODEL_CONFIG = {
    "api_url": "http://100.101.130.19:21001/v1",
    "model_name": "model",  # 或者具体的模型名称
    "api_key": "empty",
    "max_tokens": 1024,
    "temperature": 0.0,
    "timeout": 120,
}

# Judge 模板路径（相对于此文件）
TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "judge_template.j2")

# ============================================================================
# 核心功能实现
# ============================================================================


class JudgeTemplate:
    """Judge 模板处理类"""

    def __init__(self, template_path: str, dict_to_fill: Dict[str, str]):
        """
        初始化模板

        Args:
            template_path: 模板文件路径
            dict_to_fill: 要填充的字典，包含 {{origin_question}}, {{gold_target}}, {{predicted_answer}}
        """
        self.template_path = template_path

        if not os.path.exists(template_path):
            raise FileNotFoundError(f"模板文件不存在: {template_path}")

        with open(template_path, "r", encoding="utf-8") as f:
            self.template = f.read()

        self.dict_to_fill = dict_to_fill

    def fill_template(self) -> str:
        """填充模板并返回完整的 prompt"""
        filled_template = self.template
        for key, value in self.dict_to_fill.items():
            if key not in filled_template:
                print(f"⚠️  警告: 模板中未找到键 {key}")
            filled_template = filled_template.replace(key, str(value))
        return filled_template

    @staticmethod
    def parse_judge_output(output: str) -> bool:
        """
        解析 judge 模型的输出

        Args:
            output: judge 模型的输出字符串

        Returns:
            True: 正确
            False: 错误
            None: 无法判断（格式不对）
        """
        if output is None:
            return None

        # 去除首尾空白并转为小写
        cleaned_output = output.strip().lower()

        # 判断是否为正确答案
        if cleaned_output == "a" or cleaned_output == "correct":
            return True
        # 判断是否为错误答案
        elif cleaned_output == "b" or cleaned_output == "incorrect":
            return False
        # 其他情况无法确定答案
        else:
            return None


class LLMJudge:
    """LLM Judge 类，封装 judge 模型调用"""

    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化 LLM Judge

        Args:
            config: 配置字典，如果为 None 则使用默认配置 JUDGE_MODEL_CONFIG
        """
        if config is None:
            config = JUDGE_MODEL_CONFIG

        self.config = config
        self.client = OpenAI(
            api_key=config["api_key"],
            base_url=config["api_url"],
            timeout=config.get("timeout", 60),
        )

    def call_judge_model(self, prompt: str) -> str:
        """
        调用 judge 模型

        Args:
            prompt: 完整的 prompt

        Returns:
            judge 模型的输出字符串，如果失败返回 None
        """
        try:
            response = self.client.chat.completions.create(
                model=self.config["model_name"],
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.config["max_tokens"],
                temperature=self.config["temperature"],
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"⚠️  Judge 模型调用失败: {e}")
            return None


# ============================================================================
# 工具函数
# ============================================================================


def clip_thinking(model_response: str) -> str:
    """
    裁剪模型输出中的思考过程（如果有的话）

    配合 custom_response_with_im_end 使用，以判断模型是否正常结束
    """
    if "<|channel|>analysis<|message|>" in model_response:  # OpenAI OSS model
        if "<|start|>assistant<|channel|>final<|message|>" in model_response:
            return model_response.split(
                "<|start|>assistant<|channel|>final<|message|>"
            )[-1]
        else:
            return "\n"  # 模型什么都没有输出
    elif "</think>" in model_response:
        return model_response.split("</think>")[-1]
    else:
        return model_response


def check_model_output_complete(model_response: str) -> bool:
    """
    检查模型输出是否完整（是否正常结束）

    Returns:
        True: 输出完整
        False: 输出不完整（可能被截断）根据 是否包括 end_token
    """
    # 不检查  
    return True
    # end_tokens = ["<|im_end|>", "<|eot_id|>", "<|endoftext|>", "<|return|>"]
    # return any(model_response.endswith(token) for token in end_tokens)

# ============================================================================
# 主要的 Judge 函数 (可以修改)
# ============================================================================

def llm_as_judge_function(
    model_output: str, ground_truth: Dict[str, str], template_path: str = None
) -> Tuple[float, dict]:
    """
    使用 LLM 判断模型输出是否正确

    Args:
        model_output: 模型的输出字符串
        ground_truth: 包含 origin_question 和 gold_target 的字典
        template_path: judge 模板路径，默认使用 TEMPLATE_PATH

    Returns:
        (reward, extra_info):
            - reward: 1.0 表示正确，0.0 表示错误，-1.0 表示无法判断
            - extra_info: 额外信息字典
    """
    # 使用默认模板路径
    if template_path is None:
        template_path = TEMPLATE_PATH

    # 1. 裁剪思考过程
    model_output = clip_thinking(model_output)

    # 2. 检查输出是否完整
    if not check_model_output_complete(model_output):
        return 0.0, {"error": "output_incomplete", "reason": "模型输出不完整"}

    # 3. 准备 judge 的输入
    dict_to_fill = {
        "{{origin_question}}": ground_truth.get("origin_question", ""),
        "{{gold_target}}": ground_truth.get("gold_target", ""),
        "{{predicted_answer}}": model_output,
    }

    # 4. 填充模板
    try:
        template = JudgeTemplate(template_path, dict_to_fill)
        judge_prompt = template.fill_template()
    except Exception as e:
        return -1.0, {"error": "template_error", "reason": str(e)}

    # 5. 调用 judge 模型
    judge = LLMJudge()
    judge_output = judge.call_judge_model(judge_prompt)

    if judge_output is None:
        return -1.0, {"error": "judge_call_failed", "reason": "Judge 模型调用失败"}

    # 6. 解析 judge 结果
    is_correct = JudgeTemplate.parse_judge_output(judge_output)

    if is_correct is None:
        return -1.0, {
            "error": "parse_failed",
            "reason": "无法解析 judge 输出",
            "judge_output": judge_output,
        }

    # 7. 返回结果
    if is_correct:
        return 1.0, {"judge_result": "correct", "judge_output": judge_output}
    else:
        return 0.0, {"judge_result": "incorrect", "judge_output": judge_output}


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    # 测试示例
    print("=" * 80)
    print("LLM Judge 测试")
    print("=" * 80)

    # 测试数据
    ground_truth = {
        "origin_question": "What is 1+1?",
        "gold_target": "2",
    }

    # 测试正确答案
    print("\n测试 1: 正确答案")
    print("-" * 40)
    correct_output = "The answer is 2"
    reward, info = llm_as_judge_function(correct_output, ground_truth)
    print(f"输入: {correct_output}")
    print(f"结果: reward={reward}, info={info}")

    # 测试错误答案
    print("\n测试 2: 错误答案")
    print("-" * 40)
    wrong_output = "The answer is 3"
    reward, info = llm_as_judge_function(wrong_output, ground_truth)
    print(f"输入: {wrong_output}")
    print(f"结果: reward={reward}, info={info}")

    # 测试不完整输出
    print("\n测试 3: 不完整输出")
    print("-" * 40)
    incomplete_output = "The answer is"
    reward, info = llm_as_judge_function(incomplete_output, ground_truth)
    print(f"输入: {incomplete_output}")
    print(f"结果: reward={reward}, info={info}")

    print("\n" + "=" * 80)
