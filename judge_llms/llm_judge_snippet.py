"""
LLM as Judge - 使用 LLM 判断模型输出正确性

统一接口：支持字符串或字典格式的 ground_truth

**用户需修改**: (搜索: 修改)
1. 配置文件中的 Judge 模型配置（config/model_config.py）
2. Judge 模板路径（TEMPLATE_PATH）
3. 判断逻辑（llm_as_judge_function）
"""

import os
import sys
from typing import Dict, Any, Tuple
from openai import OpenAI
import threading
from datetime import datetime

# 添加父目录到 path 以便导入
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import JUDGE_MODEL_CONFIG
from common.base_judge import BaseJudge


# ============================================================================
# 配置区域 - 根据实际需求修改
# ============================================================================

# Judge 模板路径（相对于此文件）
TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "judge_template.j2")

# ============================================================================
# 调试模块
# ============================================================================


class JudgeDebugger:
    """Judge 调试器 - 用于记录 judge 的输入和输出"""

    # 类变量
    _debug_enabled = None  # 缓存环境变量读取结果
    _call_counter = 0  # 调用计数器
    _lock = threading.Lock()  # 线程锁
    _log_file = None  # 日志文件句柄

    @classmethod
    def is_debug_enabled(cls) -> bool:
        """检查是否启用调试模式（从环境变量 DEBUG_JUDGE 读取）"""
        if cls._debug_enabled is None:
            debug_env = os.environ.get("DEBUG_JUDGE", "0").lower()
            cls._debug_enabled = debug_env in ("1", "true", "yes", "on")
            if cls._debug_enabled:
                print("🔍 Judge 调试模式已启用 (DEBUG_JUDGE=1)")
        return cls._debug_enabled

    @classmethod
    def _get_log_file(cls):
        """获取日志文件句柄（延迟初始化）"""
        if cls._log_file is None and cls.is_debug_enabled():
            # 创建 logs 目录
            log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
            os.makedirs(log_dir, exist_ok=True)

            # 生成日志文件名（带时间戳）
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_path = os.path.join(log_dir, f"judge_debug_{timestamp}.log")

            try:
                cls._log_file = open(log_path, "a", encoding="utf-8")
                print(f"📝 Judge 调试日志: {log_path}")
            except Exception as e:
                print(f"⚠️  无法创建调试日志文件: {e}")
                cls._log_file = None

        return cls._log_file

    @classmethod
    def _format_output(
        cls, call_id: int, judge_input: str, judge_output: str, result: bool
    ) -> str:
        """
        格式化调试输出

        Args:
            call_id: 调用序号
            judge_input: Judge 的完整输入 prompt
            judge_output: Judge 的原始输出
            result: 判断结果（True/False）

        Returns:
            格式化后的字符串
        """
        separator = "━" * 80
        result_icon = "✅" if result else "❌"
        result_text = "正确 (Correct)" if result else "错误 (Incorrect)"

        output = f"\n{separator}\n"
        output += f"🔍 Judge 调用 #{call_id} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        output += f"{separator}\n\n"

        output += f"📥 Judge 输入 (Input Prompt):\n"
        output += f"{'-' * 80}\n"
        output += f"{judge_input}\n"
        output += f"{'-' * 80}\n\n"

        output += f"📤 Judge 输出 (Output):\n"
        output += f"{'-' * 80}\n"
        output += f"{judge_output}\n"
        output += f"{'-' * 80}\n\n"

        output += f"{result_icon} 判断结果 (Result): {result_text}\n"
        output += f"{separator}\n"

        return output

    @classmethod
    def log_judge_call(cls, judge_input: str, judge_output: str, result: bool):
        """
        记录一次 judge 调用

        Args:
            judge_input: Judge 的完整输入 prompt
            judge_output: Judge 的原始输出
            result: 判断结果（True/False）
        """
        if not cls.is_debug_enabled():
            return

        with cls._lock:
            # 增加计数器
            cls._call_counter += 1
            call_id = cls._call_counter

            # 格式化输出
            formatted_output = cls._format_output(
                call_id, judge_input, judge_output, result
            )

            # 只输出到日志文件，不打印到控制台
            log_file = cls._get_log_file()
            if log_file:
                try:
                    log_file.write(formatted_output)
                    log_file.flush()  # 立即写入
                except Exception as e:
                    print(f"⚠️  写入调试日志失败: {e}")

    @classmethod
    def close(cls):
        """关闭日志文件"""
        if cls._log_file:
            try:
                cls._log_file.close()
                cls._log_file = None
            except Exception as e:
                print(f"⚠️  关闭调试日志文件失败: {e}")


# ============================================================================
# 核心功能实现
# ============================================================================


class JudgeTemplate:
    """Judge 模板处理类"""

    def __init__(self, template_content: str, dict_to_fill: Dict[str, str]):
        """
        初始化模板

        Args:
            template_content: 模板内容字符串（不再从文件读取）
            dict_to_fill: 要填充的字典，包含 {{origin_question}}, {{gold_target}}, {{predicted_answer}}
        """
        self.template = template_content
        self.dict_to_fill = dict_to_fill

    @staticmethod
    def load_template(template_path: str) -> str:
        """
        从文件加载模板内容

        Args:
            template_path: 模板文件路径

        Returns:
            模板内容字符串
        """
        if not os.path.exists(template_path):
            raise FileNotFoundError(f"模板文件不存在: {template_path}")

        with open(template_path, "r", encoding="utf-8") as f:
            return f.read()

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

    def close(self):
        """关闭 OpenAI client 连接"""
        try:
            if hasattr(self, "client") and hasattr(self.client, "close"):
                self.client.close()
        except Exception as e:
            print(f"⚠️  关闭 Judge client 时出错: {e}")

    def __del__(self):
        """析构函数，确保连接被关闭"""
        self.close()


# ============================================================================
# 工具函数
# ============================================================================


def clip_thinking(model_response: str) -> str:
    """
    裁剪模型输出中的思考过程（如果有的话）

    根据不同模型的输出格式进行解析：
    - R1 模型：如果包含 <think> 或 </think>，截去 </think> 之前的部分
    - GPT-OSS 模型：如果包含 <|channel|>analysis<|message|>，截去 <|end|><|start|>assistant<|channel|>final<|message|> 之前的内容

    配合 custom_response_with_im_end 使用，以判断模型是否正常结束
    """
    # GPT-OSS 模型的输出
    if "<|channel|>analysis<|message|>" in model_response:
        # 使用完整的分隔符 <|end|><|start|>assistant<|channel|>final<|message|>
        if "<|end|><|start|>assistant<|channel|>final<|message|>" in model_response:
            return model_response.split(
                "<|end|><|start|>assistant<|channel|>final<|message|>"
            )[-1]
        else:
            return "\n"  # 模型什么都没有输出
    # R1 模型的输出：检查是否包含 <think> 或 </think>
    elif "<think>" in model_response or "</think>" in model_response:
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
# LLM Judge 类 - 实现统一接口
# ============================================================================


class LLMAsJudge(BaseJudge):
    """LLM Judge - 实现统一的 Judge 接口"""

    # 类变量：缓存已加载的模板内容 {template_path: template_content}
    _template_cache: Dict[str, str] = {}
    # 类变量：缓存 LLMJudge 实例（避免重复创建 OpenAI client）
    _llm_judge_instance: "LLMJudge" = None
    # 类变量：线程锁，防止多线程竞态条件
    _instance_lock = threading.Lock()
    _template_lock = threading.Lock()

    def __init__(self, template_path: str = None):
        """
        初始化 LLM Judge

        Args:
            template_path: judge 模板路径，默认使用 TEMPLATE_PATH
        """
        self.template_path = template_path or TEMPLATE_PATH

        # 使用线程锁确保在多线程环境下只初始化一次 LLMJudge 实例
        with LLMAsJudge._instance_lock:
            if LLMAsJudge._llm_judge_instance is None:
                LLMAsJudge._llm_judge_instance = LLMJudge()
                print("\n✓ 已初始化 LLM Judge 实例")
        self.llm_judge = LLMAsJudge._llm_judge_instance

        # 使用类方法加载模板（只在第一次加载时读取文件）
        self.template_content = self._get_template_content(self.template_path)

    @classmethod
    def _get_template_content(cls, template_path: str) -> str:
        """
        获取模板内容（使用缓存，避免重复读取）

        Args:
            template_path: 模板文件路径

        Returns:
            模板内容字符串
        """
        # 使用线程锁确保在多线程环境下只加载一次模板
        with cls._template_lock:
            if template_path not in cls._template_cache:
                cls._template_cache[template_path] = JudgeTemplate.load_template(
                    template_path
                )
                print(f"✓ 已加载 Judge 模板: {template_path}")
        return cls._template_cache[template_path]

    def judge(
        self, model_output: str, ground_truth: Any
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        使用 LLM 判断模型输出是否正确

        Args:
            model_output: 模型的输出字符串
            ground_truth: 支持两种格式：
                - 字典: {"origin_question": "...", "gold_target": "..."}
                - 字符串: 将使用空问题和该字符串作为目标答案

        Returns:
            (is_correct, extra_info):
                - is_correct: True 表示正确，False 表示错误
                - extra_info: 额外信息字典
        """
        # 规范化 ground_truth
        if isinstance(ground_truth, dict):
            origin_question = ground_truth.get("origin_question", "")
            gold_target = ground_truth.get("gold_target", "")
        elif isinstance(ground_truth, str):
            # 如果是字符串，使用空问题
            origin_question = ""
            gold_target = ground_truth
        else:
            return False, {
                "error": "invalid_ground_truth",
                "reason": f"不支持的 ground_truth 类型: {type(ground_truth)}",
            }

        # 1. 裁剪思考过程
        model_output = clip_thinking(model_output)

        # 2. 检查输出是否完整
        if not check_model_output_complete(model_output):
            return False, {"error": "output_incomplete", "reason": "模型输出不完整"}

        # 3. 准备 judge 的输入
        dict_to_fill = {
            "{{origin_question}}": origin_question,
            "{{gold_target}}": gold_target,
            "{{predicted_answer}}": model_output,
        }

        # 4. 填充模板（使用缓存的模板内容）
        try:
            template = JudgeTemplate(self.template_content, dict_to_fill)
            judge_prompt = template.fill_template()
        except Exception as e:
            return False, {"error": "template_error", "reason": str(e)}

        # 5. 调用 judge 模型
        judge_output = self.llm_judge.call_judge_model(judge_prompt)

        if judge_output is None:
            return False, {"error": "judge_call_failed", "reason": "Judge 模型调用失败"}

        # 6. 解析 judge 结果
        is_correct = JudgeTemplate.parse_judge_output(judge_output)

        if is_correct is None:
            return False, {
                "error": "parse_failed",
                "reason": "无法解析 judge 输出",
                "judge_output": judge_output,
            }

        # 7. 调试日志记录（如果启用）
        JudgeDebugger.log_judge_call(judge_prompt, judge_output, is_correct)

        # 8. 返回结果
        return is_correct, {
            "judge_result": "correct" if is_correct else "incorrect",
            "judge_output": judge_output,
        }

    @classmethod
    def close_all(cls):
        """关闭所有缓存的 LLMJudge 实例"""
        with cls._instance_lock:
            if cls._llm_judge_instance is not None:
                try:
                    cls._llm_judge_instance.close()
                except Exception as e:
                    print(f"⚠️  关闭 LLM Judge 实例时出错: {e}")
                finally:
                    cls._llm_judge_instance = None


# ============================================================================
# 主要的 Judge 函数 (向后兼容)
# ============================================================================

# 全局 Judge 实例缓存（避免频繁创建实例）
_global_judge_cache: Dict[str, LLMAsJudge] = {}


def llm_as_judge_function(
    model_output: str, ground_truth: Any, template_path: str = None
) -> Tuple[float, dict]:
    """
    使用 LLM 判断模型输出是否正确（向后兼容函数）

    Args:
        model_output: 模型的输出字符串
        ground_truth: 支持字典或字符串格式
        template_path: judge 模板路径，默认使用 TEMPLATE_PATH

    Returns:
        (reward, extra_info):
            - reward: 1.0 表示正确，0.0 表示错误
            - extra_info: 额外信息字典
    """
    # 使用全局缓存，避免重复创建 LLMAsJudge 实例
    cache_key = template_path or TEMPLATE_PATH
    if cache_key not in _global_judge_cache:
        _global_judge_cache[cache_key] = LLMAsJudge(template_path)

    judge = _global_judge_cache[cache_key]
    is_correct, extra_info = judge.judge(model_output, ground_truth)

    # 转换为 reward 格式（向后兼容）
    reward = 1.0 if is_correct else 0.0
    return reward, extra_info


def cleanup_judge_resources():
    """清理所有 judge 相关的资源"""
    global _global_judge_cache

    # 清理全局缓存
    _global_judge_cache.clear()

    # 关闭 LLMAsJudge 中的全局实例
    LLMAsJudge.close_all()

    # 关闭调试日志文件
    JudgeDebugger.close()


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
