"""
拒绝采样推理 Snippet (支持断点续传)
===============================================

用于生成 SFT 和 DPO 训练数据的拒绝采样推理工具。

核心功能：
- 拒绝采样：对每个问题采样多次，根据 judge 函数判断正确性
- Early Stopping：获得满足条件的样本后可提前停止
- 自动生成 SFT 和 DPO 格式数据
- 断点续传：处理中断后可以继续
- 并行推理：支持高并发
- 统计信息：详细的采样和 API 统计

使用方法：
python inference_snippet.py \\
    --model_name qwen2_7b \\
    --input_file input.jsonl \\
    --output_sft output_sft.jsonl \\
    --output_dpo output_dpo.jsonl \\
    --num_samples 8 \\
    --early_stopping \\
    --judge_module data_rl.rewards.llm_as_judge \\
    --judge_function custom_llm_as_judge_reward_fn

数据格式要求：
1. 输入数据：需要包含 prompt 字段和 ground_truth 字段（可改 extract_prompt_from_input 和 extract_ground_truth 函数适配）
2. Judge 函数：需要返回 bool 或 (float, dict) 格式
3. 输出数据：
   - SFT 格式：{instruction, input, output, passrate/max_retries}
   - DPO 格式：{instruction, input, chosen, rejected, passrate/max_retries}


**用户需修改**: (搜索: 修改)
1. 【配置区域】中的模型配置：
- MODEL_CONFIG: 根据实际需求改模型配置
2. 【数据处理区域】中的自定义函数：
- extract_prompt_from_input(item): 从输入数据提取 prompt
- extract_ground_truth(item): 从输入数据提取 ground_truth
"""

import os
import json
import time
import argparse
import concurrent.futures
import importlib
from typing import List, Dict, Any, Optional, Callable
from itertools import cycle
from tqdm import tqdm
from openai import OpenAI
from datetime import datetime
from pathlib import Path


# ============================================================================
# 【配置区域】 - 根据实际需求修改此部分
# ============================================================================

# 模型配置列表
# 注意：拒绝采样时 temperature 建议设置 > 0 以产生多样性
MODEL_CONFIG = {
    "qwen2_7b": {
        "api_url": "http://10.102.243.44:30011/v1",
        "model_name": "model",
        "max_tokens": 8192,
        "temperature": 0.7,  # 拒绝采样推荐使用非零温度
    },
    "llama3_1_8b": {
        "api_url": "http://10.102.243.44:30012/v1",
        "model_name": "model",
        "max_tokens": 8192,
        "temperature": 0.7,
    },
    "gptoss": {
        "api_url": "http://10.102.249.62:30000/v1",
        "model_name": "model",
        "max_tokens": 8192,
        "temperature": 0.7,
    },
    "qwen2_5_32b": {
        "api_url": "http://100.101.130.19:21001/v1",
        "model_name": "model",
        "max_tokens": 8192,
        "temperature": 0.7,
    },
}

# 推理参数配置
INFERENCE_CONFIG = {
    "max_retries": 5,
    "max_workers": 256,
    "api_key": "token-abc123",
    "timeout": 600,
    "save_frequency": -1,  # 每处理多少条保存一次（-1 表示禁用定期保存，只在最终保存）
    "save_failed_items": False,  # 是否保存失败的项
    "auto_resume": True,  # 默认自动从断点恢复（如果存在）
}


# ============================================================================
# 【数据处理区域】 - 根据数据格式修改此部分
# ============================================================================


def extract_prompt_from_input(item: Dict[str, Any]) -> str:
    """从输入数据中提取 prompt"""
    if "prompt" in item and len(item["prompt"]) > 0:
        return item["prompt"][0].get("content", "")
    raise ValueError(f"无法从数据中提取 prompt: {item}")


def extract_ground_truth(item: Dict[str, Any]) -> Any:
    """从输入数据中提取 ground_truth（用户可根据需要改写此函数）

    Returns:
        ground_truth 数据，格式取决于 judge 函数的需求
        如果 judge 不需要 ground_truth，可以返回 None
    """
    # 默认实现：假设在 reward_model.ground_truth 字段
    if "reward_model" in item and "ground_truth" in item["reward_model"]:
        return item["reward_model"]["ground_truth"]
    return None


def format_output_item(input_item: Dict[str, Any], model_output: str) -> Dict[str, Any]:
    """格式化输出数据项"""
    instruction = extract_prompt_from_input(input_item)
    return {
        "instruction": instruction,
        "input": "",
        "output": model_output,
    }


# ============================================================================
# 核心功能实现
# ============================================================================


class SimpleAPIAgent:
    """简化版的 API 调用代理"""

    def __init__(
        self,
        api_urls: List[str],
        model_name: str = "model",
        max_tokens: int = 8192,
        temperature: float = 0.0,
        max_retries: int = 5,
        api_key: str = "token-abc123",
        timeout: int = 120,
    ):
        self.api_urls = (
            cycle(api_urls) if isinstance(api_urls, list) else cycle([api_urls])
        )
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.api_key = api_key
        self.timeout = timeout
        self._client_cache = {}

        # 统计信息
        self.stats: Dict[str, Any] = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_tokens": 0,
            "total_latency": 0.0,
        }

    def _get_client(self, endpoint: str) -> OpenAI:
        """获取或创建 OpenAI 客户端"""
        if endpoint not in self._client_cache:
            self._client_cache[endpoint] = OpenAI(
                api_key=self.api_key,
                base_url=endpoint,
                timeout=self.timeout,
            )
        return self._client_cache[endpoint]

    def query(self, conversation: List[Dict[str, str]]) -> Optional[Dict[str, Any]]:
        """
        查询 LLM API，返回详细信息

        Returns:
            {"content": str, "tokens": int, "latency": float} 或 None
        """
        self.stats["total_requests"] += 1

        for attempt in range(self.max_retries):
            endpoint = next(self.api_urls)
            start_time = time.time()

            try:
                client = self._get_client(endpoint)
                response = client.chat.completions.create(
                    model=self.model_name,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    messages=conversation,  # type: ignore
                )

                latency = time.time() - start_time
                tokens = response.usage.total_tokens if response.usage else 0

                self.stats["successful_requests"] += 1
                self.stats["total_tokens"] += tokens
                self.stats["total_latency"] += latency

                return {
                    "content": response.choices[0].message.content,
                    "tokens": tokens,
                    "latency": latency,
                }

            except Exception:
                if attempt < self.max_retries - 1:
                    time.sleep(min(2 * (attempt + 1), 10))
                continue

        self.stats["failed_requests"] += 1
        return None

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = self.stats.copy()
        if stats["successful_requests"] > 0:
            stats["avg_latency"] = stats["total_latency"] / stats["successful_requests"]
            stats["avg_tokens"] = stats["total_tokens"] / stats["successful_requests"]
        else:
            stats["avg_latency"] = 0
            stats["avg_tokens"] = 0
        return stats


class JudgeAdapter:
    """Judge 函数适配器，支持动态加载和适配不同签名的 judge 函数"""

    def __init__(self, module_name: str, function_name: str):
        """
        初始化 JudgeAdapter

        Args:
            module_name: judge 函数所在模块的完整路径（如 "data_rl.rewards.llm_as_judge"）
            function_name: judge 函数名称（如 "custom_llm_as_judge_reward_fn"）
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

        支持两种 judge 函数签名：
        1. judge_fn(model_output: str, ground_truth: Any) -> bool
        2. judge_fn(model_output: str, ground_truth: Any, ...) -> (float, dict)

        Args:
            model_output: 模型的输出字符串
            ground_truth: 参考答案/ground truth

        Returns:
            bool: True 表示正确，False 表示错误
        """
        try:
            result = self.judge_fn(model_output, ground_truth)

            # 适配不同的返回值类型
            if isinstance(result, bool):
                return result
            elif isinstance(result, (tuple, list)) and len(result) >= 1:
                # 返回 (reward, extra_info) 的情况，提取 reward 判断
                reward = result[0]
                return float(reward) > 0.5
            elif isinstance(result, (int, float)):
                return float(result) > 0.5
            else:
                print(f"⚠️  judge 函数返回了未预期的类型: {type(result)}, 值: {result}")
                return False

        except Exception as e:
            print(f"⚠️  judge 函数执行出错: {e}")
            return False


class RejectionSampler:
    """拒绝采样器，处理多次采样和 early stopping 逻辑"""

    def __init__(
        self,
        agent: SimpleAPIAgent,
        judge_adapter: JudgeAdapter,
        num_samples: int = 8,
        early_stopping: bool = True,
    ):
        """
        初始化拒绝采样器

        Args:
            agent: API 调用代理
            judge_adapter: Judge 函数适配器
            num_samples: 每个问题最多采样次数
            early_stopping: 是否启用早停
        """
        self.agent = agent
        self.judge_adapter = judge_adapter
        self.num_samples = num_samples
        self.early_stopping = early_stopping

    def sample_with_rejection(
        self, conversation: List[Dict[str, str]], ground_truth: Any
    ) -> Dict[str, Any]:
        """
        对单个问题进行拒绝采样

        Args:
            conversation: 对话内容（用于推理）
            ground_truth: 参考答案（用于 judge）

        Returns:
            包含所有采样结果的字典：
            {
                "samples": [{"content": str, "is_correct": bool, "tokens": int, "latency": float}, ...],
                "num_correct": int,
                "num_incorrect": int,
                "total_samples": int,
                "stopped_early": bool
            }
        """
        samples = []
        num_correct = 0
        num_incorrect = 0
        stopped_early = False

        for i in range(self.num_samples):
            # 调用模型推理
            result = self.agent.query(conversation)

            if result is None:
                # 推理失败，记录但继续
                samples.append(
                    {
                        "content": "",
                        "is_correct": False,
                        "tokens": 0,
                        "latency": 0.0,
                        "failed": True,
                    }
                )
                continue

            # 调用 judge 判断
            is_correct = self.judge_adapter.judge(result["content"], ground_truth)

            samples.append(
                {
                    "content": result["content"],
                    "is_correct": is_correct,
                    "tokens": result["tokens"],
                    "latency": result["latency"],
                    "failed": False,
                }
            )

            if is_correct:
                num_correct += 1
            else:
                num_incorrect += 1

            # Early stopping 逻辑
            if self.early_stopping:
                # SFT 模式：获得 1 个正确答案就停止
                # DPO 模式：获得至少 1 正确 + 1 错误就停止
                if num_correct >= 1 and num_incorrect >= 1:
                    stopped_early = True
                    break

        return {
            "samples": samples,
            "num_correct": num_correct,
            "num_incorrect": num_incorrect,
            "total_samples": len(samples),
            "stopped_early": stopped_early,
        }


class CheckpointManager:
    """断点管理器"""

    def __init__(self, output_file: str):
        """
        基于输出文件路径初始化断点管理器

        Args:
            output_file: 输出文件路径，例如 /path/to/output.json
                         checkpoint 将保存为 /path/to/.output.checkpoint
                         失败项保存为 /path/to/.checkpoints-output/failed.jsonl
        """
        output_path = Path(output_file)
        output_dir = output_path.parent
        output_stem = output_path.stem  # 不带扩展名的文件名

        # checkpoint 文件保存在输出目录（隐藏文件）
        self.checkpoint_file = output_dir / f".{output_stem}.checkpoint"

        # 失败项保存在独立的隐藏文件夹中（每个输出文件有自己的文件夹）
        self.checkpoints_dir = output_dir / f".checkpoints-{output_stem}"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.failed_items_file = self.checkpoints_dir / "failed.jsonl"

        # 确保输出目录存在
        output_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, results: List[Optional[Dict]], processed_indices: set):
        """保存断点"""
        checkpoint = {
            "timestamp": datetime.now().isoformat(),
            "processed_indices": list(processed_indices),
            "results": results,
            "total_processed": len(processed_indices),
        }

        with open(self.checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)

    def load_checkpoint(self) -> Optional[Dict]:
        """加载断点"""
        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"⚠️  加载断点失败: {e}")
                return None
        return None

    def save_failed_item(self, index: int, input_item: Dict, error: str):
        """保存失败的项"""
        failed_item = {
            "index": index,
            "input": input_item,
            "error": error,
            "timestamp": datetime.now().isoformat(),
        }

        with open(self.failed_items_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(failed_item, ensure_ascii=False) + "\n")

    def clear_checkpoint(self):
        """清除断点"""
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()
        print("✅ 断点已清除")

    def cleanup_temp_files(self):
        """清理所有临时文件（checkpoint 和暂存文件夹）"""
        import shutil

        # 清除 checkpoint 文件
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()

        # 清除暂存文件夹
        if self.checkpoints_dir.exists():
            shutil.rmtree(self.checkpoints_dir)

        print("✅ 已清理所有临时文件")


class MultiProcessHandlerWithCheckpoint:
    """支持断点续传的多线程处理器"""

    def __init__(
        self,
        process_func,
        checkpoint_manager: CheckpointManager,
        max_workers: int = 256,
        save_frequency: int = 100,
        save_failed_items: bool = True,
    ):
        self.process_func = process_func
        self.checkpoint_manager = checkpoint_manager
        self.max_workers = max_workers
        self.save_frequency = save_frequency
        self.save_failed_items = save_failed_items

    def run(
        self,
        items: List[tuple],
        input_data: List[Dict],
        resume: bool = True,
    ) -> List[Optional[Dict]]:
        """
        并行处理任务，支持断点续传

        Args:
            items: 参数元组列表
            input_data: 原始输入数据（用于保存失败项）
            resume: 是否从断点恢复
        """
        # 初始化结果列表
        results: List[Optional[Dict]] = [None] * len(items)
        processed_indices: set = set()

        # 尝试从断点恢复
        if resume:
            checkpoint = self.checkpoint_manager.load_checkpoint()
            if checkpoint:
                print(f"📌 从断点恢复: 已处理 {checkpoint['total_processed']} 条")
                results = checkpoint["results"]
                processed_indices = set(checkpoint["processed_indices"])

        # 找出未处理的项
        remaining_indices = [i for i in range(len(items)) if i not in processed_indices]

        if not remaining_indices:
            print("✅ 所有数据已处理完成")
            return results

        print(f"🔄 需要处理: {len(remaining_indices)} 条 (总共 {len(items)} 条)")

        # 并行处理
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_workers
        ) as executor:
            future_to_index = {
                executor.submit(self.process_func, *items[idx]): idx
                for idx in remaining_indices
            }

            with tqdm(total=len(future_to_index), desc="推理进度", ncols=100) as pbar:
                for future in concurrent.futures.as_completed(future_to_index):
                    idx = future_to_index[future]

                    try:
                        result = future.result()
                        results[idx] = result

                        if result is None and self.save_failed_items:
                            self.checkpoint_manager.save_failed_item(
                                idx, input_data[idx], "推理失败"
                            )

                    except Exception as e:
                        print(f"\n⚠️  处理第 {idx} 项时出错: {e}")
                        results[idx] = None

                        if self.save_failed_items:
                            self.checkpoint_manager.save_failed_item(
                                idx, input_data[idx], str(e)
                            )

                    processed_indices.add(idx)
                    pbar.update(1)

                    # 定期保存断点（如果启用）
                    if (
                        self.save_frequency > 0
                        and len(processed_indices) % self.save_frequency == 0
                    ):
                        self.checkpoint_manager.save_checkpoint(
                            results, processed_indices
                        )

        # 最终保存
        self.checkpoint_manager.save_checkpoint(results, processed_indices)

        return results


# ============================================================================
# 工具函数
# ============================================================================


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


def format_sft_output(
    input_data: List[Dict], rejection_results: List[Dict], early_stopping: bool
) -> List[Dict]:
    """
    格式化 SFT 输出数据

    Args:
        input_data: 原始输入数据
        rejection_results: 拒绝采样结果列表
        early_stopping: 是否启用了 early stopping

    Returns:
        SFT 格式的数据列表，过滤条件：至少有一次正确
    """
    sft_data = []

    for input_item, result in zip(input_data, rejection_results):
        if result["num_correct"] == 0:
            # 没有正确答案，跳过
            continue

        # 提取 instruction
        try:
            instruction = extract_prompt_from_input(input_item)
        except Exception:
            instruction = ""

        # 找到第一个正确的答案作为 output
        output = ""
        for sample in result["samples"]:
            if sample["is_correct"]:
                output = sample["content"]
                break

        # 构建输出项
        sft_item = {
            "instruction": instruction,
            "input": "",
            "output": output,
        }

        # 根据 early_stopping 添加不同的字段
        if early_stopping:
            # 记录第一次正确时使用的尝试次数
            sft_item["max_retries"] = result["total_samples"]
        else:
            # 记录 passrate
            passrate = (
                result["num_correct"] / result["total_samples"]
                if result["total_samples"] > 0
                else 0
            )
            sft_item["passrate"] = passrate

        sft_data.append(sft_item)

    return sft_data


def format_dpo_output(
    input_data: List[Dict], rejection_results: List[Dict], early_stopping: bool
) -> List[Dict]:
    """
    格式化 DPO 输出数据

    Args:
        input_data: 原始输入数据
        rejection_results: 拒绝采样结果列表
        early_stopping: 是否启用了 early stopping

    Returns:
        DPO 格式的数据列表，过滤条件：既有正确又有错误
    """
    dpo_data = []

    for input_item, result in zip(input_data, rejection_results):
        if result["num_correct"] == 0 or result["num_incorrect"] == 0:
            # 没有正负例对，跳过
            continue

        # 提取 instruction
        try:
            instruction = extract_prompt_from_input(input_item)
        except Exception:
            instruction = ""

        # 找到第一个正确的答案作为 chosen
        chosen = ""
        for sample in result["samples"]:
            if sample["is_correct"]:
                chosen = sample["content"]
                break

        # 找到第一个错误的答案作为 rejected
        rejected = ""
        for sample in result["samples"]:
            if not sample["is_correct"] and not sample.get("failed", False):
                rejected = sample["content"]
                break

        # 构建输出项
        dpo_item = {
            "instruction": instruction,
            "input": "",
            "chosen": chosen,
            "rejected": rejected,
        }

        # 根据 early_stopping 添加不同的字段
        if early_stopping:
            # 记录凑够正负例所使用的尝试次数
            dpo_item["max_retries"] = result["total_samples"]
        else:
            # 记录 passrate
            passrate = (
                result["num_correct"] / result["total_samples"]
                if result["total_samples"] > 0
                else 0
            )
            dpo_item["passrate"] = passrate

        dpo_data.append(dpo_item)

    return dpo_data


# ============================================================================
# 主流程
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="LLM API 批量推理工具 (支持拒绝采样)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_name", type=str, required=True, choices=list(MODEL_CONFIG.keys())
    )
    parser.add_argument("--input_file", type=str, required=True)

    # 拒绝采样参数
    parser.add_argument(
        "--num_samples",
        type=int,
        default=8,
        help="拒绝采样：每个问题最多采样次数（默认: 8）",
    )
    parser.add_argument(
        "--early_stopping",
        action="store_true",
        default=True,
        help="拒绝采样：启用早停（默认: True）",
    )
    parser.add_argument(
        "--no_early_stopping",
        action="store_true",
        help="拒绝采样：禁用早停，固定采样 N 次",
    )
    parser.add_argument(
        "--output_sft",
        type=str,
        required=True,
        help="拒绝采样：SFT 格式输出文件路径",
    )
    parser.add_argument(
        "--output_dpo",
        type=str,
        required=True,
        help="拒绝采样：DPO 格式输出文件路径",
    )
    parser.add_argument(
        "--judge_module",
        type=str,
        required=True,
        help="拒绝采样：judge 函数所在模块路径（如 data_rl.rewards.llm_as_judge）",
    )
    parser.add_argument(
        "--judge_function",
        type=str,
        required=True,
        help="拒绝采样：judge 函数名称（如 custom_llm_as_judge_reward_fn）",
    )

    # 其他参数
    parser.add_argument("--max_workers", type=int, default=None)
    parser.add_argument(
        "--save-frequency",
        type=int,
        default=None,
        help="定期保存断点的频率（每处理多少条保存一次，-1 表示禁用定期保存）",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="禁用自动续推（即使存在断点也从头开始，但不会覆盖已处理数据）",
    )
    parser.add_argument(
        "--clear-checkpoint", action="store_true", help="清除断点文件后重新开始"
    )

    args = parser.parse_args()

    # 处理 early_stopping 参数
    early_stopping = args.early_stopping and not args.no_early_stopping

    # 获取模型配置
    model_config = MODEL_CONFIG[args.model_name]

    print("=" * 80)
    print(f"🚀 开始拒绝采样推理")
    print(f"📌 模型: {args.model_name}")
    print(f"📌 API URL: {model_config['api_url']}")
    print(f"📌 输入文件: {args.input_file}")
    print(f"📌 输出 SFT 文件: {args.output_sft}")
    print(f"📌 输出 DPO 文件: {args.output_dpo}")
    print(f"📌 采样次数: 最多 {args.num_samples} 次")
    print(f"📌 Early Stopping: {'✅ 启用' if early_stopping else '❌ 禁用'}")
    print(f"📌 Judge 模块: {args.judge_module}")
    print(f"📌 Judge 函数: {args.judge_function}")
    print("=" * 80)

    # 读取输入数据
    input_data = readjsonl(args.input_file)
    print(f"✅ 成功读取 {len(input_data)} 条数据\n")

    # 初始化 JudgeAdapter
    print("🔧 初始化 Judge Adapter...")
    judge_adapter = JudgeAdapter(args.judge_module, args.judge_function)

    # 初始化 API Agent
    print("🔧 初始化 API Agent...")
    agent = SimpleAPIAgent(
        api_urls=[model_config["api_url"]],
        model_name=model_config["model_name"],
        max_tokens=model_config["max_tokens"],
        temperature=model_config["temperature"],
        max_retries=INFERENCE_CONFIG["max_retries"],
        api_key=INFERENCE_CONFIG["api_key"],
        timeout=INFERENCE_CONFIG["timeout"],
    )

    # 初始化 RejectionSampler
    print("🔧 初始化 Rejection Sampler...")
    rejection_sampler = RejectionSampler(
        agent=agent,
        judge_adapter=judge_adapter,
        num_samples=args.num_samples,
        early_stopping=early_stopping,
    )

    # 初始化断点管理器（基于 SFT 输出文件路径）
    checkpoint_manager = CheckpointManager(args.output_sft)

    print(f"\n📌 断点文件: {checkpoint_manager.checkpoint_file}")
    if checkpoint_manager.checkpoint_file.exists():
        print(f"   ⚠️  检测到断点文件")

    # 清除断点（如果指定）
    if args.clear_checkpoint:
        checkpoint_manager.clear_checkpoint()

    # 决定是否续推
    should_resume = INFERENCE_CONFIG["auto_resume"] and not args.no_resume
    if should_resume and checkpoint_manager.checkpoint_file.exists():
        print(f"📌 续推模式: ✅ 启用 (将从断点恢复)")
    elif should_resume:
        print(f"📌 续推模式: ✅ 启用 (未找到断点，从头开始)")
    else:
        print(f"📌 续推模式: ❌ 禁用 (从头处理)")
    print()

    # 准备推理数据（conversation + ground_truth）
    print("🔧 准备推理数据...")
    task_items = []
    for item in input_data:
        try:
            prompt = extract_prompt_from_input(item)
            conversation = [{"role": "user", "content": prompt}]
            ground_truth = extract_ground_truth(item)
            task_items.append((conversation, ground_truth))
        except Exception as e:
            print(f"⚠️  提取数据失败: {e}")
            task_items.append(([{"role": "user", "content": ""}], None))

    # 定义拒绝采样处理函数
    def process_rejection_sampling(conversation, ground_truth):
        return rejection_sampler.sample_with_rejection(conversation, ground_truth)

    # 批量拒绝采样
    max_workers = args.max_workers or INFERENCE_CONFIG["max_workers"]
    save_frequency = (
        args.save_frequency
        if args.save_frequency is not None
        else INFERENCE_CONFIG["save_frequency"]
    )

    mp_handler = MultiProcessHandlerWithCheckpoint(
        process_rejection_sampling,
        checkpoint_manager,
        max_workers=max_workers,
        save_frequency=save_frequency,
        save_failed_items=INFERENCE_CONFIG["save_failed_items"],
    )

    if save_frequency > 0:
        print(f"📌 定期保存: 每处理 {save_frequency} 条保存一次断点")
    else:
        print(f"📌 定期保存: 禁用 (仅在最终保存)")
    print(f"🔄 开始拒绝采样推理 (并发数: {max_workers})...")
    rejection_results = mp_handler.run(task_items, input_data, resume=should_resume)

    # 统计结果
    total_count = len(rejection_results)
    failed_count = sum(1 for result in rejection_results if result is None)
    success_count = total_count - failed_count

    print(f"\n✅ 拒绝采样完成!")
    print(f"   成功: {success_count} 条")
    print(f"   失败: {failed_count} 条")

    # 处理失败的项（设置为空结果），创建类型安全的列表
    safe_rejection_results: List[Dict[str, Any]] = []
    for result in rejection_results:
        if result is None:
            safe_rejection_results.append(
                {
                    "samples": [],
                    "num_correct": 0,
                    "num_incorrect": 0,
                    "total_samples": 0,
                    "stopped_early": False,
                }
            )
        else:
            safe_rejection_results.append(result)

    # 显示拒绝采样统计
    sft_count = sum(1 for r in safe_rejection_results if r["num_correct"] > 0)
    dpo_count = sum(
        1
        for r in safe_rejection_results
        if r["num_correct"] > 0 and r["num_incorrect"] > 0
    )
    total_samples = sum(r["total_samples"] for r in safe_rejection_results)
    avg_samples = total_samples / success_count if success_count > 0 else 0

    print(f"\n📊 拒绝采样统计:")
    print(f"   满足 SFT 条件 (至少1个正确): {sft_count} 条")
    print(f"   满足 DPO 条件 (既有正确又有错误): {dpo_count} 条")
    print(f"   总采样次数: {total_samples}")
    print(f"   平均每个问题采样: {avg_samples:.2f} 次")

    # 显示 API 统计
    stats = agent.get_stats()
    print(f"\n📊 API 统计:")
    print(f"   总请求数: {stats['total_requests']}")
    print(f"   成功: {stats['successful_requests']}")
    print(f"   失败: {stats['failed_requests']}")
    print(f"   平均延迟: {stats['avg_latency']:.2f}s")
    print(f"   平均 tokens: {stats['avg_tokens']:.0f}")
    print(f"   总 tokens: {stats['total_tokens']}")

    # 格式化并保存 SFT 输出
    print(f"\n💾 生成 SFT 格式数据...")
    sft_data = format_sft_output(input_data, safe_rejection_results, early_stopping)
    writejsonl(sft_data, args.output_sft)
    print(f"✅ SFT 数据已保存: {args.output_sft} (共 {len(sft_data)} 条)")

    # 格式化并保存 DPO 输出
    print(f"\n💾 生成 DPO 格式数据...")
    dpo_data = format_dpo_output(input_data, safe_rejection_results, early_stopping)
    writejsonl(dpo_data, args.output_dpo)
    print(f"✅ DPO 数据已保存: {args.output_dpo} (共 {len(dpo_data)} 条)")

    # 清理临时文件
    if failed_count == 0:
        checkpoint_manager.cleanup_temp_files()
    else:
        print(f"\n⚠️  存在 {failed_count} 个失败项，保留 checkpoint 以便续推")

    if failed_count > 0 and INFERENCE_CONFIG["save_failed_items"]:
        print(f"⚠️  失败的项已保存到: {checkpoint_manager.failed_items_file}")

    print(f"\n🎉 处理完成!")
    print("=" * 80)


if __name__ == "__main__":
    main()
