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
- 可配置数据处理器：支持不同数据格式

使用方法：
python inference_RFT-DPO_snippet.py \\
    --model_name qwen2_7b \\
    --input_file input.jsonl \\
    --output_sft output_sft.jsonl \\
    --output_dpo output_dpo.jsonl \\
    --num_samples 8 \\
    --early_stopping \\
    --judge_module judge_llms.llm_judge_snippet \\
    --judge_function llm_as_judge_function \\
    --data_processor_module tools.data_extractors \\
    --prompt_extractor extract_prompt_from_prompt_field \\
    --ground_truth_extractor extract_ground_truth_dict

数据处理器配置：
- data_processor_module: 数据处理函数所在模块（默认: tools.data_extractors）
- prompt_extractor: 提取 prompt 的函数名称
- ground_truth_extractor: 提取 ground_truth 的函数名称

预定义的数据处理函数（在 tools.data_extractors 中）：
- extract_prompt_from_messages: 从 messages 字段提取（OpenAI 格式）
- extract_prompt_from_prompt_field: 从 prompt 字段提取
- extract_ground_truth_dict: 提取字符串格式的 ground_truth
- extract_ground_truth_dict: 提取字典格式的 ground_truth（用于 LLM Judge）

自定义数据处理器：
可以创建自己的模块，实现提取函数，然后通过参数指定。
函数签名：
  - prompt_extractor(item: Dict[str, Any]) -> str
  - ground_truth_extractor(item: Dict[str, Any]) -> Any

输出数据格式：
- SFT 格式：{instruction, input, output, passrate/max_retries}
- DPO 格式：{instruction, input, chosen, rejected, passrate/max_retries}
"""

import os
import json
import argparse
from typing import List, Dict, Any

# 导入公共模块和配置
from config import MODEL_CONFIG, INFERENCE_CONFIG
from common import (
    SimpleAPIAgent,
    JudgeAdapter,
    CheckpointManager,
    MultiProcessHandlerWithCheckpoint,
    DataProcessorAdapter,
)
from tools import readjsonl, writejsonl, writeparquet

# ============================================================================
# 核心功能实现
# ============================================================================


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


# （已移至公共模块：CheckpointManager, MultiProcessHandlerWithCheckpoint）

# ============================================================================
# 工具函数
# ============================================================================

# （已移至 tools 模块：readjsonl, writejsonl, writeparquet）


def format_sft_output(
    input_data: List[Dict],
    rejection_results: List[Dict],
    early_stopping: bool,
    data_processor: DataProcessorAdapter,
) -> List[Dict]:
    """
    格式化 SFT 输出数据

    Args:
        input_data: 原始输入数据
        rejection_results: 拒绝采样结果列表
        early_stopping: 是否启用了 early stopping
        data_processor: 数据处理器适配器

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
            instruction = data_processor.extract_prompt(input_item)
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
    input_data: List[Dict],
    rejection_results: List[Dict],
    early_stopping: bool,
    data_processor: DataProcessorAdapter,
) -> List[Dict]:
    """
    格式化 DPO 输出数据

    Args:
        input_data: 原始输入数据
        rejection_results: 拒绝采样结果列表
        early_stopping: 是否启用了 early stopping
        data_processor: 数据处理器适配器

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
            instruction = data_processor.extract_prompt(input_item)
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

    # 数据处理器配置
    parser.add_argument(
        "--data_processor_module",
        type=str,
        default="tools.data_extractors",
        help="数据处理函数所在模块路径（默认: tools.data_extractors）",
    )
    parser.add_argument(
        "--prompt_extractor",
        type=str,
        default="extract_prompt_from_prompt_field",
        help="提取 prompt 的函数名称（默认: extract_prompt_from_prompt_field）",
    )
    parser.add_argument(
        "--ground_truth_extractor",
        type=str,
        default="extract_ground_truth_dict",
        help="提取 ground_truth 的函数名称（默认: extract_ground_truth_dict）",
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
    print(f"📌 数据处理器模块: {args.data_processor_module}")
    print(f"📌 Prompt 提取器: {args.prompt_extractor}")
    print(f"📌 Ground Truth 提取器: {args.ground_truth_extractor}")
    print("=" * 80)

    # 读取输入数据
    input_data = readjsonl(args.input_file)
    print(f"✅ 成功读取 {len(input_data)} 条数据\n")

    # 初始化 DataProcessorAdapter
    print("🔧 初始化 Data Processor Adapter...")
    data_processor = DataProcessorAdapter(
        args.data_processor_module, args.prompt_extractor, args.ground_truth_extractor
    )
    print(
        f"✅ 成功加载数据处理器:\n   - Prompt 提取器: {args.prompt_extractor}\n   - Ground Truth 提取器: {args.ground_truth_extractor}"
    )

    # 初始化 JudgeAdapter
    print("\n🔧 初始化 Judge Adapter...")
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
        reasoning_effort=model_config.get("reasoning_effort"),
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
            prompt, ground_truth = data_processor.extract_all(item)
            conversation = [{"role": "user", "content": prompt}]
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
    sft_data = format_sft_output(
        input_data, safe_rejection_results, early_stopping, data_processor
    )
    writejsonl(sft_data, args.output_sft)
    print(f"✅ SFT 数据已保存: {args.output_sft} (共 {len(sft_data)} 条)")

    # 格式化并保存 DPO 输出
    print(f"\n💾 生成 DPO 格式数据...")
    dpo_data = format_dpo_output(
        input_data, safe_rejection_results, early_stopping, data_processor
    )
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

    # 清理资源
    print("\n🔧 清理资源...")
    agent.close()

    # 清理 judge 资源（如果使用了 LLM judge）
    try:
        from judge_llms.llm_judge_snippet import cleanup_judge_resources

        cleanup_judge_resources()
    except ImportError:
        pass  # 如果没有使用 LLM judge，忽略
    except Exception as e:
        print(f"⚠️  清理 judge 资源时出错: {e}")

    print("✅ 资源清理完成")


if __name__ == "__main__":
    main()
