"""
多 Response 生成器 - 为每条 Prompt 生成多个正确的 Response
===============================================

功能特性：
- 为每条 prompt 生成指定数量的正确 responses
- 迭代器读取大文件，批处理执行
- 早停机制：连续失败一定次数后提前放弃
- 最大尝试次数限制
- 断点续传：支持中断后继续
- 区分 API 失败和模型输出错误
- 部分成功结果保存
- 可配置数据处理器：支持不同数据格式

使用方法：
python inference_batch-RFT_snippet.py \
    --model_name qwen2_7b \
    --input_file large_prompts.jsonl \
    --output_file responses.jsonl \
    --partial_output_file partial_responses.jsonl \
    --num_prompts 1000 \
    --max_successful_outputs 500 \
    --responses_per_prompt 5 \
    --max_attempts 20 \
    --early_stop_attempts 5 \
    --batch_size 100 \
    --judge_module judge_llms.llm_judge_snippet \
    --judge_function llm_as_judge_function \
    --data_processor_module tools.data_extractors \
    --prompt_extractor extract_prompt_from_messages \
    --ground_truth_extractor extract_ground_truth_dict

数据处理器配置：
- data_processor_module: 数据处理函数所在模块（默认: tools.data_extractors）
- prompt_extractor: 提取 prompt 的函数名称
- ground_truth_extractor: 提取 ground_truth 的函数名称

预定义的数据处理函数（在 tools.data_extractors 中）：
- extract_prompt_from_messages: 从 messages 字段提取（OpenAI 格式）
- extract_prompt_from_prompt_field: 从 prompt 字段提取
- extract_ground_truth_dict: 提取字典格式的 ground_truth

自定义数据处理器：
可以创建自己的模块，实现提取函数，然后通过参数指定。
"""

import os
import json
import argparse
import concurrent.futures
import threading
from typing import List, Dict, Any, Iterator, Tuple, Optional
from tqdm import tqdm

# 导入公共模块和配置
from config import MODEL_CONFIG, INFERENCE_CONFIG
from common import (
    SimpleAPIAgent,
    JudgeAdapter,
    SimpleCheckpointManager,
    DataProcessorAdapter,
)


# ============================================================================
# 核心功能实现
# ============================================================================

# （已移至公共模块：SimpleAPIAgent, JudgeAdapter）


class MultiResponseGenerator:
    """多 Response 生成器"""

    def __init__(
        self,
        agent: SimpleAPIAgent,
        judge_adapter: JudgeAdapter,
        responses_per_prompt: int = 5,
        max_attempts: int = 20,
        early_stop_attempts: int = 5,
    ):
        """
        初始化多 Response 生成器

        Args:
            agent: API 调用代理
            judge_adapter: Judge 函数适配器
            responses_per_prompt: 每个 prompt 需要生成的正确 response 数量
            max_attempts: 最大尝试次数
            early_stop_attempts: 早停尝试次数（连续失败多少次后放弃）
        """
        self.agent = agent
        self.judge_adapter = judge_adapter
        self.responses_per_prompt = responses_per_prompt
        self.max_attempts = max_attempts
        self.early_stop_attempts = early_stop_attempts
        self.stop_flag = threading.Event()  # 全局停止标志

    def generate_responses(
        self, conversation: List[Dict[str, str]], ground_truth: Any, prompt_id: str = ""
    ) -> Dict[str, Any]:
        """
        为单个 prompt 生成多个正确的 responses

        Args:
            conversation: 对话内容（用于推理）
            ground_truth: 参考答案（用于 judge）
            prompt_id: prompt 标识符（用于日志）

        Returns:
            {
                "responses": [str, ...],  # 正确的 responses
                "num_attempts": int,      # 实际尝试次数
                "success_count": int,     # 成功收集的数量
                "api_failures": int,      # API 失败次数
                "judge_failures": int,    # Judge 判定失败次数
                "status": str,            # "complete", "partial", "failed"
                "early_stopped": bool,    # 是否早停
            }
        """
        responses = []
        num_attempts = 0
        api_failures = 0
        judge_failures = 0
        consecutive_failures = 0  # 连续失败次数
        early_stopped = False

        for attempt in range(self.max_attempts):
            # 检查全局停止标志
            if self.stop_flag.is_set():
                break

            num_attempts += 1

            # 调用模型推理
            result = self.agent.query(conversation)

            if result is None:
                # API 调用失败
                api_failures += 1
                consecutive_failures += 1

                # 早停检查：如果连续失败太多次
                if (
                    consecutive_failures >= self.early_stop_attempts
                    # and len(responses) == 0
                ):
                    early_stopped = True
                    break

                continue

            # 调用 judge 判断
            is_correct = self.judge_adapter.judge(result["content"], ground_truth)

            if is_correct:
                # 正确答案，添加到列表
                responses.append(result["content"])
                consecutive_failures = 0  # 重置连续失败计数

                # 检查是否已收集足够数量
                if len(responses) >= self.responses_per_prompt:
                    break
            else:
                # Judge 判定错误
                judge_failures += 1
                consecutive_failures += 1

                # 早停检查：如果连续失败太多次
                if (
                    consecutive_failures >= self.early_stop_attempts
                    # and len(responses) == 0
                ):
                    early_stopped = True
                    break

        # 确定状态
        if len(responses) >= self.responses_per_prompt:
            status = "complete"
        elif len(responses) > 0:
            status = "partial"
        else:
            status = "failed"

        return {
            "responses": responses,
            "num_attempts": num_attempts,
            "success_count": len(responses),
            "api_failures": api_failures,
            "judge_failures": judge_failures,
            "status": status,
            "early_stopped": early_stopped,
        }


# （已移至公共模块：SimpleCheckpointManager）


# ============================================================================
# 工具函数
# ============================================================================


def read_jsonl_iterator(
    filepath: str, start_index: int = 0, max_items: Optional[int] = None
) -> Iterator[Tuple[int, Dict]]:
    """
    迭代器方式读取 JSONL 文件

    Args:
        filepath: 文件路径
        start_index: 开始读取的索引（用于断点续传）
        max_items: 最多读取多少条（None 表示全部）

    Yields:
        (index, item): 索引和数据项的元组
    """
    with open(filepath, "r", encoding="utf-8") as f:
        for current_index, line in enumerate(f):
            # 跳过已处理的行
            if current_index < start_index:
                continue

            # 检查是否超过最大数量
            if max_items is not None and current_index >= start_index + max_items:
                break

            try:
                item = json.loads(line)
                yield current_index, item
            except json.JSONDecodeError as e:
                print(f"⚠️  第 {current_index + 1} 行 JSON 解析错误: {e}")
                continue

def write_jsonl_append(item: Dict, filepath: str):
    """追加写入单条 JSONL 记录"""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

def get_processed_indices(output_file: str, partial_file: str) -> set:
    """从输出文件中读取已处理的索引（智能 Resume）"""
    processed = set()

    for filepath in [output_file, partial_file]:
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            item = json.loads(line)
                            if "original_index" in item:
                                processed.add(item["original_index"])
                        except json.JSONDecodeError:
                            continue
            except Exception as e:
                print(f"⚠️  读取文件 {filepath} 失败: {e}")

    return processed

def batch_iterator(iterator: Iterator, batch_size: int) -> Iterator[List]:
    """将迭代器按批次分组"""
    batch = []
    for item in iterator:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

# ============================================================================
# 主流程
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="多 Response 生成器 - 为每条 Prompt 生成多个正确的 Response",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # 模型配置
    parser.add_argument(
        "--model_name", type=str, required=True, choices=list(MODEL_CONFIG.keys())
    )

    # 输入输出文件
    parser.add_argument(
        "--input_file", type=str, required=True, help="输入 JSONL 文件路径"
    )
    parser.add_argument(
        "--output_file", type=str, required=True, help="输出 JSONL 文件路径"
    )
    parser.add_argument(
        "--partial_output_file",
        type=str,
        required=True,
        help="部分成功结果输出文件路径",
    )

    # 任务参数
    parser.add_argument(
        "--num_prompts",
        type=int,
        default=None,
        help="处理前 N 条 prompt（None 表示处理全部）",
    )
    parser.add_argument(
        "--max_successful_outputs",
        type=int,
        default=None,
        help="最多产出 N 条成功的结果（达到目标后停止，None 表示不限制）",
    )
    parser.add_argument(
        "--responses_per_prompt",
        type=int,
        default=5,
        help="每条 prompt 需要生成的正确 response 数量（默认: 5）",
    )
    parser.add_argument(
        "--max_attempts",
        type=int,
        default=20,
        help="每条 prompt 的最大尝试次数（默认: 20）",
    )
    parser.add_argument(
        "--early_stop_attempts",
        type=int,
        default=5,
        help="早停尝试次数：连续失败多少次后放弃（默认: 5）, 与当前已成功次数无关",
    )

    # 批处理参数
    parser.add_argument(
        "--batch_size",
        type=int,
        default=100,
        help="每批处理多少条 prompt（默认: 100）",
    )
    parser.add_argument(
        "--save_frequency",
        type=int,
        default=50,
        help="每处理多少条保存一次断点（默认: 50）",
    )

    # Judge 配置
    parser.add_argument(
        "--judge_module",
        type=str,
        required=True,
        help="judge 函数所在模块路径（如 judge.llm_judge_snippet）",
    )
    parser.add_argument(
        "--judge_function",
        type=str,
        required=True,
        help="judge 函数名称（如 llm_as_judge_function）",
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
        default="extract_prompt_from_messages",
        help="提取 prompt 的函数名称（默认: extract_prompt_from_messages）",
    )
    parser.add_argument(
        "--ground_truth_extractor",
        type=str,
        default="extract_ground_truth_dict",
        help="提取 ground_truth 的函数名称（默认: extract_ground_truth_dict",
    )

    # 其他参数
    parser.add_argument(
        "--max_workers", type=int, default=None, help="并发数（默认: 256）"
    )
    parser.add_argument(
        "--clear_checkpoint", action="store_true", help="清除断点文件后重新开始"
    )

    args = parser.parse_args()

    # 获取模型配置
    model_config = MODEL_CONFIG[args.model_name]

    print("=" * 80)
    print(f"🚀 多 Response 生成器")
    print(f"📌 模型: {args.model_name}")
    print(f"📌 API URL: {model_config['api_url']}")
    print(f"📌 输入文件: {args.input_file}")
    print(f"📌 输出文件: {args.output_file}")
    print(f"📌 部分成功文件: {args.partial_output_file}")
    print(f"📌 处理数量: {args.num_prompts if args.num_prompts else '全部'}")
    print(
        f"📌 成功产出目标: {args.max_successful_outputs if args.max_successful_outputs else '不限制'}"
    )
    print(f"📌 每条 prompt 生成: {args.responses_per_prompt} 个正确 response")
    print(f"📌 最大尝试次数: {args.max_attempts}")
    print(f"📌 早停尝试次数: {args.early_stop_attempts}")
    print(f"📌 批处理大小: {args.batch_size}")
    print(f"📌 Judge 模块: {args.judge_module}")
    print(f"📌 Judge 函数: {args.judge_function}")
    print(f"📌 数据处理器模块: {args.data_processor_module}")
    print(f"📌 Prompt 提取器: {args.prompt_extractor}")
    print(f"📌 Ground Truth 提取器: {args.ground_truth_extractor}")
    print("=" * 80)

    # 初始化 DataProcessorAdapter
    print("\n🔧 初始化 Data Processor Adapter...")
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

    # 初始化 MultiResponseGenerator
    print("🔧 初始化 Multi Response Generator...")
    generator = MultiResponseGenerator(
        agent=agent,
        judge_adapter=judge_adapter,
        responses_per_prompt=args.responses_per_prompt,
        max_attempts=args.max_attempts,
        early_stop_attempts=args.early_stop_attempts,
    )

    # 初始化断点管理器
    checkpoint_manager = SimpleCheckpointManager(args.output_file)

    # 清除断点（如果指定）
    if args.clear_checkpoint:
        checkpoint_manager.clear_checkpoint()

    # 智能 Resume: 从输出文件中读取已处理的索引
    processed_indices = get_processed_indices(
        args.output_file, args.partial_output_file
    )
    processed_count = len(processed_indices)  # 已处理的数量

    if processed_indices:
        print(f"\n📌 智能 Resume: 发现 {processed_count} 条已处理数据")
        print(f"   已处理索引: {sorted(processed_indices)}")
    else:
        print(f"\n📌 从头开始处理")

    # 统计信息
    stats = {
        "total_processed": 0,
        "complete": 0,
        "partial": 0,
        "failed": 0,
        "total_api_failures": 0,
        "total_judge_failures": 0,
        "total_attempts": 0,
        "early_stopped": 0,
    }

    # 创建迭代器
    print(f"\n🔄 开始处理...")
    data_iterator = read_jsonl_iterator(
        args.input_file, start_index=0, max_items=args.num_prompts
    )

    # 并发数
    max_workers = args.max_workers or INFERENCE_CONFIG["max_workers"]

    # 是否达到成功产出目标
    reached_output_target = False

    # 批处理
    for batch in batch_iterator(data_iterator, args.batch_size):
        # 检查是否已达到成功产出目标
        if (
            args.max_successful_outputs
            and stats["complete"] >= args.max_successful_outputs
        ):
            print(
                f"\n🎯 已达到成功产出目标 ({args.max_successful_outputs} 条)，停止处理"
            )
            reached_output_target = True
            break
        # 准备批次任务
        batch_tasks = []
        for index, item in batch:
            # 智能 Resume: 跳过已处理的索引
            if index in processed_indices:
                print(f"⏭️  跳过已处理的索引 {index}")
                continue

            try:
                prompt, ground_truth = data_processor.extract_all(item)
                conversation = [{"role": "user", "content": prompt}]
                batch_tasks.append((index, item, conversation, ground_truth, prompt))
            except Exception as e:
                print(f"⚠️  处理第 {index} 条数据失败: {e}")
                continue

        # 并发处理批次
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交任务
            future_to_task = {}
            for index, item, conversation, ground_truth, prompt in batch_tasks:
                future = executor.submit(
                    generator.generate_responses, conversation, ground_truth, str(index)
                )
                future_to_task[future] = (index, item, prompt)

            # 收集结果
            with tqdm(
                total=len(future_to_task), desc=f"处理批次", ncols=100, leave=False
            ) as pbar:
                for future in concurrent.futures.as_completed(future_to_task):
                    index, item, prompt = future_to_task[future]

                    try:
                        result = future.result()

                        # 构建输出记录
                        output_item = {
                            "prompt": prompt,
                            "responses": result["responses"],
                            "num_attempts": result["num_attempts"],
                            "success_count": result["success_count"],
                            "api_failures": result["api_failures"],
                            "judge_failures": result["judge_failures"],
                            "status": result["status"],
                            "early_stopped": result["early_stopped"],
                            "original_index": index,
                        }

                        # 根据状态写入不同文件
                        if result["status"] == "complete":
                            write_jsonl_append(output_item, args.output_file)
                            stats["complete"] += 1
                        elif result["status"] == "partial":
                            write_jsonl_append(output_item, args.partial_output_file)
                            stats["partial"] += 1
                        else:
                            # failed 状态也记录到 partial 文件，方便排查
                            write_jsonl_append(output_item, args.partial_output_file)
                            stats["failed"] += 1

                        # 更新统计
                        stats["total_processed"] += 1
                        stats["total_api_failures"] += result["api_failures"]
                        stats["total_judge_failures"] += result["judge_failures"]
                        stats["total_attempts"] += result["num_attempts"]
                        if result["early_stopped"]:
                            stats["early_stopped"] += 1

                        # API 失败警报
                        if result["api_failures"] > 0:
                            print(
                                f"\n⚠️  警报：第 {index} 条 prompt 有 {result['api_failures']} 次 API 失败"
                            )

                        # 检查是否达到成功产出目标
                        if (
                            args.max_successful_outputs
                            and stats["complete"] >= args.max_successful_outputs
                        ):
                            print(
                                f"\n🎯 已达到成功产出目标 ({args.max_successful_outputs} 条)，立即停止所有任务"
                            )
                            reached_output_target = True
                            # 设置停止标志，让正在执行的任务尽快退出
                            generator.stop_flag.set()

                    except Exception as e:
                        print(f"\n⚠️  处理第 {index} 条时发生错误: {e}")
                        stats["failed"] += 1

                    pbar.update(1)

                    # 定期保存断点
                    if stats["total_processed"] % args.save_frequency == 0:
                        checkpoint_manager.save_checkpoint(
                            processed_count + stats["total_processed"], index
                        )

                    # 如果达到目标，立即退出循环并停止executor
                    if reached_output_target:
                        # 取消所有未完成的任务
                        for f in future_to_task:
                            if not f.done():
                                f.cancel()
                        # 强制关闭executor，不等待正在执行的任务
                        executor.shutdown(wait=False)
                        break

        # 批次处理完成，显示进度
        print(
            f"✅ 已处理: {stats['total_processed']} | "
            f"完成: {stats['complete']} | "
            f"部分: {stats['partial']} | "
            f"失败: {stats['failed']}"
        )

        # 如果达到目标，退出外层批次循环
        if reached_output_target:
            break

    # 最终保存断点
    if stats["total_processed"] > 0:
        checkpoint_manager.save_checkpoint(
            processed_count + stats["total_processed"], index
        )

    # 显示最终统计
    print("\n" + "=" * 80)
    if reached_output_target:
        print("🎉 已达成功产出目标，处理完成！")
    else:
        print("🎉 处理完成！")
    print("=" * 80)
    print(f"\n📊 任务统计:")
    print(f"   总处理数: {stats['total_processed']}")
    print(
        f"   完全成功: {stats['complete']} (收集到 {args.responses_per_prompt} 个正确 response)"
    )
    if args.max_successful_outputs:
        print(
            f"   成功产出进度: {stats['complete']}/{args.max_successful_outputs} "
            f"({'✅ 已达目标' if reached_output_target else '未达目标'})"
        )
    print(f"   部分成功: {stats['partial']} (收集到部分正确 response)")
    print(f"   完全失败: {stats['failed']} (没有收集到任何正确 response)")
    print(f"   早停次数: {stats['early_stopped']}")

    print(f"\n📊 尝试统计:")
    print(f"   总尝试次数: {stats['total_attempts']}")
    if stats["total_processed"] > 0:
        print(
            f"   平均每条尝试: {stats['total_attempts'] / stats['total_processed']:.2f} 次"
        )

    print(f"\n📊 失败统计:")
    print(f"   API 失败总次数: {stats['total_api_failures']} ⚠️")
    print(
        f"   Judge 判定失败: {stats['total_judge_failures']} (模型输出错误，符合预期)"
    )

    # API 统计
    api_stats = agent.get_stats()
    print(f"\n📊 API 统计:")
    print(f"   总请求数: {api_stats['total_requests']}")
    print(f"   成功: {api_stats['successful_requests']}")
    print(f"   失败: {api_stats['failed_requests']}")
    print(f"   平均延迟: {api_stats['avg_latency']:.2f}s")
    print(f"   平均 tokens: {api_stats['avg_tokens']:.0f}")
    print(f"   总 tokens: {api_stats['total_tokens']}")

    print(f"\n📁 输出文件:")
    print(f"   完整结果: {args.output_file}")
    print(f"   部分/失败结果: {args.partial_output_file}")

    # 清理断点
    if stats["failed"] == 0 and stats["partial"] == 0:
        checkpoint_manager.clear_checkpoint()
        print(f"\n✅ 所有任务完成，已清理断点文件")
    else:
        print(f"\n⚠️  存在部分成功或失败的任务，保留断点文件")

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
