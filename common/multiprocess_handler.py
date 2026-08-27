"""
Multiprocess Handler - 支持断点续传的并行处理器
"""

import concurrent.futures
from typing import Callable, Dict, List, Optional

from tqdm import tqdm

from .checkpoint_manager import CheckpointManager


class MultiProcessHandlerWithCheckpoint:
    """支持断点续传的多线程处理器"""

    def __init__(
        self,
        process_func: Callable,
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
