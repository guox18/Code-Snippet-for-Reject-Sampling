"""
Checkpoint Manager - 断点续传管理
"""

import json
from typing import List, Dict, Optional, Any
from pathlib import Path
from datetime import datetime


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


class SimpleCheckpointManager:
    """简化版的断点管理器（用于 multi-response 场景）"""

    def __init__(self, output_file: str):
        """
        基于输出文件路径初始化断点管理器

        Args:
            output_file: 输出文件路径
        """
        output_path = Path(output_file)
        output_dir = output_path.parent
        output_stem = output_path.stem

        # checkpoint 文件保存在输出目录（隐藏文件）
        self.checkpoint_file = output_dir / f".{output_stem}.checkpoint"

        # 确保输出目录存在
        output_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, processed_count: int, last_index: int):
        """保存断点"""
        checkpoint = {
            "timestamp": datetime.now().isoformat(),
            "processed_count": processed_count,
            "last_index": last_index,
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

    def clear_checkpoint(self):
        """清除断点"""
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()
        print("✅ 断点已清除")
