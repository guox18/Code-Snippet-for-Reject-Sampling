#!/usr/bin/env python3
"""Materialize a snapshot with *.rclonelink files into a usable local dir."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize rclonelink model snapshot.")
    parser.add_argument("--snapshot-dir", type=str, required=True)
    parser.add_argument("--output-root", type=str, required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--print-path-only", action="store_true")
    return parser.parse_args()


def output_dir_name(snapshot_dir: Path) -> str:
    model_hint = snapshot_dir.parent.parent.name
    short_hash = snapshot_dir.name[:8]
    return f"{model_hint}_{short_hash}"


def main() -> None:
    args = parse_args()
    snapshot_dir = Path(args.snapshot_dir).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()

    if not snapshot_dir.exists() or not snapshot_dir.is_dir():
        raise FileNotFoundError(f"Snapshot directory not found: {snapshot_dir}")

    rclonelinks = sorted(snapshot_dir.glob("*.rclonelink"))
    if not rclonelinks:
        print(str(snapshot_dir))
        return

    output_dir = output_root / output_dir_name(snapshot_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    linked = 0

    for src in snapshot_dir.iterdir():
        if src.name.endswith(".rclonelink"):
            continue
        dst = output_dir / src.name
        if dst.exists() or dst.is_symlink():
            if args.force:
                if dst.is_dir():
                    shutil.rmtree(dst)
                else:
                    dst.unlink()
            else:
                continue

        if src.is_file():
            shutil.copy2(src, dst)
            copied += 1

    for link_file in rclonelinks:
        rel_target = link_file.read_text(encoding="utf-8").strip()
        target = (snapshot_dir / rel_target).resolve()
        dst = output_dir / link_file.name.replace(".rclonelink", "")

        if dst.exists() or dst.is_symlink():
            if args.force:
                if dst.is_dir():
                    shutil.rmtree(dst)
                else:
                    dst.unlink()
            else:
                continue

        dst.symlink_to(target)
        linked += 1

    if args.print_path_only:
        print(str(output_dir))
        return

    print(f"snapshot_dir: {snapshot_dir}")
    print(f"materialized_dir: {output_dir}")
    print(f"copied_files: {copied}")
    print(f"linked_files: {linked}")


if __name__ == "__main__":
    main()
