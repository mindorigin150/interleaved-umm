"""
数据预处理总入口脚本（最小可用版本）。

当前只包含一个阶段：
1. 帧级策展（frame curation）：利用 src.preprocess.frame_curator
   对 CO3D 序列进行过暗检测、帧数检查和缺帧补帧计划生成。

设计目标：
- scripts/ 层只负责命令行参数解析和 pipeline 编排；
- 具体逻辑全部在 src/ 下实现，便于后续扩展更多阶段：
  - 多模态 LLM 过滤（屏幕拍摄 / 不完整物体 / 类别不符）；
  - 轨迹几何过滤（圆度、平滑度等）；
  - 可视化与统计报告生成。
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict


# 确保可以从源码目录导入 src 包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.preprocess.frame_curator import (
    build_action_plan,
    execute_action_plan,
)


def run_frame_curation(
    data_dir: Path,
    output_plan: Path,
    expected_frames: int,
    patch_threshold: int,
    max_consecutive_missing: int,
    dark_threshold: int,
    dark_percent: float,
    execute: bool,
) -> Dict[str, Any]:
    """
    运行“帧级策展”阶段，并返回该阶段的汇总信息。

    说明：
        - 内部直接调用 src.preprocess.frame_curator 中的函数；
        - 先构建行动计划与 per-category 统计，再根据需要真正执行；
        - 会将 plan 与 summary 写到指定路径，便于后续可视化或复现。
    """
    print("\n=== [Step 1] Frame curation ===")

    action_plan, stats = build_action_plan(
        data_dir=data_dir,
        categories=None,
        expected_frames=expected_frames,
        patch_threshold=patch_threshold,
        max_consecutive_missing=max_consecutive_missing,
        dark_threshold=dark_threshold,
        dark_percent=dark_percent,
    )

    output_plan.parent.mkdir(parents=True, exist_ok=True)
    with output_plan.open("w", encoding="utf-8") as f:
        json.dump(action_plan, f, indent=4, ensure_ascii=False)
    print(f"[frame_curation] Action plan saved to: {output_plan}")

    summary = {
        "data_dir": str(data_dir),
        "total_delete_sequences": len(action_plan["delete_sequences"]),
        "total_patch_sequences": len(action_plan["patch_sequences"]),
        "per_category": stats,
    }
    summary_path = output_plan.with_suffix(".summary.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    print(f"[frame_curation] Summary saved to: {summary_path}")

    execution_stats: Dict[str, Any] = {}
    if execute:
        execution_stats = execute_action_plan(action_plan, data_dir)

    return {
        "plan_path": str(output_plan),
        "summary_path": str(summary_path),
        "build_stats": summary,
        "execution_stats": execution_stats,
    }


def main() -> None:
    """预处理 pipeline 的命令行入口（当前仅包含帧级策展阶段）。"""
    parser = argparse.ArgumentParser(
        description="Run preprocessing pipeline on CO3D-style data (minimal version)."
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Root directory of the dataset (contains category folders).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="debug/preprocess",
        help="Directory to store intermediate plans and summaries.",
    )

    # Frame curation hyper-parameters（与 data_curator 保持一致的默认值）
    parser.add_argument(
        "--expected_frames",
        type=int,
        default=202,
        help="Expected number of frames for a complete sequence.",
    )
    parser.add_argument(
        "--patch_threshold",
        type=int,
        default=190,
        help="Sequences with fewer frames than this will be deleted instead of patched.",
    )
    parser.add_argument(
        "--max_consecutive_missing",
        type=int,
        default=4,
        help="Maximum allowed length of a consecutive missing-frame block.",
    )
    parser.add_argument(
        "--dark_threshold",
        type=int,
        default=20,
        help="Pixel intensity threshold for dark pixels (0-255).",
    )
    parser.add_argument(
        "--dark_percent",
        type=float,
        default=0.9,
        help="If the ratio of dark pixels is above this value, the image is considered too dark.",
    )

    parser.add_argument(
        "--execute_frame_curation",
        action="store_true",
        help="If set, apply frame curation changes to disk (delete / patch).",
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Preprocess pipeline started (minimal) ===")
    print(f"Data dir   : {data_dir}")
    print(f"Output dir : {output_dir}")

    pipeline_results: Dict[str, Any] = {}

    # Step 1: frame-level curation
    frame_plan_path = output_dir / "frame_action_plan.json"
    pipeline_results["frame_curation"] = run_frame_curation(
        data_dir=data_dir,
        output_plan=frame_plan_path,
        expected_frames=args.expected_frames,
        patch_threshold=args.patch_threshold,
        max_consecutive_missing=args.max_consecutive_missing,
        dark_threshold=args.dark_threshold,
        dark_percent=args.dark_percent,
        execute=args.execute_frame_curation,
    )

    # 预留空间：后续可以在这里依次添加更多阶段
    # - 多模态 LLM 过滤（屏幕 / 不完整 / 类别不符）
    # - 轨迹几何过滤
    # - 全局统计与可视化

    # 保存整个 pipeline 的汇总结果
    pipeline_summary_path = output_dir / "pipeline_summary.json"
    with pipeline_summary_path.open("w", encoding="utf-8") as f:
        json.dump(pipeline_results, f, indent=4, ensure_ascii=False)
    print(f"\nPipeline summary saved to: {pipeline_summary_path}")
    print("=== Preprocess pipeline finished ===")


if __name__ == "__main__":
    main()

