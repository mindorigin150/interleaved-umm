# --------------------------------------------------------------------------------
# 数据策展脚本: data_curator.py
#
# 功能:
# 1. 图像过暗检查: 遍历每个序列的所有图片，如果发现任何一张图片过暗，
#    则将整个序列标记为"待删除"。
# 2. 序列完整性检查与修复:
#    - 统计每个序列的实际帧数。
#    - 如果帧数严重不足 (低于修复阈值)，则将序列标记为"待删除"。
#    - 如果帧数略微不足 (高于修复阈值)，则识别缺失的帧；如果连续确实的帧大于阈值，也标记为“待删除”，
#      否则用相邻帧复制填补
#
# 模式:
# 1. 预演 (--dry_run): 默认模式。不执行任何删除或复制操作，仅生成一个
#    详细的JSON报告，说明将要对哪些序列执行何种操作。
# 2. 执行 (--execute): 在此模式下，脚本将根据扫描结果，真实地执行
#    删除序列文件夹和复制补帧的操作。务必在预演确认无误后使用！
#
# 如何使用:
# 1. 预演模式 (检查将要发生什么):
#    python data_curator.py --data_dir /path/to/your/co3d
#
#    或只测试特定类别:
#    python data_curator.py --data_dir /path/to/your/co3d --category baseballglove toybus
#
# 2. 查看报告:
#    打开生成的 action_plan.json 文件，仔细检查 "delete_sequences" 和
#    "patch_sequences" 列表中的内容是否符合预期。
#
# 3. 执行模式 (真实修改数据):
#    当且仅当预演报告无误后，添加 --execute 标志来执行操作。
#    python data_curator.py --data_dir /path/to/your/co3d --execute
# --------------------------------------------------------------------------------

import argparse
import json
from pathlib import Path

from src.preprocess.frame_curator import (
    execute_action_plan,
    build_action_plan
)


def main(args: argparse.Namespace) -> None:
    """命令行入口：构建行动计划，可选执行，并写出 summary 统计。"""
    data_dir = Path(args.data_dir)

    mode = "EXECUTION" if args.execute else "DRY_RUN"
    print(f"--- Frame curation started --- mode: {mode} ---")

    categories = args.category
    if categories:
        print(f"Only processing {len(categories)} selected categories.")

    action_plan, stats = build_action_plan(
        data_dir=data_dir,
        categories=categories,
        expected_frames=args.expected_frames,
        patch_threshold=args.patch_threshold,
        max_consecutive_missing=args.max_consecutive_missing,
        dark_threshold=args.dark_threshold,
        dark_percent=args.dark_percent,
    )

    # --- 报告与执行 ---
    print("\n\n" + "=" * 50)
    print("Scan finished. Action plan summary:")
    print("=" * 50)

    print(f"Sequences to delete: {len(action_plan['delete_sequences'])}")
    patch_count = sum(len(p["actions"]) for p in action_plan["patch_sequences"])
    print(
        f"Sequences to patch: {len(action_plan['patch_sequences'])}, "
        f"frames to patch: {patch_count}"
    )

    # 保存详细的行动计划
    output_plan_path = Path(args.output_plan)
    with output_plan_path.open("w", encoding="utf-8") as f:
        json.dump(action_plan, f, indent=4, ensure_ascii=False)
    print(f"\nAction plan saved to: {output_plan_path}")

    # 保存 summary（为后续可视化 / 论文统计做准备）
    summary = {
        "data_dir": str(data_dir),
        "total_delete_sequences": len(action_plan["delete_sequences"]),
        "total_patch_sequences": len(action_plan["patch_sequences"]),
        "per_category": stats,
    }
    summary_path = output_plan_path.with_suffix(".summary.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    print(f"Summary saved to: {summary_path}")

    if not args.execute:
        print("\nRunning in DRY_RUN mode. No changes were applied.")
        print(
            f"Please inspect '{output_plan_path}' and re-run with '--execute' "
            "to apply changes if everything looks good."
        )
        return

    execute_action_plan(action_plan, data_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CO3D 数据策展脚本：过暗检测 + 帧数检查 + 补帧。"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="包含所有类别文件夹的数据根目录。",
    )
    parser.add_argument(
        "--output_plan",
        type=str,
        default="action_plan.json",
        help="输出的行动计划 JSON 文件名。",
    )
    parser.add_argument(
        "--category",
        nargs="+",
        default=None,
        help="只处理指定的类别名称（可多个）。",
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="【危险】执行模式：真实删除与补帧，请先在预演模式确认。",
    )

    parser.add_argument(
        "--expected_frames",
        type=int,
        default=202,
        help="一个完整序列应有的帧数。",
    )
    parser.add_argument(
        "--patch_threshold",
        type=int,
        default=190,
        help="如果帧数低于此值，则删除序列；如果高于此值，则尝试修复。",
    )
    parser.add_argument(
        "--max_consecutive_missing",
        type=int,
        default=4,
        help="如果连续缺失的帧数超过此值，则直接删除该序列。",
    )

    parser.add_argument(
        "--dark_threshold",
        type=int,
        default=20,
        help="暗像素亮度阈值。",
    )
    parser.add_argument(
        "--dark_percent",
        type=float,
        default=0.9,
        help="当暗像素比例超过此值时，图片被视为 '过暗'。",
    )

    main(parser.parse_args())
