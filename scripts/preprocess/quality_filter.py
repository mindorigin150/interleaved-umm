"""
多模态 LLM 质量筛选脚本（新版）。

说明：
- 文件名沿用 detect_with_gpt4o.py，但内部已完全改为使用本地 vLLMClient，
  不再依赖 OpenAI GPT-4o；
- 脚本本身只负责解析命令行参数，并调用 src.preprocess.vision_llm_filters 中的
  高层函数 run_vllm_issue_detection；
- 具体筛选逻辑（prompt、few-shot 示例、统计聚合、JSON 报告写出）全部放在 src/ 下。

使用示例：
    python scripts/preprocess/detect_with_gpt4o.py \\
        --data_dir data/raw/co3d \\
        --output_dir debug/preprocess/llm_reports \\
        --model_path /path/to/your/vllm/model
"""

import argparse
from pathlib import Path
from typing import List, Optional

from src.preprocess.vllm_quality_filter import run_vllm_issue_detection


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description=(
            "Use a local vLLM-based multimodal model to detect "
            "screen captures or incomplete objects."
        )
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
        default="debug/preprocess/llm_reports",
        help="Directory to save per-category JSON reports.",
    )
    parser.add_argument(
        "--category",
        nargs="+",
        default=None,
        help="Only run on specific categories (optional).",
    )

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the vLLM model (e.g., a local HF repo).",
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=1,
        help="Tensor parallel size for vLLM.",
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.85,
        help="GPU memory utilization for vLLM (0.0-1.0).",
    )

    parser.add_argument(
        "--sample_size",
        type=int,
        default=3,
        help="Number of images to sample from each sequence.",
    )
    parser.add_argument(
        "--detection_threshold",
        type=float,
        default=0.6,
        help=(
            "A value between 0.0 and 1.0. A sequence is flagged with an issue "
            "if that issue appears in at least this proportion of sampled images."
        ),
    )

    parser.add_argument(
        "--example_natural_image",
        type=str,
        default=None,
        help="Path to a good example of a natural image.",
    )
    parser.add_argument(
        "--example_screen_capture",
        type=str,
        default=None,
        help="Path to a good example of a screen capture.",
    )
    parser.add_argument(
        "--example_incomplete_object",
        type=str,
        default=None,
        help="Path to a good example of an incomplete object.",
    )

    return parser.parse_args()


def main() -> None:
    """命令行入口：调用 vLLM 进行质量筛选，并打印简要统计。"""
    args = parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    if not (0.0 <= args.detection_threshold <= 1.0):
        raise SystemExit("Error: --detection_threshold must be between 0.0 and 1.0.")

    if args.sample_size <= 0:
        raise SystemExit("Error: --sample_size must be positive.")

    categories: Optional[List[str]] = args.category

    print("=== VLLM multimodal quality filter ===")
    print(f"Data dir   : {data_dir}")
    print(f"Output dir : {output_dir}")
    print(f"Model path : {args.model_path}")

    result = run_vllm_issue_detection(
        data_dir=data_dir,
        output_dir=output_dir,
        model_path=args.model_path,
        categories=categories,
        sample_size=args.sample_size,
        detection_threshold=args.detection_threshold,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        example_natural_image=(
            Path(args.example_natural_image)
            if args.example_natural_image
            else None
        ),
        example_screen_capture=(
            Path(args.example_screen_capture)
            if args.example_screen_capture
            else None
        ),
        example_incomplete_object=(
            Path(args.example_incomplete_object)
            if args.example_incomplete_object
            else None
        ),
    )

    global_stats = result.get("global_statistics", {})
    if not global_stats:
        print("No global statistics available (no sequences were processed?).")
    else:
        print("\n=== Global statistics ===")
        print(
            f"Total sequences processed : "
            f"{global_stats['total_sequences_processed']}"
        )
        print(
            f"Total bad sequences       : "
            f"{global_stats['total_bad_sequences']}"
        )
        print(
            f"Bad sequence ratio        : "
            f"{global_stats['bad_sequence_ratio']:.4f}"
        )

    print("\nAll done.")


if __name__ == "__main__":
    main()
