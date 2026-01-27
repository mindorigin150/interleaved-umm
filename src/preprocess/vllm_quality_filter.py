"""
基于多模态 vLLM 的图像质量筛选模块。

当前支持的筛选维度：
1. 屏幕拍摄（Screen Capture）：过滤掉“拍屏”类型的数据；
2. 不完整物体（Incomplete Object）：过滤掉主体明显被截断、不完整的序列。

设计目标：
- 将原先脚本 detect_with_gpt4o.py 中的核心逻辑抽离到 src/ 目录；
- 统一使用本地 vLLMClient 进行多模态推理，便于与后续 CoT 生成等模块共享；
- 对外暴露一个高层函数 run_vllm_issue_detection，供脚本或 pipeline 调用；
- 返回结构化统计信息，并在指定目录下为每个类别写出 JSON 报告。

注意：
- 函数内部的日志打印使用英文，便于在终端中快速浏览；
- 文档字符串与注释使用中文，方便后续科研写作与代码阅读。
"""

import random
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image

from src.cot_generation.vllm_client import VLLMClient


PROMPT_INSTRUCTIONS = """
You are an expert computer vision assistant. Your task is to analyze an image based on three criteria and identify any issues.

The potential issues are:
1.  **Screen Capture**: The image is a photo taken of a digital screen. These often have artifacts like pixel grids, Moiré patterns, screen glare, or unnatural colors.
2.  **Incomplete Object**: The main object in the image is clearly cut off or only partially visible. The user's goal is to see the entire object.
"""

PROMPT_TASK = """
---
**Your Task**:
Now, analyze the following new image.

**Question**: Based on the criteria above, what issues does this image have?

**Answer Instructions**:
- List all detected issues as a comma-separated string (e.g., "SCREEN_CAPTURE, INCOMPLETE").
- The possible issue labels are: `SCREEN_CAPTURE`, `INCOMPLETE_OBJECT`.
- If the image is good and has **no issues**, respond with only the word `NONE`.
"""


def _load_example_image(path: Optional[Path]) -> Optional[Image.Image]:
    """
    尝试从给定路径加载一张示例图片。

    说明：
        - 如果路径为 None 或文件不存在，返回 None；
        - 统一转换为 RGB 模式，便于后续处理；
        - 不在此处抛异常，保持调用方逻辑简单。
    """
    if path is None:
        return None
    if not path.exists():
        print(f"[warning] Example image not found: {path}")
        return None
    try:
        return Image.open(path).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        print(f"[warning] Failed to load example image {path}: {exc}")
        return None


def build_examples(
    example_natural_image: Optional[Path],
    example_screen_capture: Optional[Path],
    example_incomplete_object: Optional[Path],
) -> List[Dict[str, Any]]:
    """
    构建示例图片列表，用于 few-shot 提示。

    返回：
        一个列表，其中每个元素包含：
        - label: 文本标签，说明该示例代表的情况；
        - image: 已加载的 PIL.Image 对象（可能为 None）。
    """
    examples: List[Dict[str, Any]] = [
        {
            "label": "Good, Natural Image",
            "image": _load_example_image(example_natural_image),
        },
        {
            "label": "Bad image (Reason: Screen Capture)",
            "image": _load_example_image(example_screen_capture),
        },
        {
            "label": "Bad image (Reason: Incomplete Object)",
            "image": _load_example_image(example_incomplete_object),
        },
    ]
    return examples


def build_messages_for_image(
    image: Image.Image,
    examples: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    为单张待分析图片构建 vLLM 所需的 messages。

    说明：
        - 结构与原始 GPT-4o 版本保持一致，只是将 base64 image_url
          替换为 vLLMClient 支持的 pil_image 格式；
        - 所有上下文（说明 + 示例 + 任务）放在同一个 user 消息中。
    """
    content: List[Dict[str, Any]] = [{"type": "text", "text": PROMPT_INSTRUCTIONS}]

    for example in examples:
        example_image = example.get("image")
        if example_image is None:
            continue
        label = example.get("label", "Example")
        content.append(
            {
                "type": "text",
                "text": f"**Example: This is a '{label}'**",
            }
        )
        content.append({"type": "pil_image", "image": example_image})

    content.append({"type": "text", "text": PROMPT_TASK})
    content.append({"type": "pil_image", "image": image})

    messages = [{"role": "user", "content": content}]
    return messages


def collect_sample_tasks(
    data_dir: Path,
    categories: Optional[List[str]],
    sample_size: int,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str], int], Dict[str, int]]:
    """
    遍历数据目录，按序列随机采样若干帧，并构建待检测任务列表。

    参数：
        data_dir: CO3D 数据根目录，每个子文件夹为一个类别；
        categories: 如果为 None，则遍历所有类别；否则只处理给定类别列表；
        sample_size: 每个序列最多采样多少张图片。

    返回：
        - tasks: 任务列表，每个元素包含 category, sequence, image_path；
        - sequence_sample_counts: (category, sequence) -> 该序列采样了多少张图片；
        - total_sequences_per_category: category -> 该类别下总序列数。
    """
    tasks: List[Dict[str, Any]] = []
    sequence_sample_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    total_sequences_per_category: Dict[str, int] = defaultdict(int)

    categories_to_process: List[str]
    if categories:
        categories_to_process = categories
    else:
        categories_to_process = [
            d.name
            for d in data_dir.iterdir()
            if d.is_dir()
        ]

    print("Scanning categories to prepare tasks...")
    for category in categories_to_process:
        category_path = data_dir / category
        if not category_path.is_dir():
            continue

        sequences = [
            d.name
            for d in category_path.iterdir()
            if d.is_dir()
        ]
        total_sequences_per_category[category] = len(sequences)

        for sequence in sequences:
            image_dir = category_path / sequence / "images"
            if not image_dir.is_dir():
                continue

            all_images = sorted(
                f
                for f in os.listdir(image_dir)  # type: ignore[arg-type]
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            )
            if not all_images:
                continue

            # 随机采样若干帧
            actual_sample_size = min(len(all_images), sample_size)
            if actual_sample_size == 0:
                continue

            sampled_images = random.sample(all_images, actual_sample_size)
            sequence_key = (category, sequence)
            sequence_sample_counts[sequence_key] = actual_sample_size

            for img_name in sampled_images:
                img_path = image_dir / img_name
                tasks.append(
                    {
                        "category": category,
                        "sequence": sequence,
                        "image_path": img_path,
                    }
                )

    print(f"Total images to analyze: {len(tasks)}")
    return tasks, sequence_sample_counts, total_sequences_per_category


def run_vllm_issue_detection(
    data_dir: Path,
    output_dir: Path,
    model_path: str,
    categories: Optional[List[str]] = None,
    sample_size: int = 3,
    detection_threshold: float = 0.6,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.85,
    example_natural_image: Optional[Path] = None,
    example_screen_capture: Optional[Path] = None,
    example_incomplete_object: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    使用本地 vLLMClient 对 CO3D 序列进行质量筛选。

    功能：
        - 对每个序列随机采样若干帧；
        - 调用多模态 LLM 判断是否存在“屏幕拍摄 / 不完整物体”等问题；
        - 按比例阈值聚合每个序列的判定结果，生成“坏序列”列表；
        - 为每个类别写出 JSON 报告，同时返回整体统计信息。

    返回：
        一个 dict，包含：
        - output_dir: 报告输出目录；
        - per_category: 每个类别的统计信息（与 JSON 中一致）；
        - global_statistics: 跨类别聚合后的统计信息。
    """
    import os
    import random

    if not (0.0 <= detection_threshold <= 1.0):
        raise ValueError("detection_threshold must be between 0.0 and 1.0.")

    data_dir = data_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== [Step 2] VLLM-based multimodal filtering ===")
    print(f"Data dir   : {data_dir}")
    print(f"Output dir : {output_dir}")
    print(f"Model path : {model_path}")

    # 初始化 vLLM 客户端
    client = VLLMClient(
        model_path=model_path,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
    )

    # 准备 few-shot 示例
    examples = build_examples(
        example_natural_image=example_natural_image,
        example_screen_capture=example_screen_capture,
        example_incomplete_object=example_incomplete_object,
    )

    # 收集待检测任务
    tasks, sequence_sample_counts, total_sequences_per_category = collect_sample_tasks(
        data_dir=data_dir,
        categories=categories,
        sample_size=sample_size,
    )
    if not tasks:
        print("No images found to analyze. Skipping VLLM filtering.")
        return {
            "output_dir": str(output_dir),
            "per_category": {},
            "global_statistics": {},
        }

    # 构建批量 messages
    batch_messages: List[List[Dict[str, Any]]] = []
    from tqdm import tqdm  # 延迟导入，避免不必要依赖

    print("Building prompts for VLLM...")
    for task in tqdm(tasks, desc="Building prompts"):
        img_path: Path = task["image_path"]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            print(f"[warning] Failed to open image {img_path}: {exc}")
            # 用一个纯文本消息占位，后续结果会被视为 UNKNOWN_RESPONSE
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": PROMPT_INSTRUCTIONS + "\n" + PROMPT_TASK,
                        }
                    ],
                }
            ]
        else:
            messages = build_messages_for_image(image=image, examples=examples)
        batch_messages.append(messages)

    print("Running VLLM inference...")
    raw_outputs: List[str] = client.generate_batch(
        batch_messages,
        verbose=True,
        max_tokens=50,
    )

    # 解析结果并按序列聚合
    sequence_issues_raw: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for task, result in zip(tasks, raw_outputs):
        if not result:
            continue
        normalized = result.strip().upper()
        if normalized in {
            "NONE",
            "API_ERROR",
            "ERROR_ENCODING",
            "EMPTY_RESPONSE",
            "UNKNOWN_RESPONSE",
        }:
            continue

        # 与原脚本保持一致的解析与归一化方式
        reasons = [
            r.strip().lower().replace("_", " ")
            for r in normalized.split(",")
            if r.strip()
        ]
        sequence_key = (task["category"], task["sequence"])
        sequence_issues_raw[sequence_key].extend(reasons)

    bad_sequences_final: Dict[str, Dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for sequence_key, issues in sequence_issues_raw.items():
        category, sequence = sequence_key
        total_samples = sequence_sample_counts.get(sequence_key, 0)
        if total_samples == 0:
            continue
        issue_counts = Counter(issues)
        for issue, count in issue_counts.items():
            if (count / total_samples) >= detection_threshold:
                bad_sequences_final[category][sequence].add(issue)

    # 为每个类别写出报告，并构建 per_category / global 统计
    per_category: Dict[str, Dict[str, Any]] = {}
    global_total_sequences = 0
    global_total_bad_sequences = 0
    global_issue_summary_counts: Counter[str] = Counter()

    print("\n--- Detection complete. Saving per-category reports... ---")
    categories_to_process = (
        categories
        if categories is not None
        else list(total_sequences_per_category.keys())
    )

    for category in categories_to_process:
        total_sequences = total_sequences_per_category.get(category, 0)
        if total_sequences == 0:
            print(f"Skipping category '{category}' as no sequences were found.")
            continue

        sequences_with_reasons = bad_sequences_final.get(category, {})

        num_bad_sequences = len(sequences_with_reasons)
        bad_sequence_ratio = (
            num_bad_sequences / total_sequences if total_sequences > 0 else 0
        )

        issue_summary_counts = Counter()
        for reasons_set in sequences_with_reasons.values():
            issue_summary_counts.update(list(reasons_set))

        issue_breakdown = {
            issue: {
                "count": count,
                "ratio": count / total_sequences if total_sequences > 0 else 0,
            }
            for issue, count in issue_summary_counts.items()
        }

        stats_output = {
            "total_sequences_processed": total_sequences,
            "total_bad_sequences": num_bad_sequences,
            "bad_sequence_ratio": round(bad_sequence_ratio, 4),
            "issue_breakdown": issue_breakdown,
        }

        bad_sequences_output = {
            seq: sorted(list(reasons))
            for seq, reasons in sequences_with_reasons.items()
        }

        full_output_data = {
            "statistics": stats_output,
            "bad_sequences": bad_sequences_output,
        }

        output_path = output_dir / f"{category}.json"
        with output_path.open("w", encoding="utf-8") as f:
            import json

            json.dump(full_output_data, f, indent=4, ensure_ascii=False)

        print(
            "Saved full report for category "
            f"'{category}' to {output_path} "
            f"({num_bad_sequences}/{total_sequences} bad sequences)"
        )

        per_category[category] = {
            "report_path": str(output_path),
            "statistics": stats_output,
        }

        global_total_sequences += total_sequences
        global_total_bad_sequences += num_bad_sequences
        global_issue_summary_counts.update(issue_summary_counts)

    if global_total_sequences > 0:
        global_issue_breakdown = {
            issue: {
                "count": count,
                "ratio": count / global_total_sequences,
            }
            for issue, count in global_issue_summary_counts.items()
        }
        global_statistics: Dict[str, Any] = {
            "total_sequences_processed": global_total_sequences,
            "total_bad_sequences": global_total_bad_sequences,
            "bad_sequence_ratio": (
                global_total_bad_sequences / global_total_sequences
                if global_total_sequences > 0
                else 0
            ),
            "issue_breakdown": global_issue_breakdown,
        }
    else:
        global_statistics = {}

    return {
        "output_dir": str(output_dir),
        "per_category": per_category,
        "global_statistics": global_statistics,
    }

