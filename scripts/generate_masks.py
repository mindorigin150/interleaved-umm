#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
批量生成 SAM3 masks 的脚本
使用类别名称作为 text prompt 来分割图片
支持多GPU并行处理
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional, Set, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def log(msg: str) -> None:
    """Print log messages to stderr so they show up in cluster logs."""
    print(msg, file=sys.stderr, flush=True)


def get_all_image_paths(
    data_root: str,
    target_category: str = None,
    target_categories: List[str] = None,
    target_sequence: str = None,
    filter_dir: Optional[str] = None,
) -> List[Tuple[str, str, str, str]]:
    """
    获取所有图片路径

    Args:
        data_root: 数据根目录
        target_category: 指定单个类别（None 表示处理所有类别）
        target_categories: 指定多个类别列表（优先级高于 target_category）
        target_sequence: 指定序列（None 表示处理所有序列）

    Returns:
        List of (category, sequence, image_path, output_mask_path)
    """
    data_root = Path(data_root)
    image_paths = []

    # 可选的过滤目录，只保留 keep.json 中列出的序列
    filter_root: Optional[Path] = Path(filter_dir) if filter_dir is not None else None

    # 遍历所有类别
    for category_dir in sorted(data_root.iterdir()):
        if not category_dir.is_dir():
            continue

        category = category_dir.name

        # 如果提供了过滤目录，则只处理在 keep.json 中出现过的序列
        keep_sequences: Optional[Set[str]] = None
        if filter_root is not None:
            keep_file = filter_root / category / "keep.json"
            if not keep_file.exists():
                # 该类别没有需要保留的序列，直接跳过
                continue
            try:
                with keep_file.open("r") as f:
                    keep_list = json.load(f)
                # keep.json 中的内容是需要保留的 sequence 名称
                keep_sequences = set(keep_list)
            except Exception as e:
                log(f"加载过滤文件失败 {keep_file}: {e}")
                continue

        # 如果指定了多个类别，只处理这些类别
        if target_categories is not None and category not in target_categories:
            continue
        # 如果指定了单个类别，只处理该类别
        elif target_category is not None and category != target_category:
            continue

        # 遍历该类别下的所有序列
        for sequence_dir in sorted(category_dir.iterdir()):
            if not sequence_dir.is_dir():
                continue

            sequence = sequence_dir.name

            # 如果已经存在 masks 目录，认为该序列已经完整处理过，直接跳过
            masks_dir = sequence_dir / "masks"
            if masks_dir.exists():
                continue

            # 如果有过滤序列，只保留 keep.json 中列出的序列
            if keep_sequences is not None and sequence not in keep_sequences:
                continue

            # 如果指定了序列，只处理该序列
            if target_sequence is not None and sequence != target_sequence:
                continue

            images_dir = sequence_dir / "images"

            if not images_dir.exists():
                continue

            # 遍历该序列下的所有图片
            for image_file in sorted(images_dir.glob("frame*.jpg")):
                # 构建输出 mask 路径
                masks_dir = sequence_dir / "masks"
                mask_file = masks_dir / image_file.name

                image_paths.append((category, sequence, str(image_file), str(mask_file)))

    return image_paths


def save_mask(masks: np.ndarray, output_path: str):
    """
    保存 mask 为图片

    Args:
        masks: numpy array of shape (H, W) with instance IDs
        output_path: 输出文件路径
    """
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 将 mask 转换为二值图像 (0 或 255)
    # 如果有多个实例，将它们合并为一个 mask
    binary_mask = (masks > 0).astype(np.uint8) * 255

    # 保存为图片
    mask_image = Image.fromarray(binary_mask)
    mask_image.save(output_path)


def process_images(
    data_root: str,
    confidence_threshold: float = 0.5,
    device: str = "cuda",
    batch_size: int = 1,
    target_category: str = None,
    target_categories: List[str] = None,
    target_sequence: str = None,
    gpu_id: int = 0,
    filter_dir: Optional[str] = None,
    image_paths_subset: List[Tuple[str, str, str, str]] = None,
    checkpoint_path: str = None,
):
    """
    批量处理图片并生成 masks（单GPU进程）
    只保存检测到物体的帧，如果序列中所有帧都没检测到物体则不保存该序列

    Args:
        data_root: 数据根目录
        confidence_threshold: 置信度阈值
        device: 设备 (cuda 或 cpu)
        batch_size: int = 1,
        target_category: 指定单个类别（None 表示处理所有类别）
        target_categories: 指定多个类别列表（优先级高于 target_category）
        target_sequence: 指定序列（None 表示处理所有序列）
        gpu_id: GPU ID
        image_paths_subset: 要处理的图片路径子集
        checkpoint_path: 模型检查点路径（None 表示从 HuggingFace 自动下载）
    """
    # 设置当前进程使用的GPU
    torch.cuda.set_device(gpu_id)
    device_str = f"cuda:{gpu_id}"

    log(f"[GPU {gpu_id}] 正在初始化 SAM3 模型...")
    if checkpoint_path:
        log(f"[GPU {gpu_id}] 使用模型路径: {checkpoint_path}")

    # 启用 TF32 加速（如果是 Ampere GPU）
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 构建模型 - 注意：不要在这里指定device，稍后手动移动
    model = build_sam3_image_model(
        device="cpu",
        eval_mode=True,
        checkpoint_path=checkpoint_path,
        load_from_HF=(checkpoint_path is None)
    )
    log(f"[GPU {gpu_id}] SAM3 模型加载完成")

    # 手动将模型移动到指定的GPU
    model = model.to(device_str)
    model.eval()

    processor = Sam3Processor(model, confidence_threshold=confidence_threshold)

    # 如果没有提供子集，则扫描所有图片
    if image_paths_subset is None:
        log(f"[GPU {gpu_id}] 正在扫描图片...")
        image_paths = get_all_image_paths(
            data_root,
            target_category,
            target_categories,
            target_sequence,
            filter_dir=filter_dir,
        )
    else:
        image_paths = image_paths_subset

    log(f"[GPU {gpu_id}] 需要处理 {len(image_paths)} 张图片")

    if len(image_paths) == 0:
        log(f"[GPU {gpu_id}] 没有找到任何图片！")
        return

    # 按类别分组处理
    current_category = None

    # 按序列组织图片和 masks
    # 结构: {seq_key: [(image_path, mask_path, masks_data), ...]}
    sequences_data = {}

    # 注意：不使用 autocast，因为在多GPU环境下可能导致类型不匹配
    start_time = time.time()
    with torch.inference_mode():
        for idx, (category, sequence, image_path, mask_path) in enumerate(image_paths, start=1):
            try:
                # 如果类别改变，打印信息
                if category != current_category:
                    current_category = category
                    # print(f"\n[GPU {gpu_id}] 处理类别: {category}")

                # 创建序列的唯一标识
                seq_key = f"{category}/{sequence}"
                if seq_key not in sequences_data:
                    sequences_data[seq_key] = []

                # 读取图片
                image = Image.open(image_path).convert("RGB")

                # 设置图片
                inference_state = processor.set_image(image)

                # 使用类别名称作为 text prompt
                inference_state = processor.set_text_prompt(
                    state=inference_state,
                    prompt=category
                )

                # 获取预测结果
                masks_data = None
                if 'masks' in inference_state and inference_state['masks'] is not None:
                    masks = inference_state['masks']

                    # 将 tensor 转换为 numpy
                    if isinstance(masks, torch.Tensor):
                        masks = masks.cpu().numpy()

                    # 检查是否为空
                    if masks.size == 0 or (len(masks.shape) >= 2 and masks.shape[0] == 0):
                        # 没有检测到任何对象，标记为 None
                        masks_data = None
                    else:
                        # 如果有多个 mask，合并它们
                        if len(masks.shape) == 4:  # (B, N, H, W)
                            masks = masks[0]  # 取第一个 batch

                            # 再次检查是否为空
                            if masks.shape[0] == 0:
                                masks_data = None
                            else:
                                if len(masks.shape) == 3:  # (N, H, W)
                                    # 创建一个合并的 mask，每个实例有不同的 ID
                                    combined_mask = np.zeros(masks.shape[1:], dtype=np.uint8)
                                    for i, mask in enumerate(masks):
                                        combined_mask[mask] = i + 1
                                    masks_data = combined_mask
                                elif len(masks.shape) == 2:  # (H, W)
                                    masks_data = masks.astype(np.uint8)
                        elif len(masks.shape) == 3:  # (N, H, W)
                            # 创建一个合并的 mask，每个实例有不同的 ID
                            combined_mask = np.zeros(masks.shape[1:], dtype=np.uint8)
                            for i, mask in enumerate(masks):
                                combined_mask[mask] = i + 1
                            masks_data = combined_mask
                        elif len(masks.shape) == 2:  # (H, W)
                            masks_data = masks.astype(np.uint8)

                # 将结果添加到序列数据中
                sequences_data[seq_key].append((image_path, mask_path, masks_data))

                # 每处理一定数量图片打印一次进度，避免 tqdm 刷屏
                if idx % 100 == 0:
                    elapsed = time.time() - start_time
                    if elapsed > 0:
                        rate = idx / elapsed
                        remaining = len(image_paths) - idx
                        eta_seconds = remaining / rate if rate > 0 else 0
                        eta_h = int(eta_seconds // 3600)
                        eta_m = int((eta_seconds % 3600) // 60)
                        eta_s = int(eta_seconds % 60)
                        eta_str = f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}"
                        log(
                            f"[GPU {gpu_id}] 已处理 {idx}/{len(image_paths)} 张图片 "
                            f"({rate:.2f} img/s, 预计剩余 {eta_str})"
                        )
                    else:
                        log(f"[GPU {gpu_id}] 已处理 {idx}/{len(image_paths)} 张图片")

            except Exception as e:
                log(f"\n[GPU {gpu_id}] 处理图片时出错 {image_path}: {e}")
                # 出错也标记为 None
                seq_key = f"{category}/{sequence}"
                if seq_key not in sequences_data:
                    sequences_data[seq_key] = []
                sequences_data[seq_key].append((image_path, mask_path, None))

    # 现在检查每个序列，只保存至少有一帧检测到物体的序列
    log(f"\n[GPU {gpu_id}] 正在保存检测结果...")
    saved_sequences = 0
    skipped_sequences = 0
    total_frames_saved = 0

    for seq_key, frames_data in sequences_data.items():
        # 检查是否至少有一帧检测到物体
        has_any_detection = any(masks_data is not None for _, _, masks_data in frames_data)

        # 从任意一帧的 mask_path 推出 sequence 目录与最终 masks 目录
        _, first_mask_path, _ = frames_data[0]
        first_mask_path_path = Path(first_mask_path)
        sequence_dir = first_mask_path_path.parent.parent
        masks_dir = sequence_dir / "masks"
        tmp_masks_dir = sequence_dir / ".masks_tmp"

        # 清理可能残留的临时目录
        if tmp_masks_dir.exists():
            shutil.rmtree(tmp_masks_dir)

        if has_any_detection:
            # 先写入临时目录，序列全部写完后再原子性地替换到正式目录
            os.makedirs(tmp_masks_dir, exist_ok=True)

            # 保存所有检测到物体的 masks
            frames_saved = 0
            for image_path, mask_path, masks_data in frames_data:
                if masks_data is not None:
                    tmp_mask_path = tmp_masks_dir / Path(mask_path).name
                    save_mask(masks_data, str(tmp_mask_path))
                    frames_saved += 1

            # 用完整的临时目录替换正式目录，标记该序列已处理完成
            if masks_dir.exists():
                shutil.rmtree(masks_dir)
            os.rename(tmp_masks_dir, masks_dir)

            saved_sequences += 1
            total_frames_saved += frames_saved
        else:
            # 整个序列都没有检测到物体，也标记为已处理：创建空的 masks 目录
            if tmp_masks_dir.exists():
                shutil.rmtree(tmp_masks_dir)
            os.makedirs(masks_dir, exist_ok=True)
            skipped_sequences += 1

    log(f"\n[GPU {gpu_id}] 处理完成！")
    log(f"[GPU {gpu_id}] 保存的序列: {saved_sequences}")
    log(f"[GPU {gpu_id}] 跳过的序列（全部未检测到）: {skipped_sequences}")
    log(f"[GPU {gpu_id}] 保存的帧数: {total_frames_saved}")


def process_images_multi_gpu(
    data_root: str,
    confidence_threshold: float = 0.5,
    target_category: str = None,
    target_categories: List[str] = None,
    target_sequence: str = None,
    filter_dir: Optional[str] = None,
    num_gpus: int = None,
    checkpoint_path: str = None,
):
    """
    使用多GPU并行处理图片
    只保存检测到物体的帧，如果序列中所有帧都没检测到物体则不保存该序列

    Args:
        data_root: 数据根目录
        confidence_threshold: 置信度阈值
        target_category: 指定单个类别（None 表示处理所有类别）
        target_categories: 指定多个类别列表（优先级高于 target_category）
        target_sequence: 指定序列（None 表示处理所有序列）
        num_gpus: 使用的GPU数量（None表示使用所有可用GPU）
        checkpoint_path: 模型检查点路径（None 表示从 HuggingFace 自动下载）
    """
    # 检测可用GPU数量
    available_gpus = torch.cuda.device_count()
    if available_gpus == 0:
        log("没有检测到可用的GPU，使用CPU模式")
        process_images(
            data_root=data_root,
            confidence_threshold=confidence_threshold,
            device="cpu",
            target_category=target_category,
            target_categories=target_categories,
            target_sequence=target_sequence,
            filter_dir=filter_dir,
        )
        return

    # 确定使用的GPU数量
    if num_gpus is None:
        num_gpus = available_gpus
    else:
        num_gpus = min(num_gpus, available_gpus)

    log(f"检测到 {available_gpus} 个GPU，将使用 {num_gpus} 个GPU进行并行处理")

    # 获取所有图片路径
    log("正在扫描图片...")
    image_paths = get_all_image_paths(
        data_root,
        target_category,
        target_categories,
        target_sequence,
        filter_dir=filter_dir,
    )

    if target_category:
        log(f"指定类别: {target_category}")
    if target_categories:
        log(f"指定多个类别: {target_categories}")
    if target_sequence:
        log(f"指定序列: {target_sequence}")

    log(f"找到 {len(image_paths)} 张图片")

    if len(image_paths) == 0:
        log("没有找到任何图片！")
        return

    # 使用multiprocessing启动多个进程
    # 注意：必须在设置 spawn 之前创建 Manager
    mp.set_start_method('spawn', force=True)

    # 将图片路径平均分配给各个GPU
    images_per_gpu = len(image_paths) // num_gpus
    image_subsets = []

    for i in range(num_gpus):
        start_idx = i * images_per_gpu
        if i == num_gpus - 1:
            # 最后一个GPU处理剩余的所有图片
            end_idx = len(image_paths)
        else:
            end_idx = (i + 1) * images_per_gpu

        subset = image_paths[start_idx:end_idx]
        image_subsets.append(subset)
        log(f"GPU {i}: 分配 {len(subset)} 张图片")

    processes = []

    for gpu_id in range(num_gpus):
        p = mp.Process(
            target=process_images,
            args=(
                data_root,
                confidence_threshold,
                "cuda",
                1,
                target_category,
                target_categories,
                target_sequence,
                gpu_id,
                filter_dir,
                image_subsets[gpu_id],
                checkpoint_path,
            )
        )
        p.start()
        processes.append(p)

    # 等待所有进程完成
    for p in processes:
        p.join()

    log("\n所有GPU处理完成！")


def main():
    parser = argparse.ArgumentParser(
        description="使用 SAM3 批量生成 masks（支持多GPU并行）\n"
                    "只保存检测到物体的帧，如果序列中所有帧都没检测到物体则不保存该序列"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/images",
        help="数据根目录 (默认: data/images)",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.3,
        help="置信度阈值 (默认: 0.3，建议范围: 0.1-0.5)",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="指定类别名称 (默认: None, 处理所有类别)",
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="指定多个类别名称，用逗号分隔 (例如: apple,banana,cake)",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        default=None,
        help="指定序列名称 (默认: None, 处理所有序列)",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="过滤目录，只处理其中 keep.json 中列出的序列 (例如: data/filter_log_v4_pca)",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="使用的GPU数量 (默认: None, 使用所有可用GPU)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="模型检查点路径 (默认: None, 从 HuggingFace 自动下载)",
    )

    args = parser.parse_args()

    # 解析 categories 参数
    target_categories = None
    if args.categories:
        target_categories = [cat.strip() for cat in args.categories.split(',')]

    process_images_multi_gpu(
        data_root=args.data_root,
        confidence_threshold=args.confidence_threshold,
        target_category=args.category,
        target_categories=target_categories,
        target_sequence=args.sequence,
        filter_dir=args.filter,
        num_gpus=args.num_gpus,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()
