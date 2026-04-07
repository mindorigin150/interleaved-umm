#!/usr/bin/env python3

"""
使用 SAM3 视频模式批量生成 masks
将每个 CO3D 序列当作视频处理，通过跟踪传播确保所有帧都有 mask
支持多GPU并行处理

相比逐帧模式 (generate_masks.py)，视频模式解决了两个问题：
1. 某些帧没有 mask：跟踪会传播到检测不到的帧
2. 物体被拆分成多个 part：视频模式保持物体一致性
"""

import argparse
import json
import logging
import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import List, Optional, Set, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image

# 类别名 → Text Prompt 映射
# 部分 CO3D 类别名是连写词，SAM3 的文本编码器对自然语言短语效果更好
CATEGORY_PROMPT_MAP = {
    "baseballbat": "baseball bat",
    "baseballglove": "baseball glove",
    "cellphone": "cell phone",
    "hairdryer": "hair dryer",
    "hotdog": "hot dog",
    "hydrant": "fire hydrant",
    "parkingmeter": "parking meter",
    "stopsign": "stop sign",
    "teddybear": "teddy bear",
    "toybus": "toy bus",
    "toyplane": "toy plane",
    "toytrain": "toy train",
    "toytruck": "toy truck",
    "wineglass": "wine glass",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def log(msg: str) -> None:
    """Print log messages to stderr so they show up in cluster logs."""
    print(msg, file=sys.stderr, flush=True)


def get_prompt(category: str) -> str:
    """获取优化的 text prompt"""
    return CATEGORY_PROMPT_MAP.get(category, category)


def get_all_sequences(
    data_root: str,
    target_category: str = None,
    target_categories: List[str] = None,
    target_sequence: str = None,
    filter_dir: Optional[str] = None,
) -> List[Tuple[str, str, Path]]:
    """
    扫描所有待处理序列，跳过已有 masks/ 目录的序列

    Returns:
        List of (category, sequence, images_dir)
    """
    data_root = Path(data_root)
    sequences = []

    filter_root: Optional[Path] = Path(filter_dir) if filter_dir else None

    for category_dir in sorted(data_root.iterdir()):
        if not category_dir.is_dir():
            continue

        category = category_dir.name

        # 可选的过滤目录
        keep_sequences: Optional[Set[str]] = None
        if filter_root is not None:
            keep_file = filter_root / category / "keep.json"
            if not keep_file.exists():
                continue
            try:
                with keep_file.open("r") as f:
                    keep_sequences = set(json.load(f))
            except Exception as e:
                log(f"加载过滤文件失败 {keep_file}: {e}")
                continue

        if target_categories is not None and category not in target_categories:
            continue
        elif target_category is not None and category != target_category:
            continue

        for sequence_dir in sorted(category_dir.iterdir()):
            if not sequence_dir.is_dir():
                continue

            sequence = sequence_dir.name

            # 跳过已完成的序列（断点续传）
            if (sequence_dir / "masks").exists():
                continue

            if keep_sequences is not None and sequence not in keep_sequences:
                continue

            if target_sequence is not None and sequence != target_sequence:
                continue

            images_dir = sequence_dir / "images"
            if not images_dir.exists():
                continue

            # 确认至少有一张图片
            has_images = any(
                f.suffix.lower() in IMAGE_EXTS for f in images_dir.iterdir()
            )
            if not has_images:
                continue

            sequences.append((category, sequence, images_dir))

    return sequences


def get_frame_names(images_dir: Path) -> List[str]:
    """获取排序后的帧文件名列表，与 SAM3 io_utils 排序逻辑一致"""
    frame_names = [
        p
        for p in os.listdir(images_dir)
        if os.path.splitext(p)[-1].lower() in IMAGE_EXTS
    ]
    try:
        frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    except ValueError:
        frame_names.sort()
    return frame_names


def try_add_prompt(predictor, session_id, frame_idx, text):
    """
    尝试在指定帧添加 text prompt，返回是否检测到物体
    """
    response = predictor.handle_request(dict(
        type="add_prompt",
        session_id=session_id,
        frame_index=frame_idx,
        text=text,
    ))
    outputs = response["outputs"]

    # 检查是否检测到物体
    if "out_obj_ids" in outputs:
        obj_ids = outputs["out_obj_ids"]
        if hasattr(obj_ids, "__len__") and len(obj_ids) > 0:
            return True
    return False


def process_sequences(gpu_id, sequences_subset, args, shared_counter=None):
    """单 GPU worker：初始化 predictor，循环处理序列"""
    # 抑制 SAM3 内部输出
    sys.stdout = open(os.devnull, "w")             # print() → /dev/null
    logging.disable(logging.WARNING)                # 全局禁用 INFO + WARNING
    # monkey-patch tqdm：tqdm 默认写 stderr，env var 不一定生效
    import tqdm, tqdm.auto
    _orig_tqdm_init = tqdm.tqdm.__init__
    def _silent_tqdm_init(self, *args, **kwargs):
        kwargs["disable"] = True
        _orig_tqdm_init(self, *args, **kwargs)
    tqdm.tqdm.__init__ = _silent_tqdm_init

    torch.cuda.set_device(gpu_id)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    log(f"[GPU {gpu_id}] 正在初始化 SAM3 视频模型...")
    if args.checkpoint:
        log(f"[GPU {gpu_id}] 使用模型路径: {args.checkpoint}")

    from sam3.model.sam3_video_predictor import Sam3VideoPredictor

    # pkg_resources 和 sam3.__file__ 在某些环境下为 None，用绝对路径定位 bpe 文件
    bpe_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sam3", "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz",
    )

    predictor = Sam3VideoPredictor(checkpoint_path=args.checkpoint, bpe_path=bpe_path)
    log(f"[GPU {gpu_id}] SAM3 视频模型加载完成")

    total = len(sequences_subset)
    saved_count = 0
    empty_count = 0
    error_count = 0
    start_time = time.time()

    for seq_idx, (category, sequence, images_dir) in enumerate(sequences_subset, 1):
        seq_key = f"{category}/{sequence}"
        session_id = None

        try:
            frame_names = get_frame_names(images_dir)
            if not frame_names:
                log(f"[GPU {gpu_id}] 跳过空序列: {seq_key}")
                continue

            num_frames = len(frame_names)
            prompt_text = get_prompt(category)
            sequence_dir = images_dir.parent
            masks_dir = sequence_dir / "masks"
            tmp_masks_dir = sequence_dir / ".masks_tmp"

            # 清理可能残留的临时目录
            if tmp_masks_dir.exists():
                shutil.rmtree(tmp_masks_dir)

            # 1. 启动 session
            #    直接调用 model.init_state 以支持 offload_video_to_cpu 参数
            #    （Sam3VideoPredictor.start_session 不暴露此参数）
            with torch.inference_mode():
                inference_state = predictor.model.init_state(
                    resource_path=str(images_dir),
                    offload_video_to_cpu=args.offload_video_to_cpu,
                    async_loading_frames=True,
                )
            session_id = str(uuid.uuid4())
            predictor._ALL_INFERENCE_STATES[session_id] = {
                "state": inference_state,
                "session_id": session_id,
                "start_time": time.time(),
            }

            # 2. 尝试在不同帧添加 text prompt（回退策略）
            prompt_frames = [0, num_frames // 2, num_frames // 3]
            # 去重并过滤无效索引
            seen = set()
            unique_prompt_frames = []
            for fi in prompt_frames:
                if fi not in seen and 0 <= fi < num_frames:
                    seen.add(fi)
                    unique_prompt_frames.append(fi)
            prompt_frames = unique_prompt_frames

            prompt_success = False
            for attempt_idx, frame_idx in enumerate(prompt_frames):
                # 非第一次尝试时重置 session
                if attempt_idx > 0:
                    predictor.handle_request(dict(
                        type="reset_session",
                        session_id=session_id,
                    ))

                if try_add_prompt(predictor, session_id, frame_idx, prompt_text):
                    prompt_success = True
                    break

            if not prompt_success:
                # 所有帧都未检测到物体，创建空 masks 目录标记为已处理
                log(f"[GPU {gpu_id}] 未检测到物体: {seq_key}")
                os.makedirs(masks_dir, exist_ok=True)
                empty_count += 1
                predictor.handle_request(dict(
                    type="close_session",
                    session_id=session_id,
                ))
                session_id = None
                continue

            # 3. 传播到所有帧
            #    prompt 在第 0 帧时无需 backward，用 forward-only 跳过空的反向传播
            prompted_frame_idx = frame_idx
            propagation_direction = "forward" if prompted_frame_idx == 0 else "both"
            outputs_per_frame = {}
            for response in predictor.handle_stream_request(dict(
                type="propagate_in_video",
                session_id=session_id,
                propagation_direction=propagation_direction,
            )):
                outputs_per_frame[response["frame_index"]] = response["outputs"]

            # 4. 提取 mask 并保存（原子写入）
            os.makedirs(tmp_masks_dir, exist_ok=True)

            frames_saved = 0
            for frame_idx, out in outputs_per_frame.items():
                binary_masks = out["out_binary_masks"]

                if isinstance(binary_masks, torch.Tensor):
                    binary_masks = binary_masks.cpu().numpy()

                if binary_masks.size == 0 or len(binary_masks) == 0:
                    continue

                # 合并所有物体 mask 为一个二值图
                merged = np.any(binary_masks > 0, axis=0).astype(np.uint8) * 255

                if not merged.any():
                    continue

                # 用帧名保存
                if frame_idx < len(frame_names):
                    mask_path = tmp_masks_dir / frame_names[frame_idx]
                    Image.fromarray(merged).save(str(mask_path))
                    frames_saved += 1

            # 原子替换
            if frames_saved > 0:
                if masks_dir.exists():
                    shutil.rmtree(masks_dir)
                os.rename(tmp_masks_dir, masks_dir)
                saved_count += 1
            else:
                shutil.rmtree(tmp_masks_dir)
                os.makedirs(masks_dir, exist_ok=True)
                empty_count += 1

            # 5. 关闭 session
            predictor.handle_request(dict(
                type="close_session",
                session_id=session_id,
            ))
            session_id = None

        except Exception as e:
            log(f"[GPU {gpu_id}] 处理序列出错 {seq_key}: {e}")
            error_count += 1
            # 尝试关闭 session
            if session_id is not None:
                try:
                    predictor.handle_request(dict(
                        type="close_session",
                        session_id=session_id,
                    ))
                except Exception:
                    pass
                session_id = None
            # 清理临时目录
            tmp_dir = images_dir.parent / ".masks_tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)

        # 进度更新
        if shared_counter is not None:
            with shared_counter.get_lock():
                shared_counter.value += 1
        elif seq_idx % 10 == 0 or seq_idx == total:
            elapsed = time.time() - start_time
            rate = seq_idx / elapsed if elapsed > 0 else 0
            remaining = total - seq_idx
            eta_seconds = remaining / rate if rate > 0 else 0
            eta_h = int(eta_seconds // 3600)
            eta_m = int((eta_seconds % 3600) // 60)
            eta_s = int(eta_seconds % 60)
            pct = seq_idx / total * 100
            log(
                f"进度: {seq_idx}/{total} ({pct:.1f}%) | "
                f"{rate:.2f} seq/s | ETA {eta_h:02d}:{eta_m:02d}:{eta_s:02d}"
            )

    log(f"\n[GPU {gpu_id}] 处理完成！")
    log(f"[GPU {gpu_id}] 保存的序列: {saved_count}")
    log(f"[GPU {gpu_id}] 空序列（未检测到物体）: {empty_count}")
    log(f"[GPU {gpu_id}] 出错的序列: {error_count}")


def process_multi_gpu(args):
    """主函数：扫描序列、分配到各 GPU、启动 workers"""
    available_gpus = torch.cuda.device_count()
    if available_gpus == 0:
        log("没有检测到可用的 GPU！")
        return

    num_gpus = min(args.num_gpus, available_gpus) if args.num_gpus else available_gpus
    log(f"检测到 {available_gpus} 个 GPU，将使用 {num_gpus} 个")

    # 解析 categories
    target_categories = None
    if args.categories:
        target_categories = [c.strip() for c in args.categories.split(",")]

    log("正在扫描序列...")
    sequences = get_all_sequences(
        data_root=args.data_root,
        target_category=args.category,
        target_categories=target_categories,
        target_sequence=args.sequence,
        filter_dir=args.filter,
    )

    if args.category:
        log(f"指定类别: {args.category}")
    if target_categories:
        log(f"指定多个类别: {target_categories}")
    if args.sequence:
        log(f"指定序列: {args.sequence}")

    log(f"找到 {len(sequences)} 个待处理序列")
    if not sequences:
        log("没有找到任何待处理的序列！")
        return

    if num_gpus == 1:
        # 单 GPU 直接在主进程运行
        process_sequences(0, sequences, args)
        return

    # 多 GPU 并行
    mp.set_start_method("spawn", force=True)
    shared_counter = mp.Value('i', 0)

    # 分配序列到各 GPU
    seqs_per_gpu = len(sequences) // num_gpus
    subsets = []
    for i in range(num_gpus):
        start = i * seqs_per_gpu
        end = len(sequences) if i == num_gpus - 1 else (i + 1) * seqs_per_gpu
        subset = sequences[start:end]
        subsets.append(subset)
        log(f"GPU {i}: 分配 {len(subset)} 个序列")

    processes = []
    for gpu_id in range(num_gpus):
        p = mp.Process(
            target=process_sequences,
            args=(gpu_id, subsets[gpu_id], args, shared_counter),
        )
        p.start()
        processes.append(p)

    # 监控总进度
    total_sequences = len(sequences)
    monitor_start = time.time()
    while any(p.is_alive() for p in processes):
        time.sleep(5)
        done = shared_counter.value
        elapsed = time.time() - monitor_start
        rate = done / elapsed if elapsed > 0 else 0
        remaining = total_sequences - done
        eta_seconds = remaining / rate if rate > 0 else 0
        eta_h = int(eta_seconds // 3600)
        eta_m = int((eta_seconds % 3600) // 60)
        eta_s = int(eta_seconds % 60)
        pct = done / total_sequences * 100 if total_sequences > 0 else 0
        log(
            f"进度: {done}/{total_sequences} ({pct:.1f}%) | "
            f"{rate:.2f} seq/s | ETA {eta_h:02d}:{eta_m:02d}:{eta_s:02d}"
        )

    for p in processes:
        p.join()

    # 最终进度
    done = shared_counter.value
    elapsed = time.time() - monitor_start
    rate = done / elapsed if elapsed > 0 else 0
    log(f"进度: {done}/{total_sequences} (100.0%) | {rate:.2f} seq/s | 完成")


def main():
    parser = argparse.ArgumentParser(
        description="使用 SAM3 视频模式批量生成 masks（支持多GPU并行）"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/raw_images_v5",
        help="数据根目录 (默认: data/raw_images_v5)",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.3,
        help="置信度阈值 (默认: 0.3)",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="使用的 GPU 数量（默认: 全部）",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="指定单个类别",
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="指定多个类别，用逗号分隔 (例如: apple,banana,cake)",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        default=None,
        help="指定序列名称",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="过滤目录，只处理其中 keep.json 中列出的序列",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="模型检查点路径（默认: 从 HuggingFace 自动下载）",
    )
    parser.add_argument(
        "--offload-video-to-cpu",
        action="store_true",
        default=True,
        help="帧数据放 CPU 节省显存（默认: True）",
    )
    parser.add_argument(
        "--no-offload-video-to-cpu",
        dest="offload_video_to_cpu",
        action="store_false",
        help="帧数据放 GPU",
    )

    args = parser.parse_args()
    process_multi_gpu(args)


if __name__ == "__main__":
    main()
