"""
Depth Anything V3 (Nested) 多视角推理：生成 Metric 深度图 + 恢复相机位姿。

对 data/raw_images_v5/ 下所有 sequence 的 images/ 目录进行多视角联合推理，
使用 DA3NESTED-GIANT-LARGE-1.1 模型生成 metric depth（米）和相机位姿。

输出：
  - depth/<frame>.png  每帧深度图 (uint16 PNG, 值 = depth_meters * 1000, 即毫米)
  - camera_poses.npz   整个 sequence 的位姿 (extrinsics, intrinsics, filenames)

用法：
  conda activate da3
  export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  python scripts/run_depth_estimation.py --data_root data/raw_images_v5 \\
      --model_path /data2/models/DA3NESTED-GIANT-LARGE-1.1 --num_gpus 8
"""

import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import cv2
import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image
from tqdm import tqdm

DEPTH_SCALE = 1000  # depth_mm = depth_meters * 1000, 精度 1mm


def parse_args():
    parser = argparse.ArgumentParser(
        description="DA3 Nested 多视角深度估计 + 相机位姿恢复"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="data/raw_images_v5",
        help="数据根目录 (default: data/raw_images_v5)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="/data2/models/DA3NESTED-GIANT-LARGE-1.1",
        help="DA3 Nested 模型路径",
    )
    parser.add_argument(
        "--process_res",
        type=int,
        default=504,
        help="处理分辨率 (default: 504)",
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=None,
        help="使用 GPU 数量 (default: CUDA_VISIBLE_DEVICES 中的全部 GPU)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="强制重新处理所有 sequence（删除已有 depth/ 和 camera_poses.npz 后重跑）",
    )
    parser.add_argument(
        "--skip_poses",
        action="store_true",
        default=False,
        help="跳过相机位姿估计，只生成深度图 (default: False)",
    )
    return parser.parse_args()


def is_sequence_done(seq_path, skip_poses=False):
    """检查一个 sequence 是否已经处理完成。

    判断条件：
      1. depth/ 目录存在
      2. depth/ 下 .png 文件数 == images/ 下 .jpg 文件数
      3. 如果不跳过位姿，camera_poses.npz 必须存在
    """
    images_dir = os.path.join(seq_path, "images")
    depth_dir = os.path.join(seq_path, "depth")

    if not os.path.isdir(depth_dir):
        return False

    image_files = glob(os.path.join(images_dir, "*.jpg"))
    depth_files = glob(os.path.join(depth_dir, "*.png"))

    if len(depth_files) != len(image_files) or len(image_files) == 0:
        return False

    if not skip_poses:
        poses_file = os.path.join(seq_path, "camera_poses.npz")
        if not os.path.isfile(poses_file):
            return False

    return True


def collect_sequences(data_root, force, skip_poses):
    """收集所有待处理的 sequence 路径。

    如果 force=True，删除已有的 depth/ 和 camera_poses.npz 后重新处理。
    """
    sequences = []
    skipped = 0
    cleaned = 0

    categories = sorted(
        d
        for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d))
    )

    for category in categories:
        category_path = os.path.join(data_root, category)
        seq_ids = sorted(
            d
            for d in os.listdir(category_path)
            if os.path.isdir(os.path.join(category_path, d))
        )
        for seq_id in seq_ids:
            seq_path = os.path.join(category_path, seq_id)
            images_dir = os.path.join(seq_path, "images")

            # 必须有 images/ 目录
            if not os.path.isdir(images_dir):
                continue

            if force:
                # 删除已有输出
                depth_dir = os.path.join(seq_path, "depth")
                poses_file = os.path.join(seq_path, "camera_poses.npz")
                if os.path.isdir(depth_dir) or os.path.isfile(poses_file):
                    cleaned += 1
                if os.path.isdir(depth_dir):
                    shutil.rmtree(depth_dir)
                if os.path.isfile(poses_file):
                    os.remove(poses_file)
            else:
                if is_sequence_done(seq_path, skip_poses):
                    skipped += 1
                    continue

            sequences.append(seq_path)

    return sequences, skipped, cleaned


def split_into_chunks(lst, n):
    """将列表尽量均匀地分成 n 份。"""
    chunks = [[] for _ in range(n)]
    for i, item in enumerate(lst):
        chunks[i % n].append(item)
    return chunks


def save_results(prediction, image_files, seq_path, skip_poses):
    """保存推理结果（深度图 + 位姿）到磁盘。在后台线程中运行。

    深度图保存为 uint16 PNG，值 = depth_meters * 1000（毫米），
    最大可表示 65.535 米。
    """
    # --- 保存深度图 ---
    depth_dir = os.path.join(seq_path, "depth")
    os.makedirs(depth_dir, exist_ok=True)

    for i, img_file in enumerate(image_files):
        depth_map = prediction.depth[i]  # (H_proc, W_proc) at process_res

        # resize 回原图尺寸
        with Image.open(img_file) as img:
            orig_w, orig_h = img.size  # PIL: (width, height)

        depth_resized = cv2.resize(
            depth_map,
            (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR,
        )

        # float32 米 -> uint16 毫米
        depth_mm = np.clip(depth_resized * DEPTH_SCALE, 0, 65535).astype(np.uint16)

        stem = os.path.splitext(os.path.basename(img_file))[0]
        cv2.imwrite(os.path.join(depth_dir, f"{stem}.png"), depth_mm)

    # --- 保存相机位姿 ---
    if not skip_poses and prediction.extrinsics is not None:
        filenames = np.array(
            [os.path.basename(f) for f in image_files], dtype=object
        )

        # extrinsics shape: (N, 3, 4) 或 (N, 4, 4)
        extrinsics = prediction.extrinsics
        if extrinsics.ndim == 3 and extrinsics.shape[1] == 4:
            # (N, 4, 4) -> (N, 3, 4) 去掉最后一行 [0,0,0,1]
            extrinsics = extrinsics[:, :3, :]

        np.savez(
            os.path.join(seq_path, "camera_poses.npz"),
            extrinsics=extrinsics.astype(np.float32),  # (N, 3, 4)
            intrinsics=prediction.intrinsics.astype(np.float32),  # (N, 3, 3)
            filenames=filenames,
        )


def process_sequence(model, seq_path, process_res, skip_poses):
    """处理单个 sequence：生成深度图和位姿。

    Args:
        model: DA3 模型实例
        seq_path: sequence 目录路径
        process_res: 处理分辨率
        skip_poses: 是否跳过位姿保存

    Returns:
        (prediction, image_files) 供异步保存使用
    """
    images_dir = os.path.join(seq_path, "images")
    image_files = sorted(glob(os.path.join(images_dir, "*.jpg")))

    if len(image_files) == 0:
        return None

    # 多视角联合推理
    prediction = model.inference(
        image=image_files,
        process_res=process_res,
        infer_gs=False,
        use_ray_pose=False,
    )

    return (prediction, image_files)


def worker(rank, gpu_id, sequence_list, model_path, process_res, skip_poses):
    """单个 GPU worker 进程。

    使用 ThreadPoolExecutor 将磁盘 I/O（保存 PNG）放到后台线程，
    使 GPU 推理和磁盘写入流水线化，避免 GPU 空等。
    """
    # 设置 GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda:0")

    # 加载模型
    from depth_anything_3.api import DepthAnything3

    print(f"[Worker {rank}] Loading model on GPU {gpu_id}...")
    model = DepthAnything3.from_pretrained(model_path)
    model.to(device)
    model.eval()
    print(
        f"[Worker {rank}] Model loaded. Processing {len(sequence_list)} sequences."
    )

    # 处理 sequences —— GPU 推理与磁盘写入流水线
    failed = []
    save_executor = ThreadPoolExecutor(max_workers=2)
    pending_future = None

    for idx, seq_path in enumerate(
        tqdm(
            sequence_list,
            desc=f"GPU {gpu_id}",
            position=rank,
            leave=True,
        )
    ):
        try:
            result = process_sequence(model, seq_path, process_res, skip_poses)
            if result is not None:
                prediction, image_files = result
                # 等待上一个保存任务完成（如果有的话）
                if pending_future is not None:
                    pending_future.result()  # 抛出异常如果保存失败
                # 提交当前保存任务到后台线程
                pending_future = save_executor.submit(
                    save_results, prediction, image_files, seq_path, skip_poses
                )
        except Exception as e:
            rel_path = os.path.relpath(seq_path)
            print(f"[Worker {rank}] Error processing {rel_path}: {e}")
            failed.append((seq_path, str(e)))

    # 等待最后一个保存任务完成
    if pending_future is not None:
        try:
            pending_future.result()
        except Exception as e:
            print(f"[Worker {rank}] Error saving last sequence: {e}")

    save_executor.shutdown(wait=True)

    if failed:
        print(f"[Worker {rank}] {len(failed)} sequences failed:")
        for path, err in failed:
            print(f"  {os.path.relpath(path)}: {err}")

    return failed


def main():
    args = parse_args()

    # 从 CUDA_VISIBLE_DEVICES 读取可用 GPU
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible:
        gpu_ids = [int(x.strip()) for x in cuda_visible.split(",") if x.strip()]
    else:
        gpu_ids = list(range(torch.cuda.device_count()))

    if len(gpu_ids) == 0:
        print("Error: No GPUs available. Set CUDA_VISIBLE_DEVICES or check GPU status.")
        sys.exit(1)

    num_gpus = args.num_gpus if args.num_gpus is not None else len(gpu_ids)
    num_gpus = min(num_gpus, len(gpu_ids))
    gpu_ids = gpu_ids[:num_gpus]

    print(f"Data root:     {args.data_root}")
    print(f"Model path:    {args.model_path}")
    print(f"Process res:   {args.process_res}")
    print(f"GPUs:          {gpu_ids} ({num_gpus} total)")
    print(f"Force rerun:   {args.force}")
    print(f"Skip poses:    {args.skip_poses}")
    print()

    # 收集待处理 sequences
    print("Collecting sequences...")
    sequences, skipped, cleaned = collect_sequences(
        args.data_root, args.force, args.skip_poses
    )
    if args.force and cleaned > 0:
        print(f"Cleaned {cleaned} existing sequences (deleted depth/ and camera_poses.npz).")
    print(
        f"Found {len(sequences)} sequences to process, {skipped} already done."
    )

    if len(sequences) == 0:
        print("Nothing to do. Exiting.")
        return

    # 单 GPU 模式：直接在主进程处理
    if num_gpus == 1:
        worker(0, gpu_ids[0], sequences, args.model_path, args.process_res, args.skip_poses)
        return

    # 多 GPU 模式：按 GPU 数量分片
    chunks = split_into_chunks(sequences, num_gpus)
    for i, chunk in enumerate(chunks):
        print(f"  GPU {gpu_ids[i]}: {len(chunk)} sequences")

    # 启动多进程
    mp.set_start_method("spawn", force=True)
    processes = []
    for rank in range(num_gpus):
        if len(chunks[rank]) == 0:
            continue
        p = mp.Process(
            target=worker,
            args=(
                rank,
                gpu_ids[rank],
                chunks[rank],
                args.model_path,
                args.process_res,
                args.skip_poses,
            ),
        )
        p.start()
        processes.append(p)

    # 等待所有进程完成
    for p in processes:
        p.join()

    print("\nAll done!")


if __name__ == "__main__":
    main()
