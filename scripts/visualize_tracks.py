#!/usr/bin/env python3
"""
可视化 CoTracker 追踪结果。

对每个序列生成两个视频：
  - {category}_{sequence}_original.mp4  原始帧
  - {category}_{sequence}_tracked.mp4   叠加追踪点

Usage:
    python scripts/visualize_tracks.py \
        --seq_dirs data/original/apple/110_13051_23361 data/original/backpack/101_11748_20402 \
        --output_dir ./demo_videos --fps 10
"""

import os
import sys
import argparse
import numpy as np
import torch
import imageio
from pathlib import Path

# 添加 cowtracker 到 path 以复用 paint_point_track
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cowtracker"))
from cowtracker.utils.visualization import paint_point_track


def load_frames(image_dir):
    """从目录加载排序后的帧图片，返回 (T, H, W, C) uint8 numpy array。"""
    image_dir = Path(image_dir)
    image_files = sorted(
        f for f in image_dir.iterdir()
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']
    )
    if not image_files:
        raise ValueError(f"No images found in {image_dir}")

    from PIL import Image
    frames = [np.array(Image.open(f).convert('RGB')) for f in image_files]
    return np.stack(frames)


def write_video(frames, output_path, fps):
    """将 (T, H, W, C) uint8 帧写入 MP4（moov atom 在文件开头，兼容流式播放）。"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    writer = imageio.get_writer(
        output_path, fps=fps, macro_block_size=2,
        output_params=['-movflags', '+faststart'],
    )
    for frame in frames:
        writer.append_data(frame)
    writer.close()


def visualize_sequence(seq_dir, output_dir, fps):
    """对单个序列生成原始视频和追踪可视化视频。"""
    seq_dir = Path(seq_dir)
    image_dir = seq_dir / "images"
    tracks_path = seq_dir / "tracks.pt"

    category = seq_dir.parent.name
    sequence = seq_dir.name
    prefix = f"{category}_{sequence}"

    if not image_dir.exists():
        print(f"  跳过：images/ 不存在 ({seq_dir})")
        return
    if not tracks_path.exists():
        print(f"  跳过：tracks.pt 不存在 ({seq_dir})")
        return

    print(f"处理 {category}/{sequence} ...")

    # 加载帧
    frames = load_frames(image_dir)  # (T, H, W, C)
    T = frames.shape[0]

    # 1) 原始视频
    original_path = os.path.join(output_dir, f"{prefix}_original.mp4")
    write_video(frames, original_path, fps)
    print(f"  原始视频 → {original_path}  ({T} 帧)")

    # 2) 追踪可视化视频
    data = torch.load(tracks_path, map_location='cpu', weights_only=False)
    tracks = data['tracks']        # (1, T_track, N, 2)
    visibility = data['visibility']  # (1, T_track, N)

    # 帧数对齐
    T_track = tracks.shape[1]
    min_T = min(T, T_track)
    frames_vis = frames[:min_T]
    tracks = tracks[:, :min_T]
    visibility = visibility[:, :min_T]

    # 转换为 paint_point_track 格式: (N, T, 2) 和 (N, T)
    pts = tracks[0].permute(1, 0, 2).numpy()      # (N, T, 2)
    vis = visibility[0].permute(1, 0).numpy()       # (N, T)

    try:
        rendered = paint_point_track(frames_vis, pts, vis, rate=16, bkg_brightness=1.0)
    except torch.cuda.OutOfMemoryError:
        print(f"  GPU OOM，降采样到一半分辨率重试...")
        torch.cuda.empty_cache()
        H, W = frames_vis.shape[1], frames_vis.shape[2]
        new_H, new_W = H // 2, W // 2
        from PIL import Image as PILImage
        frames_small = np.stack([
            np.array(PILImage.fromarray(f).resize((new_W, new_H)))
            for f in frames_vis
        ])
        pts_small = pts.copy()
        pts_small[:, :, 0] *= new_W / W
        pts_small[:, :, 1] *= new_H / H
        rendered = paint_point_track(frames_small, pts_small, vis, rate=16, bkg_brightness=1.0)
    finally:
        torch.cuda.empty_cache()

    tracked_path = os.path.join(output_dir, f"{prefix}_tracked.mp4")
    write_video(rendered, tracked_path, fps)
    print(f"  追踪视频 → {tracked_path}  ({min_T} 帧, {pts.shape[0]} 点)")


def main():
    parser = argparse.ArgumentParser(description="可视化 CoTracker 追踪结果")
    parser.add_argument("--seq_dirs", nargs='+', required=True, help="序列目录路径列表")
    parser.add_argument("--output_dir", default="./demo_videos", help="输出目录")
    parser.add_argument("--fps", type=int, default=10, help="视频帧率 (默认 10)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    for seq_dir in args.seq_dirs:
        visualize_sequence(seq_dir, args.output_dir, args.fps)

    print(f"\n完成！所有视频保存在 {args.output_dir}/")


if __name__ == "__main__":
    main()
