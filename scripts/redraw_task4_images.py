"""
基于已有 JSONL metadata 重绘 task4 标记点图片。
不重新运行生成逻辑，只用新的 RADIUS/颜色/字体重绘圆点和标签。
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from tqdm import tqdm

import torch
from PIL import Image

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from task_generation.visualizer import draw_circle_with_text


def parse_frame_index(filename):
    """从文件名提取帧索引，如 frame000060_source.jpg → 60"""
    m = re.match(r"frame(\d+)_(source|target)\.jpg", filename)
    if m:
        return int(m.group(1)), m.group(2)
    return None, None


def load_tracks(tracks_path):
    data = torch.load(tracks_path, map_location="cpu")
    return data["tracks"]  # (1, T, N, 2)


def redraw_images(jsonl_dir, data_root, image_root, radius, font_size, color):
    # 收集所有 JSONL 文件
    jsonl_files = sorted(Path(jsonl_dir).rglob("*.jsonl"))
    if not jsonl_files:
        print(f"No JSONL files found in {jsonl_dir}")
        return

    print(f"Found {len(jsonl_files)} JSONL files")

    # 缓存 tracks 避免重复加载
    tracks_cache = {}

    total = 0
    success = 0
    skipped = 0

    # 先统计总数
    for jf in jsonl_files:
        with open(jf) as f:
            total += sum(1 for _ in f)

    pbar = tqdm(total=total, desc="Redrawing")

    for jsonl_file in jsonl_files:
        with open(jsonl_file) as f:
            for line in f:
                pbar.update(1)
                entry = json.loads(line.strip())

                cat = entry["category"]
                seq = entry["sequence"]
                task_info = entry["task_info"]
                images = entry["images"]

                frame_indices = task_info["frame_indices"]
                point_indices = task_info["point_indices"]
                source_labels = task_info["source_labels"]
                target_labels = task_info["target_labels"]

                # 加载 tracks
                seq_dir = os.path.join(data_root, cat, seq)
                tracks_path = os.path.join(seq_dir, "tracks.pt")

                if not os.path.exists(tracks_path):
                    skipped += 1
                    continue

                cache_key = f"{cat}/{seq}"
                if cache_key not in tracks_cache:
                    tracks_cache[cache_key] = load_tracks(tracks_path)
                tracks = tracks_cache[cache_key]

                # 遍历所有图片路径，重绘
                for img_key, img_rel_path in images.items():
                    filename = os.path.basename(img_rel_path)
                    f_idx, img_type = parse_frame_index(filename)
                    if f_idx is None:
                        continue

                    # 加载原始帧
                    orig_frame_path = os.path.join(
                        seq_dir, "images", f"frame{f_idx:06d}.jpg"
                    )
                    if not os.path.exists(orig_frame_path):
                        skipped += 1
                        continue

                    img = Image.open(orig_frame_path).convert("RGB")

                    # 选择标签
                    labels = source_labels if img_type == "source" else target_labels

                    # 绘制所有点
                    for i, p_idx in enumerate(point_indices):
                        coord = tracks[0, f_idx - 1, p_idx].numpy()
                        img = draw_circle_with_text(
                            rgb=img,
                            coord=(int(coord[0]), int(coord[1])),
                            radius=radius,
                            text=labels[i],
                            color=color,
                            font_size=font_size,
                        )

                    # 保存到 JSONL 引用的路径
                    output_path = os.path.join(image_root, img_rel_path)
                    os.makedirs(os.path.dirname(output_path), exist_ok=True)
                    img.save(output_path)

                success += 1

    pbar.close()

    # 清理缓存
    tracks_cache.clear()

    print(f"\nDone: {success} entries processed, {skipped} skipped")


def main():
    parser = argparse.ArgumentParser(description="Redraw task4 images from existing metadata")
    parser.add_argument("--jsonl_dir", type=str, required=True,
                        help="Directory containing train/val/test JSONL subdirs")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root of original data (with tracks.pt and images/)")
    parser.add_argument("--image_root", type=str, required=True,
                        help="Root for resolving JSONL image paths")
    parser.add_argument("--radius", type=int, default=15)
    parser.add_argument("--font_size", type=int, default=36)
    parser.add_argument("--color", type=str, default="255,0,0",
                        help="RGB color as comma-separated values")
    args = parser.parse_args()

    color = tuple(int(c) for c in args.color.split(","))

    redraw_images(
        jsonl_dir=args.jsonl_dir,
        data_root=args.data_root,
        image_root=args.image_root,
        radius=args.radius,
        font_size=args.font_size,
        color=color,
    )


if __name__ == "__main__":
    main()
