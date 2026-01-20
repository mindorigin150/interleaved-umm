#!/usr/bin/env python3
"""
准备 demo 所需的图片
从指定的 JSON 文件中提取图片路径，并将图片复制到 demo 目录
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, List
import argparse


def load_json_file(json_path: str) -> dict:
    """加载 JSON 文件"""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_image_paths(data: dict) -> Dict[str, str]:
    """从 JSON 数据中提取所有图片路径"""
    images = data.get('images', {})
    return images


def copy_images_for_demo(
    json_files: List[str],
    source_root: str,
    demo_dir: str,
    keep_structure: bool = True
):
    """
    复制 demo 所需的图片

    Args:
        json_files: JSON 文件路径列表
        source_root: 图片源目录（实际图片存储位置）
        demo_dir: demo 输出目录
        keep_structure: 是否保持原有目录结构
    """
    source_root = Path(source_root)
    demo_dir = Path(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)

    # 统计信息
    total_images = 0
    copied_images = 0
    skipped_images = 0
    failed_images = 0

    print(f"[*] 开始处理 {len(json_files)} 个 JSON 文件...")

    for json_file in json_files:
        json_path = Path(json_file)
        if not json_path.exists():
            print(f"[Warning] JSON 文件不存在: {json_file}")
            continue

        print(f"\n[*] 处理: {json_file}")

        # 加载 JSON
        data = load_json_file(json_file)
        images = extract_image_paths(data)

        print(f"    找到 {len(images)} 张图片")

        # 复制每张图片
        for img_key, img_rel_path in images.items():
            total_images += 1

            # 构造源文件路径
            # img_rel_path 格式: data/raw_images_v3/category/sequence/images/frameXXX.jpg
            # 需要转换为实际路径
            rel_path = Path(img_rel_path)

            # 从相对路径中提取 category/sequence/images/frameXXX.jpg 部分
            # 假设格式为 data/raw_images_v3/...
            if rel_path.parts[0] == 'data' and len(rel_path.parts) > 2:
                # 跳过 'data/raw_images_v3' 部分
                actual_rel_path = Path(*rel_path.parts[2:])
            else:
                actual_rel_path = rel_path

            source_file = source_root / actual_rel_path

            # 构造目标文件路径
            if keep_structure:
                target_file = demo_dir / img_rel_path
            else:
                # 扁平化：使用 JSON 文件名 + 图片key 作为文件名
                json_name = json_path.stem  # 例如 task1_1
                ext = source_file.suffix
                target_file = demo_dir / f"{json_name}_{img_key}{ext}"

            # 检查源文件是否存在
            if not source_file.exists():
                print(f"    [FAIL] 源文件不存在: {source_file}")
                failed_images += 1
                continue

            # 检查目标文件是否已存在
            if target_file.exists():
                skipped_images += 1
                continue

            # 创建目标目录
            target_file.parent.mkdir(parents=True, exist_ok=True)

            # 复制文件
            try:
                shutil.copy2(source_file, target_file)
                copied_images += 1
            except Exception as e:
                print(f"    [FAIL] 复制失败 {img_key}: {e}")
                failed_images += 1

    # 打印统计信息
    print("\n" + "=" * 50)
    print("处理完成")
    print(f"总图片数: {total_images}")
    print(f"成功复制: {copied_images}")
    print(f"跳过(已存在): {skipped_images}")
    print(f"失败: {failed_images}")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description='准备 demo 所需的图片'
    )
    parser.add_argument(
        '--json_files',
        nargs='+',
        required=True,
        help='JSON 文件路径列表'
    )
    parser.add_argument(
        '--source_root',
        type=str,
        default='/run/determined/NAS1/public/lixinyuan/interleaved-co3d/data/original',
        help='图片源目录（实际图片存储位置）'
    )
    parser.add_argument(
        '--demo_dir',
        type=str,
        default='demo/images',
        help='demo 输出目录'
    )
    parser.add_argument(
        '--no_keep_structure',
        action='store_true',
        help='不保持原有目录结构，使用扁平化命名'
    )

    args = parser.parse_args()

    copy_images_for_demo(
        json_files=args.json_files,
        source_root=args.source_root,
        demo_dir=args.demo_dir,
        keep_structure=not args.no_keep_structure
    )


if __name__ == '__main__':
    main()
