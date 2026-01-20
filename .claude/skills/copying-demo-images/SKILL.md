---
name: copying-demo-images
description: 准备 demo 所需的图片，从指定的 JSON 文件中提取图片路径并复制到 demo 目录。当在制作 demo 时，需要将 demo 涉及到的图片从原始数据文件夹复制到 demo 文件夹下时使用。
---



## Usage

```bash
python scripts/copy_images.py --json_files <json_file1> <json_file2> ... [options]
```

## Arguments

- `--json_files`: JSON 文件路径列表（必需）
- `--source_root`: 图片源目录，默认为 `/run/determined/NAS1/public/lixinyuan/interleaved-co3d/data/original`
- `--demo_dir`: demo 输出目录，默认为 `demo/images`
- `--no_keep_structure`: 不保持原有目录结构，使用扁平化命名

## Example

```bash
# 处理所有 task1 示例
python scripts/copy_images.py --json_files data/examples/task1_*.json --demo_dir demo/images

# 处理特定文件并使用扁平化命名
python scripts/copy_images.py --json_files data/examples/task1_1.json data/examples/task3_1.json --no_keep_structure
```
