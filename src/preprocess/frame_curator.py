"""
帧级数据策展工具：负责 CO3D 序列的帧数检查、缺帧修复计划生成，以及过暗图像检测。

本模块的设计目标是：
1. 将所有“帧数量 / 连续缺失 / 过暗”相关的筛选逻辑统一到 src 层，便于脚本和其他模块复用；
2. 提供可序列化的行动计划（action_plan），而不是直接在函数内部修改数据，方便先预演再执行；
3. 提供基础统计信息（per_category stats），用于后续可视化和论文中对清洗策略的量化描述。

注意：
- 所有对磁盘的实际修改（删除序列、复制补帧）集中在 execute_action_plan 函数；
- 打印信息使用英文（便于与其他日志系统对齐），注释和文档字符串使用中文。
"""

import math
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image


def is_image_too_dark(
    image_path: Path, dark_threshold: int, dark_percentage: float
) -> bool:
    """
    检查单张图片是否“整体过暗”。

    参数：
        image_path: 图片路径。
        dark_threshold: 将像素视为“暗像素”的亮度阈值（0–255）。
        dark_percentage: 暗像素占比阈值，超过该比例则认为整张图片过暗。

    返回：
        True 表示该图片应被视为过暗，False 表示亮度正常或无法判断。

    说明：
        - 当前策略是在灰度空间统计像素值 < dark_threshold 的比例；
        - 如果图像加载失败，函数会打印 warning 并返回 False（避免误删）。
    """
    try:
        img = Image.open(image_path).convert("L")
        np_img = np.array(img)
        return (np.sum(np_img < dark_threshold) / np_img.size) > dark_percentage
    except Exception as e:
        print(f"  [Warning] Failed to load image: {image_path}, error: {e}")
        return False


def find_missing_frames(
    image_files: Iterable[str], expected_max_frame: int
) -> Tuple[List[int], Dict[int, str]]:
    """
    根据文件名找出缺失的帧编号和已存在的帧映射。

    参数：
        image_files: 当前序列中实际存在的图像文件名列表（不含路径）。
        expected_max_frame: 理论上该序列应包含的最大帧号（通常是 202）。

    返回：
        missing_frame_nums: 按升序排序的缺失帧编号列表。
        frame_map: 从帧编号到文件名的映射，用于后续补帧时定位源文件。

    说明：
        - 默认假设文件名中包含连续数字作为帧编号，例如 "frame_000123.jpg"；
        - 如果某个文件名无法解析出帧号，会抛出 ValueError，调用方应保证命名规范。
    """

    def get_frame_num(filename: str) -> int:
        match = re.search(r"(\d+)", filename)
        if not match:
            raise ValueError(f"无法从文件名中解析帧号: {filename}")
        return int(match.group(1))
    
    if not image_files:
        return list(range(1, expected_max_frame + 1)), {}

    existing_frames = {get_frame_num(f) for f in image_files}
    expected_frames = set(range(1, expected_max_frame + 1))
    missing_frame_nums = sorted(list(expected_frames - existing_frames))
    frame_map = {get_frame_num(f): f for f in image_files}
    
    return missing_frame_nums, frame_map


def find_consecutive_missing_chunks(missing_frame_nums: List[int]) -> List[List[int]]:
    """
    将缺失的帧号列表分组为连续的块。

    示例：
        [1, 2, 4, 5, 6] -> [[1, 2], [4, 5, 6]]

    参数：
        missing_frame_nums: 已按升序排序的缺失帧编号列表。

    返回：
        连续缺失块组成的列表，每个元素是一个连续帧编号列表。

    用途：
        - 后续可以对“连续缺失的长度”施加约束，例如：
          如果某个块的长度 > max_consecutive_missing，则整条序列直接删除。
    """
    if not missing_frame_nums:
        return []
    
    chunks = []
    current_chunk = [missing_frame_nums[0]]
    for i in range(1, len(missing_frame_nums)):
        if missing_frame_nums[i] == missing_frame_nums[i-1] + 1:
            current_chunk.append(missing_frame_nums[i])
        else:
            chunks.append(current_chunk)
            current_chunk = [missing_frame_nums[i]]
    chunks.append(current_chunk)
    return chunks


def plan_patching_actions(missing_chunks: List[List[int]], frame_map: Dict[int, str]) -> List[Dict[str, str]]:
    """
    为每个缺失块规划修复动作，采用“中间点分割”的补帧策略。

    参数：
        missing_chunks: 由缺失帧块组成的列表，每个块是一个连续帧号列表。
        frame_map: 从帧编号到已有文件名的映射。

    返回：
        actions: 补帧行动列表，每个元素是形如：
            {
                "source": "frame_000010.jpg",  # 被复制的源文件名
                "target": "frame_000011.jpg",  # 新生成的目标文件名
            }

    策略说明：
        - 对每个缺失块，首先向前/向后寻找最近的有效帧，用作候选源帧；
        - 如果前后都不存在有效帧，则该块跳过（无法修复）；
        - 对缺失块按中点切分：
            - 前半部分统一用前面的源帧复制；
            - 后半部分统一用后面的源帧复制；
        - 目标文件名通过替换文件名中的数字部分生成，保持零填充长度不变。

    注意：
        - 本函数只生成“应该复制哪些文件”的计划，不会真正进行 I/O 操作；
        - 实际复制由 execute_action_plan 负责。
    """
    actions = []
    for chunk in missing_chunks:
        # 1. 寻找该缺失块前后的有效帧
        before_num = chunk[0] - 1
        while before_num > 0 and before_num not in frame_map:
            before_num -= 1

        after_num = chunk[-1] + 1
        # (假设序列不会在最后几帧全部缺失)
        while after_num not in frame_map:
            after_num += 1
            if after_num > max(frame_map.keys()) + 5: # 防止无限循环
                after_num = -1
                break
        
        # 确定用来填充的源
        source_before = frame_map.get(before_num)
        source_after = frame_map.get(after_num)

        if not source_before and not source_after:
            continue # 如果前后都找不到帧，无法修复

        # 2. 中间点分割逻辑
        mid_point_index = math.ceil(len(chunk) / 2)
        
        # 用前面的帧填充前半部分
        for i in range(mid_point_index):
            missing_num = chunk[i]
            source_filename = source_before if source_before else source_after
            base_name, ext = os.path.splitext(source_filename)
            num_str_match = re.search(r'(\d+)$', base_name)
            if num_str_match:
                num_str = num_str_match.group(1)
                target_filename = base_name[:-len(num_str)] + str(missing_num).zfill(len(num_str)) + ext
                actions.append({"source": source_filename, "target": target_filename})

        # 用后面的帧填充后半部分
        for i in range(mid_point_index, len(chunk)):
            missing_num = chunk[i]
            source_filename = source_after if source_after else source_before
            base_name, ext = os.path.splitext(source_filename)
            num_str_match = re.search(r'(\d+)$', base_name)
            if num_str_match:
                num_str = num_str_match.group(1)
                target_filename = base_name[:-len(num_str)] + str(missing_num).zfill(len(num_str)) + ext
                actions.append({"source": source_filename, "target": target_filename})
            
    return actions


def build_action_plan(
    data_dir: Path,
    categories: Iterable[str] | None,
    expected_frames: int,
    patch_threshold: int,
    max_consecutive_missing: int,
    dark_threshold: int,
    dark_percent: float,
) -> Tuple[Dict[str, list], Dict[str, Dict[str, int]]]:
    """
    扫描数据目录并构建“删除 / 补帧”的行动计划，同时返回基础统计信息。

    参数：
        data_dir:
            CO3D 数据根目录，内部按类别组织，例如：
                data_dir/
                    ├─ category_a/
                    │   ├─ seq_000001/
                    │   │   └─ images/*.jpg
                    │   └─ ...
                    └─ category_b/...
        categories:
            需要处理的类别名列表；为 None 时会自动扫描 data_dir 下所有子目录。
        expected_frames:
            理论上完整序列应包含的帧数（例如 202）。
        patch_threshold:
            “可修复”的下限。如果实际帧数 < patch_threshold，则整条序列被标记删除；
            否则进入缺帧分析与补帧规划。
        max_consecutive_missing:
            允许的最大连续缺失帧数。如果某个缺失块长度超过该阈值，则序列直接删除。
        dark_threshold:
            判定“暗像素”的灰度阈值（0–255）。
        dark_percent:
            如果暗像素占比超过该值，则视为整条序列有“过暗图片”，直接删除。

    返回：
        action_plan:
            {
                "delete_sequences": [
                    {"category": "...", "sequence": "...", "reason": "..."},
                    ...
                ],
                "patch_sequences": [
                    {
                        "category": "...",
                        "sequence": "...",
                        "image_dir": "...",
                        "actions": [{"source": "...", "target": "..."}, ...]
                    },
                    ...
                ],
            }
        stats:
            每个类别的基础统计信息，用于后续可视化或汇报：
            {
                "category_a": {
                    "sequences_scanned": ...,
                    "sequences_deleted": ...,
                    "sequences_patched": ...,
                },
                ...
            }

    使用建议：
        - 典型流程是先调用本函数得到计划（预演），检查 JSON 是否符合预期；
        - 确认后再将 action_plan 传给 execute_action_plan，执行真实的文件操作。
    """
    if not data_dir.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")

    if categories is None:
        categories_to_process = [
            d.name for d in data_dir.iterdir() if d.is_dir()
        ]
    else:
        categories_to_process = list(categories)

    print(f"Processing {len(categories_to_process)} categories...")

    action_plan: Dict[str, list] = {"delete_sequences": [], "patch_sequences": []}
    stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {
            "sequences_scanned": 0,
            "sequences_deleted": 0,
            "sequences_patched": 0,
        }
    )

    for category in sorted(categories_to_process):
        category_path = data_dir / category
        if not category_path.is_dir():
            continue

        print(f"\n[Scanning category] {category}")

        try:
            sequences = [
                d.name
                for d in category_path.iterdir()
                if d.is_dir()
            ]
        except FileNotFoundError:
            continue

        for sequence in sorted(sequences):
            stats[category]["sequences_scanned"] += 1

            sequence_path = category_path / sequence
            image_dir = sequence_path / "images"
            if not image_dir.is_dir():
                continue

            try:
                all_images = sorted(
                    f.name
                    for f in image_dir.iterdir()
                    if f.suffix.lower() in {".png", ".jpg", ".jpeg"}
                )
            except FileNotFoundError:
                continue

            # 1. 检查图像过暗（零容忍策略）
            is_dark_sequence = False
            for img_name in all_images:
                img_path = image_dir / img_name
                if is_image_too_dark(img_path, dark_threshold, dark_percent):
                    reason = f"Dark image detected: {img_name}"
                    action_plan["delete_sequences"].append(
                        {
                            "category": category,
                            "sequence": sequence,
                            "reason": reason,
                        }
                    )
                    stats[category]["sequences_deleted"] += 1
                    print(f"  Mark for deletion: {sequence} ({reason})")
                    is_dark_sequence = True
                    break
            if is_dark_sequence:
                continue

            # 2. 检查序列完整性
            frame_count = len(all_images)
            if frame_count >= expected_frames:
                continue

            if frame_count < patch_threshold:
                reason = (
                    "Too few frames "
                    f"(only {frame_count}, below patch_threshold {patch_threshold})"
                )
                action_plan["delete_sequences"].append(
                    {
                        "category": category,
                        "sequence": sequence,
                        "reason": reason,
                    }
                )
                stats[category]["sequences_deleted"] += 1
                print(f"  Mark for deletion: {sequence} ({reason})")
                continue

            # 帧数在可修复范围内，进行详细检查
            missing_nums, frame_map = find_missing_frames(
                all_images, expected_frames
            )
            missing_chunks = find_consecutive_missing_chunks(missing_nums)

            # 检查是否存在“过长”的连续缺失块
            long_gap_found = False
            for chunk in missing_chunks:
                if len(chunk) > max_consecutive_missing:
                    reason = (
                        "Long consecutive missing frames "
                        f"({len(chunk)} > max_consecutive_missing {max_consecutive_missing})"
                    )
                    action_plan["delete_sequences"].append(
                        {
                            "category": category,
                            "sequence": sequence,
                            "reason": reason,
                        }
                    )
                    stats[category]["sequences_deleted"] += 1
                    print(f"  Mark for deletion: {sequence} ({reason})")
                    long_gap_found = True
                    break

            if long_gap_found:
                continue

            # 如果没有长缺失，则计划修复
            print(
                f"  Plan to patch: {sequence} "
                f"(has {frame_count} frames, missing {len(missing_nums)} frames)"
            )
            patch_actions = plan_patching_actions(missing_chunks, frame_map)

            if patch_actions:
                action_plan["patch_sequences"].append(
                    {
                        "category": category,
                        "sequence": sequence,
                        "image_dir": str(image_dir),
                        "actions": patch_actions,
                    }
                )
                stats[category]["sequences_patched"] += 1

    return action_plan, stats


def execute_action_plan(action_plan: Dict[str, list], data_dir: Path) -> Dict[str, int]:
    """
    根据行动计划执行删除与补帧操作，并返回整体统计。

    参数：
        action_plan:
            由 build_action_plan 生成的行动计划字典。
        data_dir:
            CO3D 数据根目录，用于定位具体的序列路径。

    返回：
        一个包含整体执行结果的统计字典，例如：
        {
            "deleted_folders": 123,
            "patched_frames": 456,
        }

    说明：
        - 函数会逐条遍历 delete_sequences / patch_sequences；
        - 删除目录使用 shutil.rmtree，补帧使用 shutil.copy2；
        - 如果某个操作失败，会打印错误信息但不中断整个流程。
    """
    print("\n--- Execution mode: applying action plan on disk ---")

    deleted_count = 0
    patched_frame_count = 0

    for item in action_plan["delete_sequences"]:
        seq_path = data_dir / item["category"] / item["sequence"]
        if seq_path.is_dir():
            try:
                shutil.rmtree(seq_path)
                print(f"  Deleted sequence folder: {seq_path}")
                deleted_count += 1
            except Exception as e:  # noqa: BLE001
                print(f"  [Error] Failed to delete: {seq_path}, error: {e}")

    for item in action_plan["patch_sequences"]:
        print(f"  Patching sequence: {item['sequence']}")
        image_dir = Path(item["image_dir"])
        for action in item["actions"]:
            source_path = image_dir / action["source"]
            target_path = image_dir / action["target"]
            if source_path.exists() and not target_path.exists():
                try:
                    shutil.copy2(source_path, target_path)
                    patched_frame_count += 1
                except Exception as e:  # noqa: BLE001
                    print(
                        f"    [Error] Failed to copy: {source_path} -> {target_path}, error: {e}"
                    )

    print(f"--- Deleted sequence folders: {deleted_count} ---")
    print(f"--- Patched frames: {patched_frame_count} ---")
    print("\nAll operations completed.")

    return {
        "deleted_folders": deleted_count,
        "patched_frames": patched_frame_count,
    }
