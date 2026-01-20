"""
**任务名称：** 跨视角目标点匹配 / 旋转视角下的关键点对应

**场景设定：**
在一个静态场景中，保持物体位置固定，摄像机围绕物体进行旋转拍摄。

**输入数据：**
1.  **源视图（Source View）：** 摄像机在初始视角拍摄的物体图像，图像上标注了几个关键点，并且关键点旁边有 source_label
2.  **目标视图（Target View）：** 摄像机旋转到新视角后拍摄的同一物体图像。该图像上标注了若干个候选点，旁边标有 target_label。

**任务目标：**
模型需要分析两张图像的几何与纹理特征，从目标视图的候选点集合中，识别出哪一个点与源视图中的点 $A$ 对应于物体表面的同一物理位置（例如，如果点 2 与点 $A$ 是同一点，模型应输出 2）。


1.
The {object} in the initial view <image_start>[image_1]<image_end> remains **static**, with {num_points} points marked with labels (e.g., {source_label_1}, {source_label_2}, etc.).

Imagine a camera rotating around this {object} to a new position. The final view captured from this new angle is shown below, with four candidate points marked as **{source_label_1, source_label_2, source_label_3, source_label_4}**.

Based on the visual features and geometry, which of the numbered points in the final view corresponds to the **same physical location** as point **A** in the inital view?

**Final view**：<image_start>[image_2]<image_end>

A. Point {target_label_1}
B. Point {target_label_2}
C. Point {target_label_3}
D. Point {target_label_4}


核心流程：
1. 在整条序列上按几何约束选出 num_frames 个视角（单向旋转、跨度 < max_angle）。
2. 在这些帧上选出 num_points 个共同可见、彼此足够远的 2D 点。
3. 画出带 source_label 的起始视图、带 target_label 的终止视图。
4. 构造 QA 文本和 oracle chain（含 query 点在各 reasoning image 上的坐标）。
"""


import random
import torch
import argparse
import os
import json
from tqdm import tqdm
import numpy as np
from .visualizer import draw_circle_with_text
from .utils import (
    CO3DDataLoader,
    get_sequence_geometry_pca,
    load_frames_from_directory,
    get_relative_yaw,
    save_jsonl_splits,
    decompose_angle,
    format_image_path,
)


# ------------------------------------------------------------
# 公共几何工具：计算相对 yaw
# ------------------------------------------------------------
def get_all_relative_angles(start_idx, all_frames, seq_data_dict, mean_center, basis):
    """
    计算序列中所有帧相对于 start_idx 的 yaw 角度。

    Returns:
        list[dict]: [{'idx': frame_idx, 'angle': relative_yaw_deg}, ...]
    """
    start_info = seq_data_dict[start_idx]
    results = []

    for f_idx in all_frames:
        if f_idx == start_idx:
            results.append({"idx": f_idx, "angle": 0.0})
            continue

        f_info = seq_data_dict[f_idx]
        yaw = get_relative_yaw(
            start_info["R"],
            start_info["T"],
            f_info["R"],
            f_info["T"],
            mean_center,
            basis,
        )
        results.append({"idx": f_idx, "angle": yaw})

    return results


# ------------------------------------------------------------
# Step 1: 按几何约束选帧
# ------------------------------------------------------------
def select_frames_by_geometry(
    seq_name,
    loader,
    num_frames: int,
    min_interval: float,
    max_interval: float,
    max_angle: float,
    max_attempts: int = 5000,
):
    """
    在整条序列上选择一组帧 [f0, f1, ..., f_{num_frames-1}]，
    满足：
      - 相对 f0 的 yaw 单调递增（或递减）；
      - 相邻两帧角度间隔在 [min_interval, max_interval] 之间；
      - 整段跨度 |yaw(f_{last})| <= max_angle (< 180°).

    Returns:
        frame_indices: list[int]  按时间顺序的帧索引
        angles:        list[float] 与 frame_indices 对应的相对 yaw（相对于 f0）
        all_rel_data:  list[dict]  整条序列所有帧的角度信息（用于 oracle chain）
    """
    seq_data_dict = loader.seq_data[seq_name]
    frames = sorted(loader.get_frames(seq_name))

    if len(frames) < num_frames:
        return None, None, None

    # 计算场景几何，用于 yaw 计算
    mean_center, basis, _ = get_sequence_geometry_pca(seq_data_dict)

    for _ in range(max_attempts):
        # 留出后面至少 num_frames-1 个索引，增加成功率
        if len(frames) > num_frames:
            candidate_starts = frames[: -(num_frames - 1)]
        else:
            candidate_starts = frames

        start_idx = random.choice(candidate_starts)

        # 计算所有帧相对 start 的角度
        all_rel_data = get_all_relative_angles(
            start_idx, frames, seq_data_dict, mean_center, basis
        )

        # 构造链条
        chain = [{"idx": start_idx, "angle": 0.0}]
        future_candidates = [x for x in all_rel_data if x["idx"] > start_idx]

        for _step in range(num_frames - 1):
            last = chain[-1]
            last_angle = last["angle"]

            valid_next = []
            for cand in future_candidates:
                if cand["idx"] <= last["idx"]:
                    continue
                diff = abs(cand["angle"] - last_angle)
                if diff < min_interval or diff > max_interval:
                    continue
                # 总跨度 < max_angle
                if abs(cand["angle"]) > max_angle:
                    continue
                # 单调性：绝对角度要远离 start（避免转回来）
                if abs(cand["angle"]) <= abs(last_angle):
                    continue
                valid_next.append(cand)

            if not valid_next:
                break

            next_frame = random.choice(valid_next)
            chain.append(next_frame)

        if len(chain) == num_frames:
            frame_indices = [c["idx"] for c in chain]
            angles = [c["angle"] for c in chain]
            return frame_indices, angles, all_rel_data

    return None, None, None


# ------------------------------------------------------------
# Step 2: 在给定帧集合上选点
# ------------------------------------------------------------
def select_points_on_frames(
    tracks,
    visibility,
    frame_indices,
    num_points: int = 4,
    min_dist: int = 40,
):
    """
    在指定的 frame_indices 上，从 tracks 中选择 num_points 个点：
      - 在所有这些帧上都可见；
      - 点与点之间在每一帧中都保持至少 min_dist 像素距离。
    注意 frame_indices 是从 1 开始算的
    tracks 和 visibility 是从 0 开始编号的

    Args:
        tracks (torch.Tensor): (1, T, N, 2)
        visibility (torch.Tensor): (1, T, N)
        frame_indices (list[int]): 已经选好的帧索引（0-based）

    Returns:
        dict 或 None:
            {
                "frame_indices": frame_indices,
                "point_indices": [p0, p1, ..., p_{num_points-1}],
                "colors": [(B,G,R), ...]  # 与点一一对应
            }
            若无法选出足够点则返回 None
    """
    # 先把 frame_indices 转换成 0 based 防止出错
    frame_idx_0_based = [idx - 1 for idx in frame_indices]

    # 可见性子集 (F, N)
    vis_subset = visibility[0, frame_idx_0_based, :]
    common_visible_mask = torch.all(vis_subset, dim=0)  # (N,)
    common_visible_indices = torch.where(common_visible_mask)[0].tolist()

    if len(common_visible_indices) < num_points:
        return None

    random.shuffle(common_visible_indices)

    chosen_point_ids = []
    # (F, num_candidates, 2)
    candidate_coords = tracks[0, frame_idx_0_based][:, common_visible_indices, :]

    for i, cand_idx in enumerate(common_visible_indices):
        if len(chosen_point_ids) >= num_points:
            break

        curr_coords = candidate_coords[:, i, :]  # (F, 2)
        is_valid = True

        for chosen in chosen_point_ids:
            prev_coords = tracks[0, frame_idx_0_based, chosen, :]  # (F, 2)
            dists = torch.norm(curr_coords - prev_coords, dim=-1)  # (F,)
            if torch.any(dists < min_dist):
                is_valid = False
                break

        if is_valid:
            chosen_point_ids.append(cand_idx)

    if len(chosen_point_ids) < num_points:
        return None

    # 所有点统一给一种随机颜色
    color = (
        random.randint(50, 255),
        random.randint(50, 255),
        random.randint(50, 255),
    )
    colors = [color for _ in range(num_points)]

    return {
        "frame_indices": frame_indices,
        "point_indices": chosen_point_ids,
        "colors": colors,
    }


# ------------------------------------------------------------
# 标签生成：一次生成，外部与内部共用
# ------------------------------------------------------------
def generate_labels():
    s_labels = ["A", "B", "C", "D"]
    t_labels = ["1", "2", "3", "4"]
    random.shuffle(t_labels)
    return s_labels, t_labels


# ------------------------------------------------------------
# Task4 核心生成器
# ------------------------------------------------------------
class Task4Generator:
    def __init__(self, loader, image_prefix):
        self.loader = loader
        self.image_prefix = image_prefix
        self.cat_name = self.loader.category.replace("_", " ")

    def generate_sample(
        self,
        seq_name,
        num_points,
        sample_idx,
        image_output_dir,
        points_info,
        source_labels,
        target_labels,
        angles,
        all_rel_data,
        tracks,
    ):
        """
        构造单个样本（问题文本 + oracle + 图像 mapping）。

        Args:
            seq_name: 序列名称
            num_points: 关键点数量（通常 4）
            sample_idx: 当前序列下第几个样本
            image_output_dir: track_images/{sample_idx} 目录
            points_info: {
                "frame_indices": [...],
                "point_indices": [...],
                "colors": [...]
            }
            source_labels: ["A","B","C","D"]
            target_labels: ["1","2","3","4"] (已打乱)
            angles: 相对于起始帧的角度列表（长度与 frame_indices 相同）
            all_rel_data: 整条序列所有帧的 yaw 信息 (idx, angle)
            tracks: (1, T, N, 2)
            frame_indices: 用来构造 reasoning_images

        Returns:
            dict: 一个样本的完整 JSON 结构
        """
        frame_indices = points_info["frame_indices"]
        point_indices = points_info["point_indices"]

        # ---- 1. 随机选择 query 点 ----
        query_idx = random.randint(0, num_points - 1)
        query_source_label = source_labels[query_idx]
        correct_target_label = target_labels[query_idx]

        # query 对应的 track id
        query_track_id = point_indices[query_idx]

        # ---- 2. 旋转方向与角度信息 ----
        # angles 是每一帧与初始帧的差
        # angles[0] == 0, angles[-1] 是最后一帧的 yaw
        # 在这里 angle < 0 代表 clockwise
        direction_str = "clockwise" if angles[-1] < 0 else "counter-clockwise"

        # ---- 3. 准备 question 用到的图像路径 ----
        images_dict = {}

        start_idx = frame_indices[0]
        end_idx = frame_indices[-1]

        # 起始视图（带 source_labels）
        source_img_path = os.path.join(
            image_output_dir, f"frame{start_idx:06d}_source.jpg"
        )
        
        # reasoning image（从 1 到 -1，带 source_labels）
        reasoning_idxs = frame_indices[1:]
        reasoning_img_paths = [os.path.join(
            image_output_dir, f"frame{idx:06d}_source.jpg"
        ) for idx in reasoning_idxs]
        
        # 终止视图（带 target_labels）
        target_img_path = os.path.join(
            image_output_dir, f"frame{end_idx:06d}_target.jpg"
        )

        images_dict["image_source"] = format_image_path(
            source_img_path, self.loader.root_path, self.image_prefix
        )
        for idx, path in enumerate(reasoning_img_paths):
            images_dict[f"reasoning_image_{idx + 1}"] = format_image_path(
                path, self.loader.root_path, self.image_prefix
            )
        images_dict["image_target"] = format_image_path(
            target_img_path, self.loader.root_path, self.image_prefix
        )

        # ---- 4. 构建 oracle chain（旋转过程 + query 点坐标）----
        chain = []
        prev_target_angle = angles[0]

        # 方便根据角度查找最近帧
        # all_rel_data: list[{"idx": frame_idx, "angle": yaw}, ...]
        # 注意：all_rel_data 的角度是相对于 start_idx 的

        for i in range(1, len(frame_indices)):
            # target_angle: 当前 frame 相对于起始帧的 angle
            target_angle = angles[i]
            # delta_angle: 当前 frame 相对于上一帧的 angle
            delta_angle = abs(target_angle - prev_target_angle)
            # q_coord: query 的点在当前 frame 的坐标
            q_coord = tracks[0, frame_indices[i] - 1, query_track_id].tolist()
            
            chain_item = {
                "step_index": i,
                "action": {
                    "type": "rotate",
                    # 当前相对上一帧的相对角度差
                    "degrees": delta_angle,
                    "direction": direction_str,
                    # 当前帧相对于初始帧的总共角度差
                    "total_angle_so_far": target_angle,
                },
                "query_point_coord": {"x": q_coord[0], "y": q_coord[1]},
                "result_iamge_key": f"reasoning_image_{i}",
            }
            chain.append(chain_item)
            
            prev_target_angle = target_angle

        # ---- 5. 构造四个选项 ----
        all_options = target_labels.copy()
        random.shuffle(all_options)

        option_labels = ["A", "B", "C", "D"]
        options_text = {}
        gt_option_label = None

        for label, tgt_label in zip(option_labels, all_options):
            options_text[label] = tgt_label
            if tgt_label == correct_target_label:
                gt_option_label = label

        # ---- 6. 生成问题文本 ----
        source_labels_str = ", ".join(source_labels)
        target_labels_str = ", ".join(target_labels)

        question = f"""The {self.cat_name} in the initial view <image_start>[image_source]<image_end> remains **static**, with {num_points} points marked with labels ({source_labels_str}).

Imagine a camera rotating around this {self.cat_name} to a new position. The final view captured from this new angle is shown below, with {num_points} candidate points marked as **{target_labels_str}**.

Based on the visual features and geometry, which of the numbered points in the final view corresponds to the **same physical location** as point **{query_source_label}** in the initial view?

**Final view**: <image_start>[image_target]<image_end>

A. Point {options_text["A"]}
B. Point {options_text["B"]}
C. Point {options_text["C"]}
D. Point {options_text["D"]}"""

        # ---- 7. 打包结果 ----
        sample_id = f"task4_{seq_name}_{frame_indices[0]}_{sample_idx}"

        return {
            "id": sample_id,
            "task": "keypoint_matching",
            "sequence": seq_name,
            "category": self.loader.category,
            "question": question,
            "images": images_dict,
            "oracle_meta": {
                "direction": direction_str,
                "total_angle": target_angle,
                "frame_indices": frame_indices,
                "point_indices": point_indices,
                "source_labels": source_labels,
                "target_labels": target_labels,
                "query_point_index": query_idx,
                "query_point_source_label": query_source_label,
                "correct_target_label": correct_target_label,
                "correct_option": gt_option_label,
                "chain": chain,
            },
            "gt_answer": f"<answer>{gt_option_label}</answer>",
            "Final Answer": gt_option_label,
            "Question": question,
            **images_dict,
        }


# ------------------------------------------------------------
# main: 生成全量 Task4 数据
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate Task 4: Keypoint Matching"
    )

    parser.add_argument(
        "--root_path", type=str, required=True, help="CO3D dataset root"
    )
    parser.add_argument(
        "--output_dir", type=str, default="output_task4", help="Output directory"
    )
    parser.add_argument(
        "--image_prefix",
        type=str,
        default="data/",
        help="Prefix for image paths (logical path in JSON)",
    )
    parser.add_argument(
        "--filter_path",
        type=str,
        default=None,
        help="Root directory for filter logs (category/keep.json)",
    )

    parser.add_argument(
        "--category", type=str, default=None, help="Specific category or None for all"
    )
    parser.add_argument(
        "--num_samples", type=int, default=2, help="Samples per sequence"
    )
    parser.add_argument("--seed", type=int, default=42)

    # ---- 关键参数：几何约束与点选择 ----
    parser.add_argument(
        "--num_frames", type=int, default=5, help="轨迹中选取的帧数（>=2）"
    )
    parser.add_argument(
        "--min_interval",
        type=float,
        default=20.0,
        help="相邻两帧之间最小角度间隔 (deg)",
    )
    parser.add_argument(
        "--max_interval",
        type=float,
        default=30.0,
        help="相邻两帧之间最大角度间隔 (deg)",
    )
    parser.add_argument(
        "--max_angle",
        type=float,
        default=110.0,
        help="起始到结束视角的最大总跨度 (deg, <180)",
    )

    parser.add_argument(
        "--num_points", type=int, default=4, help="随机选取的可见点数量"
    )
    parser.add_argument(
        "--min_dist", type=int, default=40, help="选中的相邻两个点最小像素距离"
    )
    parser.add_argument(
        "--radius", type=int, default=9, help="画图中圆圈的半径大小"
    )
    parser.add_argument(
        "--font_size", type=int, default=24, help="画图中标签大小"
    )

    # ---- 切分配置 ----
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--max_items", type=int, default=10000)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = os.path.join(args.root_path, "data", "original")
    if args.category:
        categories = [args.category]
    else:
        if os.path.exists(data_dir):
            categories = sorted(
                [
                    d
                    for d in os.listdir(data_dir)
                    if os.path.isdir(os.path.join(data_dir, d))
                ]
            )
        else:
            print(f"Error: {data_dir} not found.")
            return

    all_results = []

    for cat in categories:
        loader = CO3DDataLoader(args.root_path, cat)
        if not loader.seq_data:
            continue

        generator = Task4Generator(loader, args.image_prefix)
        sequences = loader.get_sequences()

        # 过滤 keep.json
        if args.filter_path:
            keep_file = os.path.join(args.filter_path, cat, "keep.json")
            if os.path.exists(keep_file):
                try:
                    with open(keep_file, "r") as f:
                        keep_list = set(json.load(f))
                    original_count = len(sequences)
                    sequences = [s for s in sequences if s in keep_list]
                    print(
                        f"[{cat}] Filter applied: {original_count} -> {len(sequences)} sequences retained."
                    )
                except Exception as e:
                    print(
                        f"[{cat}] Error reading keep.json: {e}. Skipping category."
                    )
                    sequences = []
            else:
                print(
                    f"[{cat}] Warning: No keep.json found at {keep_file}. Skipping category."
                )
                sequences = []

        if not sequences:
            continue

        success_count = 0
        skip_no_tracks = 0
        skip_no_frames = 0
        skip_no_points = 0
        skip_generate_failed = 0

        for seq in tqdm(sequences, desc=f"Task4 - {cat}", leave=False):
            # 加载 tracks 和原始图像帧
            seq_path = os.path.join(data_dir, cat, seq)
            tracks_path = os.path.join(seq_path, "tracks.pt")
            images_path = os.path.join(seq_path, "images")

            if not os.path.exists(tracks_path) or not os.path.exists(images_path):
                skip_no_tracks += 1
                continue

            data = torch.load(tracks_path, map_location="cpu")
            tracks = data["tracks"]  # (1, T, N, 2)
            visibility = data["visibility"]
            all_frames = load_frames_from_directory(images_path)  # list of PIL images

            for sample_idx in range(args.num_samples):
                # --- Step 1: 按几何约束选帧 ---
                frame_indices, angles, all_rel_data = select_frames_by_geometry(
                    seq_name=seq,
                    loader=loader,
                    num_frames=args.num_frames,
                    min_interval=args.min_interval,
                    max_interval=args.max_interval,
                    max_angle=args.max_angle,
                )
                if frame_indices is None:
                    skip_no_frames += 1
                    continue

                # --- Step 2: 在这些帧上选点 ---
                points_info = select_points_on_frames(
                    tracks=tracks,
                    visibility=visibility,
                    frame_indices=frame_indices,
                    num_points=args.num_points,
                    min_dist=args.min_dist,
                )
                if points_info is None:
                    skip_no_points += 1
                    continue

                point_indices = points_info["point_indices"]
                colors = points_info["colors"]

                # --- Step 3: 创建图像输出目录 ---
                image_output_dir = os.path.join(
                    seq_path, "track_images", f"{sample_idx}"
                )
                os.makedirs(image_output_dir, exist_ok=True)

                # --- Step 4: 生成标签（一次生成，后面全程共用） ---
                source_labels, target_labels = generate_labels()

                # --- Step 5: 绘制带 source_label 的图（所有选中帧） ---
                for f_idx in frame_indices:
                    img = all_frames[f_idx - 1].copy()
                    for i, p_idx in enumerate(point_indices):
                        coord = tracks[0, f_idx - 1, p_idx].numpy()
                        img = draw_circle_with_text(
                            rgb=img,
                            coord=(int(coord[0]), int(coord[1])),
                            radius=args.radius,
                            text=source_labels[i],
                            color=colors[i],
                            font_size=args.font_size,
                        )
                    img.save(
                        os.path.join(
                            image_output_dir, f"frame{f_idx:06d}_source.jpg"
                        )
                    )

                # --- Step 6: 绘制带 target_label 的图（最后一帧） ---
                last_f_idx = frame_indices[-1]
                img = all_frames[last_f_idx - 1].copy()
                for i, p_idx in enumerate(point_indices):
                    coord = tracks[0, last_f_idx - 1, p_idx].numpy()
                    img = draw_circle_with_text(
                        rgb=img,
                        coord=(int(coord[0]), int(coord[1])),
                        radius=args.radius,
                        text=target_labels[i],
                        color=colors[i],
                        font_size=args.font_size,
                    )

                img.save(
                    os.path.join(
                        image_output_dir, f"frame{last_f_idx:06d}_target.jpg"
                    )
                )

                # --- Step 7: 生成样本数据 ---
                sample = generator.generate_sample(
                    seq_name=seq,
                    num_points=args.num_points,
                    sample_idx=sample_idx,
                    image_output_dir=image_output_dir,
                    points_info=points_info,
                    source_labels=source_labels,
                    target_labels=target_labels,
                    angles=angles,
                    all_rel_data=all_rel_data,
                    tracks=tracks,
                )

                if sample:
                    all_results.append(sample)
                    success_count += 1
                else:
                    skip_generate_failed += 1

        print(
            f"[{cat}] Success: {success_count}, "
            f"Skip (no tracks): {skip_no_tracks}, "
            f"Skip (no frames): {skip_no_frames}, "
            f"Skip (no points): {skip_no_points}, "
            f"Skip (generate failed): {skip_generate_failed}"
        )

    print(f"Total generated: {len(all_results)}")
    save_jsonl_splits(
        all_results,
        args.output_dir,
        ratios=(args.train_ratio, args.val_ratio, args.test_ratio),
        max_items=args.max_items,
        seed=args.seed,
    )
    print(f"Done. Output saved to {args.output_dir}")


if __name__ == "__main__":
    main()