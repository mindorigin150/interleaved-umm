import random
import logging
import torch

from .utils import (
    get_sequence_geometry_pca,
)

from .geometry_utils import (
    get_all_relative_angles,
)


logger = logging.getLogger(__name__)
# 默认最大重试次数
DEFAULT_MAX_ATTEMPTS = 5000

# 对于 task4 ，默认的点数
DEFAULT_NUM_POINTS = 4
# 对于 task4 ，默认的点之间最小距离
DEFAULT_MIN_DIST = 40


def select_frames_by_geometry(
    seq_name,
    loader,
    num_frames: int,
    min_interval: float,
    max_interval: float,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> tuple[list[int], list[float]]:
    """
    在整条序列上选择一组帧 [f0, f1, ..., f_{num_frames-1}]，
    满足：
      - 相对 f0 的 yaw 单调递增（或递减）；
      - 相邻两帧角度间隔在 [min_interval, max_interval] 之间；
      - 整段跨度 |yaw(f_{last})| <= max_angle (< 180°).
    用于产生 reasoning chain

    Returns:
        frame_indices: list[int]  按时间顺序的帧索引
        angles:        list[float] 与 frame_indices 对应的相对 yaw（相对于 f0）
    """
    seq_data_dict = loader.seq_data[seq_name]
    frames = sorted(loader.get_frames(seq_name))
    # 计算场景几何，用于 yaw 计算
    mean_center, basis, _ = get_sequence_geometry_pca(seq_data_dict)

    for _ in range(max_attempts):
        start_idx = random.choice(frames)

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
            return frame_indices, angles

    # 全部尝试失败并返回空
    logger.warning(
        f"[select_frames] FAILED for seq={seq_name} after {max_attempts} attempts. "
        f"params: num_frames={num_frames}, min_interval={min_interval}, max_interval={max_interval}"
    )
    return None, None


def select_distractor_frames_by_geometry(
    seq_name,
    loader,
    frame_indices: list[int],
    angles: list[float],
    num_distractors: int,
    min_interval: float,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> tuple[list[int], list[float]]:
    """
    在已经产生了正确答案和 cot (frame_indices) 的基础上，产生干扰项
    约束：
      1. 索引约束：干扰项的索引必须在 [min(frame_indices), max(frame_indices)] 范围之外。
      2. 角度约束：干扰项相对于起始帧的角度，与正确答案的角度差必须大于 min_interval
      3. 干扰项彼此之间的角度差也应大于 min_interval

    Returns:
        distractor_indices: list[int]  干扰项的帧索引
        angles:             list[float] 与 distractor_indices 对应的相对 yaw（相对于 f0）
    """
    seq_data_dict = loader.seq_data[seq_name]
    mean_center, basis, _ = get_sequence_geometry_pca(seq_data_dict)
    # 所有帧
    all_frames = sorted(loader.get_frames(seq_name))
    
    # 计算所有帧相对于 start_frame 的相对角度
    start_idx = frame_indices[0]
    target_idx = frame_indices[-1]
    assert start_idx == min(frame_indices)
    assert target_idx == max(frame_indices)

    # all_rel_data: {"idx", "angle"}
    all_rel_data = get_all_relative_angles(
        start_idx, all_frames, seq_data_dict, mean_center, basis
    )
    
    candidate_rel_data = [
        item for item in all_rel_data if item["idx"] < start_idx or item["idx"] > target_idx
    ]
    
    for _ in range(max_attempts):
        # 选出来 num_distractors 帧并检查是否符合条件
        # distractors 是 distractor 对应的 rel_data
        distractors = []
        # 随机打乱
        random.shuffle(candidate_rel_data)
        
        for cand in candidate_rel_data:
            cand_angle = cand["angle"]
            # 约束1：离 start 有 min_interval 以上
            delta_angle_to_start = abs(cand_angle)
            if delta_angle_to_start < min_interval:
                continue
            # 约束2: 离 target 有 min_interval 以上
            # angles[-1] 表示最后一个角度，也就是最后一帧 target 对应的角度
            delta_angle_to_target = abs(cand_angle - angles[-1])
            if delta_angle_to_target < min_interval:
                continue
            # 约束3: 距离其他已经选中的干扰项有 min_interval 以上
            is_valid = True
            
            for d in distractors:
                diff_to_other_distractors = abs(cand_angle - d["angle"])
                if diff_to_other_distractors < min_interval:
                    is_valid = False
                    break
                
            if not is_valid:
                continue
            
            distractors.append(cand)
            
            if len(distractors) == num_distractors:
                distractor_indices = [d["idx"] for d in distractors]
                distractor_angles = [d["angle"] for d in distractors]
                return distractor_indices, distractor_angles
        
    # 全部尝试失败返回空
    logger.warning(
        f"[select_distractors] FAILED for seq={seq_name} after {max_attempts} attempts. "
        f"target_angle={angles[-1]:.1f}, candidates={len(candidate_rel_data)}"
    )
    return None, None


# 在给定帧上选点
def select_points_on_frames(
    tracks,
    visibility,
    frame_indices,
    num_points: int = DEFAULT_NUM_POINTS,
    min_dist: int = DEFAULT_MIN_DIST,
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
        logger.warning(
            f"[select_points] FAILED: common_visible={len(common_visible_indices)} < num_points={num_points}, "
            f"frame_indices={frame_indices}"
        )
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
        logger.warning(
            f"[select_points] FAILED: chosen={len(chosen_point_ids)} < num_points={num_points}, "
            f"common_visible={len(common_visible_indices)}, min_dist={min_dist}, "
            f"frame_indices={frame_indices}"
        )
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