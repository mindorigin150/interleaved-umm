from .utils import (
    get_relative_yaw,
)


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