import os
import json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

# 假设你的 utils 都在 task_generation.utils 里
from task_generation.utils import (
    CO3DDataLoader, 
    get_camera_center, 
    get_view_direction,
    get_sequence_geometry
)

# ==========================================
# 配置区域
# ==========================================
ROOT_PATH = "/run/determined/NAS1/public/lixinyuan/interleaved-co3d"
CATEGORY = "hairdryer"
IMAGE_OUTPUT_DIR = "./debug/traj_v2/" 
JSON_OUTPUT_DIR = "./data/filter_log_v2/"

# ==========================================
# 1. 核心筛选算法 (V5: 增加平滑度/抖动检测)
# ==========================================

def get_pca_axis_ratio(coords):
    if len(coords) < 3: return 999.0
    centered = coords - np.mean(coords, axis=0)
    cov = np.cov(centered.T)
    eigenvalues, _ = np.linalg.eig(cov)
    eigenvalues = np.sort(eigenvalues)[::-1]
    if eigenvalues[1] < 1e-6: return 999.0
    return np.sqrt(eigenvalues[0]) / np.sqrt(eigenvalues[1])

def calculate_jitter_score(coords):
    """
    计算轨迹的局部抖动分数。
    原理：计算相邻位移向量的夹角余弦值。
    平滑轨迹的余弦值应该接近 1.0 (方向基本不变或缓慢变化)。
    抖动轨迹会有很多急转弯，余弦值会变小甚至为负。
    """
    if len(coords) < 3: return 0.0
    
    # 1. 计算位移向量: v_i = p_{i+1} - p_i
    vecs = np.diff(coords, axis=0)
    
    # 2. 归一化向量
    norms = np.linalg.norm(vecs, axis=1)
    # 避免除以0，过滤掉极小的位移
    valid_mask = norms > 1e-6
    if np.sum(valid_mask) < 2: return 0.0
    
    vecs = vecs[valid_mask]
    norms = norms[valid_mask]
    vecs_normalized = vecs / norms[:, np.newaxis]
    
    # 3. 计算相邻向量的点积 (即 cos theta)
    # dot_products[i] = v_i · v_{i+1}
    dot_products = np.sum(vecs_normalized[:-1] * vecs_normalized[1:], axis=1)
    
    # 4. 统计“糟糕的转弯”
    # 如果 cos_theta < 0.5 (夹角 > 60度)，认为是一次剧烈的抖动/急转弯
    # 正常的圆弧步进，夹角通常非常小，cos 应该 > 0.9
    bad_turns = np.sum(dot_products < 0.8) # 阈值 0.8 对应约 37度
    
    # 抖动分数 = 糟糕转弯的比例
    jitter_score = bad_turns / len(dot_products)
    
    return jitter_score

def analyze_trajectory_robust(seq_data, mean_center):
    frame_indices = sorted(list(seq_data.keys()))
    if len(frame_indices) < 10:
        return {'valid': False, 'reason': 'too_few_frames'}

    coords_xz = []
    for fid in frame_indices:
        R = seq_data[fid]['R']
        T = seq_data[fid]['T']
        C = -R.T @ T 
        dx = C[0] - mean_center[0]
        dz = C[2] - mean_center[2]
        coords_xz.append([dx, dz])
    coords_xz = np.array(coords_xz)
    
    # 几何指标
    azimuths = np.arctan2(coords_xz[:, 1], coords_xz[:, 0])
    azimuths_unwrapped = np.unwrap(azimuths)
    sweep_rad = np.max(azimuths_unwrapped) - np.min(azimuths_unwrapped)
    sweep_deg = np.degrees(sweep_rad)
    
    # 单调性
    diffs = np.diff(azimuths_unwrapped)
    valid_diffs = diffs[np.abs(diffs) > np.radians(0.5)]
    if len(valid_diffs) == 0:
        monotonicity = 0.0
    else:
        monotonicity = max(np.sum(valid_diffs > 0), np.sum(valid_diffs < 0)) / len(valid_diffs)

    # PCA & 半径
    axis_ratio = get_pca_axis_ratio(coords_xz)
    radii = np.linalg.norm(coords_xz, axis=1)
    mean_radius = np.mean(radii)
    r_min = np.percentile(radii, 5)
    r_max = np.percentile(radii, 95)
    radius_ratio = r_min / (r_max + 1e-6)
    
    # 跳变 & 弯曲度
    steps = np.linalg.norm(np.diff(coords_xz, axis=0), axis=1)
    jump_factor = np.max(steps) / (np.median(steps) + 1e-6)
    
    ideal_path_length = sweep_rad * mean_radius
    total_path_length = np.sum(steps)
    sinuosity = total_path_length / (ideal_path_length + 1e-3) if ideal_path_length > 1e-3 else 999.0

    # [新增] 计算抖动分数
    jitter_score = calculate_jitter_score(coords_xz)

    return {
        'valid': True,
        'sweep_deg': sweep_deg,
        'monotonicity': monotonicity,
        'axis_ratio': axis_ratio,
        'radius_ratio': radius_ratio,
        'jump_factor': jump_factor,
        'sinuosity': sinuosity,
        'jitter_score': jitter_score, # 新增
        'num_frames': len(frame_indices)
    }

def check_if_sequence_is_good(metrics):
    if not metrics['valid']: return False, metrics['reason']

    # ================= 阈值配置 (V5) =================
    MIN_SWEEP_DEG = 120.0
    MIN_MONOTONICITY = 0.70
    MAX_AXIS_RATIO = 1.5
    MIN_RADIUS_RATIO = 0.3
    MAX_JUMP_FACTOR = 5.0
    
    # [关键修改] 针对 Full Loop 收紧 Sinuosity
    # 你的好数据是 1.07，坏数据是 1.96。
    # 设为 1.3 比较安全，能容忍一点点误差但拒绝大抖动。
    MAX_SINUOSITY_STRICT = 1.3 
    MAX_SINUOSITY_LOOSE = 1.8 # 对于半圆可以稍微宽容一点点
    
    # [新增] 抖动分数阈值
    # 如果超过 20% 的步进都是急转弯，说明非常抖
    MAX_JITTER_SCORE = 0.20 

    # ================= 一票否决 =================
    if metrics['jump_factor'] > MAX_JUMP_FACTOR: 
        return False, f"Jump ({metrics['jump_factor']:.1f})"
    
    if metrics['radius_ratio'] < MIN_RADIUS_RATIO: 
        return False, f"Unstable Radius ({metrics['radius_ratio']:.2f})"
    
    if metrics['axis_ratio'] > MAX_AXIS_RATIO:
        return False, f"Too Flat ({metrics['axis_ratio']:.1f})"

    # [新增] 抖动检查
    if metrics['jitter_score'] > MAX_JITTER_SCORE:
        return False, f"High Jitter ({metrics['jitter_score']:.2f})"

    # ================= 分级判断 =================
    if metrics['sweep_deg'] > 270.0:
        # Full Loop
        if metrics['monotonicity'] < MIN_MONOTONICITY: 
            return False, f"Messy Loop ({metrics['monotonicity']:.2f})"
        
        # [关键修改] Full Loop 要求更高的平滑度
        if metrics['sinuosity'] > MAX_SINUOSITY_STRICT:
            return False, f"Wavy Loop ({metrics['sinuosity']:.2f})"
            
        return True, "Full Loop"
        
    elif metrics['sweep_deg'] > MIN_SWEEP_DEG:
        # Semi Loop
        if metrics['monotonicity'] < MIN_MONOTONICITY: 
            return False, f"Messy Semi ({metrics['monotonicity']:.2f})"
            
        if metrics['sinuosity'] > MAX_SINUOSITY_LOOSE:
            return False, f"Wavy Semi ({metrics['sinuosity']:.2f})"
            
        return True, "Semi Loop"
        
    else:
        return False, f"Small Angle ({metrics['sweep_deg']:.1f})"

# ==========================================
# 绘图与主流程 (微调标题显示)
# ==========================================

def plot_sequence_trajectory(loader, sequence_name, output_path, metrics):
    try:
        frame_ids = sorted(loader.get_frames(sequence_name))
        seq_data = loader.seq_data[sequence_name]
        mean_center, _, aligned_seq_data = get_sequence_geometry(seq_data, align_to_standard=True)
        
        camera_centers = []
        for fid in frame_ids:
            info = aligned_seq_data[fid]
            C = get_camera_center(info['R'], info['T'])
            camera_centers.append(C)
        camera_centers = np.array(camera_centers)
        
        x_coords = camera_centers[:, 0] - mean_center[0]
        z_coords = camera_centers[:, 2] - mean_center[2]
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        ax.plot(x_coords, z_coords, c='lightgray', alpha=0.5, linestyle='--')
        sc = ax.scatter(x_coords, z_coords, c=frame_ids, cmap='viridis', s=30, zorder=5)
        ax.scatter(0, 0, c='black', marker='X', s=200, label='Center', zorder=10)
        
        # 标题增加 Jitter Score
        title = (f"Seq: {sequence_name}\n"
                 f"Sweep={metrics['sweep_deg']:.0f}°, Mono={metrics['monotonicity']:.2f}\n"
                 f"Ratio={metrics['axis_ratio']:.2f}, Sinuosity={metrics['sinuosity']:.2f}\n"
                 f"Jitter={metrics['jitter_score']:.2f}") # 显示抖动分
        ax.set_title(title, fontsize=12)
        ax.axis('equal')
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close(fig)
    except Exception as e:
        print(f"Error plotting {sequence_name}: {e}")

def process_category(category_name, global_stats):
    print(f"\nProcessing Category: {category_name}")
    try:
        loader = CO3DDataLoader(ROOT_PATH, category_name)
        sequences = loader.get_sequences()
    except Exception as e:
        print(f"Failed to load category {category_name}: {e}")
        return

    cat_img_dir = os.path.join(IMAGE_OUTPUT_DIR, category_name)
    cat_json_dir = os.path.join(JSON_OUTPUT_DIR, category_name)
    os.makedirs(cat_json_dir, exist_ok=True)
    
    keep_list = []
    stats = {'total': len(sequences), 'kept': 0, 'rejected': 0, 'reasons': {}}
    
    for seq_name in tqdm(sequences, desc=f"Filtering {category_name}", leave=False):
        try:
            seq_data = loader.seq_data[seq_name]
            mean_center, _, aligned_seq_data = get_sequence_geometry(seq_data, align_to_standard=True)
            metrics = analyze_trajectory_robust(aligned_seq_data, mean_center)
            
            is_good, reason = check_if_sequence_is_good(metrics)
            
            if is_good:
                keep_list.append(seq_name)
                stats['kept'] += 1
                img_path = os.path.join(cat_img_dir, f"{seq_name}.png")
                plot_sequence_trajectory(loader, seq_name, img_path, metrics)
            else:
                stats['rejected'] += 1
                base_reason = reason.split('(')[0].strip()
                stats['reasons'][base_reason] = stats['reasons'].get(base_reason, 0) + 1
                
                # Debug: 如果你想看被 Jitter 筛掉的图，取消下面注释
                # if "Jitter" in base_reason or "Wavy" in base_reason:
                #     img_path = os.path.join(cat_img_dir, "rejected_jitter", f"{seq_name}.png")
                #     plot_sequence_trajectory(loader, seq_name, img_path, metrics)

        except Exception as e:
            stats['rejected'] += 1
            stats['reasons']['Error'] = stats['reasons'].get('Error', 0) + 1

    with open(os.path.join(cat_json_dir, "keep.json"), 'w') as f:
        json.dump(keep_list, f, indent=2)
    
    global_stats[category_name] = stats
    print(f"  -> Kept: {stats['kept']}/{stats['total']} ({stats['kept']/stats['total']*100:.1f}%)")

def main():
    start_time = time.time()
    print(f"{'='*60}")
    print(f"CO3D Trajectory Filtering Pipeline (V5 - Smoothness Check)")
    print(f"{'='*60}")

    if CATEGORY:
        categories_to_process = CATEGORY if isinstance(CATEGORY, list) else [CATEGORY]
    else:
        data_root = os.path.join(ROOT_PATH, 'data', 'original')
        if os.path.exists(data_root):
            categories_to_process = sorted([d for d in os.listdir(data_root) 
                                          if os.path.isdir(os.path.join(data_root, d))])
        else:
            return

    global_stats = {}
    for cat in tqdm(categories_to_process, desc="Total Progress"):
        process_category(cat, global_stats)

    os.makedirs(JSON_OUTPUT_DIR, exist_ok=True)
    stats_path = os.path.join(JSON_OUTPUT_DIR, "statistics.json")
    
    total_seqs = sum(s['total'] for s in global_stats.values())
    total_kept = sum(s['kept'] for s in global_stats.values())
    
    final_report = {
        'summary': {
            'total_categories': len(global_stats),
            'total_sequences': total_seqs,
            'total_kept': total_kept,
            'overall_pass_rate': total_kept / total_seqs if total_seqs > 0 else 0
        },
        'details': global_stats
    }
    
    with open(stats_path, 'w') as f:
        json.dump(final_report, f, indent=2)

    print(f"Pipeline Completed. Stats saved to: {stats_path}")

if __name__ == "__main__":
    main()
