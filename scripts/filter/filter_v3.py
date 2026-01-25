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
    get_sequence_geometry_pca  # <--- 确保导入了这个新函数
)

# ==========================================
# 配置区域
# ==========================================
ROOT_PATH = "/run/determined/NAS1/public/lixinyuan/interleaved-co3d"
CATEGORY = "hairdryer"
IMAGE_OUTPUT_DIR = "./debug/traj_v3_pca/"  # 修改输出目录以区分
JSON_OUTPUT_DIR = "./data/filter_log_v3_pca/"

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
    """
    if len(coords) < 3: return 0.0
    
    # 1. 计算位移向量: v_i = p_{i+1} - p_i
    vecs = np.diff(coords, axis=0)
    
    # 2. 归一化向量
    norms = np.linalg.norm(vecs, axis=1)
    valid_mask = norms > 1e-6
    if np.sum(valid_mask) < 2: return 0.0
    
    vecs = vecs[valid_mask]
    norms = norms[valid_mask]
    vecs_normalized = vecs / norms[:, np.newaxis]
    
    # 3. 计算相邻向量的点积 (即 cos theta)
    dot_products = np.sum(vecs_normalized[:-1] * vecs_normalized[1:], axis=1)
    
    # 4. 统计“糟糕的转弯” (cos < 0.8, 约 37度)
    bad_turns = np.sum(dot_products < 0.8)
    
    # 抖动分数
    jitter_score = bad_turns / len(dot_products)
    
    return jitter_score

def analyze_trajectory_robust_pca(seq_data, mean_center, basis):
    """
    使用 PCA 基底进行投影并分析轨迹
    """
    frame_indices = sorted(list(seq_data.keys()))
    if len(frame_indices) < 10:
        return {'valid': False, 'reason': 'too_few_frames'}

    # --- 1. 收集原始 3D 坐标 ---
    raw_coords = []
    for fid in frame_indices:
        # 确保转为 numpy
        R = np.array(seq_data[fid]['R'])
        T = np.array(seq_data[fid]['T'])
        C = get_camera_center(R, T)
        raw_coords.append(C)
    raw_coords = np.array(raw_coords)

    # --- 2. PCA 投影 (关键步骤) ---
    # 将世界坐标系的点投影到 PCA 计算出的局部坐标系 (u, v, n)
    # Local = (World - Center) @ Basis.T
    local_positions = (raw_coords - mean_center) @ basis.T
    
    # 提取平面坐标 (u, v) -> (x, z)
    coords_xz = local_positions[:, :2] 
    
    # --- 3. 计算指标 ---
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

    # 抖动分数
    jitter_score = calculate_jitter_score(coords_xz)

    return {
        'valid': True,
        'sweep_deg': sweep_deg,
        'monotonicity': monotonicity,
        'axis_ratio': axis_ratio,
        'radius_ratio': radius_ratio,
        'jump_factor': jump_factor,
        'sinuosity': sinuosity,
        'jitter_score': jitter_score,
        'num_frames': len(frame_indices),
        # 保存投影后的坐标用于绘图，避免重复计算
        'coords_xz': coords_xz, 
        'frame_ids': frame_indices
    }

def check_if_sequence_is_good(metrics):
    if not metrics['valid']: return False, metrics['reason']

    # ================= 阈值配置 (V5) =================
    MIN_SWEEP_DEG = 120.0
    MIN_MONOTONICITY = 0.70
    MAX_AXIS_RATIO = 1.5
    MIN_RADIUS_RATIO = 0.45
    MAX_JUMP_FACTOR = 5.0
    
    MAX_SINUOSITY_STRICT = 1.3 
    MAX_SINUOSITY_LOOSE = 1.8 
    
    MAX_JITTER_SCORE = 0.15 

    # ================= 一票否决 =================
    if metrics['jump_factor'] > MAX_JUMP_FACTOR: 
        return False, f"Jump ({metrics['jump_factor']:.1f})"
    
    if metrics['radius_ratio'] < MIN_RADIUS_RATIO: 
        return False, f"Unstable Radius ({metrics['radius_ratio']:.2f})"
    
    if metrics['axis_ratio'] > MAX_AXIS_RATIO:
        return False, f"Too Flat ({metrics['axis_ratio']:.1f})"

    if metrics['jitter_score'] > MAX_JITTER_SCORE:
        return False, f"High Jitter ({metrics['jitter_score']:.2f})"

    # ================= 分级判断 =================
    if metrics['sweep_deg'] > 270.0:
        if metrics['monotonicity'] < MIN_MONOTONICITY: 
            return False, f"Messy Loop ({metrics['monotonicity']:.2f})"
        if metrics['sinuosity'] > MAX_SINUOSITY_STRICT:
            return False, f"Wavy Loop ({metrics['sinuosity']:.2f})"
        return True, "Full Loop"
        
    elif metrics['sweep_deg'] > MIN_SWEEP_DEG:
        if metrics['monotonicity'] < MIN_MONOTONICITY: 
            return False, f"Messy Semi ({metrics['monotonicity']:.2f})"
        if metrics['sinuosity'] > MAX_SINUOSITY_LOOSE:
            return False, f"Wavy Semi ({metrics['sinuosity']:.2f})"
        return True, "Semi Loop"
        
    else:
        return False, f"Small Angle ({metrics['sweep_deg']:.1f})"

# ==========================================
# 绘图与主流程
# ==========================================

def plot_sequence_trajectory_pca(sequence_name, output_path, metrics):
    try:
        # 直接从 metrics 中获取已经投影好的坐标，不需要重新计算
        coords_xz = metrics['coords_xz']
        frame_ids = metrics['frame_ids']
        
        x_coords = coords_xz[:, 0]
        z_coords = coords_xz[:, 1]
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        ax.plot(x_coords, z_coords, c='lightgray', alpha=0.5, linestyle='--')
        sc = ax.scatter(x_coords, z_coords, c=frame_ids, cmap='viridis', s=30, zorder=5)
        
        # 绘制中心点 (PCA 投影后中心点就是 0,0)
        ax.scatter(0, 0, c='black', marker='X', s=200, label='Center', zorder=10)
        
        title = (f"Seq: {sequence_name} (PCA)\n"
                 f"Sweep={metrics['sweep_deg']:.0f}°, Mono={metrics['monotonicity']:.2f}\n"
                 f"Ratio={metrics['axis_ratio']:.2f}, Sinuosity={metrics['sinuosity']:.2f}\n"
                 f"Jitter={metrics['jitter_score']:.2f}")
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
            
            # --- 修改点：使用 PCA 方法获取几何信息 ---
            # 注意：这里返回的是 mean_center, basis, normal
            mean_center, basis, _ = get_sequence_geometry_pca(seq_data)
            
            # --- 修改点：传入 basis 进行投影分析 ---
            metrics = analyze_trajectory_robust_pca(seq_data, mean_center, basis)
            
            is_good, reason = check_if_sequence_is_good(metrics)
            
            if is_good:
                keep_list.append(seq_name)
                stats['kept'] += 1
                img_path = os.path.join(cat_img_dir, f"{seq_name}.png")
                # --- 修改点：使用新的绘图函数 ---
                plot_sequence_trajectory_pca(seq_name, img_path, metrics)
            else:
                stats['rejected'] += 1
                base_reason = reason.split('(')[0].strip()
                stats['reasons'][base_reason] = stats['reasons'].get(base_reason, 0) + 1
                
                # Debug: 查看被拒绝的样本
                # if "Jitter" in base_reason:
                #     img_path = os.path.join(cat_img_dir, "rejected_jitter", f"{seq_name}.png")
                #     plot_sequence_trajectory_pca(seq_name, img_path, metrics)

        except Exception as e:
            # print(f"Error processing {seq_name}: {e}") # 可以打开看具体错误
            stats['rejected'] += 1
            stats['reasons']['Error'] = stats['reasons'].get('Error', 0) + 1

    with open(os.path.join(cat_json_dir, "keep.json"), 'w') as f:
        json.dump(keep_list, f, indent=2)
    
    global_stats[category_name] = stats
    print(f"  -> Kept: {stats['kept']}/{stats['total']} ({stats['kept']/stats['total']*100:.1f}%)")

def main():
    start_time = time.time()
    print(f"{'='*60}")
    print(f"CO3D Trajectory Filtering Pipeline (V5 PCA - Smoothness Check)")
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
