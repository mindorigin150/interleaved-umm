"""
给定一张物体在初始视角的图片，camera将围绕该静止物体进行水平移动。旋转的方向（顺时针或逆时针）是基于从物体正上方俯视（鸟瞰视角）的平面来定义的。模型需要根据给定的旋转方向和角度，推断出新视角下的物体图像，并从四个图像中选出正确的一项。

注：{angle}就是 xx degrees, {direction} 就是 clockwise / anticlockwise

1.
The {object} in the image <image_start>[problem_image]<image_end> remains **static**. Imagine a camera rotating around this {object}. The direction of rotation is defined from a **top-down bird's-eye view**.

Please identify the view of the {object} after the camera rotates {angle} {direction} based on this top-down perspective, and select the correct answer.

A. <image_start>[image_A]<image_end>
B. <image_start>[image_B]<image_end>
C. <image_start>[image_C]<image_end>
D. <image_start>[image_D]<image_end>


2.
Given the initial view of a **static** {object}: <image_start>[problem_image]<image_end>.

Imagine looking at the setup from a bird's-eye view (from directly above) to determine the direction. Now, move the camera {angle} {direction} around the {object}.

Which of the following images shows what the {object} looks like from this new position?

A. <image_start>[image_A]<image_end>
B. <image_start>[image_B]<image_end>
C. <image_start>[image_C]<image_end>
D. <image_start>[image_D]<image_end>

"""

# 在选帧时，最大重试次数
MAX_ATTEMPTS = 50000
MAX_OUTER_RETRIES = 50
# 推理过程中间的帧数，包括 start 和 end
NUM_FRAMES = 4
# 干扰项数量
NUM_DISTRACTORS = 3

# 问题模板
QUESTION_TEMPLATES = [
    """The {category} in the image <image_start>[problem_image]<image_end> remains **static**. Imagine a camera rotating around this {category}. The direction of rotation is defined from a **top-down bird's-eye view**.

Please identify the view of the {category} after the camera rotates {angle_degrees} degrees {direction} based on this top-down perspective, and select the correct answer.

A. <image_start>[image_A]<image_end>
B. <image_start>[image_B]<image_end>
C. <image_start>[image_C]<image_end>
D. <image_start>[image_D]<image_end>""",
    """Given the initial view of a **static** {category}: <image_start>[problem_image]<image_end>.

Imagine looking at the setup from a bird's-eye view (from directly above) to determine the direction. Now, move the camera {angle_degrees} degrees {direction} around the {category}.

Which of the following images shows what the {category} looks like from this new position?

A. <image_start>[image_A]<image_end>
B. <image_start>[image_B]<image_end>
C. <image_start>[image_C]<image_end>
D. <image_start>[image_D]<image_end>"""
]


import argparse
import random
import json
import os
from tqdm import tqdm
import numpy as np
import logging

# 导入公共工具库
from .utils import (
    CO3DDataLoader, 
    format_angle_direction,
    format_image_path,
    save_jsonl_splits,
)

from .frame_utils import (
    select_frames_by_geometry,
    select_distractor_frames_by_geometry,
)

logger = logging.getLogger(__name__)

class Task1Generator:
    def __init__(self, loader, image_prefix):
        self.loader = loader
        self.image_prefix = image_prefix
        self.cat_name = self.loader.category.replace('_', ' ') 

    def generate_sample(self, seq_name, sample_idx, config):
        frame_indices = None
        angles = None
        distractor_indices = None
        distractor_angles = None

        for outer_attempt in range(MAX_OUTER_RETRIES):
            # 先选正确答案及 cot 的帧
            frame_indices, angles = select_frames_by_geometry(
                seq_name=seq_name,
                loader=self.loader,
                num_frames=config["num_frames"],
                min_interval=config["min_interval_for_reasoning"],
                max_interval=config["max_interval_for_reasoning"],
                max_attempts=MAX_ATTEMPTS
            )
            if frame_indices is None or angles is None:
                logger.debug(f"[{self.cat_name} | {seq_name}] Failed to select frames by geometry.")
                return None

            # 产生 distractor
            distractor_indices, distractor_angles = select_distractor_frames_by_geometry(
                seq_name=seq_name,
                loader=self.loader,
                frame_indices=frame_indices,
                angles=angles,
                num_distractors=NUM_DISTRACTORS,
                min_interval=config["min_interval_for_options"],
                max_attempts=MAX_ATTEMPTS
            )
            if distractor_indices is not None and distractor_angles is not None:
                if outer_attempt > 0:
                    logger.debug(
                        f"[{self.cat_name} | {seq_name}] Succeeded on outer retry {outer_attempt+1}/{MAX_OUTER_RETRIES}."
                    )
                break

            logger.debug(
                f"[{self.cat_name} | {seq_name}] Failed to select distractor frames, "
                f"retrying with new chain ({outer_attempt+1}/{MAX_OUTER_RETRIES})..."
            )

        if distractor_indices is None or distractor_angles is None:
            logger.debug(f"[{self.cat_name} | {seq_name}] Failed after {MAX_OUTER_RETRIES} outer retries.")
            return None
            
        # 根据上面的 frame_indices 和 distractors 构建 entry
        # frame_indices[0] 是初始视角, frame_indices[-1] 是正确答案
        start_idx = frame_indices[0]
        target_idx = frame_indices[-1]
        
        seq_data_dict = self.loader.seq_data[seq_name]
        start_info = seq_data_dict[start_idx]
        target_info = seq_data_dict[target_idx]
        reasoning_infos = [seq_data_dict[f] for f in frame_indices[1:]]
        distractor_infos = [seq_data_dict[d] for d in distractor_indices]
        
        # 旋转方向与角度信息
        target_angle = angles[-1]
        # 得到 target 对应的 angle 绝对值和方向(顺时针/逆时针)
        angle_deg, direction_str = format_angle_direction(target_angle)
        
        # 1. 构建选项列表
        options = [{
            "idx": target_idx,
            "path": format_image_path(target_info['path'], self.loader.root_path, self.image_prefix),
            "angle": target_angle,
            "is_correct": True
        }]
        for d_idx, d_yaw, d_info in zip(distractor_indices, distractor_angles, distractor_infos):
            options.append({
                "idx": d_idx,
                "path": format_image_path(d_info['path'], self.loader.root_path, self.image_prefix),
                "angle": d_yaw,
                "is_correct": False
            })
        
        random.shuffle(options)
        
        # 2. 映射到 A, B, C, D (保持不变，但记录正确答案的 Label)
        images_dict = {
            "problem_image": format_image_path(start_info['path'], self.loader.root_path, self.image_prefix)
        }
        option_labels = ['A', 'B', 'C', 'D']
        correct_label = ""
        
        # 用于 Oracle 数据的选项信息
        options_meta = {} 
        
        for label, opt in zip(option_labels, options):
            img_key = f"image_{label}"
            images_dict[img_key] = opt["path"]
            
            options_meta[label] = {
                "idx": opt["idx"],
                "image_key": img_key,
                "angle": opt["angle"],
                "is_correct": opt["is_correct"]
            }
            
            if opt["is_correct"]:
                correct_label = label

        # --- 3. 构建 Oracle Chain ---
        chain = []
        prev_target_angle = angles[0]

        # 预计算 PCA 几何信息，用于自然语言位姿描述
        from .pose_nlp import pose_to_natural_text
        mean_center, basis, _ = get_sequence_geometry_pca(seq_data_dict)

        # 如果 config["qa"] 为 True ，直接跳过 cot 构建
        if not config.get("qa", False):
            for i in range(1 ,len(frame_indices)):
                # 保存当前 frame
                image_info = reasoning_infos[i - 1]
                image_key = f"reasoning_image_{i}"
                images_dict[image_key] = format_image_path(
                    image_info["path"], self.loader.root_path, self.image_prefix
                )
                # target_angle: 当前 angle 相对于起始帧的总 angle
                target_angle = angles[i]
                # delta_angle: 当前 frame 相对于上一帧的 angle
                delta_angle = target_angle - prev_target_angle

                # 自然语言位姿描述：上一帧 → 当前帧的相对运动
                ref_info = seq_data_dict[frame_indices[i - 1]]
                tgt_info = seq_data_dict[frame_indices[i]]
                camera_pose_description = pose_to_natural_text(
                    ref_info['R'], ref_info['T'],
                    tgt_info['R'], tgt_info['T'],
                    mean_center, basis,
                )

                chain_item = {
                    "step_index": i,
                    "action": {
                        "type": "rotate",
                        # 当前帧相对于上一帧的角度差
                        "degrees": abs(delta_angle),
                        "direction": direction_str,
                        # 当前帧相对于起始帧的总共角度差
                        "total_angle_so_far": abs(prev_target_angle),
                        # 自然语言位姿描述
                        "camera_pose_description": camera_pose_description,
                    },
                    "result_image_key": image_key,
                    "is_final_step": (i == len(frame_indices) - 1)
                }
                chain.append(chain_item)
                prev_target_angle = target_angle

        # ------------------------------------------------------------------
        # 4. 生成 Prompt
        # ------------------------------------------------------------------
        question = random.choice(QUESTION_TEMPLATES).format(
            category=self.cat_name,
            angle_degrees=angle_deg,
            direction=direction_str
        )

        # ------------------------------------------------------------------
        # 5. 返回结构化数据 (不再包含 cot_trace 字符串)
        # ------------------------------------------------------------------
        return {
            "id": f"task1_{self.cat_name}_{seq_name}_{sample_idx}",
            "task": "camera_view_prediction",
            "category": self.cat_name,
            "sequence": seq_name,
            "question": question,
            "images": images_dict, # 包含 start, options, 和所有的 reasoning_images
            "task_info": {
                "start_frame": start_idx,
                "target_frame": target_idx,
                "angle_degrees": angle_deg,
                "direction": direction_str,
                "correct_label": correct_label,
                "options_meta": options_meta
            },
            "chain": chain,
            # gt_answer 字段暂时留空或只放答案，等 Stage 2 再填入完整的 CoT
            "gt_answer": f"<answer>{correct_label}</answer>",
            "Final Answer": correct_label,
            "Question": question,
            **images_dict,
        }

def main():
    parser = argparse.ArgumentParser(description="Generate Task 1: Camera View Prediction")
    
    # 路径配置
    parser.add_argument("--root_path", type=str, required=True, help="CO3D dataset root")
    parser.add_argument("--output_dir", type=str, default="output_task1", help="Output directory")
    parser.add_argument("--image_prefix", type=str, default="data/", help="Prefix for image paths")
    parser.add_argument("--filter_path", type=str, default=None, help="Root directory for filter logs")
    
    # 采样配置
    parser.add_argument("--category", type=str, default=None, help="Specific category or None for all")
    parser.add_argument("--num_samples", type=int, default=1, help="Samples per sequence")
    parser.add_argument("--seed", type=int, default=42)
    
    # 几何约束配置
    parser.add_argument("--num_frames", type=int, default=4, help="Number of selected frames")
    parser.add_argument("--min_interval_for_reasoning", type=float, default=15.0, help="推理图片之间最小间距")
    parser.add_argument("--max_interval_for_reasoning", type=float, default=25.0, help="推理图片之间最大间距")
    parser.add_argument("--min_interval_for_options", type=float, default=45.0, help="各个选项图片之间最小间距")
    
    # 切分配置
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--max_items", type=int, default=10000)
    
    # qa / cot
    parser.add_argument("--qa", action='store_true', help="是否只做qa，即不存 cot 内容")

    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    if args.category:
        categories = [args.category]
    else:
        data_dir = os.path.join(args.root_path, 'data', 'original')
        if os.path.exists(data_dir):
            categories = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
        else:
            print(f"Error: {data_dir} not found.")
            return

    all_results = []
    config = {
        "min_interval_for_reasoning": args.min_interval_for_reasoning,
        "max_interval_for_reasoning": args.max_interval_for_reasoning,
        "min_interval_for_options": args.min_interval_for_options,
        "qa": args.qa,
        "num_frames": args.num_frames
    }

    for cat in categories:
        loader = CO3DDataLoader(args.root_path, cat)
        if not loader.seq_data:
            continue
            
        generator = Task1Generator(loader, args.image_prefix)
        sequences = loader.get_sequences()

        if args.filter_path:
            keep_file = os.path.join(args.filter_path, cat, "keep.json")
            if os.path.exists(keep_file):
                try:
                    with open(keep_file, 'r') as f:
                        keep_list = set(json.load(f))
                    sequences = [s for s in sequences if s in keep_list]
                    print(f"[{cat}] Filter applied: {len(sequences)} sequences retained.")
                except Exception as e:
                    print(f"[{cat}] Error reading keep.json: {e}. Skipping.")
                    sequences = []
            else:
                print(f"[{cat}] Warning: No keep.json found. Skipping.")
                sequences = []
        
        if not sequences:
            continue
        
        for seq in tqdm(sequences, desc=f"Task1 - {cat}", leave=False):
            for sample_idx in range(args.num_samples):
                sample = generator.generate_sample(seq, sample_idx, config)
                if sample:
                    all_results.append(sample)

    print(f"Total generated: {len(all_results)}")
    save_jsonl_splits(
        all_results, 
        args.output_dir, 
        ratios=(args.train_ratio, args.val_ratio, args.test_ratio),
        max_items=args.max_items,
        seed=args.seed
    )
    print(f"Done. Output saved to {args.output_dir}")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
