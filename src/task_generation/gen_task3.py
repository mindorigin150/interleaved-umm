"""
**任务名称：** 围绕静止物体的相机视角排序（Camera View Ordering around Static Objects）

**任务设定：**
本任务模拟一个静止物体被移动相机拍摄的场景。相机围绕物体进行平滑的轨道旋转（Orbital Rotation）。
1.  **数据来源：** 所有图像均从一段连续的视频中抽帧获得，因此具备内在的时空连贯性。
2.  **运动约束：** 从给定的初始参考帧（Reference Frame）到序列的最后一帧，相机的总旋转角度严格限制在半个圆周（<180度）以内，保证视角的单向性和连续性。

**输入数据：**
*   一张**初始参考图（Reference Image）**，作为序列的起点（t=0）。
*   四张**候选图片（Candidate Images）**，编号为 1、2、3、4。这四张图片是参考图之后的后续帧，但顺序已被打乱。

**任务目标：**
模型需要分析参考图与候选图片之间的几何关系，将四张候选图片按照真实的时间/空间顺序重新排列，使其构成一个连贯的相机运动轨迹。

**输出格式：**
提供 A、B、C、D 四个选项，每个选项代表一种排序组合（例如 B: 2-1-4-3）。模型需选择能够恢复正确时空顺序的选项。
"""

import argparse
import random
import itertools
import json
import os
from tqdm import tqdm
import numpy as np

# 导入公共工具库
from .utils import (
    CO3DDataLoader,
    format_angle_direction,
    format_image_path,
    save_jsonl_splits,
    get_sequence_geometry_pca,
)
from .frame_utils import (
    select_frames_by_geometry,
)

# 问题模板
QUESTION_TEMPLATES = [
    """The {category} in the initial view <image_start>[problem_image]<image_end> remains **static**. Imagine a camera rotating around this {category} along a continuous path. The direction of rotation is defined from a **top-down bird's-eye view**. The total rotation from the start to the end is less than 180 degrees.

Below are four images captured during this rotation, labeled 1, 2, 3 and 4. They're currently shuffled.

1. <image_start>[image_1]<image_end>
2. <image_start>[image_2]<image_end>
3. <image_start>[image_3]<image_end>
4. <image_start>[image_4]<image_end>

Please analyze the change in perspective and determine the correct chronological order of these four images following the initial view. Select the correct sequence.

A. {sequence_A}
B. {sequence_B}
C. {sequence_C}
D. {sequence_D}""",
    """Given the initial view of the **static** {category}: <image_start>[problem_image]<image_end>.

Imagine a camera rotating around this {category} to capture a video sequence. The rotation covers an angle of less than 180 degrees. We have extracted four frames from the sequence, labeled 1 to 4, but their order is jumbled.

1. <image_start>[image_1]<image_end>
2. <image_start>[image_2]<image_end>
3. <image_start>[image_3]<image_end>
4. <image_start>[image_4]<image_end>

Which of the following four options correctly sorts these images into a coherent spatio-temporal sequence starting after the initial view?

A. {sequence_A}
B. {sequence_B}
C. {sequence_C}
D. {sequence_D}"""
]

class Task3Generator:
    def __init__(self, loader, image_prefix):
        self.loader = loader
        self.image_prefix = image_prefix
        self.cat_name = self.loader.category.replace('_', ' ')

    def generate_sample(self, seq_name, sample_idx, config):
        # 1. 使用 select frames 获取一系列 frames
        #    [f0, f0.5, f1, f1.5, f2, f2.5, f3, f3.5, f4]
        #    (min_interval = 15, max_interval = 20)
        #    或者 [f0, f1, f2, f3, f4]
        #    (min_interval = 25, max_interval = 45)
        #    其中 f0 是起始帧, f1 2 3 4 是待排序的， f0.5, 1.5, 2.5, 3.5 是推理帧
        frame_indices, angles = select_frames_by_geometry(
            seq_name=seq_name,
            loader=self.loader,
            num_frames=config['num_frames'],
            min_interval=config['min_interval'],
            max_interval=config['max_interval'],
        )
        
        # target_angle: 最后一帧的 angle
        target_angle = angles[-1]
        # 旋转 angle 绝对值和方向
        angle_deg, direction_str = format_angle_direction(target_angle)
        # frame infos, 记录所有 paths 和 angles
        frame_infos = [self.loader.get_frame_info(seq_name, idx) for idx in frame_indices]
        
        
        # 2. 处理待排序帧
        if config['num_frames'] == 9:
            key_frame_steps = [2, 4, 6, 8]
        elif config['num_frames'] == 5:
            key_frame_steps = [1, 2, 3, 4]
        # 准备打乱的数据
        to_shuffle = []
        for i, step in enumerate(key_frame_steps):
            to_shuffle.append({
                "true_order": i + 1,
                "step_idx": step,
                "path": format_image_path(frame_infos[step]["path"], self.loader.root_path, self.image_prefix)
            })
            
        # 打乱
        shuffled_list = to_shuffle.copy()
        random.shuffle(shuffled_list)
        
        # 建立映射表
        # true_to_display: 真正的第 i 张图，现在显示在 image_{label}
        # step_to_display_label: 循环构建 chain 时，知道当前 step 对应哪个 image_x
        true_to_display = {}
        step_to_display_label = {}
        images_dict = {
            "problem_image": format_image_path(frame_infos[0]["path"], self.loader.root_path, self.image_prefix),
        }
        
        for i, item in enumerate(shuffled_list):
            display_label = i + 1       # 1, 2, 3, 4
            images_dict[f"image_{display_label}"] = item["path"]
            true_to_display[item["true_order"]] = display_label
            step_to_display_label[item["step_idx"]] = display_label
        
        # 生成选项 A, B, C, D
        # 正确序列：按照 true order, 1 -> 2 -> 3 -> 4 找到对应的 display_label
        correct_seq_list = [true_to_display[i] for i in range(1, 5)]
        correct_str = "-".join(map(str, correct_seq_list))
        
        # 生成干扰项
        all_perms = list(itertools.permutations([1, 2, 3, 4]))
        distractor_pool = ["-".join(map(str, p)) for p in all_perms if list(p) != correct_seq_list]
        selected_distractors = random.sample(distractor_pool, 3)
        
        options = [{"seq": correct_str, "is_correct": True}]
        for d in selected_distractors:
            options.append({"seq": d, "is_correct": False})
        random.shuffle(options)
        
        option_labels = ["A", "B", "C", "D"]
        gt_label = ""
        sequence_options_text = {}
        for label, opt in zip(option_labels, options):
            sequence_options_text[f"sequence_{label}"] = opt["seq"]
            if opt["is_correct"]:
                gt_label = label

        # 3. 构建 chain 并准备图片数据
        chain = []
        prev_angle = angles[0]

        # 预计算 PCA 几何信息，用于自然语言位姿描述
        from .pose_nlp import pose_to_natural_text
        seq_data_dict = self.loader.seq_data[seq_name]
        mean_center, basis, _ = get_sequence_geometry_pca(seq_data_dict)

        # 如果 qa 的话直接跳过 cot 构建
        if not config.get("qa", False):
            for step in range(1, len(frame_indices)):
                # step 是从 1 开始的
                # delta_angle 是当前 step 与上一步之间的 frame angle 的差
                current_angle = angles[step]
                delta_angle = current_angle - prev_angle

                # reasoning image key
                image_key = None
                is_key_frame = None
                display_label = None

                # 在这里，step == 2 4 6 8 对应 key frame
                # 模型需要在推理到这些 step 的时候发现他们对应的是问题中的
                if step in key_frame_steps:
                    is_key_frame = True
                    display_label = step_to_display_label[step]
                    image_key = f"image_{display_label}"
                else:
                    is_key_frame = False
                    image_key = f"reasoning_image_{step}"
                    images_dict[image_key] = format_image_path(
                        frame_infos[step]["path"], self.loader.root_path, self.image_prefix
                    )

                # 自然语言位姿描述：上一帧 → 当前帧
                camera_pose_description = pose_to_natural_text(
                    frame_infos[step - 1]['R'], frame_infos[step - 1]['T'],
                    frame_infos[step]['R'], frame_infos[step]['T'],
                    mean_center, basis,
                )

                chain_item = {
                    "step_index": step,
                    "action": {
                        "type": "rotate",
                        "degrees": abs(delta_angle),
                        "direction": direction_str,
                        "total_angle_so_far": abs(prev_angle),
                        "camera_pose_description": camera_pose_description,
                    },
                    "result_image_key": image_key,
                    "is_key_frame": is_key_frame,
                    "matched_display_label": display_label,
                }
                chain.append(chain_item)
                prev_angle = current_angle
        
        # 4. 产生问题
        question = random.choice(QUESTION_TEMPLATES).format(
            category=self.cat_name,
            **sequence_options_text
        )
            
        return {
            "id": f"task3_{self.cat_name}_{seq_name}_{sample_idx}",
            "task": "camera_view_ordering",
            "category": self.cat_name,
            "sequence": seq_name,
            "question": question,
            "images": images_dict,
            "task_info": {
                "start_frame": frame_indices[0],
                "direction": direction_str,
                "correct_sequence": correct_str,
            },
            "chain": chain,
            "gt_answer": f"<answer>{gt_label}</answer>",
            "Final Answer": gt_label,
            "Question": question,
            **images_dict
        }


def main():
    parser = argparse.ArgumentParser(description="Generate Task 3: Camera View Ordering")
    
    # 路径配置
    parser.add_argument("--root_path", type=str, required=True, help="CO3D dataset root")
    parser.add_argument("--output_dir", type=str, default="output_task3", help="Output directory")
    parser.add_argument("--image_prefix", type=str, default="data/", help="Prefix for image paths")
    # [新增] 筛选名单路径
    parser.add_argument("--filter_path", type=str, default=None, help="Root directory for filter logs (containing category/keep.json)")
    
    # 采样配置
    parser.add_argument("--category", type=str, default=None, help="Specific category or None for all")
    parser.add_argument("--num_samples", type=int, default=1, help="Samples per sequence")
    parser.add_argument("--seed", type=int, default=42)
    
    # 几何约束配置
    # min_interval: 相邻两帧之间至少间隔多少度
    parser.add_argument("--min_interval", type=float, default=14.0) 
    # max_interval: 相邻两帧之间最大间隔多少度 (防止跨度太大)
    parser.add_argument("--max_interval", type=float, default=18.0)
    parser.add_argument("--num_frames", type=int, default=9)
    
    # 切分配置
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--max_items", type=int, default=10000)
    
    # qa / cot
    parser.add_argument("--qa", action='store_true', help="开启--qa 表示只构建qa，不保存推理链")

    args = parser.parse_args()
    
    # 初始化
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
        'min_interval': args.min_interval,
        'max_interval': args.max_interval,
        'qa': args.qa,
        'num_frames': args.num_frames,
    }

    for cat in categories:
        loader = CO3DDataLoader(args.root_path, cat)
        if not loader.seq_data:
            continue
            
        generator = Task3Generator(loader, args.image_prefix)
        sequences = loader.get_sequences()

        # [新增] 过滤逻辑
        if args.filter_path:
            keep_file = os.path.join(args.filter_path, cat, "keep.json")
            if os.path.exists(keep_file):
                try:
                    with open(keep_file, 'r') as f:
                        keep_list = set(json.load(f)) # 使用 set 加速查找
                    
                    original_count = len(sequences)
                    sequences = [s for s in sequences if s in keep_list]
                    print(f"[{cat}] Filter applied: {original_count} -> {len(sequences)} sequences retained.")
                except Exception as e:
                    print(f"[{cat}] Error reading keep.json: {e}. Skipping category.")
                    sequences = []
            else:
                print(f"[{cat}] Warning: No keep.json found at {keep_file}. Skipping category.")
                sequences = []
        
        if not sequences:
            continue
        
        for seq in tqdm(sequences, desc=f"Task3 - {cat}", leave=False):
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
    main()
