# src/cot_generation/cleaning_generator.py

import os
import json
import logging
import glob
import random
from PIL import Image
from tqdm import tqdm
import numpy as np

logger = logging.getLogger(__name__)

class DataCleaningGenerator:
    def __init__(self, client, image_root=None, model_name="qwen2-vl", sample_k=4, tar_reader=None):
        self.client = client
        self.image_root = image_root # 即使不用也保留属性，防止报错
        self.model_name = model_name
        self.sample_k = sample_k
        self.tar_reader = tar_reader

        self.system_prompt = (
            "You are a strict Data Quality Assurance Auditor. "
            "Your task is to verify if the visual content of the provided image sequence "
            "matches the given semantic category."
        )

    def _load_and_sample_images(self, sequence_abs_path):
        """
        从 sequence 文件夹中采样 K 张图片
        """
        if self.tar_reader:
            return self._load_and_sample_images_tar(sequence_abs_path)

        # 关键修改：直接使用 sequence_abs_path 拼接 images
        full_img_dir = os.path.join(sequence_abs_path, "images")

        # 支持 jpg, png, jpeg (大小写不敏感)
        # 使用 glob 递归查找可能太慢，直接列出目录
        if not os.path.exists(full_img_dir):
            return []

        # 获取所有图片文件
        valid_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
        all_images = [
            os.path.join(full_img_dir, f)
            for f in os.listdir(full_img_dir)
            if os.path.splitext(f)[1] in valid_extensions
        ]
        all_images.sort() # 排序保证顺序

        if not all_images:
            return []

        # 均匀采样 sample_k 张
        if len(all_images) <= self.sample_k:
            selected_paths = all_images
        else:
            indices = np.linspace(0, len(all_images) - 1, self.sample_k, dtype=int)
            selected_paths = [all_images[i] for i in indices]

        pil_images = []
        for p in selected_paths:
            try:
                img = Image.open(p).convert("RGB")
                pil_images.append(img)
            except Exception as e:
                logger.warning(f"无法读取图片 {p}: {e}")

        return pil_images

    def _load_and_sample_images_tar(self, sequence_abs_path):
        """从 tar 中采样 K 张图片（tar 模式）"""
        # sequence_abs_path 是绝对路径，需要转换为 tar member 前缀
        # 例如 /scratch/data/raw_images_v5/apple/12_104_640
        # → tar member 前缀: apple/12_104_640/images
        if self.image_root:
            prefix = self.image_root.rstrip('/') + '/'
            rel_seq = sequence_abs_path[len(prefix):] if sequence_abs_path.startswith(prefix) else sequence_abs_path
        else:
            rel_seq = sequence_abs_path
        img_dir = rel_seq.rstrip('/') + '/images'

        children = self.tar_reader.list_dir(img_dir)
        valid_extensions = {'.jpg', '.jpeg', '.png'}
        all_images = sorted(
            f for f in children
            if os.path.splitext(f)[1].lower() in valid_extensions
        )

        if not all_images:
            return []

        if len(all_images) <= self.sample_k:
            selected = all_images
        else:
            indices = np.linspace(0, len(all_images) - 1, self.sample_k, dtype=int)
            selected = [all_images[i] for i in indices]

        pil_images = []
        for fname in selected:
            member_path = f"{img_dir}/{fname}"
            try:
                img = self.tar_reader.open_image(member_path)
                if img:
                    pil_images.append(img)
            except Exception as e:
                logger.warning(f"无法读取图片 {member_path}: {e}")
        
        return pil_images

    def process_batch(self, entries, batch_size=64):
        """
        entries: List[Dict]
        batch_size: 每次提交给 vLLM 的并发数
        """
        results = []
        
        # 统计计数器
        total_processed = 0
        total_mismatches = 0
        
        # 将 entries 切分成小批次 (Chunk)
        chunks = [entries[i:i + batch_size] for i in range(0, len(entries), batch_size)]
        
        print(f"\n🚀 开始批量清洗任务 | 总数据量: {len(entries)} | Batch Size: {batch_size} | 总批次数: {len(chunks)}\n")

        for chunk_idx, chunk in enumerate(tqdm(chunks, desc="Cleaning Batches")):
            
            # --- 1. 准备数据 ---
            batch_inputs = []
            valid_indices = [] 
            
            for i, entry in enumerate(chunk):
                seq_path = entry['sequence_abs_path']
                images = self._load_and_sample_images(seq_path)
                
                if not images:
                    entry['status'] = 'error_no_images'
                    entry['is_match'] = False
                    entry['reason'] = "No images found in directory"
                    # 打印错误
                    print(f"\n[⚠️ 警告] 找不到图片: {entry['sequence_name']}")
                    continue
                
                entry['status'] = 'processed'
                
                # 构造 Prompt
                content_list = []
                for img in images:
                    content_list.append({"type": "pil_image", "image": img})
                
                user_text = (
                    f"**Category Label:** \"{entry['category']}\"\n\n"
                    "**Task:**\n"
                    "1. Analyze the provided images.\n"
                    "2. Determine if the visual content strictly depicts the category.\n"
                    "3. If unrelated, mark as mismatch.\n\n"
                    "**Output Format:**\n"
                    "Return ONLY a JSON object: {\"is_match\": true/false, \"reason\": \"...\"}"
                )
                content_list.append({"type": "text", "text": user_text})

                prompt = self.client.tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": content_list}
                    ],
                    tokenize=False,
                    add_generation_prompt=True
                )
                
                batch_inputs.append({
                    "prompt": prompt,
                    "multi_modal_data": {"image": images}
                })
                valid_indices.append(i)

            if not batch_inputs:
                results.extend(chunk)
                continue

            # --- 2. 批量推理 ---
            try:
                # 这里调用 vLLM，可能会阻塞几秒到几十秒
                batch_responses = self.client.generate_batch(batch_inputs)
                
                # --- 3. 处理结果 & 实时打印 ---
                for idx_in_batch, response_text in zip(valid_indices, batch_responses):
                    entry = chunk[idx_in_batch]
                    
                    # 解析 JSON
                    clean_json_str = response_text.replace("```json", "").replace("```", "").strip()
                    try:
                        audit_result = json.loads(clean_json_str)
                        entry['audit_result'] = audit_result
                        is_match = audit_result.get('is_match', False)
                        reason = audit_result.get('reason', 'No reason provided')
                        
                        entry['is_match'] = is_match
                        entry['reason'] = reason

                        # 【关键修改】实时打印发现的问题
                        if not is_match:
                            total_mismatches += 1
                            print(f"\n❌ [发现不匹配] Category: {entry['category']} | Seq: {entry['sequence_name']}")
                            print(f"   Reason: {reason}")
                            print(f"   Path: {entry['sequence_abs_path']}")
                            print("-" * 50)

                    except json.JSONDecodeError:
                        entry['audit_result'] = "json_parse_error"
                        entry['raw_response'] = response_text
                        entry['is_match'] = False 
                        print(f"\n⚠️ [JSON解析失败] Seq: {entry['sequence_name']} | Resp: {response_text[:100]}...")
            
            except Exception as e:
                logger.error(f"Batch inference failed: {e}")
                print(f"\n💥 Batch {chunk_idx} 失败: {e}")
                for idx in valid_indices:
                    chunk[idx]['error'] = f"Batch failed: {str(e)}"

            # 更新统计
            total_processed += len(chunk)
            results.extend(chunk)
            
            # 每 5 个 Batch 打印一次简报，让你知道它还活着
            if (chunk_idx + 1) % 5 == 0:
                print(f"   [进度报告] 已处理: {total_processed} | 累计不匹配: {total_mismatches}")

        return results
