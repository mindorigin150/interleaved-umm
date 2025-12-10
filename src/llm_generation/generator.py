import os
import re
import copy
from tqdm import tqdm
from .prompts import TASK1_SYSTEM_PROMPT, STEP_GENERATION_PROMPT, FINAL_VERIFICATION_PROMPT
from src.utils.image_utils import parse_multimodal_text 

class CoTGenerator:
    def __init__(self, client, image_root, model_name="gpt-5"):
        self.client = client
        self.image_root = image_root
        self.model_name = model_name

    def _get_content(self, text, img_map):
        # 保持不变
        def repl(match):
            content = match.group(1)
            rel_path = img_map.get(content, content)
            abs_path = os.path.join(self.image_root, rel_path)
            return f"<image_start>[{abs_path}]<image_end>"
        text_abs = re.sub(r"<image_start>\[(.*?)\]<image_end>", repl, text)
        return parse_multimodal_text(text_abs)

    def process_single_entry(self, entry):
        meta = entry['oracle_meta']
        img_map = entry['images']
        chain = meta['chain']
        
        # 1. 初始化
        history_messages = [{"role": "system", "content": TASK1_SYSTEM_PROMPT}]
        user_q = self._get_content(entry['question'], img_map)
        history_messages.append({"role": "user", "content": user_q})
        
        # 用于构建最终字符串
        full_trace_parts = [] 
        # 用于存储结构化的 CoT 列表 (N+1 steps)
        cot_list = []
        
        current_angle_so_far = 0.0
        
        # 2. 循环生成 Chain (Think 1...N)
        for i, step in enumerate(chain):
            next_key = step['result_image_key']
            step_action = step['action']
            
            # --- A. 构造 Context ---
            current_turn_messages = copy.deepcopy(history_messages)
            
            cheat_prompt = STEP_GENERATION_PROMPT.format(
                total_degrees=meta['angle_degrees'],
                direction=meta['direction'],
                current_angle_so_far=current_angle_so_far,
                step_degrees=step_action['degrees'],
                step_direction=step_action['direction'],
                next_image_key=img_map[next_key]
            )
            
            current_turn_messages.append({"role": "user", "content": self._get_content(cheat_prompt, img_map)})
            
            # --- B. 生成 Think ---
            reasoning_text = self.client.call_chat(current_turn_messages, model=self.model_name)
            
            # --- C. 保存结果 ---
            # 1. 存入 cot 列表
            cot_list.append(reasoning_text)
            
            # 2. 构建 trace 字符串
            think_block = f"<think>{reasoning_text}</think>"
            image_block = f"<image_start>[{next_key}]<image_end>"
            
            full_trace_parts.append(think_block)
            full_trace_parts.append(image_block)
            
            # --- D. 更新 History ---
            if i > 0:
                history_messages.append({"role": "user", "content": "Next step."})
            
            assistant_content = f"{think_block} <image_start>[{img_map[next_key]}]<image_end>"
            history_messages.append({"role": "assistant", "content": self._get_content(assistant_content, img_map)})
            
            current_angle_so_far = step_action['total_angle_so_far']

        # 3. 最终验证 (Think N+1)
        final_key = chain[-1]['result_image_key']
        
        current_turn_messages = copy.deepcopy(history_messages)
        final_prompt = FINAL_VERIFICATION_PROMPT.format(
            total_angle=meta['angle_degrees'],
            final_image_key=img_map[final_key],
            correct_label=meta['correct_label']
        )
        
        current_turn_messages.append({"role": "user", "content": self._get_content(final_prompt, img_map)})
        
        final_response_text = self.client.call_chat(current_turn_messages, model=self.model_name)
        
        # 保存最后一步 think
        cot_list.append(final_response_text)
        full_trace_parts.append(f"<think>{final_response_text}</think>")
        
        # 4. 数据回写
        entry['gt_answer'] = "".join(full_trace_parts)
        # 将 cot 列表保存在 oracle_meta 下，与 chain 同级
        entry['oracle_meta']['cot'] = cot_list
        
        return entry

    def process_batch(self, entries):
        results = []
        for entry in tqdm(entries, desc="Generating CoT"):
            try:
                res = self.process_single_entry(entry)
                results.append(res)
            except Exception as e:
                print(f"Error processing {entry['id']}: {e}")
        return results



    def process_batch(self, entries):
        results = []
        for entry in tqdm(entries, desc="Generating CoT"):
            try:
                res = self.process_single_entry(entry)
                results.append(res)
            except Exception as e:
                print(f"Error processing {entry['id']}: {e}")
                # 可以选择跳过或保存错误信息
        return results
