import os
import re
import logging
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_random_exponential
from src.utils.image_utils import parse_multimodal_text, parse_multimodal_text_for_vllm

# 导入 Prompts
from src.llm_generation.prompts import (
    TASK1_SYSTEM_PROMPT, TASK1_STEP_GENERATION_PROMPT, TASK1_FINAL_VERIFICATION_PROMPT,
    TASK3_SYSTEM_PROMPT, TASK3_STEP_GENERATION_PROMPT, TASK3_FINAL_VERIFICATION_PROMPT
)

logger = logging.getLogger(__name__)

class CoTGenerator:
    def __init__(self, client, image_root, model_name="gpt-4o"):
        self.client = client
        self.image_root = image_root
        self.model_name = model_name
        self.is_vllm = "VLLMClient" in client.__class__.__name__
        
        self.prompt_config = {
            "camera_view_prediction": (TASK1_SYSTEM_PROMPT, TASK1_STEP_GENERATION_PROMPT, TASK1_FINAL_VERIFICATION_PROMPT),
            "camera_view_ordering": (TASK3_SYSTEM_PROMPT, TASK3_STEP_GENERATION_PROMPT, TASK3_FINAL_VERIFICATION_PROMPT)
        }

    def _format_content(self, text, img_map, load_image=False):
        """仅做路径替换，默认不加载图片"""
        def repl(match):
            rel_path = img_map.get(match.group(1), match.group(1))
            abs_path = os.path.join(self.image_root, rel_path)
            return f"<image_start>[{abs_path}]<image_end>"
        
        text_abs = re.sub(r"<image_start>\[(.*?)\]<image_end>", repl, text)
        
        if not load_image:
            return text_abs
        
        parser = parse_multimodal_text_for_vllm if self.is_vllm else parse_multimodal_text
        return parser(text_abs)
    
    def _load_messages_images(self, messages):
        """JIT加载：将包含路径字符串的 messages 转换为包含 PIL 对象的 messages"""
        loaded_messages = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, str) and "<image_start>" in content:
                parser = parse_multimodal_text_for_vllm if self.is_vllm else parse_multimodal_text
                loaded_content = parser(content)
                loaded_messages.append({"role": role, "content": loaded_content})
            else:
                loaded_messages.append(msg)
        return loaded_messages

    def _build_step_prompt(self, entry, step_idx, current_angle):
        task_type = entry.get('task', '')
        chain = entry['chain']
        step = chain[step_idx]
        final_key = entry['chain'][-1]['result_image_key']
        
        params = {
            "current_angle_so_far": round(current_angle, 2),
            "step_degrees": round(step['action'].get('degrees', 0), 2), # 使用两位小数
            "step_direction": step['action'].get('direction', ''),
            "final_img_abs_path": final_key
        }

        if task_type == "camera_view_ordering":
            is_match = False
            matched_label = None
            if step_idx > 0 and chain[step_idx-1].get('is_key_frame'):
                is_match = True
                matched_label = chain[step_idx-1]['matched_display_label']
            
            if is_match:
                params["match_status_hint"] = f"The view you are looking at RIGHT NOW corresponds to **Candidate Image {matched_label}**. Explicitly identify this match."
            else:
                params["match_status_hint"] = "The view you are looking at RIGHT NOW is an intermediate transition. It does NOT match any candidate image."

        _, step_template, _ = self.prompt_config[task_type]
        prompt_text = step_template.format(**params)
        
        prefix = ""
        if step_idx > 0:
            prev_key = chain[step_idx-1]['result_image_key']
            prefix = f"Here is the result of the previous step: <image_start>[{prev_key}]<image_end>. Proceed to the next step.\n"
            
        return prefix + prompt_text

    def _build_final_prompt(self, entry):
        task_type = entry.get('task', '')
        meta = entry['task_info']
        final_key = entry['chain'][-1]['result_image_key']
        
        params = {
            "correct_label": meta.get('correct_label', ""),
            "final_img_abs_path": entry['images'].get(final_key, ""),
        }
        
        _, _, final_template = self.prompt_config[task_type]
        return final_template.format(**params)

    @retry(stop=stop_after_attempt(5), wait=wait_random_exponential(min=1, max=30))
    def _call_batch(self, batch_messages_list):
        """
        直接传递 messages 列表给 client。
        batch_messages_list: List[List[Dict]]
        """
        return self.client.generate_batch(batch_messages_list, temperature=0.7, max_tokens=512)

    def process_batch(self, entries, batch_size=4):
        results = []
        
        # 1. 初始化状态 (只存纯文本/路径)
        states = []
        for entry in entries:
            task_type = entry.get('task', '')
            sys_prompt = self.prompt_config[task_type][0]
            
            q_content = self._format_content("**Question:\n**" + entry["question"], entry['images'], load_image=False)
            
            states.append({
                "entry": entry,
                "history": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": q_content} 
                ],
                "step_idx": 0,
                "total_steps": len(entry['chain']),
                "current_angle": 0.0,
                "cot_trace": [],
                "full_trace": [],
                "finished": False
            })

        # 2. 循环推理
        max_possible_steps = max(s['total_steps'] for s in states) + 2
        
        for _ in tqdm(range(max_possible_steps), desc="Reasoning Steps"):
            active_indices = [i for i, s in enumerate(states) if not s['finished']]
            if not active_indices:
                break
            
            for i in range(0, len(active_indices), batch_size):
                batch_indices = active_indices[i : i + batch_size]
                
                batch_messages_list = [] # 存放这一批次的 messages 列表
                batch_metas = [] 

                # --- 核心简化区域 ---
                for idx in batch_indices:
                    s = states[idx]
                    is_final_step = s['step_idx'] >= s['total_steps']
                    
                    # A. 构建 Prompt 文本
                    if is_final_step:
                        prompt_text = self._build_final_prompt(s['entry'])
                    else:
                        prompt_text = self._build_step_prompt(s['entry'], s['step_idx'], s['current_angle'])
                    
                    # B. 格式化内容 (字符串)
                    # 重要：这里的 instruction 实际上并没有留在 history 中！
                    # step 1: [system, question, step1_prompt]
                    # step 2: [system, question, cot1, step2_prompt]
                    new_content_str = self._format_content(prompt_text, s['entry']['images'], load_image=False)
                    
                    # C. 组合 Messages (字符串)
                    temp_messages_str = s['history'] + [{"role": "user", "content": new_content_str}]
                    
                    # D. JIT 加载图片 (得到带 PIL 的 Messages)
                    loaded_messages = self._load_messages_images(temp_messages_str)
                    
                    # E. 直接加入列表，不再需要 _prepare_vllm_input
                    batch_messages_list.append(loaded_messages)
                    batch_metas.append((idx, is_final_step))
                # --------------------

                # 调用 LLM
                try:
                    responses = self._call_batch(batch_messages_list)
                except Exception as e:
                    logger.error(f"Batch inference failed: {e}")
                    responses = ["Error"] * len(batch_messages_list)
                
                # 释放内存
                del batch_messages_list
                
                # 更新状态
                for (s_idx, is_final), response in zip(batch_metas, responses):
                    s = states[s_idx]
                    s['cot_trace'].append(response)
                    
                    if is_final:
                        s['full_trace'].append(f"THOUGHT {s['step_idx']}: {response}")
                        s['finished'] = True
                    else:
                        chain_item = s['entry']['chain'][s['step_idx']]
                        next_key = chain_item['result_image_key']
                        
                        thought_block = f"THOUGHT {s['step_idx']}: {response}"
                        s['full_trace'].append(thought_block)
                        s['full_trace'].append(f"<image_start>[{next_key}]<image_end>")
                        
                        s['history'].append({"role": "assistant", "content": thought_block})
                        s['current_angle'] = chain_item['action'].get('total_angle_so_far', 0.0)
                        s['step_idx'] += 1

        # 3. 组装结果
        for s in states:
            entry = s['entry']
            entry['Text Reasoning Trace'] = " ".join(s['full_trace'])
            entry['cot'] = s['cot_trace']
            results.append(entry)
            
        return results
