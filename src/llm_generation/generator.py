import os
import re
import copy
import logging
from tqdm import tqdm
from tenacity import (
    retry, 
    stop_after_attempt, 
    wait_random_exponential, 
    retry_if_exception_type,
    before_sleep_log
)
from src.utils.image_utils import parse_multimodal_text 

# 设置 logging 以便观察重试情况
logger = logging.getLogger(__name__)

class CoTGenerator:
    def __init__(self, client, image_root, system_prompt, step_generation_prompt, final_verification_prompt, model_name="gpt-4o"):
        self.client = client
        self.image_root = image_root
        self.model_name = model_name
        
        self.system_prompt = system_prompt
        self.step_generation_prmopt = step_generation_prompt
        self.final_verification_prompt = final_verification_prompt

    def _get_content(self, text, img_map):
        def repl(match):
            content = match.group(1)
            rel_path = img_map.get(content, content)
            abs_path = os.path.join(self.image_root, rel_path)
            return f"<image_start>[{abs_path}]<image_end>"
        text_abs = re.sub(r"<image_start>\[(.*?)\]<image_end>", repl, text)
        return parse_multimodal_text(text_abs)

    # --- 新增：带有重试机制的 LLM 调用封装 ---
    # stop=stop_after_attempt(5): 最多重试 5 次
    # wait=wait_random_exponential(min=1, max=60): 等待时间在 1s 到 60s 之间指数增长
    # before_sleep: 在重试等待前打印日志
    @retry(
        stop=stop_after_attempt(5), 
        wait=wait_random_exponential(min=1, max=60),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True
    )
    def _call_llm_with_retry(self, messages):
        """
        封装 API 调用，如果失败会自动重试。
        """
        return self.client.call_chat(messages, model=self.model_name)

    def process_single_entry(self, entry):
        meta = entry['oracle_meta']
        img_map = entry['images']
        chain = meta['chain']
        
        # 1. 初始化
        history_messages = [{"role": "system", "content": self.system_prompt}]
        user_q = self._get_content(entry['question'], img_map)
        history_messages.append({"role": "user", "content": user_q})
        
        full_trace_parts = [] 
        cot_list = [] # 存储 N+1 段思考过程
        
        current_angle_so_far = 0.0
        
        # 2. 循环生成 Chain (Think 1...N)
        for i, step in enumerate(chain):
            next_key = step['result_image_key']
            step_action = step['action']
            
            # --- A. 构造 Context ---
            current_turn_messages = copy.deepcopy(history_messages)
            
            cheat_prompt = self.step_generation_prmopt.format(
                total_degrees=meta['angle_degrees'],
                direction=meta['direction'],
                current_angle_so_far=current_angle_so_far,
                step_degrees=step_action['degrees'],
                step_direction=step_action['direction'],
                next_image_key=img_map[next_key]
            )
            
            current_turn_messages.append({"role": "user", "content": self._get_content(cheat_prompt, img_map)})
            
            # --- B. 生成 Think (使用重试方法) ---
            # 这里如果失败，tenacity 会自动重试；如果 5 次都失败，会抛出异常中断当前 entry
            reasoning_text = self._call_llm_with_retry(current_turn_messages)
            
            # --- C. 保存结果 ---
            cot_list.append(reasoning_text)
            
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
        final_prompt = self.final_verification_prompt.format(
            total_angle=meta['angle_degrees'],
            final_image_key=img_map[final_key],
            correct_label=meta['correct_label']
        )
        
        current_turn_messages.append({"role": "user", "content": self._get_content(final_prompt, img_map)})
        
        # --- 生成 Final Think (使用重试方法) ---
        final_response_text = self._call_llm_with_retry(current_turn_messages)
        
        cot_list.append(final_response_text)
        full_trace_parts.append(f"<think>{final_response_text}</think>")
        
        # 4. 数据回写
        entry['gt_answer'] = "".join(full_trace_parts)
        entry['oracle_meta']['cot'] = cot_list
        
        return entry

    def process_batch(self, entries):
        results = []
        # 建议在这里配置 logging level，否则 tenacity 的 warning 可能看不到
        logging.basicConfig(level=logging.INFO)
        
        for entry in tqdm(entries, desc="Generating CoT"):
            try:
                res = self.process_single_entry(entry)
                results.append(res)
            except Exception as e:
                # 这里的 Exception 捕获的是：即使重试了 5 次依然失败的情况
                # 记录错误 ID，跳过该条数据，不影响整个 Batch 的运行
                logger.error(f"Failed to process entry {entry['id']} after retries: {e}")
                # 可选：将失败的 entry 保存到另一个 list 以便后续分析
        return results
