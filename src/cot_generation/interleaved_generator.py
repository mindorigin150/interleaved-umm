import os
import re
import logging
import time
from tenacity import retry, stop_after_attempt, wait_random_exponential
from src.utils.image_utils import parse_multimodal_text, parse_multimodal_text_for_vllm

from .prompt_loader import get_task_prompts

from .handlers import (
    CameraViewPredictionHandler,        # task1
    CameraViewOrderingHandler,          # task3
    KeyPointsMatchingHandler,           # task4
)

logger = logging.getLogger(__name__)

class CoTGenerator:
    def __init__(self, client, image_root, model_name="gpt-4o", prompt_file="analytical"):
        """
        Args:
            client: LLM client (API or vLLM)
            image_root: 图片根目录
            model_name: 模型名
            prompt_file: prompt 配置文件路径或简写名（如 "analytical", "concise"）
        """
        self.client = client
        self.image_root = image_root
        self.model_name = model_name
        self.is_vllm = "VLLMClient" in client.__class__.__name__
        self.prompt_file = prompt_file

        self.handlers = {
            "camera_view_prediction": CameraViewPredictionHandler(),
            "camera_view_ordering": CameraViewOrderingHandler(),
            "keypoint_matching": KeyPointsMatchingHandler(),
        }

    def _format_content(self, text, img_map):
        """仅做路径替换，默认不加载图片"""
        def repl(match):
            rel_path = img_map.get(match.group(1), match.group(1))
            abs_path = os.path.join(self.image_root, rel_path)
            return f"<image_start>[{abs_path}]<image_end>"

        text_abs = re.sub(r"<image_start>\[(.*?)\]<image_end>", repl, text)

        return text_abs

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

    def _build_step_prompt(self, entry, step_idx, current_angle, prompt_config):
        task_type = entry.get('task', '')
        handler = self.handlers.get(task_type)
        params = handler.get_step_params(entry, step_idx, current_angle)

        step_template = prompt_config["step"]
        prompt_text = step_template.format(**params)

        # 通用的处理逻辑：把上一阶段的结果 patch 上
        prefix = ""
        if step_idx > 0:
            prev_key = entry['chain'][step_idx-1]['result_image_key']
            prefix = f"Here is the result of the previous step: <image_start>[{prev_key}]<image_end>. Proceed to the next step.\n"

        return prefix + prompt_text

    def _build_final_prompt(self, entry, prompt_config):
        task_type = entry.get('task', '')
        handler = self.handlers.get(task_type)
        params = handler.get_final_params(entry)

        final_template = prompt_config["final"]
        return final_template.format(**params)

    @retry(stop=stop_after_attempt(5), wait=wait_random_exponential(min=1, max=30))
    def _call_batch(self, batch_messages_list, temperature=0.7, max_tokens=512, verbose=False):
        """
        直接传递 messages 列表给 client。
        batch_messages_list: List[List[Dict]]
        """
        return self.client.generate_batch(batch_messages_list, temperature=temperature, max_tokens=max_tokens, verbose=verbose)

    def process_batch(self, batch_entries, verbose=False):
        """
        处理一个 batch 的数据
        这里不做 batch slice，相关逻辑在 runner 中，调用此函数之前已经切分好
        """
        results = []

        # 1. 初始化状态
        if verbose:
            print(f"[DEBUG] Initializing states...", flush=True)
        t1 = time.time()
        states = []
        for entry in batch_entries:
            task_type = entry.get('task', '')

            prompt_config = get_task_prompts(task_type, self.prompt_file)
            sys_prompt = prompt_config["system"]

            q_content = self._format_content("**Question:\n**" + entry["question"], entry['images'])

            states.append({
                "entry": entry,
                "history": [
                    {"role": "system", "content": sys_prompt},
                ],
                "initial_question": q_content,
                "step_idx": 0,
                "total_steps": len(entry['chain']),
                "current_angle": 0.0,
                "cot_trace": [],
                "full_trace": [],
                "finished": False,
                "prompt_config": prompt_config,
            })
        t2 = time.time()
        if verbose:
            print(f"[DEBUG] Initialization finished. Total time: {t2 - t1}.", flush=True)
            print(f"[DEBUG] Prompt file: {self.prompt_file}", flush=True)

        # 2. 循环推理 (直到该 batch 所有样本结束)
        if verbose:
            print(f"[DEBUG] Begin inference...", flush=True)
        max_steps = max(s['total_steps'] for s in states) + 2

        for step in range(max_steps):
            if verbose:
                print(f"[DEBUG] Step {step} begin...", flush=True)
            t3 = time.time()
            active_states = [s for s in states if not s['finished']]
            if not active_states:
                break

            batch_data = []
            for idx, s in enumerate(active_states):
                pc = s['prompt_config']
                is_final_step = s['step_idx'] >= s['total_steps']

                # 构建 Prompt
                if is_final_step:
                    prompt_text = self._build_final_prompt(s['entry'], pc)
                else:
                    prompt_text = self._build_step_prompt(s['entry'], s['step_idx'], s['current_angle'], pc)

                # Step 0: 合并初始问题和 step prompt 为一条 user message
                if s['step_idx'] == 0 and not is_final_step:
                    combined = s['initial_question'] + "\n\n" + prompt_text
                    new_content_str = self._format_content(combined, s['entry']['images'])
                else:
                    new_content_str = self._format_content(prompt_text, s['entry']['images'])
                temp_messages_str = s['history'] + [{"role": "user", "content": new_content_str}]
                loaded_messages = self._load_messages_images(temp_messages_str)

                batch_data.append({
                    "messages": loaded_messages,
                    "meta": (idx, is_final_step),
                    "user_content": new_content_str,
                })

            t4 = time.time()
            if verbose:
                print(f"[DEBUG] Preparing: {t4 - t3}s", flush=True)

            # 统一调用 LLM
            all_responses = {}  # idx -> response
            batch_messages_list = [d["messages"] for d in batch_data]
            try:
                t5 = time.time()
                responses = self._call_batch(batch_messages_list, verbose=verbose)
                t6 = time.time()
                if verbose:
                    print(f"[DEBUG] Inference (n={len(batch_data)}): {t6 - t5}s", flush=True)
            except Exception as e:
                logger.error(f"Inference error: {e}")
                responses = ["Error"] * len(batch_messages_list)

            for d, response in zip(batch_data, responses):
                active_idx, is_final = d["meta"]
                all_responses[active_idx] = (is_final, response, d["user_content"])

            # 更新状态
            t7 = time.time()
            for active_idx, (is_final, response, user_content) in all_responses.items():
                s = active_states[active_idx]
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
                    # 存入 user + assistant，保持严格 user/assistant 交替
                    # Step 0: 存实际发送内容（含问题），后续步: 存纯文字过渡
                    if s['step_idx'] == 0:
                        s['history'].append({"role": "user", "content": user_content})
                    else:
                        s['history'].append({"role": "user", "content": "Continue to the next step."})
                    s['history'].append({"role": "assistant", "content": thought_block})
                    s['current_angle'] = chain_item['action'].get('total_angle_so_far', 0.0)
                    s['step_idx'] += 1
            t8 = time.time()
            if verbose:
                print(f"[DEBUG] Updating states: {t8 - t7}s", flush=True)
        # 3. 组装结果
        for s in states:
            entry = s['entry']
            entry['Text Reasoning Trace'] = " ".join(s['full_trace'])
            entry['cot'] = s['cot_trace']
            entry['prompt_name'] = s['prompt_config']['prompt_name']
            results.append(entry)
        t9 = time.time()
        if verbose:
            print(f"[DEBUG] Assembling results: {t9 - t8}s", flush=True)
            print(f"[DEBUG] Batch processing finished.", flush=True)

        return results
