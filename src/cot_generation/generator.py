import os
import re
import logging
import time
from tenacity import retry, stop_after_attempt, wait_random_exponential
from src.utils.image_utils import parse_multimodal_text, parse_multimodal_text_for_vllm

# 导入 Prompts (保留用于向后兼容)
from src.cot_generation.prompts import (
    TASK1_SYSTEM_PROMPT, TASK1_STEP_GENERATION_PROMPT, TASK1_FINAL_VERIFICATION_PROMPT,
    TASK3_SYSTEM_PROMPT, TASK3_STEP_GENERATION_PROMPT, TASK3_FINAL_VERIFICATION_PROMPT,
    TASK4_SYSTEM_PROMPT, TASK4_STEP_GENERATION_PROMPT,
    TASK4_FINAL_VERIFICATION_PROMPT,
)
# 导入 prompt variants
from .prompt_variants import get_variant

# 导入 handler
from .handlers import (
    CameraViewPredictionHandler,        # task1
    CameraViewOrderingHandler,          # task3
    KeyPointsMatchingHandler,           # task4
)

logger = logging.getLogger(__name__)

class CoTGenerator:
    def __init__(self, client, image_root, model_name="gpt-4o", variant=None):
        """
        Args:
            client: LLM client (API or vLLM)
            image_root: 图片根目录
            model_name: 模型名
            variant: prompt variant 名称。
                     None = 每条数据随机选一个 variant
                     "analytical" / "concise" / "feature_tracking" / "elimination" / "narrative" = 固定使用指定 variant
        """
        self.client = client
        self.image_root = image_root
        self.model_name = model_name
        self.is_vllm = "VLLMClient" in client.__class__.__name__
        self.variant = variant  # None = 随机, 否则固定

        # 1. 注册 prompt 模板 (保留用于向后兼容，当 variant="analytical" 时等价)
        self.prompt_config = {
            "camera_view_prediction": (TASK1_SYSTEM_PROMPT, TASK1_STEP_GENERATION_PROMPT, TASK1_FINAL_VERIFICATION_PROMPT),
            "camera_view_ordering": (TASK3_SYSTEM_PROMPT, TASK3_STEP_GENERATION_PROMPT, TASK3_FINAL_VERIFICATION_PROMPT),
            "keypoint_matching": (TASK4_SYSTEM_PROMPT,
            TASK4_STEP_GENERATION_PROMPT, TASK4_FINAL_VERIFICATION_PROMPT),
        }

        # 2. 注册 handler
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

    def _build_step_prompt(self, entry, step_idx, current_angle, variant_config=None):
        task_type = entry.get('task', '')
        handler = self.handlers.get(task_type)
        # 使用 handler 解析参数
        params = handler.get_step_params(entry, step_idx, current_angle)

        # 使用 variant 的 step template，或 fallback 到默认
        if variant_config:
            step_template = variant_config["step"]
        else:
            _, step_template, _ = self.prompt_config[task_type]
        prompt_text = step_template.format(**params)

        # 通用的处理逻辑：把上一阶段的结果 patch 上
        prefix = ""
        if step_idx > 0:
            prev_key = entry['chain'][step_idx-1]['result_image_key']
            prefix = f"Here is the result of the previous step: <image_start>[{prev_key}]<image_end>. Proceed to the next step.\n"

        return prefix + prompt_text

    def _build_final_prompt(self, entry, variant_config=None):
        task_type = entry.get('task', '')
        handler = self.handlers.get(task_type)
        # 使用 handler 获取参数
        params = handler.get_final_params(entry)

        # 使用 variant 的 final template，或 fallback 到默认
        if variant_config:
            final_template = variant_config["final"]
        else:
            _, _, final_template = self.prompt_config[task_type]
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

        每条数据根据 self.variant 决定 prompt 风格：
        - self.variant = None: 随机选一个 variant
        - self.variant = "analytical" / "concise" / ...: 固定使用该 variant
        """
        results = []

        # 1. 初始化状态
        if verbose:
            print(f"[DEBUG] Initializing states...", flush=True)
        t1 = time.time()
        states = []
        for entry in batch_entries:
            task_type = entry.get('task', '')

            # 为每条数据选择 variant
            variant_config = get_variant(task_type, self.variant)
            sys_prompt = variant_config["system"]

            q_content = self._format_content("**Question:\n**" + entry["question"], entry['images'])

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
                "finished": False,
                "variant_config": variant_config,  # 该条数据使用的 variant 配置
            })
        t2 = time.time()
        if verbose:
            variant_dist = {}
            for s in states:
                vn = s['variant_config']['variant_name']
                variant_dist[vn] = variant_dist.get(vn, 0) + 1
            print(f"[DEBUG] Initilization finished. Total time: {t2 - t1}.", flush=True)
            print(f"[DEBUG] Variant distribution: {variant_dist}", flush=True)

        # 2. 循环推理 (直到该 batch 所有样本结束)
        if verbose:
            print(f"[DEBUG] Begin inference...", flush=True)
        max_steps = max(s['total_steps'] for s in states) + 2

        # 这里不需要 tqdm，或者使用 leave=False 防止刷屏
        for step in range(max_steps):
            if verbose:
                print(f"[DEBUG] Step {step} begin...", flush=True)
            t3 = time.time()
            active_states = [s for s in states if not s['finished']]
            if not active_states:
                break

            # 按 (temperature, max_tokens) 分组，同一批次内使用相同推理参数
            param_groups = {}
            for idx, s in enumerate(active_states):
                vc = s['variant_config']
                key = (vc['temperature'], vc['max_tokens'])
                if key not in param_groups:
                    param_groups[key] = []

                is_final_step = s['step_idx'] >= s['total_steps']

                # 构建 Prompt
                if is_final_step:
                    prompt_text = self._build_final_prompt(s['entry'], vc)
                else:
                    prompt_text = self._build_step_prompt(s['entry'], s['step_idx'], s['current_angle'], vc)

                # 格式化 & 加载图片
                new_content_str = self._format_content(prompt_text, s['entry']['images'])
                temp_messages_str = s['history'] + [{"role": "user", "content": new_content_str}]
                loaded_messages = self._load_messages_images(temp_messages_str)

                param_groups[key].append({
                    "messages": loaded_messages,
                    "meta": (idx, is_final_step),
                })

            t4 = time.time()
            if verbose:
                print(f"[DEBUG] Preparing: {t4 - t3}s ({len(param_groups)} param groups)", flush=True)

            # 按参数组调用 LLM
            all_responses = {}  # idx -> response
            for (temp, max_tok), group in param_groups.items():
                batch_messages_list = [g["messages"] for g in group]
                try:
                    t5 = time.time()
                    responses = self._call_batch(batch_messages_list, temperature=temp, max_tokens=max_tok, verbose=verbose)
                    t6 = time.time()
                    if verbose:
                        print(f"[DEBUG] Inference (temp={temp}, max_tok={max_tok}, n={len(group)}): {t6 - t5}s", flush=True)
                except Exception as e:
                    logger.error(f"Inference error: {e}")
                    responses = ["Error"] * len(batch_messages_list)

                for g, response in zip(group, responses):
                    active_idx, is_final = g["meta"]
                    all_responses[active_idx] = (is_final, response)

            # 更新状态
            t7 = time.time()
            for active_idx, (is_final, response) in all_responses.items():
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
            entry['variant'] = s['variant_config']['variant_name']  # 记录使用了哪个 variant
            results.append(entry)
        t9 = time.time()
        if verbose:
            print(f"[DEBUG] Assemblying results: {t9 - t8}s", flush=True)
            print(f"[DEBUG] Batch processing finished.", flush=True)

        return results
