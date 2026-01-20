import os
import re
import copy
import logging
import traceback
import time
from tqdm import tqdm
from tenacity import (
    retry, 
    stop_after_attempt, 
    wait_random_exponential, 
    retry_if_exception_type,
    before_sleep_log
)
from src.utils.image_utils import parse_multimodal_text, parse_multimodal_text_for_vllm

# 导入 Prompts
from src.llm_generation.prompts import (
    TASK1_SYSTEM_PROMPT, TASK1_STEP_GENERATION_PROMPT, TASK1_FINAL_VERIFICATION_PROMPT,
    TASK3_SYSTEM_PROMPT, TASK3_STEP_GENERATION_PROMPT, TASK3_FINAL_VERIFICATION_PROMPT
)

# 设置 logging
logger = logging.getLogger(__name__)

class CoTGenerator:
    def __init__(self, client, image_root, model_name="gpt-4o"):
        self.client = client
        self.image_root = image_root
        self.model_name = model_name
        # 判断是否为 vllm，其和API采用两种图片加载方式
        self.is_vllm = "VLLMClient" in client.__class__.__name__
        
        self.prompt_map = {
            "camera_view_prediction": {
                "system": TASK1_SYSTEM_PROMPT,
                "step": TASK1_STEP_GENERATION_PROMPT,
                "final": TASK1_FINAL_VERIFICATION_PROMPT
            },
            "camera_view_ordering": {
                "system": TASK3_SYSTEM_PROMPT,
                "step": TASK3_STEP_GENERATION_PROMPT,
                "final": TASK3_FINAL_VERIFICATION_PROMPT
            }
        }

    def _get_content(self, text, img_map, lazy_load=False):
        """将 prompt 中的相对路径占位符替换为绝对路径格式

        Args:
            text: 包含图像占位符的文本
            img_map: 图像路径映射
            lazy_load: 如果为 True，仅做路径转换，不实际加载图像
        """
        def repl(match):
            content = match.group(1)
            rel_path = img_map.get(content, content)
            abs_path = os.path.join(self.image_root, rel_path)
            return f"<image_start>[{abs_path}]<image_end>"

        text_abs = re.sub(r"<image_start>\[(.*?)\]<image_end>", repl, text)

        # 如果是 lazy_load 模式，只返回路径字符串，不解析图像
        if lazy_load:
            return text_abs

        if self.is_vllm:
            return parse_multimodal_text_for_vllm(text_abs)
        else:
            return parse_multimodal_text(text_abs)

    def _load_images_in_messages(self, messages_with_paths):
        """将消息中的路径字符串转换为实际加载的图像

        Args:
            messages_with_paths: 包含图像路径占位符的消息列表

        Returns:
            加载了图像的消息列表
        """
        loaded_messages = []
        for msg in messages_with_paths:
            role = msg["role"]
            content = msg["content"]

            if isinstance(content, str):
                # 如果包含图像路径，解析并加载
                if "<image_start>" in content:
                    if self.is_vllm:
                        loaded_content = parse_multimodal_text_for_vllm(content)
                    else:
                        loaded_content = parse_multimodal_text(content)
                    loaded_messages.append({"role": role, "content": loaded_content})
                else:
                    loaded_messages.append({"role": role, "content": content})
            else:
                # 已经是列表格式，直接使用
                loaded_messages.append(msg)

        return loaded_messages

    @retry(
        stop=stop_after_attempt(8),
        wait=wait_random_exponential(min=1, max=60),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True
    )
    async def _call_llm_with_retry(self, messages):
        return await self.client.call_chat(messages, model=self.model_name)

    def _prepare_vllm_input(self, messages):
        """将 messages 转换为 vLLM batch 输入格式"""
        parsed_messages = []
        image_inputs = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if isinstance(content, list):
                new_content = []
                for item in content:
                    if item["type"] == "text":
                        new_content.append({"type": "text", "text": item["text"]})
                    elif item["type"] == "pil_image":
                        image_obj = item["image"]
                        image_inputs.append(image_obj)
                        new_content.append({"type": "image"})
                parsed_messages.append({"role": role, "content": new_content})
            elif isinstance(content, str):
                parsed_messages.append({"role": role, "content": content})

        # Apply chat template
        prompt = self.client.tokenizer.apply_chat_template(
            parsed_messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # Construct multi_modal_data
        if image_inputs:
            multi_modal_data = {
                "image": image_inputs if len(image_inputs) > 1 else image_inputs[0]
            }
        else:
            multi_modal_data = None

        return {
            "prompt": prompt,
            "multi_modal_data": multi_modal_data
        }

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(min=1, max=60),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True
    )
    def _call_llm_batch_with_retry(self, batch_messages_list, **kwargs):
        """批量调用 vLLM，带重试机制"""
        if not self.is_vllm:
            raise ValueError("Batch inference only supported for vLLM client")

        # 准备批量输入
        batch_inputs = [self._prepare_vllm_input(messages) for messages in batch_messages_list]

        # 调用 vLLM batch 接口
        return self.client.generate_batch(batch_inputs, **kwargs)

    async def process_single_entry(self, entry):
        # 确定 task 种类
        # task1: camera view prediction
        # task3: camera view ordering
        task_type = entry.get('task', 'camera_view_prediction')
        # 根据种类选择对应的 prompt
        prompts = self.prompt_map.get(task_type)
        if not prompts:
            raise ValueError(f"Unknown task type: {task_type}")

        meta = entry['oracle_meta']
        img_map = entry['images']
        chain = meta['chain']
      
        # 1. 初始化
        # system prompt: system prompt template + "The question is: {question}"
        history_messages = [{"role": "system", "content": prompts["system"]}]
        # 把 question 加入历史对话中
        question = self._get_content("**Question:\n**" + entry["question"], img_map)
        history_messages.append({"role": "user", "content": question})
      
        full_trace_parts = [] 
        cot_list = []
      
        current_angle_so_far = 0.0
      
        # 2. 循环生成 Chain (Think 1...N)
        for i, step in enumerate(chain):
            # 这一步的目标图 I_k
            next_key = step['result_image_key']
            step_action = step['action']
          
            # --- A. 准备 Context ---
            # 这里的 context 是：历史消息 + 这一轮的新指令
            current_turn_messages = copy.deepcopy(history_messages)
            # 如果是第二步以后，需要给模型上一步的结果；将上一步的结果作为 User 的新输入放进去
            if i > 0:
                # 拿到上一步的 image 占位符，如 reasoning_image_1
                prev_key = chain[i-1]['result_image_key']
                # 构造 text instruction
                # instruction: 这是上一步的结果，请继续
                step_instruction_text = f"Here is the result of the previous step: <image_start>[{prev_key}]<image_end>. Proceed to the next step."
                # 使用 _get_content 方法直接将图片嵌入，并得到 content
                step_content = self._get_content(step_instruction_text, img_map)
                
                current_turn_messages.append({"role": "user", "content": step_content})

            # --- B. 准备 Task 3 特有的匹配提示 ---
            # 默认值为空字符串 (适配 Task 1)
            match_status_hint_text = ""
            
            if task_type == "camera_view_ordering":
                is_current_view_match = False
                matched_label = None
                
                # Look Back 逻辑：检查“当前看到的图”（即上一步的结果）是否是 Key Frame
                if i == 0:
                    is_current_view_match = False
                else:
                    prev_step = chain[i-1]
                    if prev_step.get('is_key_frame'):
                        is_current_view_match = True
                        # 当前看到的图，对应的是要 order 的哪个 view
                        matched_label = prev_step['matched_display_label']
                
                # 提示模型，注意当前 view 与 matched_label 的图是 match 的
                if is_current_view_match:
                    match_status_hint_text = f"The view you are looking at RIGHT NOW corresponds to **Candidate Image {matched_label}**. Explicitly identify this match."
                else:
                    match_status_hint_text = "The view you are looking at RIGHT NOW is an intermediate transition. It does NOT match any candidate image."
                    
            current_step_direction = step_action.get('direction', '')
            if current_step_direction == 'anticlockwise':
                # 逆时针 = 摄像机向右移 = 画面向左移
                physics_rule_text = "Camera moves RIGHT -> View shifts LEFT. (Features on the Right move to Center; Center moves to Left)."
            elif current_step_direction == 'clockwise':
                # 顺时针 = 摄像机向左移 = 画面向右移
                physics_rule_text = "Camera moves LEFT -> View shifts RIGHT. (Features on the Left move to Center; Center moves to Right)."
            else:
                physics_rule_text = "Maintain current view."

            # --- C. 构造参数字典 ---
            step_format_kwargs = {
                # Task 1 & 3 通用
                "total_degrees": meta.get('angle_degrees', 0),
                "direction": meta.get('direction', step_action.get('direction', '')),
                "current_angle_so_far": current_angle_so_far,
                "step_degrees": step_action.get('degrees', 0),
                "step_direction": step_action.get('direction', ''),
                "physics_rule": physics_rule_text,
                "next_image_content": self._get_content(f"<image_start>[{next_key}]<image_end>", img_map),
              
                # Task 3 特有 (Task 1 会自动忽略这个多余参数)
                "match_status_hint": match_status_hint_text,
              
                # 辅助
                "next_image_key": img_map.get(next_key, next_key)
            }
          
            # --- D. 渲染 Prompt ---
            step_prompt_template = prompts["step"]
            cheat_prompt = step_prompt_template.format(**step_format_kwargs)
          
            current_turn_messages.append({"role": "user", "content": self._get_content(cheat_prompt, img_map)})
          
            # --- E. 调用模型 ---
            reasoning_text = await self._call_llm_with_retry(current_turn_messages)
            cot_list.append(reasoning_text)
          
            think_block = f"THOUGHT {i}: {reasoning_text}"
            image_block = f"<image_start>[{next_key}]<image_end>"
          
            full_trace_parts.append(think_block)
            full_trace_parts.append(image_block)
          
            # --- F. 更新 History ---
            # TODO: assistant 历史中不放 image ，其已经保留在 user query 中
            assistant_content = f"{think_block}"
            history_messages.append({"role": "assistant", "content": assistant_content})
          
            current_angle_so_far = step_action.get('total_angle_so_far', 0.0)

        # 3. 最终验证
        current_turn_messages = copy.deepcopy(history_messages)
        final_key = chain[-1]['result_image_key']
      
        final_format_kwargs = {
            # common args
            "correct_label": meta.get('correct_label', ""), 
            # task1 args
            "total_degrees": meta.get('angle_degrees', 0),
            "final_img_abs_path": img_map.get(final_key, ""),
            "direction": meta.get("direction"),
            # task3 args
            "correct_sequence_str": meta.get('correct_sequence_str', "")
        }
      
        final_prompt = prompts["final"].format(**final_format_kwargs)
        current_turn_messages.append({"role": "user", "content": self._get_content(final_prompt, img_map)})
      
        final_response_text = await self._call_llm_with_retry(current_turn_messages)
        cot_list.append(final_response_text)
        
        final_thought_idx = len(chain)
        full_trace_parts.append(f"THOUGHT {final_thought_idx}: {final_response_text}")

        # 最终字段映射修改
        entry['Question'] = entry.pop('question')
        entry['Text Reasoning Trace'] = " ".join(full_trace_parts)
        entry['oracle_meta']['cot'] = cot_list
        entry['Final Answer'] = str(meta.get('correct_label', ''))
        
        if 'images' in entry:
            for img_key, img_path in entry['images'].items():
                entry[img_key] = img_path
      
        return entry



    def _prepare_single_entry_tasks(self, entry):
        """为单个 entry 准备所有推理任务（不实际调用LLM）
        返回: (entry, task_list)
        task_list = [(messages, task_type, result_key, extra_info), ...]

        注意：此阶段不加载图像，只做路径转换
        """
        task_type = entry.get('task', 'camera_view_prediction')
        prompts = self.prompt_map.get(task_type)
        if not prompts:
            raise ValueError(f"Unknown task type: {task_type}")

        meta = entry['oracle_meta']
        img_map = entry['images']
        chain = meta['chain']

        # 初始化
        history_messages = [{"role": "system", "content": prompts["system"]}]
        question = self._get_content("**Question:\n**" + entry["question"], img_map, lazy_load=True)
        history_messages.append({"role": "user", "content": question})

        task_list = []
        current_angle_so_far = 0.0

        # 准备所有 chain 步骤的任务
        for i, step in enumerate(chain):
            next_key = step['result_image_key']
            step_action = step['action']

            current_turn_messages = copy.deepcopy(history_messages)

            if i > 0:
                prev_key = chain[i-1]['result_image_key']
                step_instruction_text = f"Here is the result of the previous step: <image_start>[{prev_key}]<image_end>. Proceed to the next step."
                step_content = self._get_content(step_instruction_text, img_map, lazy_load=True)
                current_turn_messages.append({"role": "user", "content": step_content})

            match_status_hint_text = ""
            if task_type == "camera_view_ordering":
                is_current_view_match = False
                matched_label = None

                if i == 0:
                    is_current_view_match = False
                else:
                    prev_step = chain[i-1]
                    if prev_step.get('is_key_frame'):
                        is_current_view_match = True
                        matched_label = prev_step['matched_display_label']

                if is_current_view_match:
                    match_status_hint_text = f"The view you are looking at RIGHT NOW corresponds to **Candidate Image {matched_label}**. Explicitly identify this match."
                else:
                    match_status_hint_text = "The view you are looking at RIGHT NOW is an intermediate transition. It does NOT match any candidate image."

            current_step_direction = step_action.get('direction', '')
            if current_step_direction == 'anticlockwise':
                physics_rule_text = "Camera moves RIGHT -> View shifts LEFT. (Features on the Right move to Center; Center moves to Left)."
            elif current_step_direction == 'clockwise':
                physics_rule_text = "Camera moves LEFT -> View shifts RIGHT. (Features on the Left move to Center; Center moves to Right)."
            else:
                physics_rule_text = "Maintain current view."

            step_format_kwargs = {
                "total_degrees": meta.get('angle_degrees', 0),
                "direction": meta.get('direction', step_action.get('direction', '')),
                "current_angle_so_far": current_angle_so_far,
                "step_degrees": step_action.get('degrees', 0),
                "step_direction": step_action.get('direction', ''),
                "physics_rule": physics_rule_text,
                "next_image_content": self._get_content(f"<image_start>[{next_key}]<image_end>", img_map, lazy_load=True),
                "match_status_hint": match_status_hint_text,
                "next_image_key": img_map.get(next_key, next_key)
            }

            step_prompt_template = prompts["step"]
            cheat_prompt = step_prompt_template.format(**step_format_kwargs)
            current_turn_messages.append({"role": "user", "content": self._get_content(cheat_prompt, img_map, lazy_load=True)})

            # 将该步骤的推理任务加入列表（但不执行）
            task_list.append((copy.deepcopy(current_turn_messages), "step", next_key, step_action))

            current_angle_so_far = step_action.get('total_angle_so_far', 0.0)

        # 准备最终验证任务
        # 注意：最终验证需要等所有 chain 步骤完成
        final_key = chain[-1]['result_image_key']
        final_format_kwargs = {
            "correct_label": meta.get('correct_label', ""),
            "total_degrees": meta.get('angle_degrees', 0),
            "final_img_abs_path": img_map.get(final_key, ""),
            "direction": meta.get("direction"),
            "correct_sequence_str": meta.get('correct_sequence_str', "")
        }

        # 最终验证的 messages 需要包含所有历史（将在执行时构建）
        task_list.append((None, "final", final_key, final_format_kwargs))

        return (entry, task_list)

    def process_batch(self, entries, batch_size=8):
        """批处理优化版本：跨样本批量推理"""
        logging.basicConfig(level=logging.INFO)

        if not self.is_vllm:
            # 如果不是 vLLM，退化到逐条处理
            logger.warning("Non-vLLM client detected, falling back to sequential processing")
            results = []
            for entry in tqdm(entries, desc="Generating CoT"):
                try:
                    res = self.process_single_entry(entry)
                    results.append(res)
                except Exception as e:
                    logger.error(f"Failed to process entry {entry.get('id', 'unknown')} (Error: {e})")
                    print("="*30 + " ERROR TRACEBACK " + "="*30)
                    traceback.print_exc()
                    print("="*77)
            return results

        # === vLLM 批处理模式 ===
        results = []

        # Step 1: 准备所有任务
        logger.info("Preparing all inference tasks...")
        all_entry_tasks = []
        for entry in entries:
            try:
                entry_with_tasks = self._prepare_single_entry_tasks(entry)
                all_entry_tasks.append(entry_with_tasks)
            except Exception as e:
                logger.error(f"Failed to prepare entry {entry.get('id', 'unknown')} (Error: {e})")
                traceback.print_exc()

        # Step 2: 执行推理（按步骤批量处理）
        logger.info(f"Starting batch inference with batch_size={batch_size}...")

        # 用于存储每个 entry 的推理状态
        entry_states = []
        for entry, task_list in all_entry_tasks:
            meta = entry['oracle_meta']
            chain = meta['chain']

            entry_states.append({
                'entry': entry,
                'task_list': task_list,
                'chain': chain,
                'history_messages': [
                    {"role": "system", "content": self.prompt_map[entry.get('task', 'camera_view_prediction')]["system"]},
                    {"role": "user", "content": self._get_content("**Question:\n**" + entry["question"], entry['images'])}
                ],
                'cot_list': [],
                'full_trace_parts': [],
                'current_step': 0,
                'completed': False,
                'error': None
            })

        # 计算最大步骤数
        max_steps = max(len(state['task_list']) for state in entry_states)

        # 逐步执行（每一轮处理所有样本的第 k 步）
        for step_idx in tqdm(range(max_steps), desc="Processing steps", position=0):
            # 收集当前步骤需要推理的任务（只收集索引和元数据，不收集完整 messages）
            pending_states = []

            for state_idx, state in enumerate(entry_states):
                if state['completed'] or state['error']:
                    continue

                if state['current_step'] >= len(state['task_list']):
                    state['completed'] = True
                    continue

                pending_states.append(state_idx)

            if not pending_states:
                break

            total_requests = len(pending_states)
            num_batches = (total_requests + batch_size - 1) // batch_size
            logger.info(f"Step {step_idx}/{max_steps-1}: Processing {total_requests} samples in {num_batches} batches")

            # 分批次处理（边收集边处理，避免内存堆积）
            all_batch_responses = []

            for batch_i in tqdm(range(num_batches), desc=f"  Batches at step {step_idx}", position=1, leave=False):
                start_idx = batch_i * batch_size
                end_idx = min(start_idx + batch_size, total_requests)

                # 动态构建当前批次的 messages
                mini_batch_messages = []
                mini_batch_indices = []

                for state_idx in pending_states[start_idx:end_idx]:
                    state = entry_states[state_idx]
                    messages, task_type_tag, result_key, extra_info = state['task_list'][state['current_step']]

                    if task_type_tag == "final":
                        # 构建最终验证的 messages
                        final_messages = copy.deepcopy(state['history_messages'])
                        final_prompt = self.prompt_map[state['entry'].get('task', 'camera_view_prediction')]["final"].format(**extra_info)
                        final_messages.append({"role": "user", "content": self._get_content(final_prompt, state['entry']['images'])})
                        mini_batch_messages.append(final_messages)
                    else:
                        mini_batch_messages.append(messages)

                    mini_batch_indices.append(state_idx)

                # 批量加载图像（只在推理前加载当前批次）
                t0 = time.time()
                loaded_mini_batch = [self._load_images_in_messages(msgs) for msgs in mini_batch_messages]
                t1 = time.time()

                # 批量推理
                try:
                    batch_start_time = time.time()
                    mini_batch_responses = self._call_llm_batch_with_retry(
                        loaded_mini_batch,
                        temperature=0.7,
                        max_tokens=1024
                    )
                    batch_duration = time.time() - batch_start_time

                    all_batch_responses.extend(mini_batch_responses)

                    # 计算吞吐量统计
                    samples_per_sec = len(mini_batch_messages) / batch_duration if batch_duration > 0 else 0
                    logger.info(f"  Batch {batch_i+1}/{num_batches} done: {len(mini_batch_messages)} samples in {batch_duration:.2f}s ({samples_per_sec:.2f} samples/s)")
                    logger.info(f"Image Load: {t1-t0:.4f}s | Inference: {batch_duration:.4f}s | Batch Size: {len(mini_batch_messages)}")

                except Exception as e:
                    logger.error(f"Batch {batch_i}/{num_batches-1} at step {step_idx} failed: {e}")
                    traceback.print_exc()
                    # 用空字符串填充失败的响应
                    all_batch_responses.extend([""] * len(mini_batch_messages))

                # 立即更新状态并释放内存
                for local_idx, state_idx in enumerate(mini_batch_indices):
                    state = entry_states[state_idx]
                    reasoning_text = mini_batch_responses[local_idx] if local_idx < len(mini_batch_responses) else ""

                    messages, task_type_tag, result_key, extra_info = state['task_list'][state['current_step']]

                    state['cot_list'].append(reasoning_text)

                    if task_type_tag == "step":
                        # Chain 步骤
                        step_idx_in_chain = state['current_step']
                        think_block = f"THOUGHT {step_idx_in_chain}: {reasoning_text}"
                        image_block = f"<image_start>[{result_key}]<image_end>"

                        state['full_trace_parts'].append(think_block)
                        state['full_trace_parts'].append(image_block)

                        # 更新历史
                        state['history_messages'].append({"role": "assistant", "content": think_block})

                    elif task_type_tag == "final":
                        # 最终验证
                        final_thought_idx = state['current_step']
                        state['full_trace_parts'].append(f"THOUGHT {final_thought_idx}: {reasoning_text}")
                        state['completed'] = True

                    state['current_step'] += 1

                # 清理临时变量，释放内存
                del mini_batch_messages
                del loaded_mini_batch
                del mini_batch_responses

        # Step 3: 组装结果
        logger.info("Assembling final results...")
        for state in entry_states:
            if state['error']:
                logger.error(f"Entry {state['entry'].get('id', 'unknown')} failed: {state['error']}")
                continue
            
            entry = state['entry']
            entry['Question'] = entry.pop('question')
            entry['Text Reasoning Trace'] = " ".join(state['full_trace_parts'])
            entry['Final Answer'] = str(entry['oracle_data'].get('correct_label', ''))
            
            # 图片平铺
            if 'images' in entry:
                for k, v in entry['images'].items():
                    entry[k] = v

            entry['oracle_meta']['cot'] = state['cot_list']
            results.append(entry)

        return results
    