# src/cot_generation/text_only_generator.py

"""
Text-Only CoT Generator

Generates text-only reasoning chains (no intermediate frame images).
The model sees only the question images (starting view + option images)
and produces a complete text reasoning chain in a single LLM call.

Key difference from interleaved_generator.py:
- Single-round LLM call (not multi-turn)
- No intermediate frame images
- Pure text reasoning output
- Optional oracle (cheat) information in prompt
"""

import os
import re
import logging
import time
from tenacity import retry, stop_after_attempt, wait_random_exponential
from src.utils.image_utils import parse_multimodal_text, parse_multimodal_text_for_vllm

from .text_only_prompts import get_text_only_prompts
from .handlers import (
    CameraViewPredictionHandler,
    CameraViewOrderingHandler,
    KeyPointsMatchingHandler,
)

logger = logging.getLogger(__name__)


class TextOnlyCoTGenerator:
    """
    Text-only CoT generator: single-round LLM call with only question images.

    Unlike CoTGenerator (interleaved), this generator:
    - Makes ONE LLM call per entry (not multi-turn)
    - Only includes question images (start view + options), no intermediate frames
    - Produces pure text reasoning output with oracle information
    """

    def __init__(self, client, image_root, model_name="gpt-4o", variant=None, tar_reader=None):
        """
        Args:
            client: LLM client (API or vLLM)
            image_root: 图片根目录
            model_name: 模型名
            variant: Reserved for future use (text-only prompt variants)
            tar_reader: 可选，CO3DTarReader 实例。提供时从 tar 读取图片。
        """
        self.client = client
        self.image_root = image_root
        self.model_name = model_name
        self.is_vllm = "VLLMClient" in client.__class__.__name__
        self.variant = variant
        self.tar_reader = tar_reader

        # 注册 handler（复用现有 handler 提取参数）
        self.handlers = {
            "camera_view_prediction": CameraViewPredictionHandler(),
            "camera_view_ordering": CameraViewOrderingHandler(),
            "keypoint_matching": KeyPointsMatchingHandler(),
        }

    def _format_content(self, text, img_map):
        """仅做路径替换，默认不加载图片（复用 interleaved_generator 逻辑）"""
        def repl(match):
            rel_path = img_map.get(match.group(1), match.group(1))
            abs_path = os.path.join(self.image_root, rel_path)
            return f"<image_start>[{abs_path}]<image_end>"

        text_abs = re.sub(r"<image_start>\[(.*?)\]<image_end>", repl, text)
        return text_abs

    def _load_messages_images(self, messages):
        """JIT加载：将包含路径字符串的 messages 转换为包含 PIL 对象的 messages"""
        # 构造 tar 读取闭包
        if self.tar_reader:
            prefix = self.image_root.rstrip('/') + '/'
            read_fn = lambda p: self.tar_reader.read_bytes(p[len(prefix):])
            open_fn = lambda p: self.tar_reader.open_image(p[len(prefix):])
        else:
            read_fn = None
            open_fn = None

        loaded_messages = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, str) and "<image_start>" in content:
                if self.is_vllm:
                    loaded_content = parse_multimodal_text_for_vllm(content, open_image_fn=open_fn)
                else:
                    loaded_content = parse_multimodal_text(content, read_fn=read_fn)
                loaded_messages.append({"role": role, "content": loaded_content})
            else:
                loaded_messages.append(msg)
        return loaded_messages

    def _get_cheat_params(self, entry):
        """
        Extract oracle (cheat) parameters from entry for text-only prompt.

        Returns a dict with task-specific oracle info (rotation details, correct answer, etc.)
        """
        task_type = entry.get('task', '')
        chain = entry.get('chain', [])
        task_info = entry.get('task_info', {})

        # Common: compute total rotation info from chain
        total_degrees = 0.0
        directions = []
        step_details = []
        for i, step in enumerate(chain):
            action = step.get('action', {})
            degrees = action.get('degrees', 0)
            direction = action.get('direction', '')
            total_degrees += degrees
            if direction and direction not in directions:
                directions.append(direction)
            step_details.append(f"Step {i+1}: {round(degrees, 1)}° {direction}")

        rotation_direction = directions[0] if len(directions) == 1 else " → ".join(directions)
        chain_summary = "; ".join(step_details)
        num_steps = len(chain)

        params = {
            "total_rotation_degrees": round(total_degrees, 1),
            "rotation_direction": rotation_direction,
            "num_steps": num_steps,
            "chain_summary": chain_summary,
        }

        if task_type == "camera_view_prediction":
            params["correct_label"] = task_info.get('correct_label', '')

        elif task_type == "camera_view_ordering":
            params["correct_sequence_str"] = task_info.get('correct_sequence', '')
            params["correct_label"] = entry.get("Final Answer", "")
            # Summarize keyframe matches
            keyframe_matches = []
            for step in chain:
                if step.get('is_key_frame'):
                    label = step.get('matched_display_label', '?')
                    angle = step.get('action', {}).get('total_angle_so_far', 0)
                    keyframe_matches.append(f"Image {label} at ~{round(angle, 1)}°")
            params["keyframe_summary"] = "; ".join(keyframe_matches) if keyframe_matches else "N/A"

        elif task_type == "keypoint_matching":
            params["query_point_source_label"] = task_info.get('query_point_source_label', '')
            params["correct_target_label"] = task_info.get('correct_target_label', '')
            params["correct_option"] = task_info.get('correct_option', '')

        return params

    def _build_prompt(self, entry):
        """
        Build the single-round prompt for text-only CoT generation.

        Returns:
            tuple: (system_prompt, user_prompt_with_images)
        """
        task_type = entry.get('task', '')
        prompts = get_text_only_prompts(task_type)

        system_prompt = prompts["system"]
        user_template = prompts["user_template"]

        # Format the user prompt with oracle params
        cheat_params = self._get_cheat_params(entry)
        user_prompt = user_template.format(**cheat_params)

        # Prepend the question (which contains image placeholders)
        question_text = entry.get("question", "")
        full_user_content = "**Question:\n**" + question_text + "\n\n" + user_prompt

        # Replace image paths
        full_user_content = self._format_content(full_user_content, entry.get('images', {}))

        return system_prompt, full_user_content

    @retry(stop=stop_after_attempt(5), wait=wait_random_exponential(min=1, max=30))
    def _call_batch(self, batch_messages_list, temperature=0.7, max_tokens=4096, verbose=False):
        """
        调用 LLM 进行批量生成。
        batch_messages_list: List[List[Dict]]
        """
        return self.client.generate_batch(batch_messages_list, temperature=temperature, max_tokens=max_tokens, verbose=verbose)

    async def process_single_entry(self, entry):
        """
        Process a single entry (for API mode with async concurrency).

        Args:
            entry: A single data entry dict

        Returns:
            dict: The entry with added 'Text Reasoning Trace', 'cot', 'variant' fields
        """
        try:
            system_prompt, user_content = self._build_prompt(entry)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ]

            # Load images into messages
            loaded_messages = self._load_messages_images(messages)

            # Single LLM call
            response = await self.client.call_chat(
                loaded_messages,
                model=self.model_name,
            )

            # Assemble result
            entry['Text Reasoning Trace'] = response
            entry['cot'] = [response]
            entry['variant'] = "text_only"

        except Exception as e:
            logger.error(f"Error processing entry {entry.get('id', '?')}: {e}")
            entry['Text Reasoning Trace'] = f"Error: {e}"
            entry['cot'] = [f"Error: {e}"]
            entry['variant'] = "text_only"

        return entry

    def process_batch(self, batch_entries, verbose=False):
        """
        Process a batch of entries (for vLLM mode).

        Single-round generation: build one prompt per entry, call LLM once per entry.

        Args:
            batch_entries: List of data entry dicts
            verbose: Whether to print debug info

        Returns:
            List[Dict]: Entries with added fields
        """
        results = []

        if verbose:
            print(f"[DEBUG] TextOnly: Building prompts for {len(batch_entries)} entries...", flush=True)
        t1 = time.time()

        # 1. Build all prompts
        batch_messages_list = []
        for entry in batch_entries:
            system_prompt, user_content = self._build_prompt(entry)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ]
            # Load images
            loaded_messages = self._load_messages_images(messages)
            batch_messages_list.append(loaded_messages)

        t2 = time.time()
        if verbose:
            print(f"[DEBUG] TextOnly: Prompt building took {t2 - t1:.2f}s", flush=True)

        # 2. Single batch LLM call
        if verbose:
            print(f"[DEBUG] TextOnly: Calling LLM for {len(batch_messages_list)} entries...", flush=True)
        try:
            t3 = time.time()
            responses = self._call_batch(batch_messages_list, verbose=verbose)
            t4 = time.time()
            if verbose:
                print(f"[DEBUG] TextOnly: Inference took {t4 - t3:.2f}s", flush=True)
        except Exception as e:
            logger.error(f"Batch inference error: {e}")
            responses = [f"Error: {e}"] * len(batch_messages_list)

        # 3. Assemble results
        for entry, response in zip(batch_entries, responses):
            entry['Text Reasoning Trace'] = response
            entry['cot'] = [response]
            entry['variant'] = "text_only"
            results.append(entry)

        t5 = time.time()
        if verbose:
            print(f"[DEBUG] TextOnly: Assembly took {t5 - t4:.2f}s", flush=True)
            print(f"[DEBUG] TextOnly: Batch processing finished. Total: {t5 - t1:.2f}s", flush=True)

        return results
