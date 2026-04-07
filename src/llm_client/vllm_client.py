import logging
import re
from typing import Any, Dict, List

from vllm import LLM, SamplingParams

from .model_configs import get_model_config

logger = logging.getLogger(__name__)


class VLLMClient:
    """
    vLLM 推理引擎封装。

    说明：
        - 支持多模态（文本 + 图像）输入；
        - 提供单条调用（call_chat）与批量调用（generate_batch）接口；
        - 输入 messages 格式与 OpenAI Chat 接口尽量保持一致，方便迁移。
    """

    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.85,
    ) -> None:
        print(f"正在初始化 vLLM 引擎，模型路径: {model_path} ...")
        self.model_path = model_path
        self.model_config = get_model_config(model_path)
        self.enable_thinking = self.model_config.pop("enable_thinking", False)

        if self.model_config:
            logger.info(f"Loaded model config for {model_path}: {self.model_config}")
        else:
            logger.info(f"No specific config found for {model_path}, using defaults")

        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            max_model_len=32764,
            limit_mm_per_prompt={"image": 20},
        )
        self.tokenizer = self.llm.get_tokenizer()
        print("vLLM 引擎初始化完成。")

    def _get_sampling_params(self, **kwargs: Any) -> SamplingParams:
        """
        Merge sampling parameters with priority: model_config > defaults.

        Model-specific configs always take precedence over defaults.
        kwargs are accepted for backward compatibility but model configs override them.
        """
        # Start with hardcoded defaults
        defaults = {
            "temperature": 0.7,
            "max_tokens": 512,
            "top_p": 1.0,
            "top_k": -1,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        }

        # Merge: defaults < model_config
        params = defaults.copy()
        params.update(self.model_config)

        return SamplingParams(
            temperature=params["temperature"],
            max_tokens=params["max_tokens"],
            top_p=params["top_p"],
            top_k=params["top_k"],
            repetition_penalty=params["repetition_penalty"],
            presence_penalty=params["presence_penalty"],
            frequency_penalty=params["frequency_penalty"],
        )

    def _prepare_single_input(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        将单个 messages 列表转换为 vLLM 的输入格式。

        说明：
            - 支持 content 为纯字符串，或由 text / pil_image 组成的列表；
            - 图像会被收集到 multi_modal_data 中，同时在文本中插入 image 占位符。
        """
        parsed_messages: List[Dict[str, Any]] = []
        image_inputs: List[Any] = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, list):
                new_content: List[Dict[str, Any]] = []
                for item in content:
                    if item["type"] == "text":
                        new_content.append({"type": "text", "text": item["text"]})
                    elif item["type"] == "pil_image":
                        image_inputs.append(item["image"])
                        new_content.append({"type": "image"})
                parsed_messages.append({"role": role, "content": new_content})
            elif isinstance(content, str):
                parsed_messages.append({"role": role, "content": content})

        prompt = self.tokenizer.apply_chat_template(
            parsed_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )

        multi_modal_data = None
        if image_inputs:
            multi_modal_data = (
                {"image": image_inputs}
                if len(image_inputs) > 1
                else {"image": image_inputs[0]}
            )

        return {"prompt": prompt, "multi_modal_data": multi_modal_data}

    async def call_chat(self, messages: List[Dict[str, Any]], **kwargs: Any) -> str:
        """
        单条调用接口。

        说明：
            - 内部复用 _prepare_single_input；
            - 注意：当前实现是同步生成后直接返回结果，只是接口保留 async 形式。
        """
        input_data = self._prepare_single_input(messages)
        sampling_params = self._get_sampling_params(**kwargs)

        outputs = self.llm.generate(
            input_data,
            sampling_params,
            use_tqdm=False,
        )
        text = outputs[0].outputs[0].text
        return self._strip_thinking(text) if self.enable_thinking else text

    def _strip_thinking(self, text: str) -> str:
        """Strip thinking tags from model output (Gemma 4 / Qwen format)."""
        # Gemma 4: <|channel>thought\n...<channel|>
        text = re.sub(r'<\|channel\>thought\n.*?<channel\|>\s*', '', text, flags=re.DOTALL)
        # Qwen: <think>...</think>
        text = re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL)
        return text.strip()

    def generate_batch(
        self,
        batch_messages: List[List[Dict[str, Any]]],
        verbose: bool = False,
        **kwargs: Any,
    ) -> List[str]:
        """
        批量生成接口。

        参数：
            batch_messages: 一个列表，其中每个元素是一组 messages；
            verbose: 是否显示 tqdm 进度条；
            kwargs: 额外的采样参数（temperature / max_tokens / top_p 等）。
        """
        inputs = [self._prepare_single_input(msgs) for msgs in batch_messages]
        sampling_params = self._get_sampling_params(**kwargs)

        outputs = self.llm.generate(
            inputs,
            sampling_params,
            use_tqdm=verbose,
        )
        results = [output.outputs[0].text for output in outputs]
        if self.enable_thinking:
            results = [self._strip_thinking(r) for r in results]
        return results

    async def close(self) -> None:
        """预留接口，当前 vLLM 无需显式关闭。"""
        return None

