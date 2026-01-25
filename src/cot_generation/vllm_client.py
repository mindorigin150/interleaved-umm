import logging
from typing import Dict, Any, List
from vllm import LLM, SamplingParams

logger = logging.getLogger(__name__)

class VLLMClient:
    def __init__(self, model_path: str, tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.85):
        print(f"正在初始化 vLLM 引擎，模型路径: {model_path} ...")
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            max_model_len=32764,
            limit_mm_per_prompt={"image": 20},
            # enable_prefix_caching=True
        )
        self.tokenizer = self.llm.get_tokenizer()
        print("vLLM 引擎初始化完成。")
        
    def _prepare_single_input(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        将单个 messages 列表转换为 vLLM 的输入格式
        """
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
                        image_inputs.append(item["image"])
                        new_content.append({"type": "image"})
                parsed_messages.append({"role": role, "content": new_content})
            elif isinstance(content, str):
                parsed_messages.append({"role": role, "content": content})
        # 1. Apply Chat Template
        prompt = self.tokenizer.apply_chat_template(
            parsed_messages,
            tokenize=False,
            add_generation_prompt=True
        )
        # 2. Construct multi_modal_data
        multi_modal_data = None
        if image_inputs:
            multi_modal_data = {
                "image": image_inputs if len(image_inputs) > 1 else image_inputs[0]
            }
        return {
            "prompt": prompt,
            "multi_modal_data": multi_modal_data
        }

    async def call_chat(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        """单条调用"""
        # 复用内部逻辑
        input_data = self._prepare_single_input(messages)
        
        sampling_params = SamplingParams(
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 16384),
            top_p=kwargs.get("top_p", 1.0)
        )
        outputs = self.llm.generate(
            input_data, # 直接传 dict
            sampling_params,
            use_tqdm=False
        )
        return outputs[0].outputs[0].text

    def generate_batch(self, batch_messages: List[List[Dict[str, Any]]], verbose=False, **kwargs) -> List[str]:
        """
        批量生成接口
        Args:
            batch_messages: 一个列表，其中每个元素都是一个 messages 列表 (List[Dict])
        """
        # 1. 批量预处理数据
        inputs = [self._prepare_single_input(msgs) for msgs in batch_messages]
        # 2. 设置采样参数
        sampling_params = SamplingParams(
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 512),
            top_p=kwargs.get("top_p", 1.0)
        )
        # 3. 批量推理
        outputs = self.llm.generate(
            inputs,
            sampling_params,
            use_tqdm=verbose
        )
        # 4. 提取结果
        return [output.outputs[0].text for output in outputs]

    async def close(self):
        pass