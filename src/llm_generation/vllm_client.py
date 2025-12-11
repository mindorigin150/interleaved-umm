import logging
from typing import Dict, Any, List, Optional
from PIL import Image
from vllm import LLM, SamplingParams

logger = logging.getLogger(__name__)

class VLLMClient:
    def __init__(self, model_path: str, tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.9):
        print(f"正在初始化 vLLM 引擎，模型路径: {model_path} ...")
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            max_model_len=65536,
            limit_mm_per_prompt={"image": 20} 
        )
        self.tokenizer = self.llm.get_tokenizer()
        print("vLLM 引擎初始化完成。")

    def call_chat(self, messages: List[Dict[str, Any]], model: str = None, **kwargs) -> str:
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
                    
                    # 【关键分支】直接处理 PIL Image
                    elif item["type"] == "pil_image":
                        image_obj = item["image"]
                        image_inputs.append(image_obj)
                        # Qwen2-VL 只需要占位符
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
        if image_inputs:
            multi_modal_data = {
                "image": image_inputs if len(image_inputs) > 1 else image_inputs[0]
            }
        else:
            multi_modal_data = None

        # 3. Sampling
        sampling_params = SamplingParams(
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 2048),
            top_p=kwargs.get("top_p", 1.0)
        )

        # 4. Generate
        outputs = self.llm.generate(
            {
                "prompt": prompt,
                "multi_modal_data": multi_modal_data,
            },
            sampling_params,
            use_tqdm=False
        )

        return outputs[0].outputs[0].text

    def generate_batch(self, inputs: List[Dict[str, Any]], **kwargs) -> List[str]:
        """
        [新增] 批量生成接口
        inputs: 列表，每个元素是 {"prompt": str, "multi_modal_data": dict}
        """
        sampling_params = SamplingParams(
            temperature=kwargs.get("temperature", 0.1), # 清洗任务温度低一点
            max_tokens=kwargs.get("max_tokens", 256),
            top_p=kwargs.get("top_p", 1.0)
        )

        # vLLM 的 generate 可以直接接收列表
        # use_tqdm=False 防止 vLLM 内部再打进度条干扰我们外部的
        outputs = self.llm.generate(
            inputs,
            sampling_params,
            use_tqdm=False 
        )

        # 按顺序提取结果
        final_texts = []
        for output in outputs:
            final_texts.append(output.outputs[0].text)
        
        return final_texts
