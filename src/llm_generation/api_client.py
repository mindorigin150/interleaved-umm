# src/llm_generation/api_client.py

import asyncio
import requests
import json
import logging
from typing import Dict, Any, Optional, List
import httpx

logger = logging.getLogger(__name__)

class AIAPIClient:
    def __init__(self, api_key: str, base_url: str, api_type: str = "openai", concurrency_limit: int = 20):
        self.api_key = api_key
        self.base_url = base_url
        self.api_type = api_type
        self.semaphore = asyncio.Semaphore(concurrency_limit)
        self.client = httpx.AsyncClient(timeout=900)
    
    def get_headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

    def _print_error_details(self, response):
        print(f"❌ HTTP 状态码: {response.status_code}")
        try:
            error_json = response.json()
            print(f"❌ API 错误信息 (JSON):")
            print(json.dumps(error_json, indent=2, ensure_ascii=False))
        except json.JSONDecodeError:
            text = response.text
            print(f"❌ 错误详情 (Text/HTML): {text[:500]}...")

    async def call_chat(self, messages: List[Dict[str, str]], model: str, **kwargs) -> str:
        """
        [新增] 专门用于 generator.py 调用的同步接口
        输入: OpenAI 格式的 messages 列表
        输出: 纯文本回复
        """
        async with self.semaphore:
            headers = self.get_headers()
            # 注意：这里我们直接用 messages 列表构建 body，而不是拆分成 user_prompt
            body = {
                "model": model,
                "messages": messages,
                "temperature": kwargs.get("temperature", 0.7),
                "max_tokens": kwargs.get("max_tokens", 65536)
            }
            
            # 确保 base_url 指向 chat/completions
            # 如果你的环境变量 BASE_URL 已经是完整的 (e.g., .../v1/chat/completions)，则直接用
            # 如果只是域名，则需要拼接。这里假设传入的是完整的 endpoint URL。
            try:
                response = await self.client.post(
                    self.base_url,
                    headers=headers,
                    json=body
                )
                response.raise_for_status()
                resp_json = response.json()
                return resp_json["choices"][0]["message"]["content"]
            
            except requests.exceptions.RequestException as e:
                print(f"❌ 请求异常: {e}")
                if hasattr(e, 'response') and e.response is not None:
                    self._print_error_details(e.response)
                return "" # 返回空字符串表示失败，由上层处理重试或跳过
    
    async def close(self):
        await self.client.aclose()