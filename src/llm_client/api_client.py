import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

import httpx
import requests

from .model_configs import get_model_config

logger = logging.getLogger(__name__)


class AIAPIClient:
    """
    通用异步 Chat API 客户端。

    说明：
        - 支持 OpenAI 兼容的 /chat/completions 接口；
        - 通过信号量限制并发，以防止打爆后端；
        - 返回结果为纯文本，由上层封装成需要的格式。
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        api_type: str = "openai",
        concurrency_limit: int = 20,
        model_name: Optional[str] = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.api_type = api_type
        self.semaphore = asyncio.Semaphore(concurrency_limit)
        self.client = httpx.AsyncClient(timeout=900)

        # Load model-specific config if model_name provided
        self.model_config = get_model_config(model_name) if model_name else {}
        if self.model_config:
            logger.info(f"Loaded model config for {model_name}: {self.model_config}")
        elif model_name:
            logger.info(f"No specific config found for {model_name}, using defaults")

    def get_headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _print_error_details(self, response: httpx.Response) -> None:
        print(f"❌ HTTP 状态码: {response.status_code}")
        try:
            error_json = response.json()
            print("❌ API 错误信息 (JSON):")
            print(json.dumps(error_json, indent=2, ensure_ascii=False))
        except json.JSONDecodeError:
            text = response.text
            print(f"❌ 错误详情 (Text/HTML): {text[:500]}...")

    async def call_chat(
        self,
        messages: List[Dict[str, str]],
        model: str,
        **kwargs: Any,
    ) -> str:
        """
        用于 CoT 生成等场景的通用 Chat 调用接口。

        参数：
            messages: OpenAI 格式的 messages 列表；
            model: 要调用的模型名称；
            kwargs: 额外的生成参数（temperature / max_tokens 等）。

        返回：
            模型回复的文本内容；如失败则返回空字符串。
        """
        async with self.semaphore:
            headers = self.get_headers()

            # Merge parameters: defaults < model_config
            defaults = {
                "temperature": 0.7,
                "max_tokens": 65536,
            }
            params = defaults.copy()
            params.update(self.model_config)

            body: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": params["temperature"],
                "max_tokens": params["max_tokens"],
            }

            try:
                response = await self.client.post(
                    self.base_url,
                    headers=headers,
                    json=body,
                )
                response.raise_for_status()
                resp_json = response.json()
                return resp_json["choices"][0]["message"]["content"]

            except requests.exceptions.RequestException as exc:  # type: ignore[misc]
                print(f"❌ 请求异常: {exc}")
                if hasattr(exc, "response") and exc.response is not None:
                    self._print_error_details(exc.response)
                return ""  # 返回空字符串表示失败，由上层处理重试或跳过

    async def close(self) -> None:
        await self.client.aclose()

