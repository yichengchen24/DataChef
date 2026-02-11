import asyncio
import httpx

from loguru import logger
from typing import List, Dict, Optional
from openai import AsyncOpenAI

from aidp.config import settings


class APILLM:
    """
    异步 LLM 调用器。用 `await caller(messages)` 即可完成一次对话请求。
    """
    def __init__(
        self,
        model_name: str = "qwen3-235b",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_concurrency: int = 32,
        try_num: int = 1,
        output_reasoning: bool = False,
        **default_params,
    ):
        self.model_name = model_name
        self.base_url = base_url or settings.openai_base_url
        self.api_key = api_key or settings.openai_api_key
        self.default_params = default_params
        self.try_num = try_num
        self.output_reasoning = output_reasoning
        self._sem = asyncio.Semaphore(max_concurrency)
        
        if '180.163.156' in self.base_url:
            http_client = httpx.AsyncClient(verify=False)
            self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url, http_client=http_client)
        else:
            self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
    
    async def __call__(
        self,
        messages: List[Dict[str, str]],
        **override_params,
    ) -> str:
        """调用 LLM, 返回 content 字符串"""
        params = {**self.default_params, **override_params}
        last_err: Exception | None = None
        base_timeout = 60

        async with self._sem:
            for i in range(self.try_num):
                try:
                    timeout = base_timeout * (i + 1)
                    coro = self._client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        **params,
                    )
                    resp = await asyncio.wait_for(coro, timeout=timeout)
                    if self.output_reasoning:
                        return resp.choices[0].message.reasoning_content, resp.choices[0].message.content
                    return resp.choices[0].message.content
                
                except asyncio.TimeoutError as e:
                    last_err = e
                    logger.warning(f"LLM call timeout after {timeout}s")

                except Exception as e:
                    last_err = e
                    logger.info(f'Exception: {e}')
                    
        raise RuntimeError(f"LLM call failed after {self.try_num} attempts") from last_err
