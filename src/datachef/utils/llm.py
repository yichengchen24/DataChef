import asyncio
import re

from loguru import logger
from openai import AsyncOpenAI
from typing import List, Dict, Optional, Any

from datachef.config import get_settings, resolve_model_endpoint


class APILLM:
    """
    LLM in ML-Planner (Planner & Coder)
    """
    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_concurrency: int = 64,
        try_num: int = 3,
        parse_reasoning: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 32768,
    ):
        if not model:
            raise ValueError("LLM model is not set.")
        self.model = model
        settings = get_settings()
        endpoint = resolve_model_endpoint(model)

        if base_url is None:
            base_url = (endpoint.base_url if endpoint else None) or settings.default_base_url
        if api_key is None:
            api_key = (endpoint.api_key if endpoint else None) or settings.default_api_key

        self.base_url = base_url
        self.api_key = api_key
        
        # set max_concurrency
        if model == 'qwen3-235b-2507-thinking':
            max_concurrency = min(max_concurrency, 4)
        elif model == 'kimi-k2-thinking':
            max_concurrency = min(max_concurrency, 4)
        elif model == 'qwen3-235b-2507':
            max_concurrency = min(max_concurrency, 8)

        if endpoint and endpoint.max_concurrency is not None:
            max_concurrency = min(max_concurrency, endpoint.max_concurrency)
            
        self.max_concurrency = max_concurrency
        self.try_num = try_num
        self.parse_reasoning = parse_reasoning
        
        # set infer params
        if 'claude' in model:
            self.infer_params = {
                'temperature': temperature,
                'max_tokens': max_tokens,
            }
        else:
            self.infer_params = {
                'temperature': temperature,
                'top_p': top_p,
                'max_tokens': max_tokens,
            }
        
        self.sem = asyncio.Semaphore(max_concurrency)
        client_kwargs: Dict[str, Any] = {}
        if self.api_key:
            client_kwargs["api_key"] = self.api_key
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        self.client = AsyncOpenAI(**client_kwargs)
        
    async def __call__(
        self,
        messages: List[Dict[str, str]],
        **infer_params,
    ):
        params = {**self.infer_params, **infer_params}
        err: Optional[Exception] = None
        
        async with self.sem:
            for _ in range(self.try_num):
                try:
                    resp = await self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        **params,
                    )
                    msg = resp.choices[0].message
                    content = msg.content
                    reasoning_content = getattr(msg, "reasoning_content", None)
                    
                    if reasoning_content and content:
                        reasoning = reasoning_content
                        response = content
                    elif content:
                        raw = content
                        m = re.search(r"<think>.*?</think>", raw, re.S)
                        if m:
                            reasoning = m.group(0).strip()
                            response = raw[m.end():].strip()
                        else:
                            reasoning = raw
                            response = raw
                    elif reasoning_content:
                        raw = reasoning_content
                        reasoning = reasoning_content
                        response = reasoning_content
                    else:
                        logger.error(f"Model returned no content and no reasoning_content: {resp}")
                        raise RuntimeError("Model returned empty output")
                    
                    if self.parse_reasoning:
                        if reasoning is None:
                            reasoning = ""
                        return reasoning, response
                    else:
                        return response
                except Exception as e:
                    err = e
                    logger.warning(e)
        
        raise RuntimeError(f"LLM call failed after {self.try_num} attempts") from err
