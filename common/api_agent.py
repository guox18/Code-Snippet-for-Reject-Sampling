"""Small OpenAI-compatible client used by the rejection-sampling runner."""

from __future__ import annotations

import time
from itertools import cycle
from typing import Any, Dict, List, Optional

from openai import OpenAI


class SimpleAPIAgent:
    def __init__(
        self,
        api_urls: List[str],
        model_name: str = "model",
        max_tokens: int = 8192,
        temperature: float = 0.0,
        max_retries: int = 5,
        api_key: str = "EMPTY",
        timeout: int = 120,
        reasoning_effort: Optional[str] = None,
        use_https: bool = False,
    ):
        del use_https  # retained for backward-compatible callers
        if not api_urls:
            raise ValueError("api_urls must contain at least one endpoint")
        self.api_urls = cycle(api_urls)
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.api_key = api_key
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self._client_cache: Dict[str, OpenAI] = {}
        self.stats: Dict[str, Any] = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_tokens": 0,
            "total_latency": 0.0,
        }

    def _get_client(self, endpoint: str) -> OpenAI:
        if endpoint not in self._client_cache:
            self._client_cache[endpoint] = OpenAI(
                api_key=self.api_key,
                base_url=endpoint,
                timeout=self.timeout,
            )
        return self._client_cache[endpoint]

    def query(self, conversation: List[Dict[str, str]]) -> Optional[Dict[str, Any]]:
        self.stats["total_requests"] += 1
        for attempt in range(self.max_retries):
            endpoint = next(self.api_urls)
            start_time = time.time()
            try:
                kwargs: Dict[str, Any] = {
                    "model": self.model_name,
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "messages": conversation,
                }
                if self.reasoning_effort:
                    kwargs["reasoning_effort"] = self.reasoning_effort
                response = self._get_client(endpoint).chat.completions.create(**kwargs)
                latency = time.time() - start_time
                tokens = response.usage.total_tokens if response.usage else 0
                self.stats["successful_requests"] += 1
                self.stats["total_tokens"] += tokens
                self.stats["total_latency"] += latency
                return {
                    "content": response.choices[0].message.content,
                    "tokens": tokens,
                    "latency": latency,
                }
            except Exception as exc:  # endpoint failures are retried by design
                if attempt < self.max_retries - 1:
                    time.sleep(min(2 * (attempt + 1), 10))
                else:
                    print(f"API request failed after retries: {exc}")
        self.stats["failed_requests"] += 1
        return None

    def get_stats(self) -> Dict[str, Any]:
        stats = self.stats.copy()
        successful = stats["successful_requests"]
        stats["avg_latency"] = stats["total_latency"] / successful if successful else 0
        stats["avg_tokens"] = stats["total_tokens"] / successful if successful else 0
        return stats

    def close(self) -> None:
        for client in self._client_cache.values():
            client.close()
        self._client_cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
