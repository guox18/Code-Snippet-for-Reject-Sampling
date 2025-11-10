"""
API Agent - 统一的 LLM API 调用封装
"""

import time
import httpx
from typing import List, Dict, Any, Optional
from itertools import cycle
from openai import OpenAI


class SimpleAPIAgent:
    """简化版的 API 调用代理"""

    def __init__(
        self,
        api_urls: List[str],
        model_name: str = "model",
        max_tokens: int = 8192,
        temperature: float = 0.0,
        max_retries: int = 5,
        api_key: str = "token-abc123",
        timeout: int = 120,
        reasoning_effort: Optional[str] = None,
        use_https: bool = False,
    ):
        self.api_urls = (
            cycle(api_urls) if isinstance(api_urls, list) else cycle([api_urls])
        )
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.api_key = api_key
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self.use_https = use_https
        self._client_cache = {}

        # 统计信息
        self.stats: Dict[str, Any] = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_tokens": 0,
            "total_latency": 0.0,
        }

    def _get_client(self, endpoint: str) -> OpenAI:
        """获取或创建 OpenAI 客户端"""
        if endpoint not in self._client_cache:
            # 如果是 HTTPS 或者明确指定使用 HTTPS，创建不验证证书的客户端
            if self.use_https or endpoint.startswith("https://"):
                self._client_cache[endpoint] = OpenAI(
                    api_key=self.api_key,
                    base_url=endpoint,
                    timeout=self.timeout,
                    http_client=httpx.Client(verify=False),
                )
            else:
                self._client_cache[endpoint] = OpenAI(
                    api_key=self.api_key,
                    base_url=endpoint,
                    timeout=self.timeout,
                )
        return self._client_cache[endpoint]

    def query(self, conversation: List[Dict[str, str]]) -> Optional[Dict[str, Any]]:
        """
        查询 LLM API，返回详细信息

        Args:
            conversation: 对话内容列表

        Returns:
            {"content": str, "tokens": int, "latency": float} 或 None（失败时）
        """
        self.stats["total_requests"] += 1

        for attempt in range(self.max_retries):
            endpoint = next(self.api_urls)
            start_time = time.time()

            try:
                client = self._get_client(endpoint)

                # 判断是否是 oss 模型，如果是则添加 reasoning_effort 参数
                if "oss" in self.model_name.lower() and self.reasoning_effort:
                    response = client.chat.completions.create(
                        model=self.model_name,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        reasoning_effort=self.reasoning_effort,
                        messages=conversation,  # type: ignore
                    )
                else:
                    response = client.chat.completions.create(
                        model=self.model_name,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        messages=conversation,  # type: ignore
                    )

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

            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(min(2 * (attempt + 1), 10))
                else:
                    # 最后一次尝试也失败了，记录错误
                    print(f"⚠️  API 调用失败: {e}")
                continue

        self.stats["failed_requests"] += 1
        return None

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = self.stats.copy()
        if stats["successful_requests"] > 0:
            stats["avg_latency"] = stats["total_latency"] / stats["successful_requests"]
            stats["avg_tokens"] = stats["total_tokens"] / stats["successful_requests"]
        else:
            stats["avg_latency"] = 0
            stats["avg_tokens"] = 0
        return stats

    def close(self):
        """关闭所有缓存的客户端和资源"""
        for endpoint, client in self._client_cache.items():
            try:
                # 关闭 OpenAI 客户端的底层 HTTP 客户端
                if hasattr(client, "_client") and hasattr(client._client, "close"):
                    client._client.close()
            except Exception as e:
                print(f"⚠️  关闭客户端 {endpoint} 时出错: {e}")
        self._client_cache.clear()

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出，自动关闭资源"""
        self.close()
        return False
