"""DeepSeek API 调用封装（OpenAI 兼容接口）：超时、重试、延迟与 Token 统计。"""

import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


@dataclass
class LLMResponse:
    content: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class DeepSeekClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
    ):
        load_dotenv()
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY", "").strip()
        self.base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        self.model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip()
        self.timeout = timeout

        if not self.api_key or self.api_key == "your_deepseek_api_key_here":
            raise ValueError("未检测到有效的 DEEPSEEK_API_KEY，请先在 .env 文件中配置。")

        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type((APITimeoutError, APIConnectionError, RateLimitError)),
        reraise=True,
    )
    def _request_once(self, prompt: str):
        # 评测场景固定 temperature=0，尽量降低采样随机性以便横向对比
        return self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )

    def chat(self, prompt: str) -> LLMResponse:
        start = time.perf_counter()
        try:
            resp = self._request_once(prompt)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
            content = (resp.choices[0].message.content or "").strip()
            usage = resp.usage
            return LLMResponse(
                content=content,
                latency_ms=elapsed_ms,
                prompt_tokens=int(usage.prompt_tokens) if usage else 0,
                completion_tokens=int(usage.completion_tokens) if usage else 0,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
            return LLMResponse(
                content="",
                latency_ms=elapsed_ms,
                prompt_tokens=0,
                completion_tokens=0,
                error=f"{type(exc).__name__}: {exc}",
            )
