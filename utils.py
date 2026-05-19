"""通用工具函数"""

from __future__ import annotations

import asyncio
from functools import wraps
from typing import Any, Callable, Coroutine


def llm_retry(max_retries: int = 3, base_delay: float = 1.0):
    """LLM 调用重试装饰器，指数退避。

    Args:
        max_retries: 最大重试次数（不含首次调用）
        base_delay: 首次退避等待秒数，后续每次翻倍
    """

    def decorator(func: Callable[..., Coroutine[Any, Any, Any]]):
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc = None
            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    if attempt < max_retries:
                        delay = base_delay * (2 ** attempt)
                        await asyncio.sleep(delay)
            raise last_exc  # type: ignore[misc]

        return wrapper
    return decorator
