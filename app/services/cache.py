"""Result cache.

Reels go viral, so the same URL arrives from many users. A hit turns a ~$0.03 / ~15s
request into a free instant one — worth more here than the code size suggests.

In-memory for the MVP, behind a Protocol so Redis is a drop-in replacement.
"""

from __future__ import annotations

import asyncio
import time
from typing import Protocol

from app.models import AnalysisResult


class CacheBackend(Protocol):
    async def get(self, key: str) -> AnalysisResult | None: ...
    async def set(self, key: str, value: AnalysisResult, ttl_seconds: int) -> None: ...


class InMemoryCache:
    """Process-local TTL cache. Fine for one instance; swap for Redis when we scale out."""

    def __init__(self, max_entries: int = 1000) -> None:
        self._entries: dict[str, tuple[float, AnalysisResult]] = {}
        self._max_entries = max_entries
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> AnalysisResult | None:
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at < time.monotonic():
                del self._entries[key]
                return None
            return value

    async def set(self, key: str, value: AnalysisResult, ttl_seconds: int) -> None:
        async with self._lock:
            if len(self._entries) >= self._max_entries:
                # Evict whatever expires soonest; good enough without an LRU structure.
                oldest = min(self._entries, key=lambda k: self._entries[k][0])
                del self._entries[oldest]
            self._entries[key] = (time.monotonic() + ttl_seconds, value)

    async def clear(self) -> None:
        async with self._lock:
            self._entries.clear()


_cache = InMemoryCache()


def get_cache() -> CacheBackend:
    return _cache
