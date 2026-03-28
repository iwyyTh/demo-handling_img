"""
src/cache/cache_manager.py
Quản lý cache hai tầng: Diskcache (mặc định) hoặc Redis (production).
"""

import json
from typing import Any, Optional
from loguru import logger


class CacheManager:
    """
    Abstraction layer cho cache.
    Hỗ trợ Diskcache (local) và Redis (production).
    """

    def __init__(self, cache_dir: str = ".cache", ttl: int = 3600, use_redis: bool = False, redis_url: str = "redis://localhost:6379"):
        self.ttl = ttl
        self.use_redis = use_redis
        self._backend = None

        if use_redis:
            self._init_redis(redis_url)
        else:
            self._init_diskcache(cache_dir)

    def _init_diskcache(self, cache_dir: str):
        try:
            import diskcache as dc
            self._backend = dc.Cache(cache_dir)
            logger.info(f"Cache Diskcache khởi tạo tại: {cache_dir}")
        except ImportError:
            logger.warning("diskcache chưa cài. Cache bị vô hiệu hóa.")
            self._backend = None

    def _init_redis(self, redis_url: str):
        try:
            import redis
            self._backend = redis.from_url(redis_url, decode_responses=True)
            self._backend.ping()
            logger.info(f"Cache Redis kết nối: {redis_url}")
        except Exception as e:
            logger.warning(f"Không kết nối được Redis ({e}). Fallback Diskcache.")
            self.use_redis = False
            self._init_diskcache(".cache")

    # ─── Public Interface ────────────────────────────────────

    def get(self, key: str) -> Optional[Any]:
        """Lấy giá trị từ cache. Trả về None nếu không có."""
        if self._backend is None:
            return None
        try:
            if self.use_redis:
                raw = self._backend.get(key)
                return json.loads(raw) if raw else None
            else:
                return self._backend.get(key)
        except Exception as e:
            logger.error(f"Cache GET lỗi [{key}]: {e}")
            return None

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Lưu giá trị vào cache."""
        if self._backend is None:
            return False
        expire = ttl or self.ttl
        try:
            if self.use_redis:
                self._backend.setex(key, expire, json.dumps(value, ensure_ascii=False))
            else:
                self._backend.set(key, value, expire=expire)
            return True
        except Exception as e:
            logger.error(f"Cache SET lỗi [{key}]: {e}")
            return False

    def exists(self, key: str) -> bool:
        """Kiểm tra key có tồn tại trong cache không."""
        if self._backend is None:
            return False
        try:
            if self.use_redis:
                return bool(self._backend.exists(key))
            else:
                return key in self._backend
        except Exception:
            return False

    def delete(self, key: str) -> bool:
        """Xóa một key khỏi cache."""
        if self._backend is None:
            return False
        try:
            if self.use_redis:
                self._backend.delete(key)
            else:
                del self._backend[key]
            return True
        except Exception:
            return False

    def clear(self) -> bool:
        """Xóa toàn bộ cache."""
        if self._backend is None:
            return False
        try:
            if self.use_redis:
                self._backend.flushdb()
            else:
                self._backend.clear()
            logger.info("Đã xóa toàn bộ cache.")
            return True
        except Exception as e:
            logger.error(f"Cache CLEAR lỗi: {e}")
            return False

    def __contains__(self, key: str) -> bool:
        return self.exists(key)
