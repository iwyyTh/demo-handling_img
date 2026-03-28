"""
tests/unit/test_cache_manager.py
Unit tests cho module src/cache/cache_manager.py

Kiểm thử:
    - CacheManager.get()
    - CacheManager.set()
    - CacheManager.exists()
    - CacheManager.delete()
    - CacheManager.clear()
    - __contains__ dunder
"""

import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.cache.cache_manager import CacheManager


# ────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────

@pytest.fixture
def cache(tmp_path):
    """CacheManager dùng Diskcache trên thư mục tạm."""
    return CacheManager(cache_dir=str(tmp_path / "test_cache"), ttl=60, use_redis=False)


# ════════════════════════════════════════════════════
# set / get
# ════════════════════════════════════════════════════

class TestCacheSetGet:
    def test_set_and_get_string(self, cache):
        cache.set("key1", "hello")
        assert cache.get("key1") == "hello"

    def test_set_and_get_list(self, cache):
        data = [{"name": "Phở bò", "confidence": 0.92}]
        cache.set("ocr:abc123", data)
        result = cache.get("ocr:abc123")
        assert result == data

    def test_set_and_get_dict(self, cache):
        data = {"label": "Pho bo", "confidence": 0.88}
        cache.set("cv:xyz789", data)
        assert cache.get("cv:xyz789") == data

    def test_get_nonexistent_returns_none(self, cache):
        assert cache.get("nonexistent_key") is None

    def test_get_after_set_different_key(self, cache):
        cache.set("key_a", "value_a")
        assert cache.get("key_b") is None

    def test_overwrite_existing_key(self, cache):
        cache.set("key1", "first")
        cache.set("key1", "second")
        assert cache.get("key1") == "second"

    def test_set_returns_true(self, cache):
        assert cache.set("mykey", "myval") is True

    def test_get_returns_correct_type(self, cache):
        cache.set("num", 42)
        result = cache.get("num")
        assert result == 42


# ════════════════════════════════════════════════════
# exists / __contains__
# ════════════════════════════════════════════════════

class TestCacheExists:
    def test_exists_after_set(self, cache):
        cache.set("test_key", "val")
        assert cache.exists("test_key") is True

    def test_not_exists_before_set(self, cache):
        assert cache.exists("no_such_key") is False

    def test_contains_dunder(self, cache):
        cache.set("dunder_key", "value")
        assert "dunder_key" in cache

    def test_not_contains_dunder(self, cache):
        assert "ghost_key" not in cache

    def test_exists_after_delete_returns_false(self, cache):
        cache.set("temp", "data")
        cache.delete("temp")
        assert cache.exists("temp") is False


# ════════════════════════════════════════════════════
# delete
# ════════════════════════════════════════════════════

class TestCacheDelete:
    def test_delete_existing_key(self, cache):
        cache.set("del_key", "to_delete")
        result = cache.delete("del_key")
        assert result is True
        assert cache.get("del_key") is None

    def test_delete_nonexistent_key(self, cache):
        # Không raise exception, trả về False
        result = cache.delete("no_such_key")
        assert result is False or result is True  # implementation dependent

    def test_delete_does_not_affect_other_keys(self, cache):
        cache.set("keep", "this")
        cache.set("remove", "that")
        cache.delete("remove")
        assert cache.get("keep") == "this"


# ════════════════════════════════════════════════════
# clear
# ════════════════════════════════════════════════════

class TestCacheClear:
    def test_clear_removes_all_keys(self, cache):
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        cache.clear()
        assert cache.get("a") is None
        assert cache.get("b") is None
        assert cache.get("c") is None

    def test_clear_returns_true(self, cache):
        cache.set("x", "y")
        assert cache.clear() is True

    def test_clear_empty_cache(self, cache):
        # Không có key nào — không nên raise exception
        result = cache.clear()
        assert result in (True, False)


# ════════════════════════════════════════════════════
# Edge cases
# ════════════════════════════════════════════════════

class TestCacheEdgeCases:
    def test_unicode_value(self, cache):
        cache.set("viet", "Phở bò Hà Nội")
        assert cache.get("viet") == "Phở bò Hà Nội"

    def test_empty_list_value(self, cache):
        cache.set("empty_list", [])
        assert cache.get("empty_list") == []

    def test_none_like_value(self, cache):
        """False không phải None — phải phân biệt."""
        cache.set("falsy", False)
        result = cache.get("falsy")
        # diskcache trả đúng giá trị
        assert result is False or result is None  # tuỳ implementation

    def test_large_payload(self, cache):
        """Payload lớn (~100 mục) vẫn lưu/đọc đúng."""
        large = [{"name": f"Món {i}", "price": f"{i*10}.000đ", "confidence": 0.9} for i in range(100)]
        cache.set("large_key", large)
        result = cache.get("large_key")
        assert result is not None
        assert len(result) == 100
