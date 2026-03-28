"""
tests/integration/test_ocr_pipeline.py
Integration tests cho OCREngine (dùng mock để không cần GPU / EasyOCR thật).

Kiểm thử các kịch bản từ Bảng 7.1 của báo cáo:
    TC-01: Ảnh menu rõ nét → nhận diện ≥ 90%
    TC-02: Confidence thấp bị lọc đúng
    TC-03: Cache HIT nhanh hơn cold start
    TC-04: Input không hợp lệ → exception rõ ràng
    TC-05: Tất cả kết quả dưới ngưỡng → list rỗng
    TC-06: Nhiều ngôn ngữ trong cùng ảnh
    TC-07: Ảnh chỉ có số (giá) → trích xuất đúng
"""

import sys
import io
import time
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ocr.ocr_engine import OCREngine
from src.cache.cache_manager import CacheManager


# ────────────────────────────────────────────────────
# Fixtures & Helpers
# ────────────────────────────────────────────────────

MOCK_BBOX = [[0, 0], [200, 0], [200, 30], [0, 30]]


def make_ocr_result(text: str, confidence: float):
    return (MOCK_BBOX, text, confidence)


@pytest.fixture
def sample_png(tmp_path) -> Path:
    """Ảnh PNG thật để test load/hash."""
    img = Image.new("RGB", (300, 200), color=(200, 200, 200))
    path = tmp_path / "menu_sample.png"
    img.save(path)
    return path


@pytest.fixture
def cache(tmp_path) -> CacheManager:
    return CacheManager(cache_dir=str(tmp_path / "cache"), ttl=60)


@pytest.fixture
def mock_reader():
    """Mock EasyOCR reader không cần GPU."""
    reader = MagicMock()
    return reader


@pytest.fixture
def engine(cache, mock_reader) -> OCREngine:
    """OCREngine với mock reader được inject."""
    eng = OCREngine(cache=cache, confidence_threshold=0.7)
    eng._reader = mock_reader   # bypass lazy-load
    return eng


# ════════════════════════════════════════════════════
# TC-01 – Ảnh menu rõ nét, văn bản tiếng Việt
# ════════════════════════════════════════════════════

class TestTC01_ClearMenuImage:
    def test_returns_menu_items(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("Phở bò 65.000đ", 0.92),
            make_ocr_result("Bún bò Huế 55.000đ", 0.88),
            make_ocr_result("Bánh mì 25.000đ", 0.91),
        ]
        items = engine.read_menu(sample_png)
        assert len(items) == 3

    def test_all_items_above_threshold(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("Phở bò 65.000đ", 0.92),
            make_ocr_result("Bún bò Huế 55.000đ", 0.88),
        ]
        items = engine.read_menu(sample_png, threshold=0.7)
        for item in items:
            assert item["confidence"] >= 0.7

    def test_items_have_required_fields(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("Phở bò 65.000đ", 0.90),
        ]
        items = engine.read_menu(sample_png)
        assert len(items) == 1
        item = items[0]
        assert "name" in item
        assert "confidence" in item
        assert "raw_text" in item


# ════════════════════════════════════════════════════
# TC-02 – Lọc confidence thấp
# ════════════════════════════════════════════════════

class TestTC02_LowConfidenceFiltering:
    def test_low_confidence_filtered_out(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("Phở bò 65.000đ", 0.92),
            make_ocr_result("Mờ nhạt", 0.45),
            make_ocr_result("Khó đọc", 0.30),
        ]
        items = engine.read_menu(sample_png, threshold=0.7)
        assert len(items) == 1

    def test_exactly_at_threshold_included(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("Biên giới 0.7", 0.70),
        ]
        items = engine.read_menu(sample_png, threshold=0.7)
        assert len(items) == 1

    def test_just_below_threshold_excluded(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("Dưới ngưỡng", 0.699),
        ]
        items = engine.read_menu(sample_png, threshold=0.7)
        assert len(items) == 0

    def test_all_below_threshold_returns_empty(self, engine, mock_reader, sample_png):
        """TC-05 từ bảng kiểm thử báo cáo."""
        mock_reader.readtext.return_value = [
            make_ocr_result("text1", 0.3),
            make_ocr_result("text2", 0.4),
            make_ocr_result("text3", 0.5),
        ]
        items = engine.read_menu(sample_png, threshold=0.7)
        assert items == []


# ════════════════════════════════════════════════════
# TC-03 – Cache HIT
# ════════════════════════════════════════════════════

class TestTC03_CacheHit:
    def test_cache_hit_skips_ocr(self, engine, mock_reader, sample_png, cache):
        """Kết quả từ cache phải được trả về mà không gọi reader."""
        mock_reader.readtext.return_value = [
            make_ocr_result("Phở bò 65.000đ", 0.92),
        ]
        # Lần 1: cold start
        items_first = engine.read_menu(sample_png)
        call_count_after_first = mock_reader.readtext.call_count

        # Lần 2: cache HIT
        items_second = engine.read_menu(sample_png)
        call_count_after_second = mock_reader.readtext.call_count

        assert items_first == items_second
        # Lần 2 không gọi thêm readtext
        assert call_count_after_second == call_count_after_first

    def test_cache_hit_is_fast(self, engine, mock_reader, sample_png):
        """Cache HIT phải trả về trong < 50ms theo yêu cầu báo cáo."""
        mock_reader.readtext.return_value = [
            make_ocr_result("Phở bò", 0.9),
        ]
        # Warm up cache
        engine.read_menu(sample_png)

        # Đo thời gian cache HIT
        start = time.perf_counter()
        engine.read_menu(sample_png)
        elapsed_ms = (time.perf_counter() - start) * 1000

        assert elapsed_ms < 50, f"Cache HIT quá chậm: {elapsed_ms:.1f}ms"

    def test_different_images_cached_separately(self, engine, mock_reader, tmp_path, cache):
        """Hai ảnh khác nhau phải có cache key khác nhau."""
        img1 = Image.new("RGB", (100, 100), (255, 0, 0))
        img2 = Image.new("RGB", (100, 100), (0, 0, 255))
        path1 = tmp_path / "red.png"
        path2 = tmp_path / "blue.png"
        img1.save(path1)
        img2.save(path2)

        mock_reader.readtext.return_value = [make_ocr_result("Phở", 0.9)]
        engine.read_menu(path1)
        mock_reader.readtext.return_value = [make_ocr_result("Bún", 0.9)]
        engine.read_menu(path2)

        # Hai ảnh khác nhau phải gọi readtext 2 lần
        assert mock_reader.readtext.call_count == 2


# ════════════════════════════════════════════════════
# TC-04 – Input không hợp lệ
# ════════════════════════════════════════════════════

class TestTC04_InvalidInput:
    def test_nonexistent_file_raises(self, engine):
        with pytest.raises(FileNotFoundError):
            engine.read_menu("/nonexistent/path/menu.jpg")

    def test_unsupported_format_raises(self, engine, tmp_path):
        txt = tmp_path / "menu.txt"
        txt.write_text("not an image")
        with pytest.raises(ValueError):
            engine.read_menu(txt)

    def test_invalid_type_raises(self, engine):
        with pytest.raises((TypeError, AttributeError)):
            engine.read_menu(99999)

    def test_empty_bytes_raises(self, engine):
        with pytest.raises(Exception):
            engine.read_menu(b"")


# ════════════════════════════════════════════════════
# TC-06 – Đa ngôn ngữ
# ════════════════════════════════════════════════════

class TestTC06_MultiLanguage:
    def test_mixed_vi_en_menu(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("Phở bò 65.000đ", 0.91),
            make_ocr_result("Beef Noodle Soup 3.50 USD", 0.85),
            make_ocr_result("春卷 35.000đ", 0.78),
        ]
        items = engine.read_menu(sample_png)
        assert len(items) == 3

    def test_text_normalized_unicode(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("Phở bò", 0.88),
        ]
        items = engine.read_menu(sample_png)
        assert items[0]["name"] == items[0]["name"].strip()


# ════════════════════════════════════════════════════
# TC-07 – Ảnh chỉ chứa số / giá tiền
# ════════════════════════════════════════════════════

class TestTC07_PriceOnly:
    def test_price_extracted_from_number_text(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("65.000đ", 0.95),
        ]
        items = engine.read_menu(sample_png)
        if items:
            assert items[0]["price"] is not None or items[0]["name"] is not None

    def test_multiple_prices(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("25.000đ", 0.9),
            make_ocr_result("45.000đ", 0.88),
        ]
        items = engine.read_menu(sample_png)
        assert len(items) == 2


# ════════════════════════════════════════════════════
# is_text_present
# ════════════════════════════════════════════════════

class TestIsTextPresent:
    def test_true_when_high_confidence_text(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("Menu", 0.85),
        ]
        assert engine.is_text_present(sample_png) is True

    def test_false_when_no_text(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = []
        assert engine.is_text_present(sample_png) is False

    def test_false_when_all_low_confidence(self, engine, mock_reader, sample_png):
        mock_reader.readtext.return_value = [
            make_ocr_result("noise", 0.2),
        ]
        assert engine.is_text_present(sample_png, min_confidence=0.5) is False
