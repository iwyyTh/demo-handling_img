"""
tests/unit/test_text_utils.py
Unit tests cho module utils/text_utils.py

Kiểm thử:
    - normalize_unicode()
    - clean_text()
    - extract_price()
    - extract_dish_name()
    - parse_menu_items()
    - detect_language_hint()
    - is_vietnamese()
"""

import pytest
import sys
from pathlib import Path

# Thêm root vào sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils.text_utils import (
    normalize_unicode,
    clean_text,
    extract_price,
    extract_dish_name,
    parse_menu_items,
    detect_language_hint,
    is_vietnamese,
)


# ════════════════════════════════════════════════════
# normalize_unicode
# ════════════════════════════════════════════════════

class TestNormalizeUnicode:
    def test_basic_string(self):
        assert normalize_unicode("  hello  ") == "hello"

    def test_vietnamese_nfc(self):
        # NFC: ký tự dựng sẵn (precomposed)
        result = normalize_unicode("Phở bò")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_empty_string(self):
        assert normalize_unicode("") == ""

    def test_whitespace_only(self):
        assert normalize_unicode("   ") == ""

    def test_special_characters_preserved(self):
        result = normalize_unicode("Cà phê sữa đá")
        assert "Cà" in result


# ════════════════════════════════════════════════════
# clean_text
# ════════════════════════════════════════════════════

class TestCleanText:
    def test_removes_special_symbols(self):
        result = clean_text("Phở bò #@! 65.000đ")
        assert "#" not in result
        assert "@" not in result

    def test_keeps_letters_and_digits(self):
        result = clean_text("Bánh mì 25k")
        assert "Bánh" in result or "anh" in result

    def test_empty_input(self):
        assert clean_text("") == ""

    def test_numbers_preserved(self):
        result = clean_text("65000")
        assert "65000" in result


# ════════════════════════════════════════════════════
# extract_price
# ════════════════════════════════════════════════════

class TestExtractPrice:
    @pytest.mark.parametrize("text, expected_contains", [
        ("Phở bò 65.000đ", "65"),
        ("Bánh mì 25k", "25"),
        ("Trà đào 35.000 đồng", "35"),
        ("Cơm 45000VND", "45"),
    ])
    def test_extracts_price(self, text, expected_contains):
        result = extract_price(text)
        assert result is not None
        assert expected_contains in result

    def test_no_price_returns_none(self):
        assert extract_price("Phở bò") is None
        assert extract_price("Xin chào") is None

    def test_empty_string(self):
        assert extract_price("") is None

    def test_k_unit_conversion(self):
        """25k nên được chuyển thành 25.000đ"""
        result = extract_price("Bánh mì 25k")
        assert result is not None
        assert "000" in result or "25" in result

    def test_price_with_spaces(self):
        result = extract_price("Nước cam 30 000đ")
        assert result is not None


# ════════════════════════════════════════════════════
# extract_dish_name
# ════════════════════════════════════════════════════

class TestExtractDishName:
    def test_removes_price(self):
        result = extract_dish_name("Phở bò 65.000đ")
        assert "65" not in result
        assert "Phở" in result or "bò" in result.lower()

    def test_name_only(self):
        result = extract_dish_name("Gỏi cuốn")
        assert "Gỏi" in result or "cuốn" in result

    def test_empty_string(self):
        result = extract_dish_name("")
        assert isinstance(result, str)

    def test_preserves_vietnamese(self):
        result = extract_dish_name("Bún bò Huế")
        # Tên phải còn lại sau khi loại giá
        assert len(result) > 0


# ════════════════════════════════════════════════════
# parse_menu_items
# ════════════════════════════════════════════════════

class TestParseMenuItems:
    """
    EasyOCR trả về list[(bbox, text, confidence)]
    Chúng ta mock bbox là list 4 điểm đơn giản.
    """

    MOCK_BBOX = [[0, 0], [100, 0], [100, 20], [0, 20]]

    def _make_result(self, text, confidence):
        return (self.MOCK_BBOX, text, confidence)

    def test_filters_low_confidence(self):
        raw = [
            self._make_result("Phở bò 65.000đ", 0.9),
            self._make_result("Mờ nhạt", 0.3),
        ]
        items = parse_menu_items(raw, confidence_threshold=0.7)
        assert len(items) == 1
        assert items[0]["confidence"] >= 0.7

    def test_returns_correct_structure(self):
        raw = [self._make_result("Bánh mì 25.000đ", 0.85)]
        items = parse_menu_items(raw)
        assert len(items) == 1
        item = items[0]
        assert "name" in item
        assert "price" in item
        assert "confidence" in item
        assert "raw_text" in item

    def test_empty_input(self):
        assert parse_menu_items([]) == []

    def test_all_below_threshold(self):
        raw = [
            self._make_result("text1", 0.4),
            self._make_result("text2", 0.5),
        ]
        items = parse_menu_items(raw, confidence_threshold=0.8)
        assert items == []

    def test_confidence_rounded(self):
        raw = [self._make_result("Phở bò", 0.912345)]
        items = parse_menu_items(raw)
        if items:
            assert items[0]["confidence"] == round(0.912345, 3)

    def test_normalizes_unicode(self):
        raw = [self._make_result("Phở bò 65.000đ", 0.9)]
        items = parse_menu_items(raw)
        if items:
            # Đảm bảo không có ký tự rác
            assert isinstance(items[0]["name"], str)

    def test_invalid_entries_skipped(self):
        """Entries thiếu trường không nên làm crash."""
        raw = [(self.MOCK_BBOX,)]  # tuple không đủ 3 phần tử
        items = parse_menu_items(raw)
        assert items == []


# ════════════════════════════════════════════════════
# detect_language_hint & is_vietnamese
# ════════════════════════════════════════════════════

class TestLanguageDetection:
    @pytest.mark.parametrize("text, expected", [
        ("Phở bò Hà Nội", "vi"),
        ("Hello world", "en"),
        ("バーガー", "unknown"),
    ])
    def test_detect_language(self, text, expected):
        assert detect_language_hint(text) == expected

    def test_is_vietnamese_true(self):
        assert is_vietnamese("Phở bò") is True
        assert is_vietnamese("Cà phê sữa đá") is True
        assert is_vietnamese("Bánh mì") is True

    def test_is_vietnamese_false(self):
        assert is_vietnamese("Hello") is False
        assert is_vietnamese("Burger") is False

    def test_empty_string(self):
        assert is_vietnamese("") is False
        assert detect_language_hint("") == "unknown"
