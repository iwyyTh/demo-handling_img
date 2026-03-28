"""
tests/integration/test_integrated_pipeline.py
Integration tests cho IntegratedPipeline.

Kiểm thử logic phân loại và điều phối:
    - mode=ocr   → chỉ chạy OCR
    - mode=cv    → chỉ chạy CV
    - mode=both  → chạy song song, merge kết quả
    - mode=unknown → trả errors
    - force_mode bỏ qua auto-detect
    - IntegratedResult.to_dict() đúng cấu trúc
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.pipeline.integrated_pipeline import IntegratedPipeline, IntegratedResult
from src.ocr.ocr_engine import OCREngine
from src.cv.food_classifier import FoodClassifier
from src.cache.cache_manager import CacheManager


# ────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────

@pytest.fixture
def sample_png(tmp_path) -> Path:
    img = Image.new("RGB", (300, 200), color=(150, 100, 80))
    path = tmp_path / "sample.png"
    img.save(path)
    return path


@pytest.fixture
def mock_ocr() -> OCREngine:
    eng = MagicMock(spec=OCREngine)
    eng.read_menu.return_value = [
        {"name": "Phở bò", "price": "65.000đ", "confidence": 0.92, "raw_text": "Phở bò 65.000đ"}
    ]
    eng.is_text_present.return_value = True
    return eng


@pytest.fixture
def mock_cv() -> FoodClassifier:
    clf = MagicMock(spec=FoodClassifier)
    clf.classify.return_value = [
        {"label": "Pho bo", "confidence": 0.92, "category": "Soup", "tags": ["beef", "noodle"]}
    ]
    clf.is_food_image.return_value = True
    return clf


@pytest.fixture
def pipeline(mock_ocr, mock_cv) -> IntegratedPipeline:
    return IntegratedPipeline(ocr_engine=mock_ocr, food_classifier=mock_cv)


# ════════════════════════════════════════════════════
# IntegratedResult
# ════════════════════════════════════════════════════

class TestIntegratedResult:
    def test_default_mode_unknown(self):
        r = IntegratedResult(mode="unknown")
        assert r.success is False

    def test_success_when_ocr_mode(self):
        r = IntegratedResult(mode="ocr", ocr_items=[{"name": "Phở"}])
        assert r.success is True

    def test_success_false_when_errors(self):
        r = IntegratedResult(mode="ocr", errors=["something failed"])
        assert r.success is False

    def test_to_dict_has_all_keys(self):
        r = IntegratedResult(mode="cv", cv_items=[{"label": "Pho bo"}])
        d = r.to_dict()
        assert "mode" in d
        assert "success" in d
        assert "ocr_results" in d
        assert "cv_results" in d
        assert "merged" in d
        assert "errors" in d

    def test_to_dict_values_correct(self):
        items = [{"label": "Pho bo", "confidence": 0.9}]
        r = IntegratedResult(mode="cv", cv_items=items)
        d = r.to_dict()
        assert d["mode"] == "cv"
        assert d["cv_results"] == items
        assert d["success"] is True


# ════════════════════════════════════════════════════
# Auto-detect mode
# ════════════════════════════════════════════════════

class TestModeDetection:
    def test_mode_ocr_when_text_only(self, mock_ocr, mock_cv, sample_png):
        mock_ocr.is_text_present.return_value = True
        mock_cv.is_food_image.return_value = False
        pipeline = IntegratedPipeline(ocr_engine=mock_ocr, food_classifier=mock_cv)
        result = pipeline.process(sample_png)
        assert result.mode == "ocr"

    def test_mode_cv_when_food_only(self, mock_ocr, mock_cv, sample_png):
        mock_ocr.is_text_present.return_value = False
        mock_cv.is_food_image.return_value = True
        pipeline = IntegratedPipeline(ocr_engine=mock_ocr, food_classifier=mock_cv)
        result = pipeline.process(sample_png)
        assert result.mode == "cv"

    def test_mode_both_when_text_and_food(self, pipeline, sample_png):
        result = pipeline.process(sample_png)
        assert result.mode == "both"

    def test_mode_unknown_when_neither(self, mock_ocr, mock_cv, sample_png):
        mock_ocr.is_text_present.return_value = False
        mock_cv.is_food_image.return_value = False
        pipeline = IntegratedPipeline(ocr_engine=mock_ocr, food_classifier=mock_cv)
        result = pipeline.process(sample_png)
        assert result.mode == "unknown"
        assert len(result.errors) > 0


# ════════════════════════════════════════════════════
# force_mode override
# ════════════════════════════════════════════════════

class TestForceMode:
    def test_force_ocr_calls_only_ocr(self, pipeline, sample_png, mock_ocr, mock_cv):
        result = pipeline.process(sample_png, force_mode="ocr")
        assert result.mode == "ocr"
        mock_ocr.read_menu.assert_called_once()
        mock_cv.classify.assert_not_called()

    def test_force_cv_calls_only_cv(self, pipeline, sample_png, mock_ocr, mock_cv):
        result = pipeline.process(sample_png, force_mode="cv")
        assert result.mode == "cv"
        mock_cv.classify.assert_called_once()
        mock_ocr.read_menu.assert_not_called()

    def test_force_both_calls_both(self, pipeline, sample_png, mock_ocr, mock_cv):
        result = pipeline.process(sample_png, force_mode="both")
        assert result.mode == "both"
        mock_ocr.read_menu.assert_called()
        mock_cv.classify.assert_called()


# ════════════════════════════════════════════════════
# OCR mode results
# ════════════════════════════════════════════════════

class TestOCRModeResults:
    def test_ocr_items_populated(self, pipeline, sample_png):
        result = pipeline.process(sample_png, force_mode="ocr")
        assert len(result.ocr_items) > 0

    def test_cv_items_empty_in_ocr_mode(self, pipeline, sample_png):
        result = pipeline.process(sample_png, force_mode="ocr")
        assert result.cv_items == []

    def test_ocr_item_has_name(self, pipeline, sample_png):
        result = pipeline.process(sample_png, force_mode="ocr")
        assert "name" in result.ocr_items[0]


# ════════════════════════════════════════════════════
# CV mode results
# ════════════════════════════════════════════════════

class TestCVModeResults:
    def test_cv_items_populated(self, pipeline, sample_png):
        result = pipeline.process(sample_png, force_mode="cv")
        assert len(result.cv_items) > 0

    def test_ocr_items_empty_in_cv_mode(self, pipeline, sample_png):
        result = pipeline.process(sample_png, force_mode="cv")
        assert result.ocr_items == []

    def test_cv_item_has_label(self, pipeline, sample_png):
        result = pipeline.process(sample_png, force_mode="cv")
        assert "label" in result.cv_items[0]


# ════════════════════════════════════════════════════
# Both mode – merge
# ════════════════════════════════════════════════════

class TestBothModeAndMerge:
    def test_both_items_populated(self, pipeline, sample_png):
        result = pipeline.process(sample_png, force_mode="both")
        assert len(result.ocr_items) > 0
        assert len(result.cv_items) > 0

    def test_merged_items_not_empty(self, pipeline, sample_png):
        result = pipeline.process(sample_png, force_mode="both")
        assert len(result.merged_items) > 0

    def test_merged_items_have_source_field(self, pipeline, sample_png):
        result = pipeline.process(sample_png, force_mode="both")
        for item in result.merged_items:
            assert "source" in item

    def test_merged_ocr_items_enriched_with_cv(self, pipeline, sample_png):
        result = pipeline.process(sample_png, force_mode="both")
        # OCR items nên được enrich với category và tags từ CV
        for item in result.merged_items:
            if item.get("source") == "ocr":
                assert "category" in item or "tags" in item

    def test_merge_static():
        """Test hàm _merge_results trực tiếp."""
        ocr = [{"name": "Phở bò", "price": "65.000đ", "confidence": 0.92}]
        cv = [{"label": "Pho bo", "confidence": 0.92, "category": "Soup", "tags": ["beef"]}]
        merged = IntegratedPipeline._merge_results(ocr, cv)
        assert len(merged) >= 1
        assert merged[0].get("source") == "ocr"

    def test_merge_with_empty_ocr():
        """Nếu không có OCR, dùng CV làm kết quả."""
        ocr = []
        cv = [{"label": "Pho bo", "confidence": 0.88, "category": "Soup", "tags": ["beef"]}]
        merged = IntegratedPipeline._merge_results(ocr, cv)
        assert len(merged) == 1
        assert merged[0]["source"] == "cv"

    def test_merge_both_empty():
        """Cả hai rỗng → kết quả rỗng."""
        merged = IntegratedPipeline._merge_results([], [])
        assert merged == []


# ════════════════════════════════════════════════════
# Error Handling
# ════════════════════════════════════════════════════

class TestErrorHandling:
    def test_ocr_exception_captured_in_errors(self, mock_cv, sample_png):
        mock_ocr = MagicMock(spec=OCREngine)
        mock_ocr.is_text_present.return_value = True
        mock_cv.is_food_image.return_value = False
        mock_ocr.read_menu.side_effect = RuntimeError("EasyOCR crashed")

        pipeline = IntegratedPipeline(ocr_engine=mock_ocr, food_classifier=mock_cv)
        result = pipeline.process(sample_png)

        assert len(result.errors) > 0
        assert result.success is False

    def test_cv_exception_captured_in_errors(self, mock_ocr, sample_png):
        mock_cv = MagicMock(spec=FoodClassifier)
        mock_ocr.is_text_present.return_value = False
        mock_cv.is_food_image.return_value = True
        mock_cv.classify.side_effect = RuntimeError("CLIP crashed")

        pipeline = IntegratedPipeline(ocr_engine=mock_ocr, food_classifier=mock_cv)
        result = pipeline.process(sample_png)

        assert len(result.errors) > 0
