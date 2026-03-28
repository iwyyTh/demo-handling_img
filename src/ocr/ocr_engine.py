"""
src/ocr/ocr_engine.py
Module OCR: Nhận diện văn bản menu bằng EasyOCR.

Pipeline:
    load_image → preprocess_for_ocr → EasyOCR.readtext → parse_menu_items → cache → JSON
"""

from pathlib import Path
from typing import Union, Optional
from loguru import logger

from utils.image_utils import load_image, preprocess_for_ocr, compute_image_hash
from utils.text_utils import parse_menu_items


class OCREngine:
    """
    Wrapper cho EasyOCR với cache tích hợp.

    Ví dụ sử dụng:
        engine = OCREngine(languages=["vi", "en"], gpu=False)
        result = engine.read_menu("path/to/menu.jpg")
    """

    def __init__(
        self,
        languages: list[str] = None,
        gpu: bool = False,
        confidence_threshold: float = 0.7,
        cache=None,
    ):
        self.languages = languages or ["vi", "en"]
        self.gpu = gpu
        self.confidence_threshold = confidence_threshold
        self.cache = cache
        self._reader = None

    def _get_reader(self):
        """Lazy-load EasyOCR reader (chỉ khởi tạo khi cần)."""
        if self._reader is None:
            try:
                import easyocr
                logger.info(f"Khởi tạo EasyOCR | ngôn ngữ={self.languages} | GPU={self.gpu}")
                self._reader = easyocr.Reader(self.languages, gpu=self.gpu)
            except ImportError:
                raise ImportError(
                    "easyocr chưa được cài. Chạy: pip install easyocr"
                )
        return self._reader

    # ─── Core Methods ────────────────────────────────────────

    def read_raw(self, image_source) -> list[tuple]:
        """
        Đọc văn bản thô từ ảnh.

        Trả về:
            list[(bbox, text, confidence)] — định dạng EasyOCR
        """
        img = load_image(image_source)
        img = preprocess_for_ocr(img)
        reader = self._get_reader()
        results = reader.readtext(img)
        logger.debug(f"OCR thô: {len(results)} vùng văn bản phát hiện")
        return results

    def read_menu(
        self,
        image_source,
        threshold: Optional[float] = None,
    ) -> list[dict]:
        """
        Pipeline OCR đầy đủ: ảnh → danh sách món ăn JSON.

        Tham số:
            image_source: đường dẫn, bytes, hoặc PIL.Image
            threshold: Ghi đè ngưỡng confidence mặc định

        Trả về:
            list[dict]: [{"name": ..., "price": ..., "confidence": ...}]
        """
        threshold = threshold or self.confidence_threshold

        # Kiểm tra cache
        cache_key = f"ocr:{compute_image_hash(image_source)}"
        if self.cache and self.cache.exists(cache_key):
            logger.info(f"Cache HIT: {cache_key}")
            return self.cache.get(cache_key)

        # Xử lý
        raw = self.read_raw(image_source)
        items = parse_menu_items(raw, confidence_threshold=threshold)

        # Lưu cache
        if self.cache:
            self.cache.set(cache_key, items)
            logger.debug(f"Đã lưu cache: {cache_key}")

        logger.info(f"OCR hoàn thành: {len(items)} mục vượt ngưỡng {threshold}")
        return items

    def is_text_present(self, image_source, min_confidence: float = 0.5) -> bool:
        """
        Kiểm tra ảnh có chứa văn bản đáng kể không.
        Dùng để phân loại ảnh trong pipeline Integrated.
        """
        try:
            raw = self.read_raw(image_source)
            significant = [r for r in raw if r[2] >= min_confidence]
            return len(significant) > 0
        except Exception as e:
            logger.warning(f"Lỗi kiểm tra văn bản: {e}")
            return False
