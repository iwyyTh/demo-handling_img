"""
src/pipeline/integrated_pipeline.py
Pipeline tích hợp: Tự động phân loại ảnh rồi chạy OCR, CV, hoặc cả hai song song.

Logic phân loại:
    - Ảnh chứa nhiều văn bản → OCR
    - Ảnh chứa hình món ăn → CV
    - Ảnh hỗn hợp → cả hai song song
    - Không phải cả hai → trả lỗi
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

from src.ocr.ocr_engine import OCREngine
from src.cv.food_classifier import FoodClassifier


@dataclass
class IntegratedResult:
    """Kết quả đầu ra của pipeline tích hợp."""
    mode: str                           # "ocr" | "cv" | "both" | "unknown"
    ocr_items: list[dict] = field(default_factory=list)
    cv_items: list[dict] = field(default_factory=list)
    merged_items: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.mode != "unknown" and not self.errors

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "success": self.success,
            "ocr_results": self.ocr_items,
            "cv_results": self.cv_items,
            "merged": self.merged_items,
            "errors": self.errors,
        }


class IntegratedPipeline:
    """
    Pipeline tích hợp OCR + CV với phân loại tự động.

    Ví dụ sử dụng:
        pipeline = IntegratedPipeline()
        result = pipeline.process("path/to/image.jpg")
        print(result.to_dict())
    """

    def __init__(
        self,
        ocr_engine: Optional[OCREngine] = None,
        food_classifier: Optional[FoodClassifier] = None,
        cache=None,
        max_workers: int = 2,
    ):
        self.ocr = ocr_engine or OCREngine(cache=cache)
        self.cv = food_classifier or FoodClassifier(cache=cache)
        self.max_workers = max_workers

    # ─── Classification ──────────────────────────────────────

    def _detect_mode(self, image_source) -> str:
        """
        Phát hiện loại ảnh để chọn chế độ xử lý.
        Trả về: "ocr" | "cv" | "both" | "unknown"
        """
        has_text = self.ocr.is_text_present(image_source)
        has_food = self.cv.is_food_image(image_source)

        if has_text and has_food:
            return "both"
        if has_text:
            return "ocr"
        if has_food:
            return "cv"
        return "unknown"

    # ─── Core Processing ─────────────────────────────────────

    def process(
        self,
        image_source,
        force_mode: Optional[str] = None,
    ) -> IntegratedResult:
        """
        Xử lý ảnh đầu vào qua pipeline tích hợp.

        Tham số:
            image_source: đường dẫn, bytes, hoặc PIL.Image
            force_mode: Bắt buộc dùng chế độ "ocr" | "cv" | "both"

        Trả về:
            IntegratedResult với đầy đủ thông tin
        """
        result = IntegratedResult(mode="unknown")

        try:
            mode = force_mode or self._detect_mode(image_source)
            result.mode = mode
            logger.info(f"Pipeline mode: {mode}")

            if mode == "ocr":
                result.ocr_items = self.ocr.read_menu(image_source)

            elif mode == "cv":
                result.cv_items = self.cv.classify(image_source)

            elif mode == "both":
                # Chạy song song bằng ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    future_ocr = executor.submit(self.ocr.read_menu, image_source)
                    future_cv = executor.submit(self.cv.classify, image_source)

                    for future in as_completed([future_ocr, future_cv]):
                        if future is future_ocr:
                            result.ocr_items = future.result()
                        else:
                            result.cv_items = future.result()

                result.merged_items = self._merge_results(result.ocr_items, result.cv_items)

            else:
                result.errors.append(
                    "Không nhận diện được loại ảnh. "
                    "Vui lòng kiểm tra lại ảnh đầu vào."
                )

        except Exception as e:
            logger.error(f"Lỗi pipeline: {e}")
            result.errors.append(str(e))

        return result

    # ─── Merge Logic ─────────────────────────────────────────

    @staticmethod
    def _merge_results(
        ocr_items: list[dict],
        cv_items: list[dict],
    ) -> list[dict]:
        """
        Hợp nhất kết quả OCR và CV thành một danh sách thống nhất.
        - OCR cung cấp tên + giá tiền
        - CV cung cấp nhãn phân loại + tags
        """
        merged = []

        # Thêm các mục từ OCR với thông tin bổ sung từ CV nếu có
        for ocr_item in ocr_items:
            entry = {**ocr_item, "source": "ocr"}
            # Tìm nhãn CV phù hợp nhất (đơn giản: lấy top-1)
            if cv_items:
                best_cv = cv_items[0]
                entry["category"] = best_cv.get("category")
                entry["tags"] = best_cv.get("tags", [])
            merged.append(entry)

        # Thêm các mục từ CV nếu không có OCR tương ứng
        if not ocr_items and cv_items:
            for cv_item in cv_items:
                merged.append({**cv_item, "source": "cv"})

        return merged
