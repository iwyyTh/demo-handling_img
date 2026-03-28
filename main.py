"""
main.py
Điểm khởi động chính của hệ thống xử lý hình ảnh.

Sử dụng:
    # Chạy pipeline OCR đơn lẻ
    python main.py --mode ocr --image path/to/menu.jpg

    # Chạy pipeline CV đơn lẻ
    python main.py --mode cv --image path/to/food.jpg

    # Chạy pipeline tích hợp (tự động phát hiện)
    python main.py --mode auto --image path/to/image.jpg

    # Khởi động REST API
    python main.py --serve
"""

import argparse
import json
import sys
from pathlib import Path

from loguru import logger


# ────────────────────────────────────────────────────
# Logger setup
# ────────────────────────────────────────────────────

logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
)
logger.add(
    "logs/app.log",
    level="DEBUG",
    rotation="10 MB",
    retention="7 days",
    encoding="utf-8",
)


# ────────────────────────────────────────────────────
# Factory helpers
# ────────────────────────────────────────────────────

def build_cache():
    """Khởi tạo CacheManager theo cấu hình."""
    from src.cache.cache_manager import CacheManager
    try:
        from config.settings import settings
        return CacheManager(
            cache_dir=settings.CACHE_DIR,
            ttl=settings.CACHE_TTL,
            use_redis=settings.USE_REDIS,
        )
    except Exception:
        return CacheManager(cache_dir=".cache", ttl=3600)


def build_ocr_engine(cache=None):
    from src.ocr.ocr_engine import OCREngine
    try:
        from config.settings import settings
        return OCREngine(
            languages=settings.OCR_LANGUAGES,
            gpu=settings.OCR_GPU,
            confidence_threshold=settings.OCR_CONFIDENCE_THRESHOLD,
            cache=cache,
        )
    except Exception:
        return OCREngine(cache=cache)


def build_food_classifier(cache=None):
    from src.cv.food_classifier import FoodClassifier
    try:
        from config.settings import settings
        return FoodClassifier(
            device=settings.CLIP_DEVICE,
            confidence_threshold=settings.CLIP_CONFIDENCE_THRESHOLD,
            top_k=settings.CLIP_TOP_K,
            cache=cache,
        )
    except Exception:
        return FoodClassifier(cache=cache)


# ────────────────────────────────────────────────────
# CLI Handlers
# ────────────────────────────────────────────────────

def run_ocr(image_path: str) -> dict:
    """Chạy pipeline OCR và trả về JSON."""
    logger.info(f"[OCR] Xử lý ảnh: {image_path}")
    cache = build_cache()
    engine = build_ocr_engine(cache)
    items = engine.read_menu(image_path)
    return {"mode": "ocr", "items": items, "count": len(items)}


def run_cv(image_path: str) -> dict:
    """Chạy pipeline Computer Vision và trả về JSON."""
    logger.info(f"[CV] Xử lý ảnh: {image_path}")
    cache = build_cache()
    clf = build_food_classifier(cache)
    items = clf.classify(image_path)
    return {"mode": "cv", "items": items, "count": len(items)}


def run_auto(image_path: str) -> dict:
    """Chạy pipeline tích hợp với tự động phát hiện chế độ."""
    logger.info(f"[AUTO] Xử lý ảnh: {image_path}")
    from src.pipeline.integrated_pipeline import IntegratedPipeline
    cache = build_cache()
    ocr = build_ocr_engine(cache)
    cv = build_food_classifier(cache)
    pipeline = IntegratedPipeline(ocr_engine=ocr, food_classifier=cv)
    result = pipeline.process(image_path)
    return result.to_dict()


def serve():
    """Khởi động REST API bằng FastAPI + Uvicorn."""
    try:
        import uvicorn
        from api import app  # noqa: F401
        logger.info("Khởi động API server tại http://localhost:8000")
        uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
    except ImportError:
        logger.error("FastAPI / uvicorn chưa được cài. Chạy: pip install fastapi uvicorn")
        sys.exit(1)


# ────────────────────────────────────────────────────
# CLI Argument Parser
# ────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Smart Tourism – Image Processing Module",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python main.py --mode ocr  --image menu.jpg
  python main.py --mode cv   --image food.jpg
  python main.py --mode auto --image any.jpg
  python main.py --serve
        """,
    )
    parser.add_argument(
        "--mode",
        choices=["ocr", "cv", "auto"],
        help="Chế độ xử lý",
    )
    parser.add_argument(
        "--image",
        type=str,
        help="Đường dẫn tới ảnh đầu vào",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Khởi động REST API server",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Lưu kết quả JSON ra file (tuỳ chọn)",
    )
    return parser.parse_args()


# ────────────────────────────────────────────────────
# Entry Point
# ────────────────────────────────────────────────────

def main():
    args = parse_args()

    if args.serve:
        serve()
        return

    if not args.mode or not args.image:
        logger.error("Cần cung cấp --mode và --image, hoặc dùng --serve")
        sys.exit(1)

    image_path = args.image
    if not Path(image_path).exists():
        logger.error(f"Không tìm thấy file: {image_path}")
        sys.exit(1)

    handlers = {"ocr": run_ocr, "cv": run_cv, "auto": run_auto}
    result = handlers[args.mode](image_path)

    output_json = json.dumps(result, ensure_ascii=False, indent=2)
    print(output_json)

    if args.output:
        Path(args.output).write_text(output_json, encoding="utf-8")
        logger.info(f"Kết quả đã lưu tại: {args.output}")


if __name__ == "__main__":
    main()
