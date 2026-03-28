"""
utils/image_utils.py
Các hàm tiện ích xử lý ảnh dùng chung cho toàn hệ thống.
"""

import hashlib
import io
from pathlib import Path
from typing import Union

import logging

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────
# Type alias
# ────────────────────────────────────────────────────
ImageInput = Union[str, Path, bytes, Image.Image]

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


# ────────────────────────────────────────────────────
# Validation
# ────────────────────────────────────────────────────

def validate_image_path(path: Union[str, Path]) -> Path:
    """Kiểm tra tệp ảnh tồn tại và định dạng được hỗ trợ."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp: {p}")
    if p.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Định dạng '{p.suffix}' không được hỗ trợ. "
            f"Các định dạng hợp lệ: {SUPPORTED_FORMATS}"
        )
    return p


def is_valid_image(path: Union[str, Path]) -> bool:
    """Trả về True nếu tệp là ảnh hợp lệ có thể mở được."""
    try:
        validate_image_path(path)
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


# ────────────────────────────────────────────────────
# Loading
# ────────────────────────────────────────────────────

def load_image(source: ImageInput) -> Image.Image:
    """
    Nạp ảnh từ nhiều nguồn khác nhau:
    - Đường dẫn tệp (str / Path)
    - Bytes thô
    - Đối tượng PIL.Image đã có sẵn
    """
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, (str, Path)):
        validate_image_path(source)
        img = Image.open(source).convert("RGB")
        logger.debug(f"Đã nạp ảnh: {source} | kích thước={img.size}")
        return img
    if isinstance(source, bytes):
        img = Image.open(io.BytesIO(source)).convert("RGB")
        logger.debug(f"Đã nạp ảnh từ bytes | kích thước={img.size}")
        return img
    raise TypeError(f"Kiểu đầu vào không được hỗ trợ: {type(source)}")


# ────────────────────────────────────────────────────
# Preprocessing
# ────────────────────────────────────────────────────

def resize_image(img: Image.Image, max_dim: int = 1280) -> Image.Image:
    """
    Resize ảnh sao cho cạnh dài nhất ≤ max_dim,
    giữ nguyên tỉ lệ khung hình.
    """
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    scale = max_dim / max(w, h)
    new_size = (int(w * scale), int(h * scale))
    resized = img.resize(new_size, Image.LANCZOS)
    logger.debug(f"Resize: {(w, h)} → {new_size}")
    return resized


def enhance_contrast(img: Image.Image, factor: float = 1.5) -> Image.Image:
    """Tăng độ tương phản để cải thiện nhận diện văn bản."""
    enhancer = ImageEnhance.Contrast(img)
    return enhancer.enhance(factor)


def denoise(img: Image.Image) -> Image.Image:
    """Loại nhiễu bằng bộ lọc trung vị nhẹ."""
    return img.filter(ImageFilter.MedianFilter(size=3))


def to_grayscale(img: Image.Image) -> Image.Image:
    """Chuyển ảnh sang grayscale (giữ 3 kênh để tương thích)."""
    return img.convert("L").convert("RGB")


def preprocess_for_ocr(
    img: Image.Image,
    max_dim: int = 1280,
    contrast_factor: float = 1.5,
) -> Image.Image:
    """
    Pipeline tiền xử lý chuẩn cho OCR:
    resize → tăng tương phản → loại nhiễu.
    """
    img = resize_image(img, max_dim)
    img = enhance_contrast(img, contrast_factor)
    img = denoise(img)
    return img


def preprocess_for_clip(
    img: Image.Image,
    target_size: tuple[int, int] = (224, 224),
) -> Image.Image:
    """
    Pipeline tiền xử lý chuẩn cho CLIP:
    resize về 224×224 rồi chuẩn hóa.
    """
    return img.resize(target_size, Image.LANCZOS)


# ────────────────────────────────────────────────────
# Utilities
# ────────────────────────────────────────────────────

def compute_image_hash(source: ImageInput) -> str:
    """
    Tính MD5 hash của ảnh để làm cache key.
    Nếu source là path → hash nội dung file.
    Nếu source là bytes → hash trực tiếp.
    """
    if isinstance(source, (str, Path)):
        with open(source, "rb") as f:
            raw = f.read()
    elif isinstance(source, bytes):
        raw = source
    elif isinstance(source, Image.Image):
        buf = io.BytesIO()
        source.save(buf, format="PNG")
        raw = buf.getvalue()
    else:
        raise TypeError(f"Không thể hash kiểu: {type(source)}")
    return hashlib.md5(raw).hexdigest()


def image_to_numpy(img: Image.Image) -> np.ndarray:
    """Chuyển PIL Image → numpy array (H, W, C) dtype=uint8."""
    return np.array(img)


def numpy_to_image(arr: np.ndarray) -> Image.Image:
    """Chuyển numpy array → PIL Image."""
    return Image.fromarray(arr.astype(np.uint8))


def get_image_info(img: Image.Image) -> dict:
    """Trả về thông tin cơ bản của ảnh."""
    return {
        "width": img.width,
        "height": img.height,
        "mode": img.mode,
        "format": getattr(img, "format", None),
    }
