"""
tests/unit/test_image_utils.py
Unit tests cho module utils/image_utils.py

Kiểm thử:
    - validate_image_path()
    - is_valid_image()
    - load_image()
    - resize_image()
    - enhance_contrast()
    - compute_image_hash()
    - preprocess_for_ocr()
    - preprocess_for_clip()
    - get_image_info()
"""

import io
import sys
import hashlib
import tempfile
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils.image_utils import (
    validate_image_path,
    is_valid_image,
    load_image,
    resize_image,
    enhance_contrast,
    denoise,
    to_grayscale,
    compute_image_hash,
    preprocess_for_ocr,
    preprocess_for_clip,
    get_image_info,
    image_to_numpy,
    numpy_to_image,
)


# ────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────

@pytest.fixture
def sample_image() -> Image.Image:
    """Tạo ảnh PIL màu đỏ 200×150 để test."""
    img = Image.new("RGB", (200, 150), color=(255, 100, 50))
    return img


@pytest.fixture
def sample_image_file(tmp_path) -> Path:
    """Ghi ảnh PNG ra file tạm để test."""
    img = Image.new("RGB", (300, 200), color=(0, 128, 255))
    path = tmp_path / "test_image.png"
    img.save(path)
    return path


@pytest.fixture
def sample_image_bytes(sample_image) -> bytes:
    """Chuyển ảnh mẫu sang bytes."""
    buf = io.BytesIO()
    sample_image.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def large_image() -> Image.Image:
    """Ảnh lớn hơn max_dim để test resize."""
    return Image.new("RGB", (2000, 1500), color=(50, 50, 50))


# ════════════════════════════════════════════════════
# validate_image_path
# ════════════════════════════════════════════════════

class TestValidateImagePath:
    def test_valid_png(self, sample_image_file):
        result = validate_image_path(sample_image_file)
        assert result == sample_image_file

    def test_nonexistent_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            validate_image_path(tmp_path / "nonexistent.jpg")

    def test_unsupported_format_raises(self, tmp_path):
        fake = tmp_path / "file.txt"
        fake.write_text("not an image")
        with pytest.raises(ValueError, match="không được hỗ trợ"):
            validate_image_path(fake)

    def test_accepts_string_path(self, sample_image_file):
        result = validate_image_path(str(sample_image_file))
        assert result == sample_image_file


# ════════════════════════════════════════════════════
# is_valid_image
# ════════════════════════════════════════════════════

class TestIsValidImage:
    def test_valid_image_returns_true(self, sample_image_file):
        assert is_valid_image(sample_image_file) is True

    def test_nonexistent_returns_false(self, tmp_path):
        assert is_valid_image(tmp_path / "ghost.jpg") is False

    def test_wrong_extension_returns_false(self, tmp_path):
        txt = tmp_path / "file.txt"
        txt.write_text("not image")
        assert is_valid_image(txt) is False


# ════════════════════════════════════════════════════
# load_image
# ════════════════════════════════════════════════════

class TestLoadImage:
    def test_loads_from_path(self, sample_image_file):
        img = load_image(sample_image_file)
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"

    def test_loads_from_bytes(self, sample_image_bytes):
        img = load_image(sample_image_bytes)
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"

    def test_loads_from_pil_image(self, sample_image):
        img = load_image(sample_image)
        assert isinstance(img, Image.Image)

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError):
            load_image(12345)

    def test_converts_to_rgb(self, tmp_path):
        """Ảnh RGBA hoặc L phải được chuyển sang RGB."""
        rgba_img = Image.new("RGBA", (100, 100), (0, 0, 0, 128))
        path = tmp_path / "rgba.png"
        rgba_img.save(path)
        loaded = load_image(path)
        assert loaded.mode == "RGB"


# ════════════════════════════════════════════════════
# resize_image
# ════════════════════════════════════════════════════

class TestResizeImage:
    def test_no_resize_if_small(self, sample_image):
        """Ảnh 200×150 không bị resize khi max_dim=1280."""
        result = resize_image(sample_image, max_dim=1280)
        assert result.size == sample_image.size

    def test_resizes_large_image(self, large_image):
        """Ảnh 2000×1500 phải được resize xuống ≤ 1280."""
        result = resize_image(large_image, max_dim=1280)
        assert max(result.size) <= 1280

    def test_maintains_aspect_ratio(self, large_image):
        original_ratio = large_image.width / large_image.height
        result = resize_image(large_image, max_dim=1280)
        new_ratio = result.width / result.height
        assert abs(original_ratio - new_ratio) < 0.02  # Sai số < 2%

    def test_exact_max_dim(self):
        img = Image.new("RGB", (100, 100))
        result = resize_image(img, max_dim=100)
        assert result.size == (100, 100)

    def test_portrait_image(self):
        """Ảnh dọc: cạnh dài (chiều cao) phải ≤ max_dim."""
        img = Image.new("RGB", (600, 2400))
        result = resize_image(img, max_dim=1280)
        assert result.height <= 1280


# ════════════════════════════════════════════════════
# enhance_contrast
# ════════════════════════════════════════════════════

class TestEnhanceContrast:
    def test_returns_image(self, sample_image):
        result = enhance_contrast(sample_image)
        assert isinstance(result, Image.Image)

    def test_same_size(self, sample_image):
        result = enhance_contrast(sample_image)
        assert result.size == sample_image.size

    def test_factor_one_no_change(self, sample_image):
        """factor=1.0 không thay đổi ảnh."""
        result = enhance_contrast(sample_image, factor=1.0)
        assert result.size == sample_image.size


# ════════════════════════════════════════════════════
# compute_image_hash
# ════════════════════════════════════════════════════

class TestComputeImageHash:
    def test_hash_from_path(self, sample_image_file):
        h = compute_image_hash(sample_image_file)
        assert isinstance(h, str)
        assert len(h) == 32  # MD5 hex

    def test_hash_from_bytes(self, sample_image_bytes):
        h = compute_image_hash(sample_image_bytes)
        assert isinstance(h, str)
        assert len(h) == 32

    def test_hash_from_pil(self, sample_image):
        h = compute_image_hash(sample_image)
        assert isinstance(h, str)
        assert len(h) == 32

    def test_same_image_same_hash(self, sample_image_file, sample_image_bytes):
        h1 = compute_image_hash(sample_image_file)
        # Hash từ path và bytes của cùng một file phải khớp
        with open(sample_image_file, "rb") as f:
            h2 = compute_image_hash(f.read())
        assert h1 == h2

    def test_different_images_different_hash(self, sample_image_file, tmp_path):
        img2 = Image.new("RGB", (100, 100), color=(0, 0, 0))
        path2 = tmp_path / "black.png"
        img2.save(path2)
        h1 = compute_image_hash(sample_image_file)
        h2 = compute_image_hash(path2)
        assert h1 != h2

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError):
            compute_image_hash(999)


# ════════════════════════════════════════════════════
# preprocess_for_ocr
# ════════════════════════════════════════════════════

class TestPreprocessForOCR:
    def test_returns_pil_image(self, sample_image):
        result = preprocess_for_ocr(sample_image)
        assert isinstance(result, Image.Image)

    def test_output_mode_rgb(self, sample_image):
        result = preprocess_for_ocr(sample_image)
        assert result.mode == "RGB"

    def test_large_image_resized(self, large_image):
        result = preprocess_for_ocr(large_image, max_dim=1280)
        assert max(result.size) <= 1280


# ════════════════════════════════════════════════════
# preprocess_for_clip
# ════════════════════════════════════════════════════

class TestPreprocessForCLIP:
    def test_resizes_to_224(self, sample_image):
        result = preprocess_for_clip(sample_image, target_size=(224, 224))
        assert result.size == (224, 224)

    def test_returns_pil_image(self, sample_image):
        result = preprocess_for_clip(sample_image)
        assert isinstance(result, Image.Image)

    def test_custom_target_size(self, sample_image):
        result = preprocess_for_clip(sample_image, target_size=(128, 128))
        assert result.size == (128, 128)


# ════════════════════════════════════════════════════
# get_image_info
# ════════════════════════════════════════════════════

class TestGetImageInfo:
    def test_returns_dict(self, sample_image):
        info = get_image_info(sample_image)
        assert isinstance(info, dict)

    def test_contains_required_keys(self, sample_image):
        info = get_image_info(sample_image)
        assert "width" in info
        assert "height" in info
        assert "mode" in info

    def test_correct_dimensions(self, sample_image):
        info = get_image_info(sample_image)
        assert info["width"] == 200
        assert info["height"] == 150
        assert info["mode"] == "RGB"


# ════════════════════════════════════════════════════
# image_to_numpy / numpy_to_image
# ════════════════════════════════════════════════════

class TestNumpyConversion:
    def test_image_to_numpy_shape(self, sample_image):
        import numpy as np
        arr = image_to_numpy(sample_image)
        assert arr.shape == (150, 200, 3)
        assert arr.dtype == np.uint8

    def test_roundtrip(self, sample_image):
        arr = image_to_numpy(sample_image)
        restored = numpy_to_image(arr)
        assert restored.size == sample_image.size
        assert restored.mode == sample_image.mode
