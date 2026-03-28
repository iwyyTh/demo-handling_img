"""
utils/text_utils.py
Các hàm tiện ích xử lý văn bản (OCR post-processing, parse menu).
"""

import re
import unicodedata
from typing import Optional


# ────────────────────────────────────────────────────
# Unicode / Text Normalization
# ────────────────────────────────────────────────────

def normalize_unicode(text: str) -> str:
    """
    Chuẩn hóa Unicode NFC để thống nhất biểu diễn tiếng Việt.
    Ví dụ: 'Pho\u0309' → 'Phở' (dạng tổ hợp → dạng có sẵn).
    """
    return unicodedata.normalize("NFC", text.strip())


def clean_text(text: str) -> str:
    """Loại bỏ ký tự đặc biệt không mong muốn, giữ chữ cái và số."""
    text = normalize_unicode(text)
    # Giữ lại chữ cái, số, khoảng trắng, dấu phẩy, dấu chấm, gạch ngang
    text = re.sub(r"[^\w\s.,\-đĐàáạảãăắặẳẵâấậẩẫèéẹẻẽêếệểễìíịỉĩòóọỏõôốộổỗơớợởỡùúụủũưứựửữỳýỵỷỹ]", "", text)
    return text.strip()


# ────────────────────────────────────────────────────
# Price Parsing
# ────────────────────────────────────────────────────

PRICE_PATTERNS = [
    r"(\d{1,3}(?:[.,]\d{3})*)\s*(?:đ|đồng|VND|vnd|k|K|nghìn)",
    r"(\d{1,3}(?:[.,]\d{3})+)",     # Số có dấu phân tách hàng nghìn
    r"(\d{4,7})",                    # Số thuần (≥ 4 chữ số)
]

PRICE_UNIT_MAP = {
    "k": 1_000,
    "K": 1_000,
    "nghìn": 1_000,
}


def extract_price(text: str) -> Optional[str]:
    """
    Trích xuất giá tiền từ chuỗi văn bản OCR.
    Trả về chuỗi đã chuẩn hóa hoặc None nếu không tìm thấy.

    Ví dụ:
        "Phở bò 65.000đ" → "65.000đ"
        "Bánh mì 25k"    → "25.000đ"
    """
    for pattern in PRICE_PATTERNS:
        m = re.search(pattern, text)
        if m:
            raw_price = m.group(0).strip()
            # Chuẩn hóa k/K → 000
            for unit, multiplier in PRICE_UNIT_MAP.items():
                if raw_price.endswith(unit):
                    num = re.sub(r"[^\d]", "", raw_price[: -len(unit)])
                    return f"{int(num) * multiplier:,}đ".replace(",", ".")
            return raw_price
    return None


def extract_dish_name(text: str) -> str:
    """
    Tách tên món ăn từ chuỗi OCR (loại bỏ phần giá tiền nếu có).

    Ví dụ:
        "Phở bò 65.000đ" → "Phở bò"
    """
    # Loại bỏ giá tiền và ký tự số cuối dòng
    name = re.sub(
        r"\s*\d{1,3}(?:[.,]\d{3})*\s*(?:đ|đồng|VND|vnd|k|K|nghìn)?\s*$",
        "",
        text,
    ).strip()
    return normalize_unicode(name) if name else normalize_unicode(text)


# ────────────────────────────────────────────────────
# Menu Parsing
# ────────────────────────────────────────────────────

def parse_menu_items(
    ocr_results: list[tuple],
    confidence_threshold: float = 0.7,
) -> list[dict]:
    """
    Chuyển kết quả thô từ EasyOCR thành danh sách menu có cấu trúc.

    Tham số:
        ocr_results: list của (bbox, text, confidence) từ EasyOCR
        confidence_threshold: Ngưỡng lọc kết quả kém tin cậy

    Trả về:
        list[dict]: Danh sách {"name": ..., "price": ..., "confidence": ...}
    """
    items = []
    for entry in ocr_results:
        if len(entry) < 3:
            continue
        bbox, text, confidence = entry[0], entry[1], entry[2]

        if confidence < confidence_threshold:
            continue

        text = normalize_unicode(str(text))
        if not text:
            continue

        price = extract_price(text)
        name = extract_dish_name(text)

        items.append(
            {
                "name": name,
                "price": price,
                "confidence": round(float(confidence), 3),
                "raw_text": text,
            }
        )
    return items


# ────────────────────────────────────────────────────
# Language Detection (đơn giản)
# ────────────────────────────────────────────────────

VIETNAMESE_CHARS = set("àáạảãăắặẳẵâấậẩẫèéẹẻẽêếệểễìíịỉĩòóọỏõôốộổỗơớợởỡùúụủũưứựửữỳýỵỷỹđ")


def is_vietnamese(text: str) -> bool:
    """Kiểm tra văn bản có chứa ký tự tiếng Việt hay không."""
    lowered = text.lower()
    return any(c in VIETNAMESE_CHARS for c in lowered)


def detect_language_hint(text: str) -> str:
    """
    Phát hiện ngôn ngữ gợi ý (đơn giản, không dùng ML).
    Trả về: 'vi', 'en', hoặc 'unknown'.
    """
    if is_vietnamese(text):
        return "vi"
    if re.search(r"[a-zA-Z]", text):
        return "en"
    return "unknown"
