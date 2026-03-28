"""
src/cv/food_classifier.py
Module Computer Vision: Nhận diện món ăn bằng CLIP Zero-Shot.

Pipeline:
    load_image → preprocess_for_clip → CLIP encode → cosine similarity → top-K → enrich_tags → JSON
"""

from pathlib import Path
from typing import Optional
from loguru import logger

from utils.image_utils import load_image, preprocess_for_clip, compute_image_hash


# ────────────────────────────────────────────────────
# Danh sách món ăn Việt Nam (Food Database tĩnh)
# ────────────────────────────────────────────────────

DEFAULT_FOOD_LABELS = [
    "Pho bo",          # Phở bò
    "Bun bo Hue",      # Bún bò Huế
    "Banh mi",         # Bánh mì
    "Com tam",         # Cơm tấm
    "Goi cuon",        # Gỏi cuốn
    "Ca phe sua da",   # Cà phê sữa đá
    "Bun rieu",        # Bún riêu
    "Che",             # Chè
    "Banh xeo",        # Bánh xèo
    "Hu tieu",         # Hủ tiếu
    "Mi quang",        # Mì Quảng
    "Cao lau",         # Cao lầu
    "Banh cuon",       # Bánh cuốn
    "Nem ran",         # Nem rán
    "Lau",             # Lẩu
]

# Tags nguyên liệu theo nhãn món
INGREDIENT_TAGS: dict[str, list[str]] = {
    "Pho bo":        ["beef", "noodle", "broth", "herbs"],
    "Bun bo Hue":    ["beef", "noodle", "spicy", "lemongrass"],
    "Banh mi":       ["bread", "pork", "vegetables", "sauce"],
    "Com tam":       ["rice", "pork", "egg", "grilled"],
    "Goi cuon":      ["shrimp", "pork", "rice paper", "herbs"],
    "Ca phe sua da": ["coffee", "condensed milk", "ice"],
    "Bun rieu":      ["crab", "tofu", "noodle", "tomato"],
    "Che":           ["dessert", "sweet", "coconut"],
    "Banh xeo":      ["crepe", "shrimp", "pork", "bean sprouts"],
    "Hu tieu":       ["noodle", "pork", "broth", "seafood"],
    "Mi quang":      ["noodle", "turmeric", "pork", "shrimp"],
    "Cao lau":       ["noodle", "pork", "herbs", "Hoi An"],
    "Banh cuon":     ["rice roll", "pork", "mushroom", "steamed"],
    "Nem ran":       ["fried", "pork", "vegetables", "crispy"],
    "Lau":           ["hotpot", "broth", "vegetables", "meat"],
}

# Ánh xạ nhãn → danh mục ẩm thực
FOOD_CATEGORIES: dict[str, str] = {
    "Pho bo":        "Soup",
    "Bun bo Hue":    "Soup",
    "Banh mi":       "Sandwich",
    "Com tam":       "Rice",
    "Goi cuon":      "Appetizer",
    "Ca phe sua da": "Drink",
    "Bun rieu":      "Soup",
    "Che":           "Dessert",
    "Banh xeo":      "Crepe",
    "Hu tieu":       "Noodle",
    "Mi quang":      "Noodle",
    "Cao lau":       "Noodle",
    "Banh cuon":     "Dumpling",
    "Nem ran":       "Appetizer",
    "Lau":           "Hotpot",
}


class FoodClassifier:
    """
    Wrapper cho CLIP Zero-Shot với danh sách món ăn Việt Nam.

    Ví dụ sử dụng:
        clf = FoodClassifier(device="cpu")
        result = clf.classify("path/to/food.jpg")
        # [{"label": "Pho bo", "confidence": 0.92, "category": "Soup", ...}]
    """

    def __init__(
        self,
        food_labels: list[str] = None,
        device: str = "cpu",
        confidence_threshold: float = 0.5,
        top_k: int = 3,
        cache=None,
    ):
        self.food_labels = food_labels or DEFAULT_FOOD_LABELS
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.top_k = top_k
        self.cache = cache
        self._model = None
        self._preprocess_fn = None

    def _get_model(self):
        """Lazy-load CLIP model."""
        if self._model is None:
            try:
                import clip
                import torch
                device = self.device
                if device == "cuda" and not torch.cuda.is_available():
                    logger.warning("CUDA không khả dụng. Dùng CPU.")
                    device = "cpu"
                self._model, self._preprocess_fn = clip.load("ViT-B/32", device=device)
                self.device = device
                logger.info(f"CLIP model đã tải | device={device}")
            except ImportError:
                raise ImportError(
                    "clip chưa được cài. Chạy:\n"
                    "pip install git+https://github.com/openai/CLIP.git"
                )
        return self._model, self._preprocess_fn

    # ─── Core Methods ────────────────────────────────────────

    def classify(
        self,
        image_source,
        threshold: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """
        Phân loại ảnh món ăn bằng CLIP Zero-Shot.

        Tham số:
            image_source: đường dẫn, bytes, hoặc PIL.Image
            threshold: Ngưỡng confidence tối thiểu (mặc định: 0.5)
            top_k: Số nhãn trả về (mặc định: 3)

        Trả về:
            list[dict]: [{"label": ..., "confidence": ..., "category": ..., "tags": [...]}]
        """
        import torch

        threshold = threshold or self.confidence_threshold
        top_k = top_k or self.top_k

        # Kiểm tra cache
        cache_key = f"cv:{compute_image_hash(image_source)}"
        if self.cache and self.cache.exists(cache_key):
            logger.info(f"Cache HIT: {cache_key}")
            return self.cache.get(cache_key)

        # Tải model và ảnh
        model, preprocess_fn = self._get_model()
        img = load_image(image_source)
        img = preprocess_for_clip(img)
        img_tensor = preprocess_fn(img).unsqueeze(0).to(self.device)

        # Tạo text prompts
        prompts = [f"a Vietnamese food dish called {label}" for label in self.food_labels]

        import clip
        tokens = clip.tokenize(prompts).to(self.device)

        # Encode và tính similarity
        with torch.no_grad():
            img_features = model.encode_image(img_tensor)
            text_features = model.encode_text(tokens)
            similarity = (img_features @ text_features.T).softmax(dim=-1)

        scores, indices = similarity[0].topk(min(top_k, len(self.food_labels)))

        # Xây dựng kết quả
        results = []
        for score, idx in zip(scores.tolist(), indices.tolist()):
            if score < threshold:
                continue
            label = self.food_labels[idx]
            results.append({
                "label": label,
                "confidence": round(score, 3),
                "category": FOOD_CATEGORIES.get(label, "Unknown"),
                "tags": INGREDIENT_TAGS.get(label, []),
            })

        # Lưu cache
        if self.cache:
            self.cache.set(cache_key, results)

        logger.info(f"CV phân loại xong: {len(results)} nhãn vượt ngưỡng {threshold}")
        return results

    def is_food_image(self, image_source, threshold: float = 0.4) -> bool:
        """
        Kiểm tra ảnh có phải là ảnh đồ ăn không.
        Dùng trong pipeline Integrated để phân loại input.
        """
        results = self.classify(image_source, threshold=threshold, top_k=1)
        return len(results) > 0
