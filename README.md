# 🍜 Smart Tourism — Module Xử Lý Hình Ảnh

> **Môn học:** CTT009 — Tư Duy Tính Toán  
> **Module:** Xử lý hình ảnh (Image Handling) cho Hệ thống Du lịch thông minh  
> **Chức năng:** Nhận diện Menu & Món ăn từ ảnh → Văn bản / JSON

---

## 📁 Cấu Trúc Repository

```
image_processing_system/
│
├── main.py                          # Điểm khởi động CLI chính
├── requirements.txt                 # Thư viện đầy đủ (production)
├── requirements-test.txt            # Thư viện nhẹ (chỉ test)
├── pytest.ini                       # Cấu hình Pytest
├── setup.py                         # Package setup
├── .env.example                     # Mẫu biến môi trường
│
├── config/
│   ├── __init__.py
│   └── settings.py                  # Cấu hình tập trung (Pydantic)
│
├── src/
│   ├── __init__.py
│   ├── ocr/
│   │   ├── __init__.py
│   │   └── ocr_engine.py            # Pipeline OCR (EasyOCR)
│   ├── cv/
│   │   ├── __init__.py
│   │   └── food_classifier.py       # Pipeline CV (CLIP Zero-Shot)
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── integrated_pipeline.py   # Pipeline tích hợp OCR + CV
│   ├── cache/
│   │   ├── __init__.py
│   │   └── cache_manager.py         # Cache Diskcache / Redis
│   └── database/
│       └── __init__.py
│
├── utils/
│   ├── __init__.py
│   ├── image_utils.py               # Tiện ích xử lý ảnh (PIL)
│   └── text_utils.py                # Tiện ích xử lý văn bản OCR
│
├── tests/
│   ├── conftest.py                  # Shared fixtures & markers
│   ├── unit/
│   │   ├── test_text_utils.py       # 40+ test cases cho text_utils
│   │   ├── test_image_utils.py      # 35+ test cases cho image_utils
│   │   └── test_cache_manager.py    # 25+ test cases cho cache
│   └── integration/
│       ├── test_ocr_pipeline.py     # 8 kịch bản theo bảng báo cáo
│       ├── test_cv_pipeline.py      # Test CLIP + tag enrichment
│       └── test_integrated_pipeline.py  # Test IntegratedPipeline
│
├── scripts/
│   └── (scripts tiện ích)
├── docs/
└── logs/
```

---

## ⚙️ Thiết Lập Môi Trường

### Bước 1 — Tạo Virtual Environment

```bash
# Tạo venv (Python 3.10+)
python -m venv .venv

# Kích hoạt (Linux / macOS)
source .venv/bin/activate

# Kích hoạt (Windows)
.venv\Scripts\activate
```

### Bước 2 — Cài thư viện

```bash
# Cài đặt đầy đủ (production + AI models)
pip install -r requirements.txt

# HOẶC: cài nhẹ chỉ để chạy tests (không cần GPU / download model)
pip install -r requirements-test.txt

# Cài CLIP (từ GitHub)
pip install git+https://github.com/openai/CLIP.git
```

### Bước 3 — Cấu hình biến môi trường

```bash
cp .env.example .env
# Chỉnh sửa .env theo môi trường của bạn
```

### Bước 4 — Cài package nội bộ (cho import đúng)

```bash
pip install -e .
```

---

## 🚀 Chạy Ứng Dụng

### Pipeline OCR (Nhận diện văn bản menu)

```bash
python main.py --mode ocr --image path/to/menu.jpg
```

**Kết quả mẫu:**

```json
{
  "mode": "ocr",
  "count": 3,
  "items": [
    { "name": "Phở bò", "price": "65.000đ", "confidence": 0.921 },
    { "name": "Bún bò Huế", "price": "55.000đ", "confidence": 0.883 },
    { "name": "Bánh mì", "price": "25.000đ", "confidence": 0.91 }
  ]
}
```

### Pipeline Computer Vision (Nhận diện món ăn)

```bash
python main.py --mode cv --image path/to/food.jpg
```

**Kết quả mẫu:**

```json
{
  "mode": "cv",
  "count": 2,
  "items": [
    {
      "label": "Pho bo",
      "confidence": 0.923,
      "category": "Soup",
      "tags": ["beef", "noodle", "broth"]
    },
    {
      "label": "Bun bo Hue",
      "confidence": 0.541,
      "category": "Soup",
      "tags": ["beef", "spicy"]
    }
  ]
}
```

### Pipeline Tích Hợp (Tự động phát hiện)

```bash
python main.py --mode auto --image path/to/any.jpg
```

### Lưu kết quả ra file

```bash
python main.py --mode ocr --image menu.jpg --output result.json
```

### Khởi động REST API

```bash
python main.py --serve
# Truy cập: http://localhost:8000/docs
```

---

## 🧪 Chạy Tests

### Chạy toàn bộ test suite

```bash
pytest
```

### Chạy theo nhóm

```bash
# Chỉ unit tests (nhanh, không cần AI model)
pytest tests/unit/ -v

# Chỉ integration tests
pytest tests/integration/ -v

# Một file cụ thể
pytest tests/unit/test_text_utils.py -v

# Một test class cụ thể
pytest tests/unit/test_text_utils.py::TestExtractPrice -v

# Một test case cụ thể
pytest tests/unit/test_text_utils.py::TestExtractPrice::test_no_price_returns_none -v
```

### Chạy với báo cáo coverage

```bash
pytest --cov=src --cov=utils --cov-report=term-missing

# Tạo báo cáo HTML
pytest --cov=src --cov=utils --cov-report=html:reports/coverage_html
# Mở: reports/coverage_html/index.html
```

### Bỏ qua tests chậm (cần GPU/model)

```bash
pytest -m "not slow and not gpu"
```

### Chạy nhanh không có coverage

```bash
pytest tests/unit/ --no-cov -q
```

---

## 🗺️ Kiến Trúc Pipeline

```
Ảnh đầu vào (menu / món ăn)
         │
         ▼
┌─────────────────────┐
│  IntegratedPipeline │ ← Phân loại tự động
│  (auto-detect mode) │
└──────┬──────┬───────┘
       │      │
   has_text  has_food
       │      │
  ┌────▼──┐ ┌─▼────────────┐
  │  OCR  │ │    CV         │
  │Engine │ │  Classifier   │
  └────┬──┘ └─┬────────────┘
       │      │
       ▼      ▼
    EasyOCR  CLIP Zero-Shot
    (vi, en) (ViT-B/32)
       │      │
       ▼      ▼
   parse_menu enrich_tags
       │      │
       └──────┘
            │
     ┌──────▼──────┐
     │ CacheManager│  ← Diskcache / Redis
     └──────┬──────┘
            │
            ▼
      JSON Output
```

---

## 📊 Bảng Kiểm Thử (Test Coverage)

| Kịch bản                       | Module Test                                   | Status |
| ------------------------------ | --------------------------------------------- | ------ |
| TC-01: Ảnh menu rõ nét ≥ 90%   | `test_ocr_pipeline::TestTC01`                 | ✅     |
| TC-02: Lọc confidence thấp     | `test_ocr_pipeline::TestTC02`                 | ✅     |
| TC-03: Cache HIT < 50ms        | `test_ocr_pipeline::TestTC03`                 | ✅     |
| TC-04: Input không hợp lệ      | `test_ocr_pipeline::TestTC04`                 | ✅     |
| TC-05: Tất cả dưới ngưỡng → [] | `test_ocr_pipeline::TestTC02`                 | ✅     |
| TC-06: Đa ngôn ngữ             | `test_ocr_pipeline::TestTC06`                 | ✅     |
| TC-07: Ảnh chỉ số/giá          | `test_ocr_pipeline::TestTC07`                 | ✅     |
| CV: Tag enrichment             | `test_cv_pipeline::TestEnrichment`            | ✅     |
| CV: Non-food → empty           | `test_cv_pipeline::TestFoodClassifier`        | ✅     |
| Pipeline: auto-detect mode     | `test_integrated_pipeline::TestModeDetection` | ✅     |
| Pipeline: parallel both        | `test_integrated_pipeline::TestBothMode`      | ✅     |
| Pipeline: error capture        | `test_integrated_pipeline::TestErrorHandling` | ✅     |

---

## 🔧 Công Nghệ Sử Dụng

| Thành phần      | Công nghệ             | Lý do                                            |
| --------------- | --------------------- | ------------------------------------------------ |
| OCR             | EasyOCR               | Hỗ trợ tiếng Việt, pip install, output bbox+conf |
| Computer Vision | CLIP Zero-Shot        | Không cần training, JSON label+score             |
| Embedding       | sentence-transformers | Tìm kiếm ngữ nghĩa cho VectorDB                  |
| Cache (dev)     | Diskcache             | Không cần server, phù hợp prototype              |
| Cache (prod)    | Redis                 | Multi-process, tốc độ cao                        |
| Database (dev)  | SQLite                | Không cần cài đặt                                |
| Database (prod) | PostgreSQL + pgvector | Tìm kiếm ngữ nghĩa                               |
| Testing         | Pytest + pytest-cov   | Coverage report, fixtures mạnh                   |
| API             | FastAPI               | Auto docs, async, type hints                     |

---

## 📚 Tài Liệu Tham Khảo

- [EasyOCR Documentation](https://github.com/JaidedAI/EasyOCR)
- [CLIP: Connecting Text and Images — OpenAI](https://openai.com/blog/clip)
- [sentence-transformers — Hugging Face](https://www.sbert.net)
- [Diskcache Documentation](http://www.grantjenks.com/docs/diskcache)
- [PostgreSQL Documentation](https://www.postgresql.org/docs)
