
# PhoBERT Sentiment Analysis

## Mục lục
- [Giới thiệu](#giới-thiệu)
- [Luồng hoạt động](#luồng-hoạt-động)
- [Cài đặt & Yêu cầu](#cài-đặt--yêu-cầu)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Hướng dẫn sử dụng](#hướng-dẫn-sử-dụng)
	- [Huấn luyện mô hình](#huấn-luyện-mô-hình)
	- [Dự đoán nhanh](#dự-đoán-nhanh)
	- [API FastAPI](#api-fastapi)
	- [Giao diện Streamlit](#giao-diện-streamlit)
	- [Pipeline inference](#pipeline-inference)
- [Đóng góp](#đóng-góp)
- [License](#license)

---

## Giới thiệu
Dự án phân loại cảm xúc bình luận sản phẩm sử dụng PhoBERT (vinai/phobert-base) cho tiếng Việt. Hỗ trợ phân loại nhị phân:
- **Positive** (4-5 sao)
- **Negative** (1-3 sao)

## Luồng hoạt động
1. **Tiền xử lý & Chuẩn bị dữ liệu:** Làm sạch, chuyển đổi nhãn, tách train/test.
2. **Huấn luyện PhoBERT:** Train với class_weight để giải quyết mất cân bằng, lưu checkpoint tốt nhất.
3. **Dự đoán & Triển khai:** Dự đoán nhanh bằng script, API hoặc giao diện, dễ dàng tích hợp hệ thống lớn hơn.

![](docs/flow.png)

## Cài đặt & Yêu cầu
```bash
pip install torch transformers fastapi uvicorn streamlit pandas
```


## Cấu trúc thư mục
```text
├── data/                  # Dữ liệu thô & đã xử lý
├── models/                # Lưu model truyền thống (nếu có)
├── results_phobert/       # Checkpoint PhoBERT đã huấn luyện
├── src/
│   ├── api/                   # Mã nguồn API
│   ├── ui/                    # Giao diện người dùng
│   ├── pipeline/              # Pipeline inference
│   ├── data_processing/       # Tiền xử lý, chuẩn bị dữ liệu
│   ├── training/              # Huấn luyện mô hình
│   ├── inference/             # Dự đoán
│   ├── utils/                 # Tiện ích chung
│   ├── ...
├── notebooks/             # Notebook phân tích, thử nghiệm
├── scripts/               # Script tiện ích, chạy nhanh
├── tests/                 # Unit test, integration test
├── configs/               # Cấu hình dự án
├── docs/                  # Tài liệu, hình minh họa
├── .github/workflows/     # CI/CD pipeline
├── .gitignore
├── README.md
└── ...
```

## Hướng dẫn sử dụng

### Huấn luyện mô hình
```bash
python src/train_phobert.py
```

### Dự đoán nhanh
- 1 câu:
```bash
python src/predict_phobert.py "Câu cần dự đoán"
```
- Nhiều câu (CSV):
```bash
python src/predict_phobert.py input.csv output.csv
```

### API FastAPI
```bash
uvicorn src.api_phobert:app --reload
```
- Truy cập docs API: http://127.0.0.1:8000/docs
- Gửi POST request tới `/predict` với JSON:
```json
{"text": "Sản phẩm rất tốt!"}
```

### Giao diện Streamlit
```bash
streamlit run src/streamlit_demo.py
```
- Giao diện web sẽ mở ra, nhập câu cần dự đoán và nhấn "Dự đoán" để xem kết quả.

### Pipeline inference
```python
from src.inference_pipeline import PhoBERTSentimentPipeline
pipe = PhoBERTSentimentPipeline()
print(pipe.predict('Sản phẩm rất tốt!'))
```


