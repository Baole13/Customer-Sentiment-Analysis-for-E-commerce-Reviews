import requests
import pandas as pd
import time
import random

PRODUCTS = [
    {"id": 187140722, "name": "Tâm Lý Học Về Tiền", "category": "Sách"},
    {"id": 74021317, "name": "Đắc Nhân Tâm", "category": "Sách"},
    {"id": 272654346, "name": "iPhone 15 Pro Max", "category": "Điện tử"},
    {"id": 194463448, "name": "Nồi chiên không dầu", "category": "Gia dụng"},
    {"id": 115041496, "name": "Máy lọc không khí", "category": "Gia dụng"},
]

BASE_URL = "https://tiki.vn/api/v2/reviews"

HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json"
}

all_data = []

for product in PRODUCTS:
    print(f"\nCrawling: {product['name']}")
    page = 1

    while True:
        params = {
            "product_id": product["id"],
            "page": page,
            "limit": 20
        }

        r = requests.get(BASE_URL, params=params, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            break

        reviews = r.json().get("data", [])
        if not reviews:
            break

        for item in reviews:
            comment = item.get("content", "").strip()
            rating = item.get("rating")

            if not comment or rating == 3:
                continue

            label = 1 if rating >= 4 else 0

            all_data.append({
                "product_id": product["id"],
                "product_name": product["name"],
                "category": product["category"],
                "rating": rating,
                "comment": comment.replace("\n", " "),
                "label": label,
                "source": "tiki"
            })

        page += 1
        time.sleep(random.uniform(0.4, 0.8))

df = pd.DataFrame(all_data)
df.drop_duplicates(subset=["comment"], inplace=True)

df.to_csv("tiki_sentiment_dataset.csv", index=False, encoding="utf-8-sig")

print("\n HOÀN TẤT")
print("Tổng số mẫu:", len(df))
print(df["label"].value_counts())
