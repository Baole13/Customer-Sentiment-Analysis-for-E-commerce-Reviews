import re
import pandas as pd

def clean_text(text: str) -> str:
    if pd.isna(text):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+", "", text)       
    text = re.sub(r"\d+", "", text)            
    text = re.sub(r"[^\w\s]", "", text)        
    text = re.sub(r"\s+", " ", text).strip()   

    return text

def rating_to_label(rating: int) -> str:

    try:
        rating = int(rating)
    except:
        return None

    if rating >= 4:
        return "positive"
    elif rating == 3:
        return "neutral"
    else:
        return "negative"

def dataset_overview(df: pd.DataFrame):

    print("Tổng số dòng:", len(df))
    print("\n Phân bố nhãn:")
    print(df["label"].value_counts())

    print("\nVí dụ dữ liệu:")
    for i in range(3):
        print("-" * 40)
        print("RAW  :", df.iloc[i]["comment"])
        print("CLEAN:", df.iloc[i]["clean_comment"])
