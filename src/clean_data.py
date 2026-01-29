import os
import re
import pandas as pd

# =====================
# PATH SETUP
# =====================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "tiki_sentiment_dataset.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

OUTPUT_PATH = os.path.join(PROCESSED_DIR, "tiki_clean.csv")

# =====================
# TEXT CLEAN FUNCTIONS
# =====================

def remove_emoji(text):
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "]+",
        flags=re.UNICODE
    )
    return emoji_pattern.sub("", text)


def clean_text(text):
    text = str(text).lower()

    text = remove_emoji(text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove special characters (giữ tiếng Việt)
    text = re.sub(r"[^\w\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễ"
                  r"ìíịỉĩòóọỏõôồốộổỗơờớợởỡ"
                  r"ùúụủũưừứựửữỳýỵỷỹđ]", " ", text)

    # Normalize spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# =====================
# LOAD DATA
# =====================
df = pd.read_csv(RAW_PATH)

print("📥 Raw samples:", len(df))

# Drop NA
df = df.dropna(subset=["comment", "label"])

# Clean text
df["clean_comment"] = df["comment"].apply(clean_text)

# Remove empty after cleaning
df = df[df["clean_comment"].str.len() > 5]

# =====================
# SAVE
# =====================
df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

print("✅ Clean xong!")
print("📦 Final samples:", len(df))
print("📁 Saved to:", OUTPUT_PATH)
print(df[["comment", "clean_comment", "label"]].head())
