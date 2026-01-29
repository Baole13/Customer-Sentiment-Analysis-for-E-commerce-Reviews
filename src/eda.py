import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/processed/tiki_clean.csv")

print("Tổng số mẫu:", len(df))
print(df.head())

label_map = {0: "Negative", 1: "Positive", 2: "Neutral"}
df["label_name"] = df["label"].map(label_map)

print(df["label_name"].value_counts())


df["label_name"].value_counts().plot(
    kind="bar",
    title="Phân bố nhãn cảm xúc",
    xlabel="Sentiment",
    ylabel="Số lượng"
)
plt.show()


df["text_length"] = df["clean_comment"].apply(lambda x: len(x.split()))

print(df["text_length"].describe())
