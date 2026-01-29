import pandas as pd

df = pd.read_csv("data/processed/tgdd_clean.csv")

texts = df["clean_comment"].tolist()
labels = df["label"].tolist()

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=5
)

X_tfidf = tfidf.fit_transform(texts)

print("TF-IDF shape:", X_tfidf.shape)

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y = le.fit_transform(labels)

print(le.classes_)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

tokenizer = Tokenizer(num_words=30000, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

X_seq = pad_sequences(
    sequences,
    maxlen=100,
    padding="post",
    truncating="post"
)

print("Sequence shape:", X_seq.shape)

import pickle

with open("data/processed/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

from transformers import AutoTokenizer

phobert_tokenizer = AutoTokenizer.from_pretrained(
    "vinai/phobert-base",
    use_fast=False
)

encoded = phobert_tokenizer(
    texts[:5],
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

print(encoded)

import joblib

joblib.dump(tfidf, "data/processed/tfidf_vectorizer.pkl")
joblib.dump(le, "data/processed/label_encoder.pkl")
