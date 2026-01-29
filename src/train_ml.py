import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/processed/tiki_clean.csv")

X = df["clean_comment"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train:", len(X_train))
print("Test:", len(X_test))

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=20000
)

X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)
model.fit(X_train_vec, y_train)

from sklearn.metrics import classification_report, confusion_matrix

y_pred = model.predict(X_test_vec)

print(classification_report(
    y_test, y_pred,
    target_names=["Negative", "Positive", "Neutral"],
    labels=[0, 1, 2],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


