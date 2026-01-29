from transformers import AutoTokenizer
import pandas as pd

tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")

df = pd.read_csv("data/processed/tiki_clean.csv")
df = df[df["rating"].isin([1,2,3,4,5])]
df["binary_label"] = df["rating"].apply(lambda x: 1 if x >= 4 else 0)
df = df[["clean_comment", "binary_label"]]

def tokenize(batch):
    return tokenizer(
        batch["clean_comment"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

from datasets import Dataset

dataset = Dataset.from_pandas(
    df.rename(columns={"binary_label": "label"})
)

dataset = dataset.map(tokenize, batched=True)

dataset = dataset.rename_column("label", "labels")
dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "labels"]
)

from datasets import ClassLabel
class_label = ClassLabel(names=["0", "1"])
dataset = dataset.cast_column("labels", class_label)
dataset = dataset.train_test_split(
    test_size=0.2,
    stratify_by_column="labels"
)

train_ds = dataset["train"]
test_ds = dataset["test"]

print(train_ds)

train_ds.save_to_disk("data/phobert/train")
test_ds.save_to_disk("data/phobert/test")
