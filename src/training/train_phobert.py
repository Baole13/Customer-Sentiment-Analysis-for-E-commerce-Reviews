# Original content of train_phobert.py
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments, AutoTokenizer
import torch
import numpy as np
from datasets import load_from_disk
from sklearn.utils.class_weight import compute_class_weight

# Load dataset
train_ds = load_from_disk("data/phobert/train")
test_ds = load_from_disk("data/phobert/test")


labels = [int(l) for l in train_ds["labels"]]
class_names = ["Negative", "Positive"]
import collections
label_counts = collections.Counter(labels)
print(f"Label distribution in train_ds: {label_counts}")
if len(label_counts) < 2:
    raise ValueError(f"Train set only contains one class: {list(label_counts.keys())}. Please check your train/test split or dataset.")

class_weight = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=labels
)
class_weight = torch.tensor(class_weight, dtype=torch.float)

# PhoBERT model
model = AutoModelForSequenceClassification.from_pretrained(
    "vinai/phobert-base",
    num_labels=2
)

from transformers import Trainer
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weight.to(model.device))
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss

training_args = TrainingArguments(
    output_dir="./results_phobert",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    save_strategy="epoch",
    logging_dir="./logs_phobert",
    logging_steps=50,
    metric_for_best_model="f1",
)

def compute_metrics(pred):
    from sklearn.metrics import f1_score, accuracy_score, classification_report
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    f1 = f1_score(labels, preds, average="macro")
    acc = accuracy_score(labels, preds)
    report = classification_report(labels, preds, target_names=class_names, digits=4)
    print(report)
    return {"accuracy": acc, "f1": f1}

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.save_model("./results_phobert")
trainer.evaluate()
