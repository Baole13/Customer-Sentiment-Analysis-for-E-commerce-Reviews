from fastapi import FastAPI
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

app = FastAPI()

MODEL_PATH = './results_phobert/checkpoint-573'
MODEL_NAME = 'vinai/phobert-base'
LABEL_MAP = {0: 'Negative', 1: 'Positive'}

model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model.eval()

@app.post('/predict')
def predict_sentiment(text: str):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()
    return {'label': LABEL_MAP[pred]}
