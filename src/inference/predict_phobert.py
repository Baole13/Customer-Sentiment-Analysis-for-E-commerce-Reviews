from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import pandas as pd
import sys

MODEL_PATH = './results_phobert/checkpoint-573'  
MODEL_NAME = 'vinai/phobert-base'

# Load model và tokenizer
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model.eval()

LABEL_MAP = {0: 'Negative', 1: 'Positive'}

def predict_sentence(text):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()
    return LABEL_MAP[pred]

def predict_csv(input_csv, output_csv):
    df = pd.read_csv(input_csv)
    texts = df['clean_comment'].tolist()
    results = []
    for text in texts:
        label = predict_sentence(text)
        results.append(label)
    df['predicted_label'] = results
    df.to_csv(output_csv, index=False)
    print(f"Saved predictions to {output_csv}")

if __name__ == '__main__':
    if len(sys.argv) == 2:
        print(predict_sentence(sys.argv[1]))
    elif len(sys.argv) == 3:
        predict_csv(sys.argv[1], sys.argv[2])
    else:
        print("Usage:")
        print("  python predict_phobert.py 'Câu cần dự đoán'")
        print("  python predict_phobert.py input.csv output.csv")
