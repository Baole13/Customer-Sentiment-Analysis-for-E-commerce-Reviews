from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

class PhoBERTSentimentPipeline:
    def __init__(self, model_path='./results_phobert/checkpoint-573', model_name='vinai/phobert-base'):
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model.eval()
        self.label_map = {0: 'Negative', 1: 'Positive'}

    def predict(self, text):
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            outputs = self.model(**inputs)
            pred = torch.argmax(outputs.logits, dim=1).item()
        return self.label_map[pred]

    def predict_batch(self, texts):
        results = []
        for text in texts:
            results.append(self.predict(text))
        return results
