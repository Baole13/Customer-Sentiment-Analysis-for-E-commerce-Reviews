import streamlit as st
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

MODEL_PATH = './results_phobert/checkpoint-573'
MODEL_NAME = 'vinai/phobert-base'
LABEL_MAP = {0: 'Negative', 1: 'Positive'}

@st.cache_resource
def load_model():
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model.eval()
    return model, tokenizer

model, tokenizer = load_model()

st.title('PhoBERT Sentiment Analysis Demo')
text = st.text_area('Nhập câu cần dự đoán:', height=100)

if st.button('Dự đoán'):
    if text.strip():
        inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model(**inputs)
            pred = torch.argmax(outputs.logits, dim=1).item()
        st.success(f'Kết quả: {LABEL_MAP[pred]}')
    else:
        st.warning('Vui lòng nhập nội dung!')
