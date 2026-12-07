import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "models/distilbert_sentiment"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

app = FastAPI(title="Customer Feedback Sentiment API")

class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1)

@app.post("/predict")
def predict(request: PredictionRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text must not be empty.")
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        probabilities = torch.softmax(model(**inputs).logits, dim=1)[0]
    index = int(torch.argmax(probabilities))
    return {
        "label": model.config.id2label[index],
        "confidence": float(probabilities[index])
    }
