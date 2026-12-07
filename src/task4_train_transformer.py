import os
import time
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

MODEL_NAME = "distilbert-base-uncased"
DATA_PATH = "data/customer_feedback.csv"
MODEL_DIR = "models/distilbert_sentiment"
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("Run task3_classical_nlp_embeddings.py first.")

df = pd.read_csv(DATA_PATH)
labels = sorted(df.label.unique())
label_to_id = {label: i for i, label in enumerate(labels)}
id_to_label = {i: label for label, i in label_to_id.items()}
df["labels"] = df.label.map(label_to_id)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
for text in ["I love the excellent customer service.", "The product is terrible and disappointing."]:
    result = tokenizer(text)
    print("Tokens:", tokenizer.convert_ids_to_tokens(result["input_ids"]))
    print("Input IDs:", result["input_ids"])
    print("Attention mask:", result["attention_mask"])

sentiment = pipeline("sentiment-analysis")
ner = pipeline("ner", aggregation_strategy="simple")
for text in [
    "I really enjoyed the helpful customer support.",
    "The product is disappointing and does not work.",
    "The delivery arrived yesterday."
]:
    print("Sentiment:", text, sentiment(text))
for text in [
    "Satya Nadella works at Microsoft in Seattle.",
    "Apple was founded in California.",
    "Ravi visited Chennai on Monday."
]:
    print("NER:", text, ner(text))

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df.labels)
train_df, val_df = train_test_split(train_df, test_size=0.15, random_state=42, stratify=train_df.labels)

def prepare(frame):
    dataset = Dataset.from_pandas(frame[["text", "labels"]], preserve_index=False)
    dataset = dataset.map(lambda batch: tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128), batched=True)
    dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return dataset

train_data, val_data, test_data = map(prepare, [train_df, val_df, test_df])
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(labels), id2label=id_to_label, label2id=label_to_id
)

def metrics(result):
    logits, true = result
    pred = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(true, pred), "f1": f1_score(true, pred, average="macro")}

args = TrainingArguments(
    output_dir="outputs/distilbert_training",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
    fp16=torch.cuda.is_available()
)
trainer = Trainer(model=model, args=args, train_dataset=train_data, eval_dataset=val_data, compute_metrics=metrics)
start = time.perf_counter()
trainer.train()
training_seconds = time.perf_counter() - start
trainer.save_model(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
results = trainer.evaluate(test_data)
start = time.perf_counter()
predictions = trainer.predict(test_data)
inference_seconds = (time.perf_counter() - start) / len(test_data)
print("DistilBERT test metrics:", results)
print("Training seconds:", training_seconds)
print("Inference seconds per row:", inference_seconds)

comparison_path = "outputs/task3_nlp_comparison.csv"
if os.path.exists(comparison_path):
    baseline = pd.read_csv(comparison_path)
    transformer_row = pd.DataFrame([{
        "Model": "DistilBERT",
        "Accuracy": results["eval_accuracy"],
        "Macro F1": results["eval_f1"],
        "Training Time (s)": training_seconds,
        "Inference Time (s/row)": inference_seconds
    }])
    baseline = baseline.rename(columns={"Features": "Model"})
    baseline["Training Time (s)"] = np.nan
    baseline["Inference Time (s/row)"] = np.nan
    pd.concat([baseline, transformer_row], ignore_index=True).to_csv("outputs/task4_model_comparison.csv", index=False)

print("BERT is an encoder architecture that reads context bidirectionally.")
print("GPT is a decoder architecture that generates text token by token.")
print("BERT is commonly used for classification and language understanding.")
print("GPT is commonly used for text generation and open-ended dialogue.")
print("For sentiment classification, an encoder such as DistilBERT is a suitable choice.")
