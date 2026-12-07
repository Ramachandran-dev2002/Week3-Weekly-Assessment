import os
import re
import time
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

SEED = 42
os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

positive = [
    "I love this product it works perfectly", "Excellent service and helpful support",
    "The experience was wonderful and easy", "Very happy with quality and delivery",
    "Great value and friendly customer service", "Fantastic product exceeded expectations"
]
negative = [
    "I hate this product it never works", "Terrible service and unhelpful support",
    "The experience was awful and frustrating", "Very unhappy with poor quality and delay",
    "Bad value and rude customer service", "Disappointing product failed expectations"
]
neutral = [
    "The product arrived and is working", "The service was provided as requested",
    "The experience was average and ordinary", "The quality and delivery were acceptable",
    "Customer service answered my question", "This product meets basic requirements"
]
rows = []
for label, templates in [("positive", positive), ("negative", negative), ("neutral", neutral)]:
    for i in range(120):
        rows.append({"text": templates[i % len(templates)] + [" today", " for my account", " after the update"][i % 3], "label": label})
df = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
df.to_csv("data/customer_feedback.csv", index=False)

def clean_text(text):
    return re.sub(r"\\s+", " ", re.sub(r"[^a-z\\s]", " ", text.lower())).strip()

df["clean_text"] = df["text"].apply(clean_text)
X_train, X_test, y_train, y_test = train_test_split(
    df.clean_text, df.label, test_size=0.2, random_state=SEED, stratify=df.label
)
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=2000, random_state=SEED))
])
start = time.perf_counter()
model.fit(X_train, y_train)
training_time = time.perf_counter() - start
start = time.perf_counter()
predictions = model.predict(X_test)
inference_time = (time.perf_counter() - start) / len(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print("Macro F1:", f1_score(y_test, predictions, average="macro"))
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions, labels=["negative", "neutral", "positive"]))
print(classification_report(y_test, predictions))

vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]
words = np.array(vectorizer.get_feature_names_out())
for index, label in enumerate(classifier.classes_):
    top = np.argsort(classifier.coef_[index])[-10:][::-1]
    print(f"Top words for {label}:", words[top].tolist())

tokens = [text.split() for text in df.clean_text]
word2vec = Word2Vec(tokens, vector_size=50, window=5, min_count=1, workers=1, sg=1, seed=SEED, epochs=100)
for word in ["product", "service"]:
    print("Nearest to", word, word2vec.wv.most_similar(word, topn=5))
print("king - man + woman requires those words in the training vocabulary; this feedback dataset does not contain them.")

def sentence_vector(text):
    vectors = [word2vec.wv[word] for word in text.split() if word in word2vec.wv]
    return np.mean(vectors, axis=0) if vectors else np.zeros(50)

train_vectors = np.vstack([sentence_vector(text) for text in X_train])
test_vectors = np.vstack([sentence_vector(text) for text in X_test])
embedding_model = LogisticRegression(max_iter=2000, random_state=SEED)
embedding_model.fit(train_vectors, y_train)
embedding_predictions = embedding_model.predict(test_vectors)
comparison = pd.DataFrame([
    {"Features": "TF-IDF", "Accuracy": accuracy_score(y_test, predictions), "Macro F1": f1_score(y_test, predictions, average="macro")},
    {"Features": "Average Word2Vec", "Accuracy": accuracy_score(y_test, embedding_predictions), "Macro F1": f1_score(y_test, embedding_predictions, average="macro")}
])
print(comparison.to_string(index=False))
comparison.to_csv("outputs/task3_nlp_comparison.csv", index=False)
print("TF-IDF training seconds:", training_time)
print("TF-IDF inference seconds per text:", inference_time)
