# Week 3 Weekly Assessment — Deep Learning + NLP

Four tasks from the supplied assessment PDF, plus a FastAPI serving file.

## Files

- `src/task1_neural_network_fundamentals.py`: NumPy 2-4-1 XOR network, activation/loss functions, learning-rate experiments, loss plots and PyTorch autograd.
- `src/task2_pytorch_training_pipeline.py`: Breast Cancer dataset, `CsvDataset`, DataLoaders, MLP, 40-epoch training loop, validation, early stopping, state-dict reload and Logistic Regression comparison.
- `src/task3_classical_nlp_embeddings.py`: Creates 360 labelled synthetic feedback texts, cleans text, trains TF-IDF + Logistic Regression, reports metrics, top words, Word2Vec nearest words and averaged sentence-vector comparison.
- `src/task4_train_transformer.py`: DistilBERT tokenizer examples, sentiment and NER pipelines, fine-tuning, accuracy/F1 evaluation and comparison output.
- `src/api.py`: FastAPI `POST /predict` endpoint.
- `data/`, `models/`, `outputs/`: generated data, model files and plots/results.

## Setup — Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run in order

```powershell
python src/task1_neural_network_fundamentals.py
python src/task2_pytorch_training_pipeline.py
python src/task3_classical_nlp_embeddings.py
python src/task4_train_transformer.py
```

Task 3 creates `data/customer_feedback.csv`; Task 4 uses it. Task 4 downloads pretrained Hugging Face models and fine-tunes DistilBERT, so it requires internet and may take time. Use Colab/GPU if available.

## Start the API after Task 4 finishes

```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`, choose `POST /predict`, and test:

```json
{"text": "The support team was very helpful."}
```

An empty string returns HTTP 422.

## Git workflow

The assessment asks for regular commits with clear messages and warns not to commit `.env` files, keys or passwords.

```powershell
git init
git add .
git commit -m "Start Week 3 deep learning NLP assessment"
```

After each completed task:

```powershell
git add .
git commit -m "Complete Task 1 neural network fundamentals"
git commit -m "Complete Task 2 PyTorch training pipeline"
git commit -m "Complete Task 3 classical NLP baseline"
git commit -m "Complete Task 4 transformer fine-tuning and API"
```

For each later commit, run `git add .` before the commit command. Do not commit virtual environments or downloaded model weights.

## Data note

The PDF allows creating a labelled dataset. Task 3 generates 360 synthetic short feedback texts across positive, negative and neutral labels. Metrics from this generated dataset are demonstration results, not real-world performance. The PDF's example scores are illustrative, not guaranteed.
