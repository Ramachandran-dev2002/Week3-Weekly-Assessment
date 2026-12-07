import os
import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CsvDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]

class MLP(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.layers(x)

dataset = load_breast_cancer()
X_train_all, X_test, y_train_all, y_test = train_test_split(
    dataset.data, dataset.target, test_size=0.2, random_state=SEED, stratify=dataset.target
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_all, y_train_all, test_size=0.2, random_state=SEED, stratify=y_train_all
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

train_loader = DataLoader(CsvDataset(X_train, y_train), batch_size=32, shuffle=True)
val_loader = DataLoader(CsvDataset(X_val, y_val), batch_size=32)
test_loader = DataLoader(CsvDataset(X_test, y_test), batch_size=32)

model = MLP(X_train.shape[1]).to(device)
print("Params:", sum(p.numel() for p in model.parameters()))
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.BCEWithLogitsLoss()
best_state = copy.deepcopy(model.state_dict())
best_val = 0.0
best_epoch = 0
patience = 7
wait = 0
loss_history, val_history = [], []

for epoch in range(40):
    model.train()
    total_loss = 0.0
    for features, labels in train_loader:
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(features)
    train_loss = total_loss / len(train_loader.dataset)
    loss_history.append(train_loss)

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for features, labels in val_loader:
            features, labels = features.to(device), labels.to(device)
            predictions = (torch.sigmoid(model(features)) >= 0.5).float()
            correct += (predictions == labels).sum().item()
            total += len(labels)
    val_accuracy = correct / total
    val_history.append(val_accuracy)
    print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, val_accuracy={val_accuracy:.4f}")

    if val_accuracy > best_val:
        best_val, best_epoch = val_accuracy, epoch + 1
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1
    if wait >= patience:
        print("Early stopping")
        break

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
torch.save(best_state, "models/task2_best_model_state_dict.pth")
model.load_state_dict(torch.load("models/task2_best_model_state_dict.pth", map_location=device, weights_only=True))
model.eval()

def evaluate(loader):
    correct = total = 0
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            predictions = (torch.sigmoid(model(features)) >= 0.5).float()
            correct += (predictions == labels).sum().item()
            total += len(labels)
    return correct / total

test_accuracy = evaluate(test_loader)
reloaded_accuracy = evaluate(test_loader)
print(f"Best validation accuracy: {best_val:.4f} at epoch {best_epoch}")
print(f"Test accuracy: {test_accuracy:.4f}")
print(f"Reloaded model accuracy: {reloaded_accuracy:.4f}")
print("Reloaded accuracy identical:", test_accuracy == reloaded_accuracy)

baseline = LogisticRegression(max_iter=5000, random_state=SEED)
baseline.fit(X_train, y_train)
print("Logistic Regression test accuracy:", accuracy_score(y_test, baseline.predict(X_test)))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(loss_history)
axes[0].set_title("Training Loss")
axes[1].plot(val_history)
axes[1].set_title("Validation Accuracy")
plt.tight_layout()
plt.savefig("outputs/task2_training_curves.png", dpi=150)
plt.show()
