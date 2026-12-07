import os
import numpy as np
import matplotlib.pyplot as plt
import torch

np.random.seed(42)
torch.manual_seed(42)

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def mse(y_true, y_pred):
    return np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)

def cross_entropy(y_true, y_pred):
    p = np.clip(y_pred, 1e-12, 1 - 1e-12)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

def train_xor(lr, epochs=5000):
    np.random.seed(42)
    W1 = np.random.randn(2, 4) * np.sqrt(2 / 2)
    b1 = np.zeros((1, 4))
    W2 = np.random.randn(4, 1) * np.sqrt(2 / 4)
    b2 = np.zeros((1, 1))
    history = []
    for _ in range(epochs):
        z1 = X @ W1 + b1
        a1 = relu(z1)
        predictions = sigmoid(a1 @ W2 + b2)
        loss = cross_entropy(y, predictions)
        history.append(loss)
        dz2 = (predictions - y) / len(X)
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0, keepdims=True)
        dz1 = (dz2 @ W2.T) * (z1 > 0)
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
    return np.asarray(history), sigmoid(relu(X @ W1 + b1) @ W2 + b2)

print("softmax:", np.round(softmax(np.array([2.0, 1.0, 0.1])), 3))
losses, predictions = train_xor(0.5)
print("XOR predictions:", np.round(predictions.ravel(), 2))
print("XOR classes:", (predictions.ravel() >= 0.5).astype(int))
print("Final loss:", round(losses[-1], 6))

os.makedirs("outputs", exist_ok=True)
plt.figure(figsize=(8, 4))
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Binary cross-entropy")
plt.title("XOR Training Loss")
plt.tight_layout()
plt.savefig("outputs/task1_xor_loss.png", dpi=150)
plt.show()

plt.figure(figsize=(8, 4))
for rate in [0.01, 0.5, 5]:
    history, _ = train_xor(rate, 500)
    plt.plot(history, label=f"lr={rate}")
plt.xlabel("Epoch")
plt.ylabel("Binary cross-entropy")
plt.title("Learning Rate Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/task1_learning_rate_comparison.png", dpi=150)
plt.show()

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
((w * 2 + b - 10) ** 2).backward()
print("Autograd w.grad:", w.grad.item())
print("Autograd b.grad:", b.grad.item())
print("Dropout: Randomly disables neurons during training to reduce overfitting.")
print("BatchNorm: Normalizes activations within a mini-batch to stabilize training.")
print("Early stopping: Stops when validation performance stops improving and restores the best weights.")
