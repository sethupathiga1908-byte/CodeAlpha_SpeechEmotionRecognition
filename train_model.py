
from pathlib import Path
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")
print("Training device:", device)

data = np.load("data/processed/train_test_data.npz")

X_train = torch.tensor(data["X_train"], dtype=torch.float32)
y_train = torch.tensor(data["y_train"], dtype=torch.long)
X_val = torch.tensor(data["X_val"], dtype=torch.float32)
y_val = torch.tensor(data["y_val"], dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=32,
    shuffle=True
)


class EmotionNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(240, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.5),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(64, 8)
        )

    def forward(self, x):
        return self.network(x)


def macro_f1_score(predictions, targets):
    f1_scores = []

    for class_id in range(8):
        tp = ((predictions == class_id) & (targets == class_id)).sum().item()
        fp = ((predictions == class_id) & (targets != class_id)).sum().item()
        fn = ((predictions != class_id) & (targets == class_id)).sum().item()

        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )

        f1_scores.append(f1)

    return np.mean(f1_scores)


model = EmotionNet().to(device)

counts = torch.bincount(y_train, minlength=8).float()
weights = len(y_train) / (8 * counts.clamp(min=1))

criterion = nn.CrossEntropyLoss(
    weight=weights,
    label_smoothing=0.05
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0005,
    weight_decay=0.01
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=5
)

best_f1 = -1
best_val_loss = float("inf")
best_state = None

patience = 20
wait = 0
epochs = 100

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for xb, yb in train_loader:
        optimizer.zero_grad()

        outputs = model(xb)
        loss = criterion(outputs, yb)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        total_loss += loss.item()

    model.eval()

    with torch.no_grad():
        val_outputs = model(X_val)
        val_loss = criterion(val_outputs, y_val).item()

        predictions = val_outputs.argmax(dim=1)
        val_accuracy = (
            (predictions == y_val).float().mean().item() * 100
        )

        val_f1 = macro_f1_score(
            predictions,
            y_val
        )

    scheduler.step(val_loss)

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_val_loss = val_loss

        best_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1

    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {total_loss/len(train_loader):.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.2f}% | "
            f"Val Macro F1: {val_f1*100:.2f}%"
        )

    if wait >= patience:
        print("Early stopping activated.")
        break

Path("models").mkdir(exist_ok=True)

model.load_state_dict(best_state)

torch.save(
    model.state_dict(),
    "models/speech_emotion_model.pth"
)

print("\nImproved training completed!")
print("Best Validation Macro F1:", round(best_f1 * 100, 2), "%")
print("Best Validation Loss:", round(best_val_loss, 4))
print("Model saved: models/speech_emotion_model.pth")
