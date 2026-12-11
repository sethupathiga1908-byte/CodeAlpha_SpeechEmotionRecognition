
import numpy as np
import torch
import torch.nn as nn

EMOTIONS = [
    "neutral", "calm", "happy", "sad",
    "angry", "fearful", "disgust", "surprised"
]

class EmotionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(240, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 8)
        )

    def forward(self, x):
        return self.network(x)


data = np.load("data/processed/train_test_data.npz")

X_test = torch.tensor(data["X_test"], dtype=torch.float32)
y_test = data["y_test"]

model = EmotionNet()
model.load_state_dict(
    torch.load(
        "models/speech_emotion_model.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

with torch.no_grad():
    outputs = model(X_test)
    predictions = outputs.argmax(dim=1).numpy()

accuracy = np.mean(predictions == y_test) * 100

confusion = np.zeros((8, 8), dtype=int)
np.add.at(confusion, (y_test, predictions), 1)

precisions = []
recalls = []
f1_scores = []

print("\nSPEECH EMOTION RECOGNITION RESULTS")
print("=" * 45)
print(f"Test Accuracy: {accuracy:.2f}%")

print("\nCLASSIFICATION REPORT")
print("-" * 65)
print(f"{'Emotion':<12}{'Precision':>12}{'Recall':>12}{'F1':>12}")

for i, emotion in enumerate(EMOTIONS):
    tp = confusion[i, i]
    fp = confusion[:, i].sum() - tp
    fn = confusion[i, :].sum() - tp

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    precisions.append(precision)
    recalls.append(recall)
    f1_scores.append(f1)

    print(
        f"{emotion:<12}{precision:>11.2%}"
        f"{recall:>11.2%}{f1:>11.2%}"
    )

print("-" * 65)
print(f"Macro Precision: {np.mean(precisions):.2%}")
print(f"Macro Recall:    {np.mean(recalls):.2%}")
print(f"Macro F1 Score:  {np.mean(f1_scores):.2%}")

print("\nCONFUSION MATRIX")
print(confusion)

np.savetxt(
    "confusion_matrix.csv",
    confusion,
    delimiter=",",
    fmt="%d"
)

print("\nSaved: confusion_matrix.csv")
