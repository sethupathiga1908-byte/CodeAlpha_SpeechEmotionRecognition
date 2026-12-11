
import numpy as np

data = np.load("data/processed/ravdess_features.npz")

X = data["X"]
y = data["y"]
actors = data["actors"]

# Actor-independent split
train_actors = list(range(1, 17))
val_actors = list(range(17, 21))
test_actors = list(range(21, 25))

train_mask = np.isin(actors, train_actors)
val_mask = np.isin(actors, val_actors)
test_mask = np.isin(actors, test_actors)

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

# Normalize using training data only
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std < 1e-8] = 1.0

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

np.savez_compressed(
    "data/processed/train_test_data.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    mean=mean,
    std=std
)

print("Dataset split completed!")
print("Training:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Testing:", X_test.shape, y_test.shape)

print("Train actors:", train_actors)
print("Validation actors:", val_actors)
print("Test actors:", test_actors)
