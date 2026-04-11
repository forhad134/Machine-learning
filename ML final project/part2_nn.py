import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, cohen_kappa_score,
                              classification_report)
import warnings
warnings.filterwarnings("ignore")


# 1. Load and Explore the Data Set

digits = load_digits()
X, y = digits.data, digits.target

print("=== Dataset Shape ===")
print(f"X: {X.shape}, y: {y.shape}")

print("\n=== Class Distribution ===")
unique, counts = np.unique(y, return_counts=True)
for cls, cnt in zip(unique, counts):
    print(f"  Digit {cls}: {cnt} samples")

print("\n=== Descriptive Statistics (pixel values) ===")
import pandas as pd
df_stats = pd.DataFrame(X)
print(df_stats.describe().round(2))


# 2. Data Visualization


# Sample digit images
fig, axes = plt.subplots(2, 10, figsize=(14, 4))
for digit in range(10):
    idx = np.where(y == digit)[0][0]
    axes[0, digit].imshow(digits.images[idx], cmap="gray_r")
    axes[0, digit].set_title(f"Label: {digit}", fontsize=8)
    axes[0, digit].axis("off")
    idx2 = np.where(y == digit)[0][1]
    axes[1, digit].imshow(digits.images[idx2], cmap="gray_r")
    axes[1, digit].axis("off")
plt.suptitle("Sample Digit Images from load_digits Dataset", fontsize=13)
plt.tight_layout()
plt.savefig("digit_samples.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: digit_samples.png")

# Pixel intensity histogram
plt.figure(figsize=(8, 4))
plt.hist(X.flatten(), bins=17, color="steelblue", edgecolor="black")
plt.xlabel("Pixel Intensity (0–16)")
plt.ylabel("Frequency")
plt.title("Histogram of Pixel Intensities – load_digits")
plt.tight_layout()
plt.savefig("pixel_histogram.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: pixel_histogram.png")

# Mean digit image per class
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
axes = axes.flatten()
for digit in range(10):
    mean_img = X[y == digit].mean(axis=0).reshape(8, 8)
    axes[digit].imshow(mean_img, cmap="hot")
    axes[digit].set_title(f"Avg Digit {digit}", fontsize=9)
    axes[digit].axis("off")
plt.suptitle("Mean Pixel Image per Class", fontsize=13)
plt.tight_layout()
plt.savefig("mean_digit_images.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: mean_digit_images.png")


# 3. Preprocessing

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\nTraining set: {X_train_sc.shape[0]} samples")
print(f"Test set    : {X_test_sc.shape[0]} samples")


# 4. Initial MLP Model & K-Fold CV

kf = KFold(n_splits=5, shuffle=True, random_state=42)

mlp_initial = MLPClassifier(hidden_layer_sizes=(100,), activation="relu",
                              solver="adam", max_iter=500, random_state=42)

print("\n=== Initial MLP – 5-Fold Cross-Validation ===")
cv_scores = cross_val_score(mlp_initial, X_train_sc, y_train, cv=kf, scoring="accuracy")
for i, s in enumerate(cv_scores, 1):
    print(f"  Fold {i}: {s:.4f}")
print(f"  Mean : {cv_scores.mean():.4f}  Std: {cv_scores.std():.4f}")


# 5. GridSearchCV Hyperparameter Tuning

print("\n=== GridSearchCV – MLPClassifier ===")
param_grid = {
    "hidden_layer_sizes": [(100,), (100, 50), (150, 100)],
    "activation":         ["relu", "tanh"],
    "solver":             ["adam", "sgd"],
    "learning_rate":      ["constant", "adaptive"],
    "max_iter":           [300, 500],
    "batch_size":         [32, 64],
}

grid = GridSearchCV(MLPClassifier(random_state=42), param_grid,
                    cv=kf, scoring="accuracy", n_jobs=-1, verbose=1)
grid.fit(X_train_sc, y_train)

print("\nBest Parameters:")
for k, v in grid.best_params_.items():
    print(f"  {k}: {v}")
print(f"Best CV Accuracy: {grid.best_score_:.4f}")


# 6. Evaluate Final Model

best_mlp = grid.best_estimator_
y_pred   = best_mlp.predict(X_test_sc)

acc   = accuracy_score(y_test, y_pred)
prec  = precision_score(y_test, y_pred, average="weighted")
rec   = recall_score(y_test, y_pred, average="weighted")
f1    = f1_score(y_test, y_pred, average="weighted")
kappa = cohen_kappa_score(y_test, y_pred)
cm    = confusion_matrix(y_test, y_pred)

print("\n=== Test-Set Classification Metrics ===")
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"Kappa     : {kappa:.4f}")
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=range(10), yticklabels=range(10))
plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")
plt.title("Confusion Matrix – Optimized MLPClassifier")
plt.tight_layout()
plt.savefig("confusion_matrix_mlp.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: confusion_matrix_mlp.png")

# Training loss curve (refit best model manually to capture loss)
best_params = grid.best_params_.copy()
best_params["max_iter"] = 500
mlp_curve = MLPClassifier(**best_params, random_state=42)
mlp_curve.fit(X_train_sc, y_train)

plt.figure(figsize=(8, 4))
plt.plot(mlp_curve.loss_curve_, color="steelblue", linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Training Loss Curve – Optimized MLP")
plt.tight_layout()
plt.savefig("mlp_loss_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: mlp_loss_curve.png")

# K-fold on best model
cv_final = cross_val_score(best_mlp, X_train_sc, y_train, cv=kf, scoring="accuracy")
print("\n=== K-Fold CV Scores (Final MLP Model) ===")
for i, s in enumerate(cv_final, 1):
    print(f"  Fold {i}: {s:.4f}")
print(f"  Mean : {cv_final.mean():.4f}  Std: {cv_final.std():.4f}")

plt.figure(figsize=(7, 4))
plt.plot(range(1, 6), cv_final, marker="o", color="steelblue", linewidth=2)
plt.axhline(cv_final.mean(), color="tomato", linestyle="--",
            label=f"Mean = {cv_final.mean():.3f}")
plt.xlabel("Fold")
plt.ylabel("Accuracy")
plt.title("K-Fold Cross-Validation – Optimized MLP")
plt.legend()
plt.tight_layout()
plt.savefig("kfold_mlp.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: kfold_mlp.png")
