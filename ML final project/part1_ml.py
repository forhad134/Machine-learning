import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, cohen_kappa_score,
                              classification_report)
import warnings
warnings.filterwarnings("ignore")


# 1. Load and Explore the Data Set

data = load_wine(as_frame=True)
df = data.frame
df["target"] = data.target

print("=== Dataset Shape ===")
print(df.shape)

print("\n=== First 5 Rows ===")
print(df.head())

print("\n=== Data Types ===")
print(df.dtypes)

print("\n=== Descriptive Statistics ===")
print(df.describe())

print("\n=== Class Distribution ===")
print(df["target"].value_counts())


# 2. Data Visualization


# Histogram of all features
fig, axes = plt.subplots(4, 4, figsize=(16, 12))
axes = axes.flatten()
for i, col in enumerate(data.feature_names):
    axes[i].hist(df[col], bins=20, color="steelblue", edgecolor="black")
    axes[i].set_title(col, fontsize=8)
    axes[i].set_xlabel("Value")
    axes[i].set_ylabel("Frequency")
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)
plt.suptitle("Feature Histograms – Wine Dataset", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("histograms.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: histograms.png")

# Correlation matrix
plt.figure(figsize=(14, 10))
corr = df[data.feature_names].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, annot_kws={"size": 7})
plt.title("Correlation Matrix – Wine Dataset", fontsize=14)
plt.tight_layout()
plt.savefig("correlation_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: correlation_matrix.png")


# 3. Preprocessing

X = df[data.feature_names]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# 4. Algorithm Comparison

kf = KFold(n_splits=5, shuffle=True, random_state=42)

candidates = {
    "kNN (k=5)":              KNeighborsClassifier(n_neighbors=5),
    "LDA":                    LinearDiscriminantAnalysis(),
    "Naive Bayes":            GaussianNB(),
}

print("\n=== 5-Fold Cross-Validation Accuracy Comparison ===")
cv_results = {}
for name, model in candidates.items():
    scores = cross_val_score(model, X_train_sc, y_train, cv=kf, scoring="accuracy")
    cv_results[name] = scores
    print(f"{name:25s}  mean={scores.mean():.4f}  std={scores.std():.4f}")

# Bar chart of CV scores
fig, ax = plt.subplots(figsize=(8, 5))
names  = list(cv_results.keys())
means  = [v.mean() for v in cv_results.values()]
stds   = [v.std()  for v in cv_results.values()]
bars = ax.bar(names, means, yerr=stds, capsize=6,
              color=["steelblue", "seagreen", "tomato"])
ax.set_ylabel("Mean CV Accuracy")
ax.set_title("Algorithm Comparison – 5-Fold CV")
ax.set_ylim(0, 1.05)
for bar, mean in zip(bars, means):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{mean:.3f}", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig("cv_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: cv_comparison.png")


# 5. Selected Model: kNN – Hyperparameter Tuning

print("\n=== GridSearchCV – kNN ===")
param_grid = {
    "n_neighbors": [3, 5, 7, 9, 11, 15],
    "weights":     ["uniform", "distance"],
    "metric":      ["euclidean", "manhattan"],
}
grid = GridSearchCV(KNeighborsClassifier(), param_grid,
                    cv=kf, scoring="accuracy", n_jobs=-1)
grid.fit(X_train_sc, y_train)

print("Best parameters:", grid.best_params_)
print("Best CV accuracy:", round(grid.best_score_, 4))


# 6. Final Model Evaluation

best_knn = grid.best_estimator_
y_pred = best_knn.predict(X_test_sc)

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
print("\nConfusion Matrix:")
print(cm)
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# Confusion matrix heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=data.target_names,
            yticklabels=data.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix – Optimized kNN")
plt.tight_layout()
plt.savefig("confusion_matrix_knn.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: confusion_matrix_knn.png")

# K-fold scores for selected model
cv_final = cross_val_score(best_knn, X_train_sc, y_train, cv=kf, scoring="accuracy")
print("\n=== K-Fold CV Scores (Final kNN Model) ===")
for i, s in enumerate(cv_final, 1):
    print(f"  Fold {i}: {s:.4f}")
print(f"  Mean : {cv_final.mean():.4f}  Std: {cv_final.std():.4f}")

plt.figure(figsize=(7, 4))
plt.plot(range(1, 6), cv_final, marker="o", color="steelblue", linewidth=2)
plt.axhline(cv_final.mean(), color="tomato", linestyle="--", label=f"Mean = {cv_final.mean():.3f}")
plt.xlabel("Fold")
plt.ylabel("Accuracy")
plt.title("K-Fold Cross-Validation – Optimized kNN")
plt.legend()
plt.tight_layout()
plt.savefig("kfold_knn.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: kfold_knn.png")
