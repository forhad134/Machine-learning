import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer, KNNImputer
import warnings
warnings.filterwarnings('ignore')

# Create the dataset with intentional missing values to simulate real-world data
np.random.seed(42)
n = 300

data = pd.DataFrame({
    'Age':        np.where(np.random.rand(n) < 0.08, np.nan,
                           np.random.randint(22, 65, n).astype(float)),
    'YearsExp':   np.where(np.random.rand(n) < 0.06, np.nan,
                           np.round(np.random.uniform(0, 30, n), 1)),
    'Education':  np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n,
                                   p=[0.15, 0.45, 0.30, 0.10]),
    'Department': np.random.choice(['Engineering', 'Marketing', 'Finance', 'HR', 'Sales'], n),
    'PerformanceScore': np.where(np.random.rand(n) < 0.05, np.nan,
                                  np.round(np.random.uniform(1, 5, n), 2)),
    'TrainingHours': np.where(np.random.rand(n) < 0.07, np.nan,
                               np.random.randint(0, 100, n).astype(float)),
    'Salary': None
})

# Build the target variable (Salary) based on the features plus some noise
edu_map  = {'High School': 0, 'Bachelor': 1, 'Master': 2, 'PhD': 3}
dept_map = {'Engineering': 5000, 'Finance': 4500, 'Marketing': 3500, 'HR': 3000, 'Sales': 3200}

salary = (
    30000
    + data['Age'].fillna(data['Age'].median()) * 800
    + data['YearsExp'].fillna(data['YearsExp'].median()) * 1200
    + data['Education'].map(edu_map) * 8000
    + data['Department'].map(dept_map)
    + data['PerformanceScore'].fillna(data['PerformanceScore'].median()) * 3000
    + data['TrainingHours'].fillna(data['TrainingHours'].median()) * 150
    + np.random.normal(0, 5000, n)
)
data['Salary'] = np.round(salary, 2)

# Step 1: Explore the dataset
print("Dataset shape:", data.shape)
print("\nFeatures:", list(data.columns))
print("\nData types:\n", data.dtypes)
print("\nMissing values:\n", data.isnull().sum())
print("\nBasic statistics:\n", data.describe())

print("\nUnique values per feature:")
for col in data.columns:
    uv = data[col].dropna().unique()
    if len(uv) <= 10:
        print(f"  {col}: {sorted(uv.tolist())}")
    else:
        print(f"  {col}: {len(uv)} unique values (min={uv.min():.2f}, max={uv.max():.2f})")

# Step 2: Encode categorical features so they work with linear regression
le_edu  = LabelEncoder()
le_dept = LabelEncoder()
data['Education_enc']  = le_edu.fit_transform(data['Education'])
data['Department_enc'] = le_dept.fit_transform(data['Department'])

print("\nEducation encoding:", dict(zip(le_edu.classes_, le_edu.transform(le_edu.classes_))))
print("Department encoding:", dict(zip(le_dept.classes_, le_dept.transform(le_dept.classes_))))

# Step 3: Generate the correlation matrix (only works after encoding)
numeric_cols = ['Age', 'YearsExp', 'Education_enc', 'Department_enc',
                'PerformanceScore', 'TrainingHours', 'Salary']
corr_matrix = data[numeric_cols].corr()
print("\nCorrelation matrix:\n", corr_matrix.round(3))

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, annot_kws={"size": 9})
ax.set_title("Correlation Matrix (Encoded Features)", fontsize=13, pad=12)
plt.tight_layout()
plt.savefig("fig_correlation.png", dpi=150)
plt.close()

# Step 4: Train a baseline model by just dropping rows with missing values
feature_cols = ['Age', 'YearsExp', 'Education_enc', 'Department_enc',
                'PerformanceScore', 'TrainingHours']

X_raw = data[feature_cols].dropna()
y_raw = data.loc[X_raw.index, 'Salary']

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_raw, y_raw, test_size=0.2, random_state=42)

model_base = LinearRegression()
model_base.fit(X_train_r, y_train_r)
score_base = model_base.score(X_test_r, y_test_r)

print(f"\nBaseline (drop NaN rows) - samples used: {len(X_raw)}")
print(f"  Train R2: {model_base.score(X_train_r, y_train_r):.4f}")
print(f"  Test  R2: {score_base:.4f}")

# Step 5: Compare three imputation strategies
X_full = data[feature_cols].reset_index(drop=True)
y_full = data['Salary'].reset_index(drop=True)

imputers = {
    'Mean Imputer':   SimpleImputer(strategy='mean'),
    'Median Imputer': SimpleImputer(strategy='median'),
    'KNN Imputer':    KNNImputer(n_neighbors=5)
}

scores = {}
for name, imp in imputers.items():
    X_imp = imp.fit_transform(X_full)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_imp, y_full, test_size=0.2, random_state=42)
    m = LinearRegression()
    m.fit(X_tr, y_tr)
    scores[name] = {'train': m.score(X_tr, y_tr), 'test': m.score(X_te, y_te)}
    print(f"{name}: train R2={scores[name]['train']:.4f}, test R2={scores[name]['test']:.4f}")

# Bar chart comparing imputer scores
labels  = list(scores.keys())
train_s = [scores[k]['train'] for k in labels]
test_s  = [scores[k]['test']  for k in labels]

x = np.arange(len(labels))
w = 0.35
fig, ax = plt.subplots(figsize=(9, 5))
b1 = ax.bar(x - w/2, train_s, w, label='Train R2', color='steelblue')
b2 = ax.bar(x + w/2, test_s,  w, label='Test R2',  color='coral')
ax.bar_label(b1, fmt='%.4f', padding=3, fontsize=8)
ax.bar_label(b2, fmt='%.4f', padding=3, fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("R2 Score")
ax.set_title("Linear Regression R2 by Imputation Strategy", fontsize=12)
ax.axhline(score_base, color='green', linestyle='--', linewidth=1.5,
           label=f'Baseline (drop NaN) = {score_base:.4f}')
ax.legend()
all_vals = train_s + test_s + [score_base]
ax.set_ylim(min(all_vals) - 0.02, 1.02)
plt.tight_layout()
plt.savefig("fig_imputer_comparison.png", dpi=150)
plt.close()

# Distribution plots after KNN imputation
knn_imp = KNNImputer(n_neighbors=5)
X_knn   = pd.DataFrame(knn_imp.fit_transform(X_full), columns=feature_cols)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, col in zip(axes.flat, feature_cols):
    ax.hist(X_knn[col], bins=25, color='teal', edgecolor='white', alpha=0.85)
    ax.set_title(col, fontsize=10)
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
plt.suptitle("Feature Distributions After KNN Imputation", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("fig_distributions.png", dpi=150, bbox_inches='tight')
plt.close()

# Final summary
print(f"\n{'Strategy':<25} {'Train R2':>10} {'Test R2':>10}")
print("-" * 47)
print(f"{'Baseline (drop NaN)':<25} {model_base.score(X_train_r, y_train_r):>10.4f} {score_base:>10.4f}")
for k, v in scores.items():
    print(f"{k:<25} {v['train']:>10.4f} {v['test']:>10.4f}")