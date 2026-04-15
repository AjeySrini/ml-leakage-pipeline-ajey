from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd

# =========================================================
# Task 1 — Reproduce and Identify Leakage
# =========================================================

# Generate synthetic dataset
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    random_state=42
)

# WRONG APPROACH: scaling entire dataset before splitting
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train_bad, X_test_bad, y_train_bad, y_test_bad = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

lr_bad = LogisticRegression(max_iter=1000)
lr_bad.fit(X_train_bad, y_train_bad)

train_pred_bad = lr_bad.predict(X_train_bad)
test_pred_bad = lr_bad.predict(X_test_bad)

train_acc_bad = accuracy_score(y_train_bad, train_pred_bad)
test_acc_bad = accuracy_score(y_test_bad, test_pred_bad)

print("=== Task 1: Flawed Baseline with Data Leakage ===")
print("Train Accuracy:", round(train_acc_bad, 4))
print("Test Accuracy :", round(test_acc_bad, 4))
print()
print("Problem with this approach:")
print("StandardScaler was fit on the full dataset before train-test split.")
print("This means information from the test set influenced preprocessing,")
print("which causes data leakage and can inflate evaluation results.")


# =========================================================
# Task 2 — Fix Workflow Using Pipeline
# =========================================================

# Split first
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Correct pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

# Train on training set only
pipeline.fit(X_train, y_train)

train_pred = pipeline.predict(X_train)
test_pred = pipeline.predict(X_test)

train_acc = accuracy_score(y_train, train_pred)
test_acc = accuracy_score(y_test, test_pred)

# 5-fold cross-validation
cv_scores = cross_val_score(pipeline, X, y, cv=5)

print("\n=== Task 2: Correct Pipeline-Based Workflow ===")
print("Train Accuracy:", round(train_acc, 4))
print("Test Accuracy :", round(test_acc, 4))
print("CV Scores     :", np.round(cv_scores, 4))
print("Mean CV Score :", round(cv_scores.mean(), 4))
print("Std Dev       :", round(cv_scores.std(), 4))


# =========================================================
# Task 3 — Decision Tree Depth Experiment
# =========================================================

depths = [1, 5, 20]
results = []

for depth in depths:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)

    y_train_pred_tree = tree.predict(X_train)
    y_test_pred_tree = tree.predict(X_test)

    train_acc_tree = accuracy_score(y_train, y_train_pred_tree)
    test_acc_tree = accuracy_score(y_test, y_test_pred_tree)

    results.append({
        "max_depth": depth,
        "train_accuracy": round(train_acc_tree, 4),
        "test_accuracy": round(test_acc_tree, 4)
    })

results_df = pd.DataFrame(results)

print("\n=== Task 3: Decision Tree Depth Comparison ===")
print(results_df.to_string(index=False))

# Simple explanation
best_row = results_df.loc[results_df["test_accuracy"].idxmax()]
best_depth = best_row["max_depth"]

print("\nConclusion:")
print(f"Among depths {depths}, max_depth={best_depth} gives the best test accuracy.")
print("Depth=1 is usually too simple and may underfit.")
print("Depth=20 is usually too complex and may overfit.")
print("The middle depth often gives a better balance between fit and generalization.")