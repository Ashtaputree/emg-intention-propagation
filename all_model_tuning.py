import os
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# =========================
# LOAD DATA
# =========================
X = np.load("X_all.npy")
y = np.load("y_all.npy")

print("Loaded:")
print("X:", X.shape)
print("y:", y.shape)

# =========================
# FILTER (REST + 5 GESTURES)
# =========================
mask = y <= 5
X = X[mask]
y = y[mask]

print("\nAfter filtering:")
print("X:", X.shape)
print("Classes:", np.unique(y))

# =========================
# SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# =========================
# SCALE (for LDA / SVM / KNN)
# =========================
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

results = []

def evaluate(name, params, y_true, y_pred, t):
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro")
    weighted = f1_score(y_true, y_pred, average="weighted")

    results.append({
        "Model": name,
        "Params": params,
        "Accuracy": round(acc, 4),
        "Macro_F1": round(macro, 4),
        "Weighted_F1": round(weighted, 4),
        "Time_sec": round(t, 2)
    })

    print(f"{name} | {params}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Macro F1: {macro:.4f}")
    print(f"  Weighted F1: {weighted:.4f}")
    print(f"  Time: {t:.2f}s\n")

# =========================
# LDA (3 configs)
# =========================
print("\n===== LDA =====")
for solver in ["svd", "lsqr", "eigen"]:
    start = time.time()

    if solver == "svd":
        model = LinearDiscriminantAnalysis(solver=solver)
    else:
        model = LinearDiscriminantAnalysis(solver=solver, shrinkage="auto")

    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    evaluate("LDA", f"solver={solver}", y_test, y_pred, time.time() - start)

# =========================
# SVM (1 config only)
# =========================
print("\n===== SVM =====")
start = time.time()

svm = LinearSVC(
    C=1.0,
    class_weight="balanced",
    dual=False,
    max_iter=3000,
    random_state=42
)

svm.fit(X_train_s, y_train)
y_pred = svm.predict(X_test_s)

evaluate("SVM", "C=1.0, class_weight=balanced", y_test, y_pred, time.time() - start)

# =========================
# KNN (1 config only)
# =========================
print("\n===== KNN =====")
start = time.time()

knn = KNeighborsClassifier(
    n_neighbors=5,
    weights="uniform",
    n_jobs=-1
)

knn.fit(X_train_s, y_train)
y_pred = knn.predict(X_test_s)

evaluate("KNN", "k=5, weights=uniform", y_test, y_pred, time.time() - start)

# =========================
# RF (1 config only)
# =========================
print("\n===== RF =====")
start = time.time()

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)   # RF on raw features
y_pred = rf.predict(X_test)

evaluate("RF", "trees=100", y_test, y_pred, time.time() - start)

# =========================
# FINAL TABLE
# =========================
df = pd.DataFrame(results)
df = df.sort_values(by=["Macro_F1", "Accuracy"], ascending=False)

print("\n===== FINAL RESULTS =====")
print(df.to_string(index=False))

os.makedirs("models", exist_ok=True)
df.to_csv("models/model_comparison.csv", index=False)

print("\n✅ Saved: models/model_comparison.csv")