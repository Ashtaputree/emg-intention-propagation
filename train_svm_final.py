import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import joblib

# =========================
# PATHS
# =========================
ROOT = os.getcwd()
MODEL_DIR = os.path.join(ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# =========================
# LOAD DATA
# =========================
X = np.load("X_all.npy")
y = np.load("y_all.npy")
subject_ids = np.load("subject_ids.npy")

print("Loaded shapes:")
print("X:", X.shape)
print("y:", y.shape)
print("subjects:", subject_ids.shape)

# =========================
# REDUCE GESTURES FOR DEMO
# =========================
mask = y <= 5  # rest + 5 gestures
X = X[mask]
y = y[mask]

print("\nAfter gesture filtering:")
print("X:", X.shape)
print("Classes:", np.unique(y))

# =========================
# TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# =========================
# SCALE
# =========================
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# =========================
# TRAIN SVM (LINEAR)
# =========================
svm = LinearSVC(
    C=1.0,
    class_weight="balanced",
    dual=False,
    max_iter=5000,
    random_state=42
)

print("\nTraining Linear SVM...")
svm.fit(X_train_s, y_train)

# =========================
# EVALUATE
# =========================
y_pred = svm.predict(X_test_s)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n===== SVM RESULTS =====")
print("Accuracy:", acc)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# SAVE CONFUSION MATRIX
# =========================
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("SVM Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "svm_confusion_matrix.png"))
plt.close()

# =========================
# SAVE MODEL
# =========================
joblib.dump(
    {"model": svm, "scaler": scaler},
    os.path.join(MODEL_DIR, "svm_model.joblib")
)

print("\n✅ Saved: models/svm_model.joblib")
