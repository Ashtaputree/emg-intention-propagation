"""
PROPER LEAVE-ONE-SUBJECT-OUT (LOSO) CROSS-VALIDATION
=====================================================
This replaces the broken train_test_split() approach.
Trains on 19 subjects, tests on 1 unseen subject, repeats for all 20.

Features:
  - Checkpoints after each model so crashes don't lose progress
  - On re-run, skips models that already have saved results
"""

import numpy as np
import os
import json
import time
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import SGDClassifier          # fast linear SVM
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# =========================
# LOAD DATA
# =========================
print("=" * 70)
print("LEAVE-ONE-SUBJECT-OUT (LOSO) CROSS-VALIDATION")
print("=" * 70)

X = np.load("X_all.npy")
y = np.load("y_all.npy")
subject_ids = np.load("subject_ids.npy")

print(f"\nLoaded data:")
print(f"  X shape: {X.shape}")
print(f"  y shape: {y.shape}")
print(f"  subject_ids shape: {subject_ids.shape}")

# =========================
# FILTER GESTURES (0-5)
# =========================
mask = y <= 5
X = X[mask]
y = y[mask]
subject_ids = subject_ids[mask]

unique_subjects = np.unique(subject_ids)
unique_classes = np.unique(y)
n_subjects = len(unique_subjects)
n_classes = len(unique_classes)

print(f"\nAfter filtering:")
print(f"  X shape: {X.shape}")
print(f"  Classes: {unique_classes} ({n_classes} classes)")
print(f"  Subjects: {unique_subjects} ({n_subjects} subjects)")
print(f"  Samples per subject:")
for s in unique_subjects:
    count = np.sum(subject_ids == s)
    print(f"    Subject {int(s):2d}: {count:6d} samples")

# =========================
# DEFINE MODELS
# =========================
def get_models():
    """Return dictionary of models to evaluate."""
    return {
        "RF": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5, weights="uniform", n_jobs=-1
        ),
        "SVM": SGDClassifier(
            loss="hinge", alpha=1e-4, class_weight="balanced",
            max_iter=1000, random_state=42, n_jobs=-1
        ),
        "LDA": LinearDiscriminantAnalysis(solver="svd"),
    }

# =========================
# LOSO CROSS-VALIDATION
# =========================
def run_loso(X, y, subject_ids, model_name, model_factory):
    """
    Run Leave-One-Subject-Out cross-validation.
    
    For each subject:
      - Train on all OTHER subjects
      - Test on the held-out subject
      - Record accuracy and per-class metrics
    """
    unique_subjects = np.unique(subject_ids)
    n_subjects = len(unique_subjects)
    
    # Whether this model needs feature scaling
    needs_scaling = model_name in ["KNN", "SVM", "LDA"]
    
    results = []
    all_y_true = []
    all_y_pred = []
    
    print(f"\n{'='*70}")
    print(f"MODEL: {model_name} (LOSO, {n_subjects} folds)")
    print(f"{'='*70}")
    
    total_start = time.time()
    
    for i, test_subject in enumerate(unique_subjects):
        # Split: train on all except test_subject
        train_mask = subject_ids != test_subject
        test_mask = subject_ids == test_subject
        
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        
        # Scale if needed
        if needs_scaling:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
        
        # Train and predict
        model = model_factory()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Metrics for this fold
        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        
        results.append({
            "subject": int(test_subject),
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "n_test_samples": len(y_test),
        })
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        
        print(f"  Subject {int(test_subject):2d}: "
              f"Acc={acc:.3f}  Macro-F1={macro_f1:.3f}  "
              f"(n={len(y_test)})")
    
    total_time = time.time() - total_start
    
    # Aggregate results
    results_df = pd.DataFrame(results)
    mean_acc = results_df["accuracy"].mean()
    std_acc = results_df["accuracy"].std()
    mean_f1 = results_df["macro_f1"].mean()
    std_f1 = results_df["macro_f1"].std()
    
    print(f"\n  {'─'*50}")
    print(f"  MEAN Accuracy:  {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"  MEAN Macro-F1:  {mean_f1:.4f} ± {std_f1:.4f}")
    print(f"  Total time:     {total_time:.1f}s")
    print(f"  {'─'*50}")
    
    # Overall confusion matrix
    cm = confusion_matrix(all_y_true, all_y_pred, labels=unique_classes)
    
    # Overall classification report
    print(f"\n  Overall Classification Report:")
    print(classification_report(
        all_y_true, all_y_pred,
        target_names=[f"Class {int(c)}" for c in unique_classes],
        zero_division=0
    ))
    
    return {
        "model": model_name,
        "per_subject": results_df,
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "mean_macro_f1": mean_f1,
        "std_macro_f1": std_f1,
        "confusion_matrix": cm,
        "y_true": np.array(all_y_true),
        "y_pred": np.array(all_y_pred),
        "total_time": total_time,
    }


# =========================
# RUN ALL MODELS (with checkpointing)
# =========================
os.makedirs("results_loso", exist_ok=True)
CHECKPOINT_FILE = "results_loso/_checkpoint.json"

def load_checkpoint():
    """Load results for models that already finished."""
    if not os.path.exists(CHECKPOINT_FILE):
        return {}
    with open(CHECKPOINT_FILE, "r") as f:
        return json.load(f)

def save_checkpoint(completed_models):
    """Save list of completed model names."""
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(completed_models, f)

completed = load_checkpoint()
all_results = {}
models = get_models()

for model_name, model_instance in models.items():
    # Check if this model has saved per-subject CSV from a previous run
    csv_path = f"results_loso/loso_{model_name}_per_subject.csv"
    if model_name in completed and os.path.exists(csv_path):
        print(f"\n⏭️  SKIPPING {model_name} (checkpoint found: {csv_path})")
        # Reload saved results to include in summary/plots
        per_subj = pd.read_csv(csv_path)
        all_results[model_name] = {
            "model": model_name,
            "per_subject": per_subj,
            "mean_accuracy": per_subj["accuracy"].mean(),
            "std_accuracy": per_subj["accuracy"].std(),
            "mean_macro_f1": per_subj["macro_f1"].mean(),
            "std_macro_f1": per_subj["macro_f1"].std(),
            "confusion_matrix": None,  # will regenerate in plots if needed
            "y_true": None,
            "y_pred": None,
            "total_time": 0,
        }
        continue

    # Create a factory function that returns a fresh model each fold
    factory = lambda m=model_name: get_models()[m]
    result = run_loso(X, y, subject_ids, model_name, factory)
    all_results[model_name] = result

    # Save per-subject CSV immediately
    result["per_subject"].to_csv(csv_path, index=False)
    # Save confusion matrix
    np.save(f"results_loso/loso_{model_name}_cm.npy", result["confusion_matrix"])
    # Update checkpoint
    completed[model_name] = True
    save_checkpoint(completed)
    print(f"💾 Checkpoint saved for {model_name}")

# =========================
# SUMMARY TABLE
# =========================
print("\n" + "=" * 70)
print("LOSO CROSS-VALIDATION SUMMARY")
print("=" * 70)

summary_rows = []
for name, r in all_results.items():
    summary_rows.append({
        "Model": name,
        "Accuracy (mean±std)": f"{r['mean_accuracy']:.4f} ± {r['std_accuracy']:.4f}",
        "Macro-F1 (mean±std)": f"{r['mean_macro_f1']:.4f} ± {r['std_macro_f1']:.4f}",
        "Time (s)": f"{r['total_time']:.1f}",
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))
summary_df.to_csv("results_loso/loso_summary.csv", index=False)

# =========================
# SAVE PER-SUBJECT RESULTS (already saved via checkpoint, but ensure all are there)
# =========================
for name, r in all_results.items():
    csv_path = f"results_loso/loso_{name}_per_subject.csv"
    if not os.path.exists(csv_path):
        r["per_subject"].to_csv(csv_path, index=False)

# =========================
# PLOT 1: PER-SUBJECT ACCURACY (ALL MODELS)
# =========================
fig, ax = plt.subplots(figsize=(14, 6))

x = np.arange(n_subjects)
width = 0.2
colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']

for i, (name, r) in enumerate(all_results.items()):
    per_subj = r["per_subject"]
    ax.bar(x + i * width, per_subj["accuracy"], width,
           label=f"{name} (μ={r['mean_accuracy']:.3f})",
           color=colors[i], alpha=0.85)

ax.set_xlabel("Test Subject", fontsize=12)
ax.set_ylabel("Accuracy", fontsize=12)
ax.set_title("LOSO Cross-Validation: Per-Subject Accuracy", fontsize=14, fontweight='bold')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels([f"S{int(s)}" for s in unique_subjects], rotation=45)
ax.legend(loc='upper right')
ax.set_ylim(0, 1.0)
ax.axhline(y=1/n_classes, color='red', linestyle='--', alpha=0.5, label='Chance level')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("results_loso/loso_per_subject_accuracy.png", dpi=150)
plt.close()
print("\n✅ Saved: results_loso/loso_per_subject_accuracy.png")

# =========================
# PLOT 2: CONFUSION MATRICES
# =========================
gesture_names = ["Rest", "Fist", "Open", "Pinch", "Point", "ThumbUp"]

# Collect models that have confusion matrices (either from run or loaded from .npy)
models_with_cm = {}
for name, r in all_results.items():
    cm = r["confusion_matrix"]
    if cm is None:
        # Try loading from saved .npy
        cm_path = f"results_loso/loso_{name}_cm.npy"
        if os.path.exists(cm_path):
            cm = np.load(cm_path)
    if cm is not None:
        models_with_cm[name] = (r, cm)

if models_with_cm:
    fig, axes = plt.subplots(1, len(models_with_cm), figsize=(6 * len(models_with_cm), 5))
    if len(models_with_cm) == 1:
        axes = [axes]

    for ax, (name, (r, cm)) in zip(axes, models_with_cm.items()):
        # Normalize by row (true labels)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                    xticklabels=gesture_names[:n_classes],
                    yticklabels=gesture_names[:n_classes],
                    ax=ax, vmin=0, vmax=1)
        ax.set_title(f"{name}\n(Acc: {r['mean_accuracy']:.3f}±{r['std_accuracy']:.3f})",
                     fontsize=11, fontweight='bold')
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.suptitle("LOSO Confusion Matrices (Row-Normalized)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("results_loso/loso_confusion_matrices.png", dpi=150)
    plt.close()
    print("✅ Saved: results_loso/loso_confusion_matrices.png")
else:
    print("⚠️  No confusion matrices available for plotting (all loaded from checkpoint)")

# =========================
# PLOT 3: MODEL COMPARISON BOX PLOT
# =========================
fig, ax = plt.subplots(figsize=(8, 5))

data_for_box = []
labels_for_box = []
for name, r in all_results.items():
    accs = r["per_subject"]["accuracy"].values
    data_for_box.append(accs)
    labels_for_box.append(f"{name}\n(μ={r['mean_accuracy']:.3f})")

bp = ax.boxplot(data_for_box, labels=labels_for_box, patch_artist=True)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)

ax.set_ylabel("Accuracy per Subject", fontsize=12)
ax.set_title("LOSO: Model Comparison (Distribution Across Subjects)",
             fontsize=13, fontweight='bold')
ax.axhline(y=1/n_classes, color='red', linestyle='--', alpha=0.5)
ax.text(0.5, 1/n_classes + 0.01, f"Chance ({1/n_classes:.3f})", 
        color='red', alpha=0.7, fontsize=9)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("results_loso/loso_model_comparison_boxplot.png", dpi=150)
plt.close()
print("✅ Saved: results_loso/loso_model_comparison_boxplot.png")

print("\n" + "=" * 70)
print("LOSO EVALUATION COMPLETE")
print("=" * 70)
print(f"All results saved to: results_loso/")
print("=" * 70)
