"""
SEGMENT COMPARISON EXPERIMENT
==============================
The KEY experiment for the panel:
  Compare classification with FOREARM-ONLY vs FOREARM+UPPER_ARM (fused).
  
This directly tests the hypothesis: "Does adding upper arm EMG improve
gesture classification over forearm-only?"

Uses LOSO cross-validation on DB7 data.
"""

import numpy as np
import os
import sys
import time
import json
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# =========================
# CONFIG
# =========================
FEATURE_DIR = os.path.join("data", "processed", "db7_features")
RESULTS_DIR = os.path.join("results_segment_comparison")
os.makedirs(RESULTS_DIR, exist_ok=True)

CHECKPOINT_FILE = os.path.join(RESULTS_DIR, "_checkpoint.json")

# =========================
# HELPERS
# =========================
def load_features(mode):
    """Load pre-extracted features for a given mode."""
    X = np.load(os.path.join(FEATURE_DIR, f"X_db7_{mode}.npy"))
    y = np.load(os.path.join(FEATURE_DIR, f"y_db7_{mode}.npy"))
    subjects = np.load(os.path.join(FEATURE_DIR, f"subjects_db7_{mode}.npy"))
    return X, y, subjects


def get_models():
    """Models for evaluation."""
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


def get_ensemble():
    """Soft-voting ensemble of RF + KNN + LDA."""
    return VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
            ("knn", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
            ("lda", LinearDiscriminantAnalysis(solver="svd")),
        ],
        voting="hard",
        n_jobs=-1,
    )


def run_loso(X, y, subjects, model_factory, model_name, needs_scaling=True):
    """Run LOSO and return results."""
    unique_subjects = np.unique(subjects)
    results = []
    all_y_true = []
    all_y_pred = []
    
    for test_subj in unique_subjects:
        train_mask = subjects != test_subj
        test_mask = subjects == test_subj
        
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        
        # Handle NaN/Inf
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
        
        if needs_scaling:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
        
        model = model_factory()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        
        results.append({
            "subject": int(test_subj),
            "accuracy": acc,
            "macro_f1": macro_f1,
            "n_test": len(y_test),
        })
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        
        print(f"    S{int(test_subj):2d}: Acc={acc:.3f}  F1={macro_f1:.3f}")
    
    results_df = pd.DataFrame(results)
    cm = confusion_matrix(all_y_true, all_y_pred)
    
    return {
        "per_subject": results_df,
        "mean_acc": results_df["accuracy"].mean(),
        "std_acc": results_df["accuracy"].std(),
        "mean_f1": results_df["macro_f1"].mean(),
        "std_f1": results_df["macro_f1"].std(),
        "cm": cm,
    }


# =========================
# MAIN EXPERIMENT
# =========================
if __name__ == "__main__":
    print("=" * 70)
    print("SEGMENT COMPARISON EXPERIMENT — NinaPro DB7")
    print("=" * 70)
    
    # Check which feature files exist
    modes_to_test = []
    for mode in ["forearm_only", "fused"]:
        fpath = os.path.join(FEATURE_DIR, f"X_db7_{mode}.npy")
        if os.path.exists(fpath):
            modes_to_test.append(mode)
            X = np.load(fpath)
            print(f"  ✅ {mode}: {X.shape}")
        else:
            print(f"  ❌ {mode}: not found — run multisite_features.py first")
    
    if len(modes_to_test) < 2:
        print("\n⚠️ Need both forearm_only AND fused features.")
        print("   Run: python multisite_features.py")
        sys.exit(1)
    
    # Load checkpoint
    checkpoint = {}
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE) as f:
            checkpoint = json.load(f)
    
    # Run each mode × model combination
    all_comparison = {}
    
    models_to_run = {
        "RF": (lambda: get_models()["RF"], False),
        "KNN": (lambda: get_models()["KNN"], True),
        "SVM": (lambda: get_models()["SVM"], True),
        "LDA": (lambda: get_models()["LDA"], True),
        "Ensemble": (get_ensemble, True),
    }
    
    for mode in modes_to_test:
        X, y, subjects = load_features(mode)
        
        # Handle NaN/Inf in features
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        unique_subjects = np.unique(subjects)
        unique_classes = np.unique(y)
        
        print(f"\n{'='*70}")
        print(f"MODE: {mode.upper()}  ({X.shape[1]} features)")
        print(f"  Subjects: {len(unique_subjects)}, Classes: {len(unique_classes)}")
        print(f"{'='*70}")
        
        mode_results = {}
        
        for model_name, (model_factory, needs_scaling) in models_to_run.items():
            key = f"{mode}_{model_name}"
            csv_path = os.path.join(RESULTS_DIR, f"{key}_per_subject.csv")
            
            if key in checkpoint and os.path.exists(csv_path):
                print(f"\n  ⏭️ SKIP {model_name} (checkpoint)")
                per_subj = pd.read_csv(csv_path)
                mode_results[model_name] = {
                    "per_subject": per_subj,
                    "mean_acc": per_subj["accuracy"].mean(),
                    "std_acc": per_subj["accuracy"].std(),
                    "mean_f1": per_subj["macro_f1"].mean(),
                    "std_f1": per_subj["macro_f1"].std(),
                }
                continue
            
            print(f"\n  📊 {model_name} (LOSO, {len(unique_subjects)} folds)")
            t0 = time.time()
            result = run_loso(X, y, subjects, model_factory, model_name, needs_scaling)
            dt = time.time() - t0
            
            print(f"\n  → {model_name}: Acc={result['mean_acc']:.4f}±{result['std_acc']:.4f}, "
                  f"F1={result['mean_f1']:.4f}±{result['std_f1']:.4f} [{dt:.0f}s]")
            
            mode_results[model_name] = result
            
            # Save checkpoint
            result["per_subject"].to_csv(csv_path, index=False)
            if result.get("cm") is not None:
                np.save(os.path.join(RESULTS_DIR, f"{key}_cm.npy"), result["cm"])
            checkpoint[key] = True
            with open(CHECKPOINT_FILE, "w") as f:
                json.dump(checkpoint, f)
        
        all_comparison[mode] = mode_results
    
    # =========================
    # COMPARISON TABLE
    # =========================
    print("\n" + "=" * 70)
    print("SEGMENT COMPARISON RESULTS")
    print("=" * 70)
    
    rows = []
    for mode in modes_to_test:
        for model_name, r in all_comparison[mode].items():
            rows.append({
                "Segment Mode": mode,
                "Model": model_name,
                "Accuracy": f"{r['mean_acc']:.4f} ± {r['std_acc']:.4f}",
                "Macro-F1": f"{r['mean_f1']:.4f} ± {r['std_f1']:.4f}",
            })
    
    comparison_df = pd.DataFrame(rows)
    print(comparison_df.to_string(index=False))
    comparison_df.to_csv(os.path.join(RESULTS_DIR, "segment_comparison.csv"), index=False)
    
    # =========================
    # PLOT: COMPARISON BAR CHART
    # =========================
    model_names = list(models_to_run.keys())
    n_models = len(model_names)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    x = np.arange(n_models)
    width = 0.35
    
    colors = {"forearm_only": "#2196F3", "fused": "#FF5722"}
    
    for metric_idx, metric in enumerate(["mean_acc", "mean_f1"]):
        ax = axes[metric_idx]
        
        for i, mode in enumerate(modes_to_test):
            values = [all_comparison[mode][m][metric] for m in model_names]
            stds = [all_comparison[mode][m][f"std_{'acc' if 'acc' in metric else 'f1'}"]
                    for m in model_names]
            
            offset = -width/2 + i * width
            label = "Forearm Only" if mode == "forearm_only" else "Forearm + Upper Arm"
            bars = ax.bar(x + offset, values, width, 
                         yerr=stds, capsize=3,
                         label=label, color=colors[mode], alpha=0.8)
            
            # Add value labels
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f"{val:.3f}", ha='center', va='bottom', fontsize=8)
        
        metric_label = "Accuracy" if "acc" in metric else "Macro F1-Score"
        ax.set_ylabel(metric_label, fontsize=12)
        ax.set_title(f"LOSO {metric_label} by Segment Mode", fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(0, 1.05)
    
    plt.suptitle("Does Adding Upper Arm EMG Improve Classification?",
                 fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(RESULTS_DIR, "segment_comparison_bars.png"), dpi=150)
    plt.close()
    print(f"\n✅ Saved: {RESULTS_DIR}/segment_comparison_bars.png")
    
    # =========================
    # PLOT: PER-SUBJECT IMPROVEMENT
    # =========================
    # Show how each subject benefits (or not) from multi-site
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Use ensemble results
    best_model = "Ensemble" if "Ensemble" in all_comparison[modes_to_test[0]] else "RF"
    
    forearm_subj = all_comparison["forearm_only"][best_model]["per_subject"]
    fused_subj = all_comparison["fused"][best_model]["per_subject"]
    
    # Merge on subject
    merged = forearm_subj.merge(fused_subj, on="subject", suffixes=("_forearm", "_fused"))
    merged["improvement"] = merged["accuracy_fused"] - merged["accuracy_forearm"]
    
    subjects_sorted = merged.sort_values("improvement")
    colors_bar = ["#4CAF50" if v >= 0 else "#F44336" for v in subjects_sorted["improvement"]]
    
    ax.bar(range(len(subjects_sorted)), subjects_sorted["improvement"] * 100,
           color=colors_bar, alpha=0.8)
    ax.set_xticks(range(len(subjects_sorted)))
    ax.set_xticklabels([f"S{int(s)}" for s in subjects_sorted["subject"]], rotation=45)
    ax.set_ylabel("Accuracy Change (%)", fontsize=12)
    ax.set_title(f"Per-Subject Impact of Adding Upper Arm EMG ({best_model})",
                 fontsize=13, fontweight='bold')
    ax.axhline(y=0, color='black', linewidth=0.8)
    ax.grid(axis='y', alpha=0.3)
    
    mean_imp = merged["improvement"].mean() * 100
    ax.axhline(y=mean_imp, color='blue', linestyle='--', alpha=0.5)
    ax.text(0.5, mean_imp + 0.3, f"Mean: {mean_imp:+.1f}%", color='blue', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "per_subject_improvement.png"), dpi=150)
    plt.close()
    print(f"✅ Saved: {RESULTS_DIR}/per_subject_improvement.png")
    
    # =========================
    # SUMMARY
    # =========================
    print("\n" + "=" * 70)
    print("KEY FINDING:")
    
    for model_name in model_names:
        if model_name in all_comparison["forearm_only"] and model_name in all_comparison["fused"]:
            fa = all_comparison["forearm_only"][model_name]["mean_acc"]
            fu = all_comparison["fused"][model_name]["mean_acc"]
            diff = (fu - fa) * 100
            arrow = "↑" if diff > 0 else "↓"
            print(f"  {model_name}: Forearm={fa:.3f}, Fused={fu:.3f} ({arrow}{abs(diff):.1f}%)")
    
    print("=" * 70)
