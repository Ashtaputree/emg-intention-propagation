"""
PANEL PRESENTATION FIGURE GENERATOR
=====================================
Generates publication-quality figures for the April 23 panel.
Combines results from:
  - NinaPro DB2 LOSO (forearm-only baseline)
  - NinaPro DB7 segment comparison (forearm vs multi-site)

Run this AFTER:
  1. python loso_evaluation.py       (DB2 baseline)
  2. python multisite_features.py    (DB7 feature extraction)
  3. python segment_comparison.py    (DB7 comparison)
"""

import numpy as np
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Premium styling
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'figure.facecolor': 'white',
    'axes.facecolor': '#FAFAFA',
    'axes.grid': True,
    'grid.alpha': 0.3,
})

RESULTS_LOSO = "results_loso"
RESULTS_DB7 = "results_db7"
RESULTS_SEG = "results_segment_comparison"
OUTPUT_DIR = "results_panel_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Colors
COLORS = {
    "RF": "#2196F3",
    "KNN": "#4CAF50",
    "SVM": "#FF9800",
    "LDA": "#9C27B0",
    "Ensemble": "#E91E63",
    "forearm_only": "#2196F3",
    "fused": "#FF5722",
}

# =========================
# FIGURE 1: Combined Overview
# =========================
def figure_overview():
    """
    Summary figure showing:
      - DB2 LOSO baseline (left)
      - DB7 segment comparison (right)
    """
    # Load DB2 results
    db2_summary = pd.read_csv(os.path.join(RESULTS_LOSO, "loso_summary.csv"))
    
    # Load DB7 segment comparison
    seg_file = os.path.join(RESULTS_SEG, "segment_comparison.csv")
    if not os.path.exists(seg_file):
        print("⚠️ Segment comparison not found, generating DB2-only figure")
        # Just do DB2
        fig, ax = plt.subplots(figsize=(10, 6))
        
        models = db2_summary["Model"].values
        # Parse accuracy values
        accs = []
        stds = []
        for val in db2_summary["Accuracy (mean±std)"].values:
            parts = val.split("±")
            accs.append(float(parts[0].strip()))
            stds.append(float(parts[1].strip()))
        
        x = np.arange(len(models))
        bars = ax.bar(x, accs, yerr=stds, capsize=5,
                     color=[COLORS.get(m, '#666') for m in models], alpha=0.85)
        
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f"{acc:.1%}", ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=12)
        ax.set_ylabel("LOSO Cross-Subject Accuracy", fontsize=12)
        ax.set_title("NinaPro DB2: Inter-Subject Accuracy (Forearm-Only EMG)\n"
                     "Leave-One-Subject-Out, 18 Subjects, 6 Gestures",
                     fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.axhline(y=1/6, color='red', linestyle='--', alpha=0.5)
        ax.text(len(models)-1, 1/6 + 0.02, "Chance (16.7%)", color='red', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "panel_fig1_overview.png"), dpi=200)
        plt.close()
        print("✅ Saved: panel_fig1_overview.png")
        return
    
    seg_df = pd.read_csv(seg_file)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # LEFT: DB2 Baseline
    models = db2_summary["Model"].values
    accs = []
    stds = []
    for val in db2_summary["Accuracy (mean±std)"].values:
        parts = val.split("±")
        accs.append(float(parts[0].strip()))
        stds.append(float(parts[1].strip()))
    
    x = np.arange(len(models))
    bars = ax1.bar(x, accs, yerr=stds, capsize=5,
                  color=[COLORS.get(m, '#666') for m in models], alpha=0.85)
    
    for bar, acc in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{acc:.1%}", ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=11)
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.set_title("NinaPro DB2: Forearm-Only Baseline\n(18 Subjects, 6 Gestures)",
                  fontsize=12, fontweight='bold')
    ax1.set_ylim(0, 1.05)
    ax1.axhline(y=1/6, color='red', linestyle='--', alpha=0.4)
    
    # RIGHT: DB7 Segment Comparison
    seg_forearm = seg_df[seg_df["Segment Mode"] == "forearm_only"]
    seg_fused = seg_df[seg_df["Segment Mode"] == "fused"]
    
    seg_models = seg_forearm["Model"].values
    n_seg_models = len(seg_models)
    x2 = np.arange(n_seg_models)
    width = 0.35
    
    fa_accs = []
    fu_accs = []
    for val in seg_forearm["Accuracy"].values:
        fa_accs.append(float(val.split("±")[0].strip()))
    for val in seg_fused["Accuracy"].values:
        fu_accs.append(float(val.split("±")[0].strip()))
    
    ax2.bar(x2 - width/2, fa_accs, width, label="Forearm Only",
            color=COLORS["forearm_only"], alpha=0.8)
    ax2.bar(x2 + width/2, fu_accs, width, label="+ Upper Arm",
            color=COLORS["fused"], alpha=0.8)
    
    for i in range(n_seg_models):
        diff = (fu_accs[i] - fa_accs[i]) * 100
        color = '#4CAF50' if diff > 0 else '#F44336'
        arrow = "↑" if diff > 0 else "↓"
        ax2.text(x2[i], max(fa_accs[i], fu_accs[i]) + 0.02,
                f"{arrow}{abs(diff):.1f}%", ha='center', fontsize=9,
                color=color, fontweight='bold')
    
    ax2.set_xticks(x2)
    ax2.set_xticklabels(seg_models, fontsize=11)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_title("NinaPro DB7: Multi-Site Comparison\n(22 Subjects, Forearm vs Forearm+Upper Arm)",
                  fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=10, loc='lower right')
    
    plt.suptitle("Multi-Site EMG Intention Detection: Cross-Subject Evaluation",
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "panel_fig1_overview.png"), dpi=200,
                bbox_inches='tight')
    plt.close()
    print("✅ Saved: panel_fig1_overview.png")


# =========================
# FIGURE 2: Subject variability narrative
# =========================
def figure_subject_variability():
    """Show the high inter-subject variability that motivates this work."""
    # Load per-subject results from DB2
    models = ["RF", "KNN", "SVM", "LDA"]
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Load RF per-subject (best model)
    rf_file = os.path.join(RESULTS_LOSO, "loso_RF_per_subject.csv")
    if not os.path.exists(rf_file):
        print("⚠️ RF results not found")
        return
    
    rf = pd.read_csv(rf_file)
    
    # Sort by accuracy
    rf_sorted = rf.sort_values("accuracy")
    
    colors = plt.cm.RdYlGn(rf_sorted["accuracy"].values)
    
    bars = ax.bar(range(len(rf_sorted)), rf_sorted["accuracy"].values,
                 color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_xticks(range(len(rf_sorted)))
    ax.set_xticklabels([f"S{int(s)}" for s in rf_sorted["subject"]], rotation=45)
    ax.set_ylabel("LOSO Accuracy", fontsize=12)
    ax.set_title("Inter-Subject Variability in EMG Gesture Recognition (RF, DB2)\n"
                 "This variability is WHY cross-subject generalization is hard",
                 fontsize=13, fontweight='bold')
    
    mean_acc = rf["accuracy"].mean()
    ax.axhline(y=mean_acc, color='blue', linestyle='--', alpha=0.5)
    ax.text(len(rf_sorted)-1, mean_acc + 0.01, f"Mean: {mean_acc:.1%}",
            color='blue', fontsize=10)
    
    # Annotate best and worst
    worst_idx = 0
    best_idx = len(rf_sorted) - 1
    ax.annotate(f"Worst: {rf_sorted.iloc[worst_idx]['accuracy']:.1%}",
               xy=(worst_idx, rf_sorted.iloc[worst_idx]['accuracy']),
               xytext=(worst_idx + 2, rf_sorted.iloc[worst_idx]['accuracy'] - 0.05),
               arrowprops=dict(arrowstyle='->', color='red'),
               fontsize=10, color='red', fontweight='bold')
    
    ax.set_ylim(0.75, 1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "panel_fig2_variability.png"), dpi=200)
    plt.close()
    print("✅ Saved: panel_fig2_variability.png")


# =========================
# FIGURE 3: Confusion matrix comparison
# =========================
def figure_confusion_comparison():
    """Side-by-side confusion matrices: DB2 vs DB7 (if available)."""
    # DB2 confusion matrix (RF)
    cm_path = os.path.join(RESULTS_LOSO, "loso_RF_cm.npy")
    if not os.path.exists(cm_path):
        print("⚠️ RF confusion matrix not found")
        return
    
    cm_db2 = np.load(cm_path)
    
    # Check for DB7 confusion matrix
    cm_db7_path = os.path.join(RESULTS_SEG, "fused_RF_cm.npy")
    has_db7 = os.path.exists(cm_db7_path)
    
    if has_db7:
        cm_db7 = np.load(cm_db7_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(7, 5))
    
    # DB2
    gesture_names_db2 = ["Rest", "Fist", "Open", "Pinch", "Point", "ThumbUp"]
    cm_norm = cm_db2.astype(float) / cm_db2.sum(axis=1, keepdims=True)
    
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=gesture_names_db2[:cm_db2.shape[0]],
                yticklabels=gesture_names_db2[:cm_db2.shape[0]],
                ax=ax1, vmin=0, vmax=1)
    ax1.set_title("DB2: Forearm-Only (RF)", fontweight='bold')
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("True")
    
    if has_db7:
        cm_norm_db7 = cm_db7.astype(float) / cm_db7.sum(axis=1, keepdims=True)
        n_classes = cm_db7.shape[0]
        gesture_labels = [f"G{i}" for i in range(n_classes)]
        
        sns.heatmap(cm_norm_db7, annot=True, fmt=".2f", cmap="Oranges",
                    xticklabels=gesture_labels,
                    yticklabels=gesture_labels,
                    ax=ax2, vmin=0, vmax=1)
        ax2.set_title("DB7: Multi-Site Fused (RF)", fontweight='bold')
        ax2.set_xlabel("Predicted")
        ax2.set_ylabel("True")
    
    plt.suptitle("LOSO Confusion Matrices (Row-Normalized)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "panel_fig3_confusion.png"), dpi=200)
    plt.close()
    print("✅ Saved: panel_fig3_confusion.png")


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    print("=" * 60)
    print("GENERATING PANEL PRESENTATION FIGURES")
    print("=" * 60)
    
    print("\n📊 Figure 1: Overview comparison...")
    figure_overview()
    
    print("\n📊 Figure 2: Subject variability...")
    figure_subject_variability()
    
    print("\n📊 Figure 3: Confusion matrices...")
    figure_confusion_comparison()
    
    print("\n" + "=" * 60)
    print(f"ALL FIGURES SAVED TO: {OUTPUT_DIR}/")
    print("=" * 60)
    print("\nThese figures are ready for your panel presentation slides.")
    print("Copy them directly into PowerPoint/Google Slides.")
