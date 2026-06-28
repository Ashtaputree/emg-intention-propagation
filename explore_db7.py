"""
EXPLORE NinaPro DB7 — Multi-Site EMG Data
==========================================
Load one subject from DB7, visualize EMG from forearm vs upper arm channels.
This generates the "money slide" for the panel: multi-site activation patterns.

DB7 Channel Map:
  Ch 1-8:   Forearm (ring around radio-humeral joint)
  Ch 9-10:  Forearm (flexor/extensor digitorum)
  Ch 11:    BICEPS BRACHII  (upper arm)
  Ch 12:    TRICEPS BRACHII (upper arm)
"""

import numpy as np
import os
import sys
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.io import loadmat
from scipy.signal import butter, filtfilt
import warnings
warnings.filterwarnings('ignore')

# =========================
# CONFIG
# =========================
DB7_DIR = os.path.join("data", "raw", "ninapro_db7")
OUTPUT_DIR = os.path.join("results_db7")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Channel groupings (0-indexed)
SEGMENTS = {
    "forearm_ring": list(range(0, 8)),    # Ch 1-8
    "forearm_muscle": list(range(8, 10)), # Ch 9-10
    "upper_arm": list(range(10, 12)),     # Ch 11-12 (biceps, triceps)
}

SEGMENT_LABELS = {
    "forearm_ring": "Forearm (Ring, Ch 1-8)",
    "forearm_muscle": "Forearm (Flex/Ext, Ch 9-10)",
    "upper_arm": "Upper Arm (Biceps/Triceps, Ch 11-12)",
}

SEGMENT_COLORS = {
    "forearm_ring": "#2196F3",
    "forearm_muscle": "#4CAF50",
    "upper_arm": "#FF5722",
}

# =========================
# LOAD DATA
# =========================
def find_subject_file(subject_num):
    """Find and extract DB7 subject data."""
    zip_path = os.path.join(DB7_DIR, f"Subject_{subject_num}.zip")
    
    if not os.path.exists(zip_path):
        print(f"❌ Subject_{subject_num}.zip not found in {DB7_DIR}")
        print(f"   Run download_db7.py first!")
        sys.exit(1)
    
    # Extract zip to temp location
    extract_dir = os.path.join(DB7_DIR, f"Subject_{subject_num}")
    if not os.path.exists(extract_dir):
        print(f"Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(extract_dir)
    
    # Find .mat files
    mat_files = []
    for root, dirs, files in os.walk(extract_dir):
        for f in files:
            if f.endswith('.mat'):
                mat_files.append(os.path.join(root, f))
    
    return sorted(mat_files)


def load_db7_subject(subject_num):
    """Load EMG + labels from one DB7 subject."""
    mat_files = find_subject_file(subject_num)
    
    if not mat_files:
        print(f"❌ No .mat files found for Subject {subject_num}")
        sys.exit(1)
    
    print(f"\nFound {len(mat_files)} exercise files for Subject {subject_num}:")
    for f in mat_files:
        print(f"  {os.path.basename(f)}")
    
    all_emg = []
    all_labels = []
    all_repetitions = []
    
    for mat_file in mat_files:
        data = loadmat(mat_file)
        
        # Print available keys (first file only)
        if mat_file == mat_files[0]:
            print(f"\n  Keys in .mat file: {[k for k in data.keys() if not k.startswith('_')]}")
        
        # EMG data
        if 'emg' in data:
            emg = data['emg']
            all_emg.append(emg)
            print(f"  {os.path.basename(mat_file)}: EMG shape = {emg.shape}")
        
        # Labels
        if 'restimulus' in data:
            all_labels.append(data['restimulus'].flatten())
        elif 'stimulus' in data:
            all_labels.append(data['stimulus'].flatten())
        
        # Repetitions
        if 'rerepetition' in data:
            all_repetitions.append(data['rerepetition'].flatten())
        elif 'repetition' in data:
            all_repetitions.append(data['repetition'].flatten())
    
    emg = np.vstack(all_emg)
    labels = np.concatenate(all_labels)
    reps = np.concatenate(all_repetitions) if all_repetitions else None
    
    print(f"\n  Total EMG shape: {emg.shape}")
    print(f"  Total labels:    {labels.shape}")
    print(f"  Unique gestures: {np.unique(labels)}")
    print(f"  EMG channels:    {emg.shape[1]}")
    
    return emg, labels, reps


def bandpass_filter(data, lowcut=20, highcut=450, fs=2000, order=4):
    """Apply bandpass filter to EMG data."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = min(highcut / nyq, 0.99)
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data, axis=0)


def compute_envelope(emg, window_ms=100, fs=2000):
    """Compute EMG envelope (RMS over sliding window)."""
    window = int(window_ms * fs / 1000)
    emg_rect = np.abs(emg)
    # Moving average
    kernel = np.ones(window) / window
    envelope = np.apply_along_axis(
        lambda x: np.convolve(x, kernel, mode='same'), 0, emg_rect
    )
    return envelope


# =========================
# PLOT 1: OVERVIEW OF ALL CHANNELS
# =========================
def plot_channel_overview(emg, labels, fs=2000, duration_sec=30):
    """Plot all 12 EMG channels color-coded by segment."""
    n_samples = min(duration_sec * fs, len(emg))
    t = np.arange(n_samples) / fs
    
    fig, axes = plt.subplots(12, 1, figsize=(16, 14), sharex=True)
    fig.suptitle("NinaPro DB7: 12-Channel EMG Overview (Multi-Site)",
                 fontsize=14, fontweight='bold')
    
    for ch in range(12):
        ax = axes[ch]
        # Determine segment
        if ch < 8:
            seg = "forearm_ring"
        elif ch < 10:
            seg = "forearm_muscle"
        else:
            seg = "upper_arm"
        
        color = SEGMENT_COLORS[seg]
        ax.plot(t, emg[:n_samples, ch], color=color, linewidth=0.3, alpha=0.8)
        ax.set_ylabel(f"Ch{ch+1}", fontsize=8, rotation=0, ha='right')
        ax.tick_params(labelsize=7)
        
        # Shade active gesture regions
        active = labels[:n_samples] > 0
        if np.any(active):
            ax.fill_between(t, ax.get_ylim()[0], ax.get_ylim()[1],
                           where=active, alpha=0.1, color='gray')
    
    axes[-1].set_xlabel("Time (s)", fontsize=11)
    
    # Add segment labels on right side
    for ch, ax in enumerate(axes):
        if ch == 3:
            ax.annotate("FOREARM\n(ring)", xy=(1.02, 0.5),
                       xycoords='axes fraction', fontsize=9,
                       color=SEGMENT_COLORS["forearm_ring"], fontweight='bold')
        elif ch == 8:
            ax.annotate("FOREARM\n(muscle)", xy=(1.02, 0.5),
                       xycoords='axes fraction', fontsize=9,
                       color=SEGMENT_COLORS["forearm_muscle"], fontweight='bold')
        elif ch == 10:
            ax.annotate("UPPER\nARM", xy=(1.02, 0.5),
                       xycoords='axes fraction', fontsize=9,
                       color=SEGMENT_COLORS["upper_arm"], fontweight='bold')
    
    plt.tight_layout(rect=[0, 0, 0.95, 0.96])
    plt.savefig(os.path.join(OUTPUT_DIR, "db7_channel_overview.png"), dpi=150)
    plt.close()
    print("✅ Saved: results_db7/db7_channel_overview.png")


# =========================
# PLOT 2: MONEY SLIDE — Segment Activation Comparison
# =========================
def plot_segment_activation(emg, labels, reps, fs=2000, gesture_id=1):
    """
    THE MONEY SLIDE for the panel.
    Show how forearm vs upper arm activate during the same gesture.
    """
    # Filter EMG
    emg_filt = bandpass_filter(emg, fs=fs)
    envelope = compute_envelope(emg_filt, window_ms=150, fs=fs)
    
    # Find instances of the target gesture
    gesture_mask = labels == gesture_id
    if not np.any(gesture_mask):
        print(f"⚠️ Gesture {gesture_id} not found, trying gesture 1")
        gesture_id = 1
        gesture_mask = labels == gesture_id
    
    # Get transitions (gesture start/end points)
    diff = np.diff(gesture_mask.astype(int))
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1
    
    if len(starts) == 0:
        print("⚠️ No gesture transitions found")
        return
    
    # Take first few repetitions with some context
    n_reps = min(3, len(starts))
    
    fig, axes = plt.subplots(3, n_reps, figsize=(5*n_reps, 8), sharey='row')
    if n_reps == 1:
        axes = axes.reshape(-1, 1)
    
    fig.suptitle(f"Multi-Site Activation: Gesture {gesture_id} — Forearm vs Upper Arm",
                 fontsize=14, fontweight='bold')
    
    for rep_i in range(n_reps):
        # Extract window around gesture
        start = max(0, starts[rep_i] - int(0.5 * fs))  # 0.5s before
        end_idx = ends[rep_i] if rep_i < len(ends) else starts[rep_i] + int(3 * fs)
        end = min(len(emg), end_idx + int(0.5 * fs))    # 0.5s after
        
        t = np.arange(end - start) / fs
        gesture_active = labels[start:end] > 0
        
        # Row 1: Forearm ring (mean envelope across Ch 1-8)
        forearm_env = np.mean(envelope[start:end, 0:8], axis=1)
        axes[0, rep_i].plot(t, forearm_env, color=SEGMENT_COLORS["forearm_ring"],
                           linewidth=1.5)
        axes[0, rep_i].fill_between(t, 0, forearm_env, alpha=0.3,
                                    color=SEGMENT_COLORS["forearm_ring"])
        axes[0, rep_i].fill_between(t, 0, axes[0, rep_i].get_ylim()[1] if axes[0, rep_i].get_ylim()[1] > 0 else 1,
                                    where=gesture_active, alpha=0.1, color='gray')
        axes[0, rep_i].set_title(f"Rep {rep_i+1}", fontsize=11)
        
        # Row 2: Forearm muscles (mean envelope Ch 9-10)
        muscle_env = np.mean(envelope[start:end, 8:10], axis=1)
        axes[1, rep_i].plot(t, muscle_env, color=SEGMENT_COLORS["forearm_muscle"],
                           linewidth=1.5)
        axes[1, rep_i].fill_between(t, 0, muscle_env, alpha=0.3,
                                    color=SEGMENT_COLORS["forearm_muscle"])
        axes[1, rep_i].fill_between(t, 0, axes[1, rep_i].get_ylim()[1] if axes[1, rep_i].get_ylim()[1] > 0 else 1,
                                    where=gesture_active, alpha=0.1, color='gray')
        
        # Row 3: Upper arm (mean envelope Ch 11-12)
        upper_env = np.mean(envelope[start:end, 10:12], axis=1)
        axes[2, rep_i].plot(t, upper_env, color=SEGMENT_COLORS["upper_arm"],
                           linewidth=1.5)
        axes[2, rep_i].fill_between(t, 0, upper_env, alpha=0.3,
                                    color=SEGMENT_COLORS["upper_arm"])
        axes[2, rep_i].fill_between(t, 0, axes[2, rep_i].get_ylim()[1] if axes[2, rep_i].get_ylim()[1] > 0 else 1,
                                    where=gesture_active, alpha=0.1, color='gray')
        
        axes[2, rep_i].set_xlabel("Time (s)", fontsize=10)
    
    axes[0, 0].set_ylabel("Forearm Ring\n(Ch 1-8)", fontsize=10,
                          color=SEGMENT_COLORS["forearm_ring"], fontweight='bold')
    axes[1, 0].set_ylabel("Forearm Muscle\n(Ch 9-10)", fontsize=10,
                          color=SEGMENT_COLORS["forearm_muscle"], fontweight='bold')
    axes[2, 0].set_ylabel("Upper Arm\n(Ch 11-12)", fontsize=10,
                          color=SEGMENT_COLORS["upper_arm"], fontweight='bold')
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, "db7_segment_activation.png"), dpi=150)
    plt.close()
    print("✅ Saved: results_db7/db7_segment_activation.png")


# =========================
# PLOT 3: Temporal Onset Analysis
# =========================
def plot_temporal_onset(emg, labels, fs=2000, gesture_id=1):
    """
    Show that muscles activate in sequence:
    upper arm stabilizes → forearm activates → fine motor execution
    """
    emg_filt = bandpass_filter(emg, fs=fs)
    envelope = compute_envelope(emg_filt, window_ms=100, fs=fs)
    
    # Find gesture starts
    gesture_mask = labels == gesture_id
    diff = np.diff(gesture_mask.astype(int))
    starts = np.where(diff == 1)[0] + 1
    
    if len(starts) < 2:
        print("⚠️ Not enough gesture repetitions for onset analysis")
        return
    
    # Average across repetitions
    window_before = int(0.3 * fs)  # 300ms before onset
    window_after = int(1.5 * fs)   # 1.5s after onset
    
    aligned_forearm = []
    aligned_muscle = []
    aligned_upper = []
    
    for s in starts:
        start = s - window_before
        end = s + window_after
        if start < 0 or end > len(envelope):
            continue
        
        # Mean envelope per segment
        aligned_forearm.append(np.mean(envelope[start:end, 0:8], axis=1))
        aligned_muscle.append(np.mean(envelope[start:end, 8:10], axis=1))
        aligned_upper.append(np.mean(envelope[start:end, 10:12], axis=1))
    
    if not aligned_forearm:
        print("⚠️ No valid repetitions for onset analysis")
        return
    
    # Average across repetitions
    mean_forearm = np.mean(aligned_forearm, axis=0)
    mean_muscle = np.mean(aligned_muscle, axis=0)
    mean_upper = np.mean(aligned_upper, axis=0)
    
    # Normalize each to [0, 1]
    def normalize(x):
        mn, mx = x.min(), x.max()
        if mx - mn < 1e-10:
            return x * 0
        return (x - mn) / (mx - mn)
    
    mean_forearm = normalize(mean_forearm)
    mean_muscle = normalize(mean_muscle)
    mean_upper = normalize(mean_upper)
    
    t = np.arange(len(mean_forearm)) / fs - (window_before / fs)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    ax.plot(t, mean_upper, color=SEGMENT_COLORS["upper_arm"],
            linewidth=2.5, label="Upper Arm (Biceps/Triceps)")
    ax.plot(t, mean_muscle, color=SEGMENT_COLORS["forearm_muscle"],
            linewidth=2.5, label="Forearm (Flex/Ext Digitorum)")
    ax.plot(t, mean_forearm, color=SEGMENT_COLORS["forearm_ring"],
            linewidth=2.5, label="Forearm (Ring)")
    
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.5, label='Gesture onset')
    ax.fill_betweenx([0, 1], 0, t[-1], alpha=0.05, color='green')
    
    ax.set_xlabel("Time relative to gesture onset (s)", fontsize=12)
    ax.set_ylabel("Normalized EMG Envelope", fontsize=12)
    ax.set_title(f"Temporal Muscle Activation Sequence — Gesture {gesture_id}\n"
                 f"(Averaged over {len(aligned_forearm)} repetitions)",
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-0.05, 1.1)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "db7_temporal_onset.png"), dpi=150)
    plt.close()
    print("✅ Saved: results_db7/db7_temporal_onset.png")


# =========================
# PLOT 4: Per-segment feature importance stats
# =========================
def plot_segment_statistics(emg, labels, fs=2000):
    """Compare signal characteristics across segments."""
    # Compute per-segment stats for active vs rest
    rest_mask = labels == 0
    active_mask = labels > 0
    
    segments = {
        "Forearm Ring\n(Ch 1-8)": slice(0, 8),
        "Forearm Muscle\n(Ch 9-10)": slice(8, 10),
        "Upper Arm\n(Ch 11-12)": slice(10, 12),
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    
    # 1. RMS comparison (rest vs active)
    rest_rms = []
    active_rms = []
    seg_names = []
    colors = [SEGMENT_COLORS["forearm_ring"], SEGMENT_COLORS["forearm_muscle"],
              SEGMENT_COLORS["upper_arm"]]
    
    for name, ch_slice in segments.items():
        seg_names.append(name)
        rest_rms.append(np.sqrt(np.mean(emg[rest_mask][:, ch_slice] ** 2)))
        active_rms.append(np.sqrt(np.mean(emg[active_mask][:, ch_slice] ** 2)))
    
    x = np.arange(len(seg_names))
    axes[0].bar(x - 0.15, rest_rms, 0.3, label="Rest", color='lightgray')
    axes[0].bar(x + 0.15, active_rms, 0.3, label="Active", color=colors)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seg_names, fontsize=9)
    axes[0].set_ylabel("RMS Amplitude")
    axes[0].set_title("Signal Power by Segment", fontweight='bold')
    axes[0].legend()
    
    # 2. SNR (signal-to-noise ratio: active RMS / rest RMS)
    snr = [a / r if r > 0 else 0 for a, r in zip(active_rms, rest_rms)]
    axes[1].bar(x, snr, color=colors, alpha=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(seg_names, fontsize=9)
    axes[1].set_ylabel("SNR (Active/Rest RMS)")
    axes[1].set_title("Signal-to-Noise Ratio", fontweight='bold')
    axes[1].axhline(y=1, color='red', linestyle='--', alpha=0.5)
    
    # 3. Per-gesture activation strength
    unique_gestures = np.unique(labels[labels > 0])
    n_gestures = len(unique_gestures)
    
    for i, (name, ch_slice) in enumerate(segments.items()):
        gesture_rms = []
        for g in unique_gestures:
            g_mask = labels == g
            gesture_rms.append(np.sqrt(np.mean(emg[g_mask][:, ch_slice] ** 2)))
        axes[2].plot(unique_gestures, gesture_rms, 'o-', color=colors[i],
                    label=name.replace('\n', ' '), linewidth=2, markersize=6)
    
    axes[2].set_xlabel("Gesture ID")
    axes[2].set_ylabel("RMS Amplitude")
    axes[2].set_title("Per-Gesture Activation", fontweight='bold')
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)
    
    plt.suptitle("NinaPro DB7: Segment-Level Signal Analysis", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, "db7_segment_stats.png"), dpi=150)
    plt.close()
    print("✅ Saved: results_db7/db7_segment_stats.png")


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    print("=" * 60)
    print("EXPLORE NinaPro DB7 — Multi-Site EMG")
    print("=" * 60)
    
    # Try subject 1
    subject = 1
    emg, labels, reps = load_db7_subject(subject)
    
    print(f"\n--- Generating plots ---")
    
    # Plot 1: Channel overview
    print("\n📊 Plot 1: Channel overview...")
    plot_channel_overview(emg, labels)
    
    # Plot 2: Segment activation (money slide)
    print("\n📊 Plot 2: Segment activation comparison...")
    # Try a few gestures to find a good one
    for g in [1, 2, 3]:
        if np.sum(labels == g) > 1000:
            plot_segment_activation(emg, labels, reps, gesture_id=g)
            break
    
    # Plot 3: Temporal onset
    print("\n📊 Plot 3: Temporal onset analysis...")
    for g in [1, 2, 3]:
        if np.sum(labels == g) > 1000:
            plot_temporal_onset(emg, labels, gesture_id=g)
            break
    
    # Plot 4: Segment statistics
    print("\n📊 Plot 4: Segment statistics...")
    plot_segment_statistics(emg, labels)
    
    print("\n" + "=" * 60)
    print("EXPLORATION COMPLETE")
    print(f"All plots saved to: {OUTPUT_DIR}/")
    print("=" * 60)
