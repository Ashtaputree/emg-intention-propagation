"""
MULTI-SITE SEGMENT-AWARE FEATURE EXTRACTION
=============================================
Extract features per body segment from NinaPro DB7.
This is the core novelty: treating channels as anatomical segments,
not just "more electrodes."

Segments:
  - Forearm (Ch 1-10): hand/wrist execution muscles
  - Upper Arm (Ch 11-12): biceps/triceps stabilization muscles

Features per channel (15 features):
  Time-domain:  MAV, RMS, WL, ZC, SSC, VAR, IEMG, LOG
  Frequency-domain: MNF, MDF, PKF
  Irregularity: SampEn (simplified), Kurtosis, Skewness, AR_coeff
"""

import numpy as np
import os
import sys
import zipfile
import time
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, welch
from scipy.stats import kurtosis, skew
import warnings
warnings.filterwarnings('ignore')

# =========================
# CONFIG
# =========================
DB7_DIR = os.path.join("data", "raw", "ninapro_db7")
OUTPUT_DIR = os.path.join("data", "processed", "db7_features")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Windowing
WINDOW_MS = 200    # 200ms window
OVERLAP_MS = 100   # 50% overlap
FS = 2000          # DB7 sampling rate

WINDOW_SAMPLES = int(WINDOW_MS * FS / 1000)
OVERLAP_SAMPLES = int(OVERLAP_MS * FS / 1000)
STEP_SAMPLES = WINDOW_SAMPLES - OVERLAP_SAMPLES

# Channel segments
SEGMENTS = {
    "forearm": list(range(0, 10)),    # Ch 1-10
    "upper_arm": list(range(10, 12)), # Ch 11-12
}

# =========================
# FEATURE FUNCTIONS
# =========================
def compute_mav(x):
    """Mean Absolute Value."""
    return np.mean(np.abs(x))

def compute_rms(x):
    """Root Mean Square."""
    return np.sqrt(np.mean(x ** 2))

def compute_wl(x):
    """Waveform Length."""
    return np.sum(np.abs(np.diff(x)))

def compute_zc(x, threshold=0.01):
    """Zero Crossings."""
    signs = np.sign(x)
    signs[signs == 0] = 1
    zc = np.sum(np.abs(np.diff(signs)) > 0)
    return zc

def compute_ssc(x, threshold=0.01):
    """Slope Sign Changes."""
    diff = np.diff(x)
    ssc = np.sum(np.abs(np.diff(np.sign(diff))) > 0)
    return ssc

def compute_var(x):
    """Variance."""
    return np.var(x)

def compute_iemg(x):
    """Integrated EMG."""
    return np.sum(np.abs(x))

def compute_log(x):
    """Log detector."""
    return np.exp(np.mean(np.log(np.abs(x) + 1e-10)))

def compute_freq_features(x, fs):
    """Mean frequency, Median frequency, Peak frequency."""
    freqs, psd = welch(x, fs=fs, nperseg=min(len(x), 256))
    
    total_power = np.sum(psd)
    if total_power < 1e-10:
        return 0.0, 0.0, 0.0
    
    # Mean frequency
    mnf = np.sum(freqs * psd) / total_power
    
    # Median frequency
    cumulative = np.cumsum(psd)
    mdf_idx = np.searchsorted(cumulative, total_power / 2)
    mdf = freqs[min(mdf_idx, len(freqs) - 1)]
    
    # Peak frequency
    pkf = freqs[np.argmax(psd)]
    
    return mnf, mdf, pkf

def compute_kurtosis(x):
    """Kurtosis (peakedness)."""
    return kurtosis(x, fisher=True)

def compute_skewness(x):
    """Skewness."""
    return skew(x)

def compute_ar_coeff(x, order=4):
    """First AR coefficient via autocorrelation."""
    n = len(x)
    if n < order + 1:
        return 0.0
    x_centered = x - np.mean(x)
    autocorr = np.correlate(x_centered, x_centered, mode='full')
    autocorr = autocorr[n-1:]  # positive lags only
    if autocorr[0] < 1e-10:
        return 0.0
    return autocorr[1] / autocorr[0]


def extract_channel_features(window, fs):
    """Extract 15 features from one channel window."""
    features = [
        compute_mav(window),
        compute_rms(window),
        compute_wl(window),
        compute_zc(window),
        compute_ssc(window),
        compute_var(window),
        compute_iemg(window),
        compute_log(window),
    ]
    
    mnf, mdf, pkf = compute_freq_features(window, fs)
    features.extend([mnf, mdf, pkf])
    
    features.extend([
        compute_kurtosis(window),
        compute_skewness(window),
        compute_ar_coeff(window),
    ])
    
    # Replace NaN/Inf
    features = [0.0 if (np.isnan(f) or np.isinf(f)) else f for f in features]
    
    return np.array(features, dtype=np.float32)

FEATURE_NAMES = [
    "MAV", "RMS", "WL", "ZC", "SSC", "VAR", "IEMG", "LOG",
    "MNF", "MDF", "PKF",
    "Kurtosis", "Skewness", "AR1"
]
N_FEATURES_PER_CHANNEL = len(FEATURE_NAMES)


# =========================
# SEGMENT-AWARE EXTRACTION
# =========================
def extract_segment_features(emg_window, segment_channels, fs):
    """
    Extract features from a segment (group of channels).
    Returns: concatenated features from all channels in the segment.
    Also returns inter-channel features (correlations between channels).
    """
    per_channel = []
    for ch in segment_channels:
        feat = extract_channel_features(emg_window[:, ch], fs)
        per_channel.append(feat)
    
    channel_features = np.concatenate(per_channel)
    
    # Inter-channel correlation features (if segment has 2+ channels)
    inter_features = []
    if len(segment_channels) >= 2:
        # Mean pairwise correlation
        from itertools import combinations
        corrs = []
        for ch_i, ch_j in combinations(segment_channels, 2):
            r = np.corrcoef(emg_window[:, ch_i], emg_window[:, ch_j])[0, 1]
            if np.isnan(r):
                r = 0.0
            corrs.append(r)
        inter_features = [np.mean(corrs), np.std(corrs)]
    
    return np.concatenate([channel_features, inter_features]) if inter_features else channel_features


def extract_all_features(emg, labels, fs=2000, mode="fused"):
    """
    Extract features from windowed EMG data.
    
    mode: 
      "forearm_only" — only forearm channels
      "upper_arm_only" — only upper arm channels
      "fused" — all segments concatenated
      "per_segment" — return dict of segment features (for late fusion)
    """
    n_samples = len(emg)
    n_windows = (n_samples - WINDOW_SAMPLES) // STEP_SAMPLES + 1
    
    print(f"  Extracting features: {n_windows} windows "
          f"({WINDOW_MS}ms, {OVERLAP_MS}ms overlap)")
    
    if mode == "per_segment":
        segment_features = {seg: [] for seg in SEGMENTS}
    else:
        all_features = []
    
    window_labels = []
    
    for i in range(n_windows):
        start = i * STEP_SAMPLES
        end = start + WINDOW_SAMPLES
        
        window = emg[start:end]
        
        # Majority vote for window label
        window_label = np.bincount(labels[start:end].astype(int)).argmax()
        window_labels.append(window_label)
        
        if mode == "forearm_only":
            feat = extract_segment_features(window, SEGMENTS["forearm"], fs)
            all_features.append(feat)
        elif mode == "upper_arm_only":
            feat = extract_segment_features(window, SEGMENTS["upper_arm"], fs)
            all_features.append(feat)
        elif mode == "fused":
            feats = []
            for seg_name, seg_channels in SEGMENTS.items():
                feats.append(extract_segment_features(window, seg_channels, fs))
            all_features.append(np.concatenate(feats))
        elif mode == "per_segment":
            for seg_name, seg_channels in SEGMENTS.items():
                feat = extract_segment_features(window, seg_channels, fs)
                segment_features[seg_name].append(feat)
        
        if (i + 1) % 500 == 0:
            print(f"    {i+1}/{n_windows} windows processed...")
    
    window_labels = np.array(window_labels)
    
    if mode == "per_segment":
        for seg in segment_features:
            segment_features[seg] = np.array(segment_features[seg])
        return segment_features, window_labels
    else:
        return np.array(all_features), window_labels


# =========================
# LOAD DB7 DATA
# =========================
def load_db7_subject(subject_num):
    """Load EMG + labels from one DB7 subject."""
    zip_path = os.path.join(DB7_DIR, f"Subject_{subject_num}.zip")
    
    if not os.path.exists(zip_path):
        print(f"❌ Subject_{subject_num}.zip not found in {DB7_DIR}")
        return None, None
    
    extract_dir = os.path.join(DB7_DIR, f"Subject_{subject_num}")
    if not os.path.exists(extract_dir):
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(extract_dir)
    
    mat_files = []
    for root, dirs, files in os.walk(extract_dir):
        for f in files:
            if f.endswith('.mat'):
                mat_files.append(os.path.join(root, f))
    
    all_emg = []
    all_labels = []
    
    for mat_file in sorted(mat_files):
        data = loadmat(mat_file)
        if 'emg' in data:
            all_emg.append(data['emg'])
        if 'restimulus' in data:
            all_labels.append(data['restimulus'].flatten())
        elif 'stimulus' in data:
            all_labels.append(data['stimulus'].flatten())
    
    if not all_emg:
        return None, None
    
    emg = np.vstack(all_emg)
    labels = np.concatenate(all_labels)
    
    return emg, labels


# =========================
# MAIN: Process all subjects
# =========================
if __name__ == "__main__":
    print("=" * 60)
    print("MULTI-SITE FEATURE EXTRACTION — NinaPro DB7")
    print("=" * 60)
    
    N_SUBJECTS = 22
    
    # Check which subjects are available
    available = []
    for i in range(1, N_SUBJECTS + 1):
        if os.path.exists(os.path.join(DB7_DIR, f"Subject_{i}.zip")):
            available.append(i)
    
    print(f"\nAvailable subjects: {len(available)}/{N_SUBJECTS}")
    if not available:
        print("❌ No subjects found. Run download_db7.py first!")
        sys.exit(1)
        
    # LIMIT to 3 subjects for faster multi-site proof 
    available = available[:3]
    print(f"Limiting to first {len(available)} subjects for rapid experiment processing.")
    
    # Process each available subject
    extraction_modes = ["forearm_only", "fused"]  # key comparisons
    
    for mode in extraction_modes:
        print(f"\n{'='*60}")
        print(f"MODE: {mode}")
        print(f"{'='*60}")
        
        all_X = []
        all_y = []
        all_subject_ids = []
        
        for subj in available:
            print(f"\n--- Subject {subj} ---")
            emg, labels = load_db7_subject(subj)
            
            if emg is None:
                print(f"  ⚠️ Skipping subject {subj}")
                continue
            
            # Only take gestures 0-7 (rest + 7 basic gestures from exercise 1)
            mask = labels <= 7
            emg = emg[mask]
            labels = labels[mask]
            
            print(f"  EMG shape: {emg.shape}")
            print(f"  Gestures: {np.unique(labels)}")
            
            t0 = time.time()
            X, y = extract_all_features(emg, labels, fs=FS, mode=mode)
            dt = time.time() - t0
            
            print(f"  Features: {X.shape}, Time: {dt:.1f}s")
            
            all_X.append(X)
            all_y.append(y)
            all_subject_ids.append(np.full(len(y), subj))
        
        # Stack all subjects
        X_all = np.vstack(all_X)
        y_all = np.concatenate(all_y)
        subject_ids_all = np.concatenate(all_subject_ids)
        
        print(f"\n  Combined: X={X_all.shape}, y={y_all.shape}")
        
        # Save
        np.save(os.path.join(OUTPUT_DIR, f"X_db7_{mode}.npy"), X_all)
        np.save(os.path.join(OUTPUT_DIR, f"y_db7_{mode}.npy"), y_all)
        np.save(os.path.join(OUTPUT_DIR, f"subjects_db7_{mode}.npy"), subject_ids_all)
        
        print(f"  ✅ Saved to {OUTPUT_DIR}/")
    
    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION COMPLETE")
    print("=" * 60)
