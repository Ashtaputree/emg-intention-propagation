# Capstone Project Checkpoint — April 20

## Current Project Status
The **EMG Intention Propagation System** now exists in **two complete implementations**: the original Python simulation and a proper **MATLAB/Simulink** rewrite. Both are ready for the April 23rd panel defense.

---

### 1. Original Python Pipeline (Unchanged from Apr 13)
*   `multisite_features.py` — Segment-aware feature extraction (14 features × 12 channels)
*   `loso_evaluation.py` — Leave-One-Subject-Out cross-validation (KNN, LDA, SVM, RF)
*   `segment_comparison.py` — Forearm-only vs Fused accuracy proof
*   `generate_panel_figures.py` — Publication-ready defense figures
*   `serve_simulation.py` — Flask backend streaming predictions
*   `visualizer/` — Three.js 3D hand + Chart.js oscilloscope dashboard

### 2. NEW: MATLAB/Simulink Implementation (`simulink/` folder — 18 files)

#### Core Signal Processing (Exact replica of Python pipeline)
*   `load_db7_subject.m` — Loads NinaPro DB7 `.mat` files (native MATLAB, no scipy needed)
*   `preprocess_emg.m` — Butterworth bandpass 20–450 Hz + 50 Hz IIR notch filter
*   `extract_channel_features.m` — 14 features per channel (MAV, RMS, WL, ZC, SSC, VAR, IEMG, LOG, MNF, MDF, PKF, Kurtosis, Skewness, AR1)
*   `extract_segment_features.m` — Segment-aware grouping (Forearm Ch 1-10, Upper Arm Ch 11-12) + inter-channel correlations
*   `extract_all_features.m` — 200 ms sliding window with 50% overlap

#### Classifiers & Evaluation
*   `run_loso_evaluation.m` — Full LOSO cross-validation with KNN (`fitcknn`), LDA (`fitcdiscr`), SVM (`fitcecoc`), RF (`TreeBagger`), confusion matrices, and per-subject accuracy bars
*   `run_segment_comparison.m` — Bar chart comparing forearm-only vs fused accuracy across all 4 models
*   `generate_panel_figures.m` — 4 figures: temporal cascade, EMG heatmap, feature importance, prediction timeline

#### Simulink Block Diagram Model
*   `build_simulink_model.m` — Programmatically creates `emg_intention_sim.slx` with:
    - `From Workspace` sources (EMG timeseries + labels)
    - `MATLAB Function` blocks for buffering, feature extraction, classification
    - `Scope` blocks for raw EMG, predictions, and true-vs-predicted comparison
    - `Display` block for current gesture name
*   `block_emg_buffer.m` — Sliding window buffer (400 samples, 50% overlap) using persistent variables
*   `block_label_buffer.m` — Majority-vote label buffer (codegen-compatible manual loop)
*   `block_feature_extraction.m` — All 14 features re-implemented for Simulink code generation (manual FFT, kurtosis, skewness instead of `pwelch`/`kurtosis`/`skewness`)
*   `block_classifier.m` — KNN prediction via `coder.extrinsic` to access workspace model at runtime

#### Standalone Real-Time Demo
*   `realtime_simulation.m` — Full live dashboard in native MATLAB graphics (no Simulink license needed):
    - Finger activation bar chart (5 fingers, color-coded)
    - Confidence gauge with color indicators
    - EMG oscilloscope (3-channel live trace)
    - Prediction timeline (stairs plot: predicted vs true)
    - Same rest-frame skipping logic as Python's `serve_simulation.py`

#### Setup
*   `setup_paths.m` — Adds all functions to MATLAB path
*   `main_simulink_pipeline.m` — Master script: runs Steps 1–8 end-to-end (load → preprocess → features → train → Simulink → figures → comparison)
*   `README.m` — Full documentation with file listing and Python equivalents

---

## How to Run

### Python Demo (Same as before)
```
python serve_simulation.py
# Open visualizer/index.html in browser
```

### MATLAB/Simulink (NEW)
```matlab
cd('C:\...\Capstone\simulink')
setup_paths
main_simulink_pipeline       % Full pipeline + Simulink model
% OR
realtime_simulation          % Just the live demo
```

---

## The Panel Defense Strategy (Updated)

*   **Slide 1:** Introduce "Intention Propagation" concept
*   **Slide 2:** Temporal cascade diagram (upper arm fires before forearm)
*   **Slide 3:** Segment comparison bar chart (fused > forearm-only)
*   **Slide 4:** MATLAB/Simulink block diagram — shows engineering-grade signal processing pipeline
*   **Live Demo Options:**
    - **Option A (Browser):** `python serve_simulation.py` + `visualizer/index.html` — 3D hand
    - **Option B (MATLAB):** `realtime_simulation` — native MATLAB dashboard with finger bars, oscilloscope, confidence gauge
    - **Option C (Simulink):** Open `emg_intention_sim.slx` → Play — proper block-diagram simulation with scopes

## Required MATLAB Toolboxes
| Toolbox | Used By |
|---|---|
| Signal Processing Toolbox | `preprocess_emg.m`, `extract_channel_features.m` |
| Statistics & ML Toolbox | All classifier training and prediction |
| Simulink *(optional)* | `build_simulink_model.m` only |

## Next Steps (Before Apr 23)
*   Run `main_simulink_pipeline` on the lab machine to verify all toolboxes are available
*   If Simulink is not available, the `realtime_simulation.m` standalone demo covers the same ground
*   Optionally record a short screen capture of the MATLAB dashboard running for a backup video
