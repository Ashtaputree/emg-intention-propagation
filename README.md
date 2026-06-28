# EMG Intention Propagation System

An advanced biomedical engineering framework for real-time electromyography (EMG) signal processing, feature extraction, and gesture prediction. This system enables the translation of forearm and upper-arm muscle activity into joint activations, bridging the gap between physiological signals and mechanical control (e.g., prosthetic hands).

---

## 📌 Project Status: Work in Progress
This project is an ongoing research and development effort:
* **Completed:** End-to-end Python processing pipeline, Leave-One-Subject-Out (LOSO) cross-validation, real-time Three.js visualization dashboard, and a complete MATLAB/Simulink real-time emulation replica.
* **In Progress:** Physical hardware-in-the-loop (HIL) integration, prosthetic hand synchronization, and further optimization of classification latency.

---

## 🎯 Goal & Objectives
The core objective of the **EMG Intention Propagation System** is to decode multi-channel EMG signals into intent gestures.
1. **Denoising & Filtering:** Process raw EMG signals using Butterworth bandpass filters (20–450 Hz) and IIR notch filters (50 Hz) to eliminate motion artifacts and electrical hum.
2. **Feature Extraction:** Compute 14 time-domain and frequency-domain features (MAV, RMS, WL, ZC, SSC, VAR, IEMG, LOG, MNF, MDF, PKF, Kurtosis, Skewness, AR1) across 12 channels in 200 ms sliding windows.
3. **Classification & Fusion:** Implement multi-model classification (KNN, LDA, SVM, RF) using Leave-One-Subject-Out (LOSO) cross-validation, comparing forearm-only signals against forearm/upper-arm fused feature spaces.
4. **Real-Time Emulation:** Stream predictions via a Flask server to a Three.js 3D hand visualizer, or run hardware-compatible simulations directly in MATLAB/Simulink.

---

## 📂 Repository Structure

The repository contains two parallel implementations:

### 1. Python Pipeline (`/`)
*   `multisite_features.py` — Segment-aware feature extraction (14 features × 12 channels).
*   `loso_evaluation.py` — Full cross-validation suite for model benchmarking.
*   `serve_simulation.py` — Flask server streaming real-time predictions.
*   `visualizer/` — Three.js 3D hand and Chart.js oscilloscope dashboard.

### 2. MATLAB & Simulink Implementation (`/simulink`)
*   `main_simulink_pipeline.m` — Master script running the entire pipeline (load → filter → extract → train → model build).
*   `build_simulink_model.m` — Programmatic builder for the `emg_intention_sim.slx` Simulink model.
*   `realtime_simulation.m` — Interactive standalone MATLAB dashboard (visualizes confidence gauges, signal scopes, and joint activations).

---

## ⚡ Quick Start

### Python Visualizer Demo
1. Install dependencies:
   ```bash
   pip install flask numpy scikit-learn joblib
   ```
2. Start the Flask streaming backend:
   ```bash
   python serve_simulation.py
   ```
3. Open `visualizer/index.html` in your web browser to view the interactive 3D hand.

### MATLAB Dashboard
1. Open MATLAB and navigate to the `simulink` directory:
   ```matlab
   cd('simulink')
   ```
2. Add paths and run the simulation:
   ```matlab
   setup_paths
   realtime_simulation
   ```

---

## 📊 Results Summary
Fused sensor topologies (combining forearm and upper arm features) demonstrate a significant boost in classification accuracy across KNN, LDA, SVM, and Random Forest models compared to forearm-only configurations. Complete benchmark summaries are generated under the `/results_*` directories.
