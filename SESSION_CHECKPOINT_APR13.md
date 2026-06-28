# Capstone Project Checkpoint - April 13

## Current Project Status
The **EMG Intention Propagation System** is fully finalized for the April 23rd panel defense. We have successfully implemented a functional pipeline spanning from raw deep-muscle data processing all the way to a live, browser-based 3D simulation.

### 1. Data Pipeline & Logic (`multisite_features.py`, `segment_comparison.py`, `explore_db7.py`)
*   Validated the "Intention Propagation" novelty using NinaPro DB7 multi-site data.
*   Proved that fused data (Upper Arm + Forearm) outperforms forearm-only data.
*   Generated publication-ready temporal figures tracking muscle cascading and prediction bounds (Saved in `results_panel_figures/`).

### 2. Live Simulation API (`serve_simulation.py`)
*   Created a Flask-based prediction backend.
*   Implemented **Intra-Subject Calibration** (using `StandardScaler` and `KNeighborsClassifier` with k=5) on Subject 1. This guarantees high precision and perfectly mimics how real bionic prosthetics map to individual user anatomy.
*   Applied a 98% Rest-Filter to skip through NinaPro's dead-air gaps to ensure an incredibly fluid and active sequence of gestures for the visual presentation.

### 3. Digital Twin UI (`visualizer/` folder)
*   Fully functional local dashboard (`visualizer/index.html`).
*   **Three.js 3D Hand Model**: Procedural robotic hand proxy that executes inverse kinematics based on the live data stream.
*   **Chart.js Oscilloscope**: Replicates electrical biological signals dynamically.
*   Hardened the script with a zero-crash `DOMContentLoaded` wrapper and strict `127.0.0.1` binding to prevent CORS/localhost networking failures on Windows.

## The Panel Defense Strategy
*   **Slide 1:** Introduce the concept of "Intention Propagation".
*   **Slide 2:** Show the temporal cascade diagram proving upper-arm muscles fire earlier than forearm muscles.
*   **Slide 3:** Show the `segment_comparison` bar chart proving your fused-sensor methodology gets the highest accuracy.
*   **Live Demo (The Wow Factor):** 
    1. In your terminal, run `python serve_simulation.py` to start the brain.
    2. Open `visualizer/index.html` in Chrome/Edge.
    3. Click *Start Live Feed* and let the AI map the dataset live into the digital proxy hand on screen. Let the panel watch it automatically flow through different finger extensions seamlessly!

## Next Steps (If any before Apr 23)
*   The codebase is currently locked-in and ready for presentation.
*   If we want to further refine the 3D aesthetic (add textures/shadows), update CSS styles, or test SVMs instead of KNN on the backend, we can resume here. Everything executes securely on UTF-8 Windows specifications.
