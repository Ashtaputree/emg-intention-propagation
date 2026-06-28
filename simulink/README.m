%% README
% =========================================================================
%  EMG INTENTION PROPAGATION — MATLAB/SIMULINK IMPLEMENTATION
% =========================================================================
%
%  This folder contains the complete MATLAB/Simulink rewrite of the
%  Python-based EMG Intention Propagation capstone simulation.
%
%  ┌─────────────────────────────────────────────────────────────────┐
%  │                     QUICK START                                │
%  │                                                                │
%  │  1.  Open MATLAB                                               │
%  │  2.  cd into this folder:                                      │
%  │        >> cd('C:\...\Capstone\simulink')                       │
%  │  3.  Run path setup:                                           │
%  │        >> setup_paths                                          │
%  │  4.  Run the full pipeline:                                    │
%  │        >> main_simulink_pipeline                               │
%  │  5.  OR run just the live demo:                                │
%  │        >> realtime_simulation                                  │
%  └─────────────────────────────────────────────────────────────────┘
%
%  REQUIRED TOOLBOXES:
%    - Signal Processing Toolbox      (butter, filtfilt, iirnotch, pwelch)
%    - Statistics and ML Toolbox      (fitcknn, fitcdiscr, fitcecoc, TreeBagger)
%    - Simulink                       (only for the Simulink model)
%
%  FILE LISTING:
%  ─────────────────────────────────────────────────────────────────
%  SETUP & MASTER SCRIPTS
%    setup_paths.m               — Run first: adds this folder to path
%    main_simulink_pipeline.m    — Full end-to-end pipeline
%    realtime_simulation.m       — Standalone live demo (no Simulink needed)
%
%  CORE FUNCTIONS (Signal Processing Pipeline)
%    load_db7_subject.m          — Load NinaPro DB7 .mat files
%    preprocess_emg.m            — Bandpass 20-450 Hz + 50 Hz notch
%    extract_channel_features.m  — 14 features per EMG channel
%    extract_segment_features.m  — Segment-aware extraction + inter-ch corr
%    extract_all_features.m      — Windowed extraction (200ms, 50% overlap)
%    gesture_to_joints.m         — Map gesture class to finger joint angles
%
%  EVALUATION & ANALYSIS
%    run_loso_evaluation.m       — Leave-One-Subject-Out cross-validation
%    run_segment_comparison.m    — Forearm-only vs Fused accuracy comparison
%    generate_panel_figures.m    — Panel defense figures (4 publication plots)
%
%  SIMULINK MODEL
%    build_simulink_model.m      — Programmatically creates .slx model
%    block_emg_buffer.m          — Paste into EMG_Buffer MATLAB Fcn block
%    block_label_buffer.m        — Paste into Label_Buffer MATLAB Fcn block
%    block_feature_extraction.m  — Paste into Feature_Extraction Fcn block
%    block_classifier.m          — Paste into Classifier MATLAB Fcn block
%
%  DATA REQUIREMENTS:
%    Place NinaPro DB7 subject zips in:
%      ../data/raw/ninapro_db7/Subject_1.zip
%      ../data/raw/ninapro_db7/Subject_2.zip
%      etc.
%
%  PYTHON EQUIVALENTS:
%    load_db7_subject.m          ↔  multisite_features.py  (load_db7_subject)
%    preprocess_emg.m            ↔  config_emg.json params
%    extract_channel_features.m  ↔  multisite_features.py  (extract_channel_features)
%    extract_all_features.m      ↔  multisite_features.py  (extract_all_features)
%    run_loso_evaluation.m       ↔  loso_evaluation.py
%    run_segment_comparison.m    ↔  segment_comparison.py
%    generate_panel_figures.m    ↔  generate_panel_figures.py
%    realtime_simulation.m       ↔  serve_simulation.py + visualizer/
%    build_simulink_model.m      ↔  (NEW — no Python equivalent)
%
% =========================================================================
