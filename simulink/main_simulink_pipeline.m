%% MAIN_SIMULINK_PIPELINE.m
% =========================================================================
%  EMG INTENTION PROPAGATION — COMPLETE MATLAB/SIMULINK PIPELINE
% =========================================================================
%  Master script that runs the entire pipeline end-to-end:
%
%    Step 1: Load NinaPro DB7 data
%    Step 2: Preprocess (bandpass + notch)
%    Step 3: Extract segment-aware features (forearm + upper arm)
%    Step 4: Train KNN classifier (intra-subject calibration)
%    Step 5: Prepare workspace variables for Simulink
%    Step 6: Build the Simulink model (programmatic)
%    Step 7: Generate panel defense figures
%    Step 8: Run segment comparison analysis
%
%  USAGE:
%    >> cd simulink
%    >> main_simulink_pipeline
%
%  After running, open the Simulink model and press Play.
% =========================================================================

clc; clear; close all;
fprintf('\n');
fprintf('============================================================\n');
fprintf('  EMG INTENTION PROPAGATION — MATLAB/SIMULINK PIPELINE\n');
fprintf('  Capstone Defense Build\n');
fprintf('============================================================\n');
fprintf('  Start time: %s\n', datestr(now));
fprintf('============================================================\n\n');

Fs = 2000;           % NinaPro DB7 sampling rate
SUBJECT = 1;         % Intra-subject calibration on Subject 1
MAX_GESTURES = 7;    % Gestures 0-7

%% ====================================================================
%  STEP 1: LOAD DATA
%  ====================================================================
fprintf('\n>>> STEP 1: Loading NinaPro DB7 Subject %d...\n', SUBJECT);
[emg_raw, labels] = load_db7_subject(SUBJECT);

if isempty(emg_raw)
    error('Failed to load Subject %d. Ensure data is in data/raw/ninapro_db7/', SUBJECT);
end

fprintf('  Raw EMG:  %d samples x %d channels\n', size(emg_raw, 1), size(emg_raw, 2));
fprintf('  Labels:   %d samples, classes: %s\n', length(labels), mat2str(unique(labels)'));

%% ====================================================================
%  STEP 2: PREPROCESS
%  ====================================================================
fprintf('\n>>> STEP 2: Preprocessing (Bandpass 20-450 Hz + 50 Hz Notch)...\n');
emg_clean = preprocess_emg(emg_raw, Fs);

% Filter to gestures 0-7
mask = labels <= MAX_GESTURES;
emg_clean = emg_clean(mask, :);
labels = labels(mask);
fprintf('  After gesture filter: %d samples\n', size(emg_clean, 1));

%% ====================================================================
%  STEP 3: FEATURE EXTRACTION (Fused Mode)
%  ====================================================================
fprintf('\n>>> STEP 3: Extracting segment-aware features (FUSED mode)...\n');
[X, y] = extract_all_features(emg_clean, labels, Fs, 'fused');
fprintf('  Feature matrix: %d windows x %d features\n', size(X, 1), size(X, 2));

%% ====================================================================
%  STEP 4: TRAIN CLASSIFIER (Intra-Subject KNN)
%  ====================================================================
fprintf('\n>>> STEP 4: Training KNN classifier (intra-subject calibration)...\n');

% 70/30 split (same as serve_simulation.py)
split_idx = round(0.7 * size(X, 1));

X_train = X(1:split_idx, :);
y_train = y(1:split_idx);
X_test  = X(split_idx+1:end, :);
y_test  = y(split_idx+1:end);

% Standardize (StandardScaler equivalent)
scaler_mu    = mean(X_train);
scaler_sigma = std(X_train);
scaler_sigma(scaler_sigma < 1e-10) = 1;

X_train_s = (X_train - scaler_mu) ./ scaler_sigma;
X_test_s  = (X_test  - scaler_mu) ./ scaler_sigma;

% Train KNN (k=5, same as Python)
knn_model = fitcknn(X_train_s, y_train, 'NumNeighbors', 5);

% Evaluate
y_pred = predict(knn_model, X_test_s);
acc = sum(y_pred == y_test) / length(y_test);
fprintf('  KNN Accuracy (intra-subject): %.4f  (%.1f%%)\n', acc, acc*100);

% Quick confusion matrix
fprintf('\n  Confusion Matrix:\n');
figure('Name', 'KNN Intra-Subject', 'Visible', 'off');
cm = confusionchart(y_test, y_pred, ...
    'Title', sprintf('KNN Intra-Subject (Acc = %.1f%%)', acc*100), ...
    'RowSummary', 'row-normalized');
saveas(gcf, fullfile('..', 'results_panel_figures_simulink', 'knn_confusion.png'));
close(gcf);

% Also train additional classifiers for comparison
fprintf('\n  Training additional classifiers for comparison...\n');

lda_model = fitcdiscr(X_train_s, y_train, 'DiscrimType', 'linear');
y_pred_lda = predict(lda_model, X_test_s);
acc_lda = sum(y_pred_lda == y_test) / length(y_test);
fprintf('    LDA Accuracy: %.4f\n', acc_lda);

t_svm = templateSVM('KernelFunction', 'linear');
svm_model = fitcecoc(X_train_s, y_train, 'Learners', t_svm);
y_pred_svm = predict(svm_model, X_test_s);
acc_svm = sum(y_pred_svm == y_test) / length(y_test);
fprintf('    SVM Accuracy: %.4f\n', acc_svm);

rf_model = TreeBagger(100, X_train, y_train, 'Method', 'classification');
y_pred_rf = str2double(predict(rf_model, X_test));
acc_rf = sum(y_pred_rf == y_test) / length(y_test);
fprintf('    RF  Accuracy: %.4f\n', acc_rf);

%% ====================================================================
%  STEP 5: PREPARE WORKSPACE FOR SIMULINK
%  ====================================================================
fprintf('\n>>> STEP 5: Preparing Simulink workspace variables...\n');

t = (0:size(emg_clean, 1) - 1)' / Fs;
emg_ts   = timeseries(emg_clean, t);
label_ts = timeseries(labels, t);

% These variables are now in the base workspace for Simulink to access:
%   emg_ts, label_ts, knn_model, scaler_mu, scaler_sigma
fprintf('  emg_ts:       timeseries %d x %d  (%.1f s duration)\n', ...
        size(emg_clean, 1), size(emg_clean, 2), t(end));
fprintf('  label_ts:     timeseries %d x 1\n', length(labels));
fprintf('  knn_model:    KNN (k=5, %d features)\n', size(X_train, 2));
fprintf('  scaler_mu:    1 x %d\n', length(scaler_mu));
fprintf('  scaler_sigma: 1 x %d\n', length(scaler_sigma));

%% ====================================================================
%  STEP 6: BUILD SIMULINK MODEL
%  ====================================================================
fprintf('\n>>> STEP 6: Building Simulink model...\n');
try
    build_simulink_model();
    fprintf('  Simulink model created successfully.\n');
catch ME
    fprintf('  WARNING: Could not build Simulink model.\n');
    fprintf('  Reason: %s\n', ME.message);
    fprintf('  (This is OK if you do not have a Simulink license.)\n');
    fprintf('  You can still use the standalone simulation below.\n');
end

%% ====================================================================
%  STEP 7: GENERATE PANEL FIGURES
%  ====================================================================
fprintf('\n>>> STEP 7: Generating panel defense figures...\n');
try
    generate_panel_figures();
catch ME
    fprintf('  WARNING: Figure generation error: %s\n', ME.message);
end

%% ====================================================================
%  STEP 8: SEGMENT COMPARISON
%  ====================================================================
fprintf('\n>>> STEP 8: Running segment comparison analysis...\n');
try
    run_segment_comparison();
catch ME
    fprintf('  WARNING: Segment comparison error: %s\n', ME.message);
end

%% ====================================================================
%  DONE
%  ====================================================================
fprintf('\n');
fprintf('============================================================\n');
fprintf('  PIPELINE COMPLETE\n');
fprintf('============================================================\n');
fprintf('  KNN Accuracy:    %.1f%%\n', acc * 100);
fprintf('  LDA Accuracy:    %.1f%%\n', acc_lda * 100);
fprintf('  SVM Accuracy:    %.1f%%\n', acc_svm * 100);
fprintf('  RF  Accuracy:    %.1f%%\n', acc_rf * 100);
fprintf('------------------------------------------------------------\n');
fprintf('  Workspace variables ready for Simulink:\n');
fprintf('    emg_ts, label_ts, knn_model, scaler_mu, scaler_sigma\n');
fprintf('------------------------------------------------------------\n');
fprintf('  NEXT STEPS:\n');
fprintf('    1. Open emg_intention_sim.slx in Simulink\n');
fprintf('    2. Paste block code from block_*.m files into\n');
fprintf('       each MATLAB Function block\n');
fprintf('    3. Press Play to run the real-time simulation\n');
fprintf('------------------------------------------------------------\n');
fprintf('  OR: Run >> realtime_simulation  for a standalone demo\n');
fprintf('============================================================\n');
fprintf('  End time: %s\n', datestr(now));
fprintf('============================================================\n');
