%% REALTIME_SIMULATION.m
% =========================================================================
%  STANDALONE REAL-TIME EMG SIMULATION (No Simulink Required)
% =========================================================================
%  This script replicates the Python serve_simulation.py + visualizer
%  entirely within MATLAB, using native MATLAB graphics.
%
%  It streams through the test data window-by-window, updates:
%    - A 3D bar chart showing finger activations
%    - A live EMG oscilloscope (3 channels)
%    - A prediction timeline
%    - Confidence gauge
%
%  USAGE:
%    >> cd simulink
%    >> realtime_simulation
%
%  Press Ctrl+C to stop.
% =========================================================================

clc; close all;
fprintf('\n');
fprintf('============================================================\n');
fprintf('  REAL-TIME EMG INTENTION SIMULATION (Standalone MATLAB)\n');
fprintf('============================================================\n\n');

Fs = 2000;

%% ---- Load and preprocess ----
fprintf('Loading Subject 1 data...\n');
[emg_raw, labels] = load_db7_subject(1);
emg = preprocess_emg(emg_raw, Fs);

mask = labels <= 7;
emg = emg(mask, :);
labels = labels(mask);

%% ---- Extract features and train ----
fprintf('Extracting features (fused mode)...\n');
[X, y] = extract_all_features(emg, labels, Fs, 'fused');

split = round(0.7 * size(X, 1));
X_train = X(1:split, :);  y_train = y(1:split);
X_test  = X(split+1:end, :); y_test = y(split+1:end);

mu = mean(X_train);  sigma = std(X_train);
sigma(sigma < 1e-10) = 1;
X_train_s = (X_train - mu) ./ sigma;
X_test_s  = (X_test  - mu) ./ sigma;

fprintf('Training KNN (k=5)...\n');
knn = fitcknn(X_train_s, y_train, 'NumNeighbors', 5);
[y_all_pred, y_all_scores] = predict(knn, X_test_s);

acc = sum(y_all_pred == y_test) / length(y_test);
fprintf('KNN Accuracy: %.1f%%\n\n', acc * 100);

%% ---- Downsample rest frames for active demo (same as Python) ----
rng(42);
active_mask = (y_test > 0) | (rand(size(y_test)) > 0.98);
X_stream    = X_test_s(active_mask, :);
y_true      = y_test(active_mask);
y_pred      = y_all_pred(active_mask);
scores      = y_all_scores(active_mask, :);

N_STREAM = length(y_pred);
fprintf('Streaming %d active gesture windows...\n', N_STREAM);

%% ---- Gesture definitions ----
GESTURE_NAMES = {'Rest', 'Index Ext', 'Peace', 'Middle Ext', ...
                 'Ring Ext', 'Pinky Ext', 'Thumb Ext', 'Grasp'};
FINGER_NAMES  = {'Thumb', 'Index', 'Middle', 'Ring', 'Pinky'};

%% ================================================================
%  CREATE LIVE DASHBOARD
%  ================================================================
fig = figure('Name', 'EMG Intention Propagation — Live Simulation', ...
             'NumberTitle', 'off', ...
             'Position', [50, 50, 1400, 750], ...
             'Color', [0.08, 0.08, 0.12], ...
             'MenuBar', 'none', 'ToolBar', 'figure');

% ---- Subplot 1: Finger Activation Bars ----
ax1 = subplot(2, 3, [1, 2]);
finger_bars = bar(1:5, zeros(1, 5), 'FaceColor', 'flat');
finger_bars.CData = [0.94 0.28 0.28;   % red
                     0.13 0.59 0.95;   % blue
                     0.30 0.69 0.31;   % green
                     1.00 0.60 0.00;   % orange
                     0.61 0.15 0.69];  % purple
set(gca, 'XTickLabel', FINGER_NAMES, 'FontSize', 12, ...
    'Color', [0.12, 0.12, 0.18], 'XColor', 'w', 'YColor', 'w');
ylim([0, 1.2]);
ylabel('Activation', 'FontSize', 13, 'Color', 'w');
title('Finger Activation', 'FontSize', 15, 'FontWeight', 'bold', 'Color', 'w');
grid on;

% ---- Subplot 2: Confidence Gauge (simple bar) ----
ax2 = subplot(2, 3, 3);
conf_bar = barh(1, 0, 'FaceColor', [0.10, 0.74, 0.61]);
set(gca, 'YTick', [], 'XLim', [0, 100], ...
    'Color', [0.12, 0.12, 0.18], 'XColor', 'w', 'YColor', 'w', ...
    'FontSize', 12);
xlabel('Confidence (%)', 'FontSize', 13, 'Color', 'w');
title_conf = title('Confidence: 0%', 'FontSize', 15, ...
                    'FontWeight', 'bold', 'Color', 'w');

% ---- Subplot 3: EMG Oscilloscope ----
ax3 = subplot(2, 3, [4, 5]);
osc_len = 100;
osc_data = zeros(osc_len, 3);
osc_lines = plot(1:osc_len, osc_data, 'LineWidth', 1.5);
osc_lines(1).Color = [1.0, 0.34, 0.13];
osc_lines(2).Color = [0.30, 0.69, 0.31];
osc_lines(3).Color = [0.13, 0.59, 0.95];
set(gca, 'Color', [0.12, 0.12, 0.18], 'XColor', 'w', 'YColor', 'w', ...
    'FontSize', 11, 'XLim', [1, osc_len], 'YLim', [-2, 2]);
xlabel('Window', 'FontSize', 12, 'Color', 'w');
ylabel('Signal Amplitude', 'FontSize', 12, 'Color', 'w');
title('EMG Oscilloscope (Simulated)', 'FontSize', 14, ...
      'FontWeight', 'bold', 'Color', 'w');
legend({'Ch 1 (Forearm)', 'Ch 6 (Forearm)', 'Ch 11 (Bicep)'}, ...
       'TextColor', 'w', 'Color', [0.15, 0.15, 0.20], ...
       'Location', 'northeast');
grid on;

% ---- Subplot 4: Prediction Timeline ----
ax4 = subplot(2, 3, 6);
timeline_len = 80;
pred_history  = zeros(1, timeline_len);
true_history  = zeros(1, timeline_len);
line_pred = stairs(1:timeline_len, pred_history, 'r-', 'LineWidth', 2);
hold on;
line_true = stairs(1:timeline_len, true_history, 'c--', 'LineWidth', 1.5);
set(gca, 'Color', [0.12, 0.12, 0.18], 'XColor', 'w', 'YColor', 'w', ...
    'FontSize', 11, 'XLim', [1, timeline_len], 'YLim', [-0.5, 7.5]);
yticks(0:7);
yticklabels(GESTURE_NAMES);
xlabel('Window', 'FontSize', 12, 'Color', 'w');
title('Prediction Timeline', 'FontSize', 14, 'FontWeight', 'bold', 'Color', 'w');
legend({'Predicted', 'True'}, 'TextColor', 'w', ...
       'Color', [0.15, 0.15, 0.20], 'Location', 'northeast');
grid on;

% ---- Main title ----
annotation(fig, 'textbox', [0.25, 0.95, 0.5, 0.05], ...
    'String', 'EMG INTENTION PROPAGATION — LIVE SIMULATION', ...
    'FontSize', 18, 'FontWeight', 'bold', 'Color', [0.40, 0.85, 1.0], ...
    'HorizontalAlignment', 'center', 'EdgeColor', 'none', ...
    'FitBoxToText', 'off');

drawnow;

%% ================================================================
%  STREAMING LOOP
%  ================================================================
fprintf('\n========================================\n');
fprintf('  SIMULATION RUNNING — Close window or Ctrl+C to stop\n');
fprintf('========================================\n\n');

idx = 1;
DELAY = 0.15;   % seconds between frames (adjustable)

while ishandle(fig)
    if idx > N_STREAM
        idx = 1;   % loop back
    end

    pred_g  = y_pred(idx);
    true_g  = y_true(idx);
    conf    = max(scores(idx, :)) * 100;

    % ---- Update finger activations ----
    joints = gesture_to_joints(pred_g);
    % Convert joint angles to activation bars (0=fully open, pi/2.2=fully closed)
    activations = joints / (pi / 2.2);
    finger_bars.YData = activations;

    % ---- Update confidence ----
    conf_bar.XData = conf;
    if conf >= 80
        conf_bar.FaceColor = [0.10, 0.74, 0.61];   % green
    elseif conf >= 50
        conf_bar.FaceColor = [1.00, 0.76, 0.03];    % yellow
    else
        conf_bar.FaceColor = [0.94, 0.28, 0.28];    % red
    end
    title_conf.String = sprintf('%s  |  Confidence: %.0f%%', ...
                                GESTURE_NAMES{pred_g + 1}, conf);

    % ---- Update oscilloscope ----
    % Generate synthetic EMG-like signal based on gesture
    amp = 0.3 + (pred_g > 0) * 0.9;
    new_vals = [sin(idx * 0.3) * amp + randn * 0.2, ...
                sin(idx * 0.5 + 1) * amp + randn * 0.2, ...
                sin(idx * 0.7 + 2) * amp * 0.8 + randn * 0.15];
    osc_data = [osc_data(2:end, :); new_vals];
    for k = 1:3
        osc_lines(k).YData = osc_data(:, k);
    end

    % ---- Update prediction timeline ----
    pred_history = [pred_history(2:end), pred_g];
    true_history = [true_history(2:end), true_g];
    line_pred.YData = pred_history;
    line_true.YData = true_history;

    % ---- Advance ----
    % Skip rest frames (same logic as Python serve_simulation.py)
    if true_g == 0 && rand > 0.1
        idx = idx + 5;
    elseif true_g > 0
        if rand > 0.8
            idx = idx + 1;
        end
    else
        idx = idx + 1;
    end

    drawnow limitrate;
    pause(DELAY);
end

fprintf('\nSimulation ended.\n');
