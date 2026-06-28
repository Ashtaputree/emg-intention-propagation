function generate_panel_figures()
%GENERATE_PANEL_FIGURES  Create publication-ready figures for the panel defense.
%   generate_panel_figures()
%
%   Generates:
%     1. Temporal cascade diagram  (upper arm fires before forearm)
%     2. Multi-channel EMG heatmap (segment-aware activation)
%     3. Feature importance bar chart (which features matter most)
%     4. Real-time prediction timeline (gesture sequence)

    fprintf('%s\n', repmat('=', 1, 70));
    fprintf('GENERATING PANEL DEFENSE FIGURES\n');
    fprintf('%s\n', repmat('=', 1, 70));

    Fs = 2000;
    results_dir = fullfile('..', 'results_panel_figures_simulink');
    if ~exist(results_dir, 'dir'), mkdir(results_dir); end

    % Load Subject 1 data
    [emg_raw, labels] = load_db7_subject(1);
    emg = preprocess_emg(emg_raw, Fs);

    mask = labels <= 7;
    emg = emg(mask, :);
    labels = labels(mask);

    % ================================================================
    %  FIGURE 1: Temporal Cascade — Intention Propagation
    % ================================================================
    %  Shows that upper-arm muscles activate BEFORE forearm muscles
    %  during gesture initiation (the core "novelty" claim).
    % ================================================================
    fprintf('\n  [1/4] Temporal Cascade Diagram...\n');

    % Find onset of a gesture (transition from rest to gesture 1)
    gesture_id = 1;   % Index extension
    transitions = find(diff(labels == gesture_id) == 1);
    if length(transitions) >= 3
        onset = transitions(3);  % pick the 3rd occurrence for clarity
    else
        onset = transitions(1);
    end

    % Extract 500 ms before and 500 ms after onset
    win_before = round(0.5 * Fs);
    win_after  = round(0.5 * Fs);
    s = max(1, onset - win_before);
    e = min(size(emg, 1), onset + win_after);
    t_ms = ((s:e) - onset) / Fs * 1000;   % time relative to onset (ms)

    fig1 = figure('Name', 'Temporal Cascade', ...
                  'Position', [50, 50, 1200, 600], 'Visible', 'off');

    % Upper arm envelope (Ch 11-12 mean)
    upper_env = mean(abs(emg(s:e, 11:12)), 2);
    % Forearm envelope (Ch 1-10 mean)
    fore_env  = mean(abs(emg(s:e, 1:10)), 2);

    % Smooth with moving average
    kern = ones(50, 1) / 50;
    upper_smooth = conv(upper_env, kern, 'same');
    fore_smooth  = conv(fore_env, kern, 'same');

    % Normalize for visual comparison
    upper_smooth = upper_smooth / max(upper_smooth + 1e-10);
    fore_smooth  = fore_smooth  / max(fore_smooth  + 1e-10);

    plot(t_ms, upper_smooth, 'r-', 'LineWidth', 2.5); hold on;
    plot(t_ms, fore_smooth,  'b-', 'LineWidth', 2.5);
    xline(0, '--k', 'Gesture Onset', 'LineWidth', 1.5, ...
          'LabelOrientation', 'horizontal', 'FontSize', 11);

    legend({'Upper Arm (Ch 11-12)', 'Forearm (Ch 1-10)'}, ...
           'FontSize', 12, 'Location', 'northwest');
    xlabel('Time relative to gesture onset (ms)', 'FontSize', 13);
    ylabel('Normalized Muscle Activation', 'FontSize', 13);
    title('Intention Propagation: Upper Arm Fires Before Forearm', ...
          'FontSize', 15, 'FontWeight', 'bold');
    grid on;  set(gca, 'FontSize', 12);

    saveas(fig1, fullfile(results_dir, 'temporal_cascade.png'));
    saveas(fig1, fullfile(results_dir, 'temporal_cascade.fig'));
    close(fig1);

    % ================================================================
    %  FIGURE 2: Multi-Channel EMG Heatmap
    % ================================================================
    fprintf('  [2/4] Multi-Channel EMG Heatmap...\n');

    fig2 = figure('Name', 'EMG Heatmap', ...
                  'Position', [50, 50, 1400, 500], 'Visible', 'off');

    % Take 5 seconds of data around onset for the heatmap
    hm_s = max(1, onset - 2*Fs);
    hm_e = min(size(emg, 1), onset + 3*Fs);
    hm_data = abs(emg(hm_s:hm_e, :))';   % 12 x T

    % Smooth each channel
    for ch = 1:12
        hm_data(ch, :) = conv(hm_data(ch, :), kern', 'same');
    end

    % Normalize each channel independently
    for ch = 1:12
        mx = max(hm_data(ch, :));
        if mx > 1e-10
            hm_data(ch, :) = hm_data(ch, :) / mx;
        end
    end

    t_hm = ((hm_s:hm_e) - onset) / Fs * 1000;

    imagesc(t_hm, 1:12, hm_data);
    colormap(jet);  colorbar;
    hold on;
    yline(10.5, '--w', 'LineWidth', 2);
    xline(0, '--w', 'LineWidth', 2);

    ch_labels = arrayfun(@(i) sprintf('Ch %d', i), 1:12, 'UniformOutput', false);
    ch_labels{11} = 'Ch 11 (Bicep)';
    ch_labels{12} = 'Ch 12 (Tricep)';
    set(gca, 'YTick', 1:12, 'YTickLabel', ch_labels, 'FontSize', 11);
    xlabel('Time relative to onset (ms)', 'FontSize', 13);
    ylabel('EMG Channel', 'FontSize', 13);
    title('Multi-Site EMG Activation Heatmap', ...
          'FontSize', 15, 'FontWeight', 'bold');

    % Add segment labels
    text(-max(abs(t_hm))*0.95, 5.5, 'FOREARM', 'Color', 'w', ...
         'FontSize', 14, 'FontWeight', 'bold', ...
         'HorizontalAlignment', 'center', 'Rotation', 90);
    text(-max(abs(t_hm))*0.95, 11.5, 'UPPER', 'Color', 'w', ...
         'FontSize', 14, 'FontWeight', 'bold', ...
         'HorizontalAlignment', 'center', 'Rotation', 90);

    saveas(fig2, fullfile(results_dir, 'emg_heatmap.png'));
    saveas(fig2, fullfile(results_dir, 'emg_heatmap.fig'));
    close(fig2);

    % ================================================================
    %  FIGURE 3: Feature Importance (Random Forest)
    % ================================================================
    fprintf('  [3/4] Feature Importance (Random Forest)...\n');

    [X, y] = extract_all_features(emg, labels, Fs, 'fused');

    % Train RF and extract importance
    rf = TreeBagger(100, X, y, 'Method', 'classification', ...
                    'OOBPredictorImportance', 'on');
    imp = rf.OOBPermutedPredictorDeltaError;

    % Feature names
    feat_names_per_ch = {'MAV','RMS','WL','ZC','SSC','VAR','IEMG','LOG', ...
                         'MNF','MDF','PKF','Kurt','Skew','AR1'};
    all_feat_names = {};
    for ch = 1:10
        for fi = 1:14
            all_feat_names{end+1} = sprintf('F%d_%s', ch, feat_names_per_ch{fi}); %#ok
        end
    end
    all_feat_names{end+1} = 'F_InterMean';
    all_feat_names{end+1} = 'F_InterStd';
    for ch = 11:12
        for fi = 1:14
            all_feat_names{end+1} = sprintf('U%d_%s', ch, feat_names_per_ch{fi}); %#ok
        end
    end
    all_feat_names{end+1} = 'U_InterMean';
    all_feat_names{end+1} = 'U_InterStd';

    % Top 20 most important
    [sorted_imp, sort_idx] = sort(imp, 'descend');
    top_n = min(20, length(sorted_imp));

    fig3 = figure('Name', 'Feature Importance', ...
                  'Position', [50, 50, 1000, 600], 'Visible', 'off');

    barh(1:top_n, sorted_imp(top_n:-1:1), 'FaceColor', [0.20, 0.60, 0.86]);
    if top_n <= length(all_feat_names)
        set(gca, 'YTick', 1:top_n, ...
            'YTickLabel', all_feat_names(sort_idx(top_n:-1:1)));
    end
    xlabel('Importance (OOB Permuted Delta Error)', 'FontSize', 13);
    title('Top 20 Most Important Features (Random Forest)', ...
          'FontSize', 15, 'FontWeight', 'bold');
    grid on;  set(gca, 'FontSize', 10);

    saveas(fig3, fullfile(results_dir, 'feature_importance.png'));
    saveas(fig3, fullfile(results_dir, 'feature_importance.fig'));
    close(fig3);

    % ================================================================
    %  FIGURE 4: Prediction Timeline
    % ================================================================
    fprintf('  [4/4] Prediction Timeline...\n');

    % Standardize and predict
    split = round(0.7 * size(X, 1));
    X_train = X(1:split, :);  y_train = y(1:split);
    X_test  = X(split+1:end, :); y_test = y(split+1:end);

    mu = mean(X_train); sigma = std(X_train);
    sigma(sigma < 1e-10) = 1;
    X_train_s = (X_train - mu) ./ sigma;
    X_test_s  = (X_test  - mu) ./ sigma;

    knn = fitcknn(X_train_s, y_train, 'NumNeighbors', 5);
    y_pred = predict(knn, X_test_s);

    % Show first 500 windows
    n_show = min(500, length(y_pred));
    t_win = (1:n_show) * 0.1;   % each window = 100 ms step

    fig4 = figure('Name', 'Prediction Timeline', ...
                  'Position', [50, 50, 1400, 400], 'Visible', 'off');

    stairs(t_win, y_test(1:n_show), 'b-', 'LineWidth', 1.5); hold on;
    stairs(t_win, y_pred(1:n_show), 'r--', 'LineWidth', 1.5);

    legend({'True Gesture', 'Predicted Gesture'}, ...
           'FontSize', 12, 'Location', 'northeast');
    xlabel('Time (s)', 'FontSize', 13);
    ylabel('Gesture Class', 'FontSize', 13);
    title('Real-Time Prediction Timeline (KNN, Intra-Subject)', ...
          'FontSize', 15, 'FontWeight', 'bold');
    yticks(0:7);
    gesture_labels = {'Rest','Index','Peace','Middle','Ring','Pinky','Thumb','Grasp'};
    yticklabels(gesture_labels);
    grid on;  set(gca, 'FontSize', 11);
    ylim([-0.5, 7.5]);

    saveas(fig4, fullfile(results_dir, 'prediction_timeline.png'));
    saveas(fig4, fullfile(results_dir, 'prediction_timeline.fig'));
    close(fig4);

    fprintf('\n%s\n', repmat('=', 1, 70));
    fprintf('All panel figures saved to %s\n', results_dir);
    fprintf('%s\n', repmat('=', 1, 70));
end
