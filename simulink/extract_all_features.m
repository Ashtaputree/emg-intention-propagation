function [X, y_win] = extract_all_features(emg, labels, Fs, extract_mode)
%EXTRACT_ALL_FEATURES  Windowed, segment-aware feature extraction.
%   [X, y_win] = extract_all_features(emg, labels, Fs, extract_mode)
%
%   Slides a 200 ms window (50 % overlap) over the EMG and extracts
%   segment-aware features for each window.
%
%   Inputs:
%       emg          — (N x 12) preprocessed EMG
%       labels       — (N x 1) gesture labels
%       Fs           — sampling rate (2000)
%       extract_mode — 'forearm_only' | 'upper_arm_only' | 'fused'
%   Outputs:
%       X     — (W x D) feature matrix (one row per window)
%       y_win — (W x 1) majority-vote label per window

    % ---- Windowing parameters (mirrors Python config) ----
    WINDOW_MS  = 200;
    OVERLAP_MS = 100;
    win_samp   = round(WINDOW_MS  * Fs / 1000);   % 400 samples
    step_samp  = win_samp - round(OVERLAP_MS * Fs / 1000);  % 200 samples

    % ---- Segment channel indices (MATLAB is 1-indexed) ----
    FOREARM_CH   = 1:10;     % Ch 1-10
    UPPER_ARM_CH = 11:12;    % Ch 11-12

    n_samples = size(emg, 1);
    n_windows = floor((n_samples - win_samp) / step_samp) + 1;

    fprintf('  Extracting features: %d windows (%d ms, %d ms overlap)\n', ...
            n_windows, WINDOW_MS, OVERLAP_MS);

    % Pre-compute output dimension with a dummy window
    dummy_win = emg(1:win_samp, :);
    switch extract_mode
        case 'forearm_only'
            d = length(extract_segment_features(dummy_win, FOREARM_CH, Fs));
        case 'upper_arm_only'
            d = length(extract_segment_features(dummy_win, UPPER_ARM_CH, Fs));
        case 'fused'
            d = length(extract_segment_features(dummy_win, FOREARM_CH, Fs)) + ...
                length(extract_segment_features(dummy_win, UPPER_ARM_CH, Fs));
        otherwise
            error('Unknown extract_mode: %s', extract_mode);
    end

    X     = zeros(n_windows, d);
    y_win = zeros(n_windows, 1);

    t_start = tic;

    for i = 1:n_windows
        s = (i - 1) * step_samp + 1;
        e = s + win_samp - 1;

        chunk        = emg(s:e, :);
        chunk_labels = labels(s:e);

        % Majority vote for the window label (MATLAB built-in mode())
        y_win(i) = mode(double(chunk_labels));

        switch extract_mode
            case 'forearm_only'
                feat = extract_segment_features(chunk, FOREARM_CH, Fs);
            case 'upper_arm_only'
                feat = extract_segment_features(chunk, UPPER_ARM_CH, Fs);
            case 'fused'
                feat_f = extract_segment_features(chunk, FOREARM_CH, Fs);
                feat_u = extract_segment_features(chunk, UPPER_ARM_CH, Fs);
                feat   = [feat_f, feat_u];
        end

        X(i, :) = feat;

        if mod(i, 1000) == 0
            fprintf('    %d / %d windows (%.1f s elapsed)\n', ...
                    i, n_windows, toc(t_start));
        end
    end

    fprintf('  Feature extraction complete -- X: %s  (%.1f s)\n', ...
            mat2str(size(X)), toc(t_start));
end
