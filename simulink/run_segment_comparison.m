function run_segment_comparison()
%RUN_SEGMENT_COMPARISON  Compare forearm-only vs fused (multi-site) accuracy.
%   run_segment_comparison()
%
%   Replicates segment_comparison.py — extracts features in both modes,
%   trains classifiers on each, and produces a bar chart proving that
%   fused (Upper Arm + Forearm) outperforms forearm-only.

    fprintf('%s\n', repmat('=', 1, 70));
    fprintf('SEGMENT COMPARISON — Forearm-Only vs Fused (Multi-Site)\n');
    fprintf('%s\n', repmat('=', 1, 70));

    Fs = 2000;
    SUBJECTS_TO_USE = 1:3;   % Match Python: first 3 subjects

    results_dir = fullfile('..', 'results_segment_comparison_simulink');
    if ~exist(results_dir, 'dir'), mkdir(results_dir); end

    modes = {'forearm_only', 'fused'};
    model_names = {'KNN', 'LDA', 'SVM', 'RF'};

    % Storage: rows = models, cols = modes
    acc_table = zeros(length(model_names), length(modes));

    for mi = 1:length(modes)
        current_mode = modes{mi};
        fprintf('\n%s\n  MODE: %s\n%s\n', repmat('-', 1, 50), ...
                current_mode, repmat('-', 1, 50));

        all_X = [];
        all_y = [];

        for subj = SUBJECTS_TO_USE
            fprintf('\n  --- Subject %d ---\n', subj);
            [emg_raw, labels] = load_db7_subject(subj);

            if isempty(emg_raw)
                fprintf('  Skipping subject %d\n', subj);
                continue;
            end

            % Preprocess
            emg = preprocess_emg(emg_raw, Fs);

            % Filter to gestures 0-7
            mask = labels <= 7;
            emg = emg(mask, :);
            labels = labels(mask);

            fprintf('  EMG: %s   Gestures: %s\n', ...
                    mat2str(size(emg)), mat2str(unique(labels)'));

            % Extract features
            [X, y] = extract_all_features(emg, labels, Fs, current_mode);
            fprintf('  Features: %s\n', mat2str(size(X)));

            all_X = [all_X; X]; %#ok<AGROW>
            all_y = [all_y; y]; %#ok<AGROW>
        end

        fprintf('\n  Combined: X = %s\n', mat2str(size(all_X)));

        % ---- Train/test split (70/30, same as Python) ----
        split = round(0.7 * size(all_X, 1));
        X_train = all_X(1:split, :);     y_train = all_y(1:split);
        X_test  = all_X(split+1:end, :); y_test  = all_y(split+1:end);

        % Standardize
        mu = mean(X_train);
        sigma = std(X_train);
        sigma(sigma < 1e-10) = 1;
        X_train_s = (X_train - mu) ./ sigma;
        X_test_s  = (X_test  - mu) ./ sigma;

        % ---- Evaluate each classifier ----
        for ki = 1:length(model_names)
            mname = model_names{ki};
            switch mname
                case 'KNN'
                    mdl = fitcknn(X_train_s, y_train, 'NumNeighbors', 5);
                    y_pred = predict(mdl, X_test_s);
                case 'LDA'
                    mdl = fitcdiscr(X_train_s, y_train, 'DiscrimType', 'linear');
                    y_pred = predict(mdl, X_test_s);
                case 'SVM'
                    t_svm = templateSVM('KernelFunction', 'linear');
                    mdl = fitcecoc(X_train_s, y_train, 'Learners', t_svm);
                    y_pred = predict(mdl, X_test_s);
                case 'RF'
                    mdl = TreeBagger(100, X_train, y_train, ...
                                     'Method', 'classification');
                    y_pred = str2double(predict(mdl, X_test));
            end

            acc = sum(y_pred == y_test) / length(y_test);
            acc_table(ki, mi) = acc;
            fprintf('    %s Accuracy: %.4f\n', mname, acc);
        end
    end

    % ================================================================
    %  BAR CHART — Forearm-Only vs Fused
    % ================================================================
    fig = figure('Name', 'Segment Comparison', ...
                 'Position', [100, 100, 800, 500]);

    x = categorical(model_names);
    x = reordercats(x, model_names);

    b = bar(x, acc_table);
    b(1).FaceColor = [0.85, 0.33, 0.10];   % orange  — forearm only
    b(2).FaceColor = [0.00, 0.45, 0.74];   % blue    — fused

    legend({'Forearm Only', 'Fused (Forearm + Upper Arm)'}, ...
           'Location', 'northwest', 'FontSize', 11);
    ylabel('Accuracy', 'FontSize', 13);
    title('Segment Comparison: Multi-Site Advantage', ...
          'FontSize', 15, 'FontWeight', 'bold');
    ylim([0, 1.0]);
    grid on;
    set(gca, 'FontSize', 12);

    % Add value labels on bars
    for k = 1:2
        xtips = b(k).XEndPoints;
        ytips = b(k).YEndPoints;
        labels_txt = arrayfun(@(v) sprintf('%.1f%%', v*100), ytips, ...
                              'UniformOutput', false);
        text(xtips, ytips + 0.02, labels_txt, ...
             'HorizontalAlignment', 'center', 'FontSize', 10, ...
             'FontWeight', 'bold');
    end

    saveas(fig, fullfile(results_dir, 'segment_comparison.png'));
    saveas(fig, fullfile(results_dir, 'segment_comparison.fig'));
    close(fig);

    % ---- Save table as CSV ----
    T = array2table(acc_table, 'VariableNames', modes, ...
                    'RowNames', model_names);
    writetable(T, fullfile(results_dir, 'segment_comparison.csv'), ...
               'WriteRowNames', true);

    fprintf('\n%s\n', repmat('=', 1, 70));
    disp(T);
    fprintf('Results saved to %s\n', results_dir);
    fprintf('%s\n', repmat('=', 1, 70));
end
