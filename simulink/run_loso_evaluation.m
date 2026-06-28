function loso_results = run_loso_evaluation(X, y, subject_ids)
%RUN_LOSO_EVALUATION  Leave-One-Subject-Out cross-validation.
%   loso_results = run_loso_evaluation(X, y, subject_ids)
%
%   Mirrors loso_evaluation.py — trains on N-1 subjects, tests on the
%   held-out subject, repeats for every subject. Evaluates KNN, LDA,
%   SVM (linear), and Random Forest.
%
%   Inputs:
%       X           — (W x D) feature matrix
%       y           — (W x 1) labels
%       subject_ids — (W x 1) subject IDs
%   Output:
%       loso_results — struct with per-model summary tables and plots

    unique_subj = unique(subject_ids);
    n_subj      = length(unique_subj);

    % Filter to gestures 0–7
    mask = y <= 7;
    X = X(mask, :);
    y = y(mask);
    subject_ids = subject_ids(mask);

    unique_classes = unique(y);
    n_classes = length(unique_classes);

    fprintf('\n%s\n', repmat('=', 1, 70));
    fprintf('LEAVE-ONE-SUBJECT-OUT (LOSO) CROSS-VALIDATION\n');
    fprintf('%s\n', repmat('=', 1, 70));
    fprintf('  Subjects: %d   Classes: %d   Samples: %d\n', ...
            n_subj, n_classes, length(y));

    % ---- Model definitions ----
    model_names = {'KNN', 'LDA', 'SVM', 'RF'};
    needs_scale = [true, true, true, false];

    results_dir = fullfile('..', 'results_loso_simulink');
    if ~exist(results_dir, 'dir'), mkdir(results_dir); end

    summary = table();

    for m = 1:length(model_names)
        mname = model_names{m};
        fprintf('\n  --- %s ---\n', mname);

        all_y_true = [];
        all_y_pred = [];
        per_subj_acc = zeros(n_subj, 1);

        t0 = tic;

        for s = 1:n_subj
            test_id = unique_subj(s);
            train_mask = subject_ids ~= test_id;
            test_mask  = subject_ids == test_id;

            X_train = X(train_mask, :);  y_train = y(train_mask);
            X_test  = X(test_mask, :);   y_test  = y(test_mask);

            % Optional scaling
            if needs_scale(m)
                mu = mean(X_train);
                sigma = std(X_train);
                sigma(sigma < 1e-10) = 1;
                X_train = (X_train - mu) ./ sigma;
                X_test  = (X_test  - mu) ./ sigma;
            end

            % Train model
            switch mname
                case 'KNN'
                    mdl = fitcknn(X_train, y_train, 'NumNeighbors', 5);
                case 'LDA'
                    mdl = fitcdiscr(X_train, y_train, 'DiscrimType', 'linear');
                case 'SVM'
                    t_svm = templateSVM('KernelFunction', 'linear', ...
                                        'Standardize', false);
                    mdl = fitcecoc(X_train, y_train, 'Learners', t_svm);
                case 'RF'
                    mdl = TreeBagger(100, X_train, y_train, ...
                                     'Method', 'classification', ...
                                     'OOBPrediction', 'off');
            end

            % Predict
            y_pred = predict(mdl, X_test);

            % TreeBagger returns cell array of char — convert
            if iscell(y_pred)
                y_pred = str2double(y_pred);
            end

            acc = sum(y_pred == y_test) / length(y_test);
            per_subj_acc(s) = acc;

            all_y_true = [all_y_true; y_test];   %#ok<AGROW>
            all_y_pred = [all_y_pred; y_pred];    %#ok<AGROW>

            fprintf('    Subject %2d: Acc = %.3f  (n=%d)\n', ...
                    test_id, acc, length(y_test));
        end

        elapsed = toc(t0);
        mean_acc = mean(per_subj_acc);
        std_acc  = std(per_subj_acc);

        fprintf('  MEAN Accuracy: %.4f +/- %.4f  (%.1f s)\n', ...
                mean_acc, std_acc, elapsed);

        % Append to summary
        row = table(string(mname), mean_acc, std_acc, elapsed, ...
                    'VariableNames', {'Model','MeanAcc','StdAcc','Time_s'});
        summary = [summary; row]; %#ok<AGROW>

        % Confusion matrix figure
        fig = figure('Name', sprintf('CM — %s', mname), 'Visible', 'off');
        confusionchart(all_y_true, all_y_pred, ...
            'Title', sprintf('%s LOSO Confusion Matrix (Acc = %.3f)', mname, mean_acc), ...
            'RowSummary', 'row-normalized');
        saveas(fig, fullfile(results_dir, sprintf('loso_%s_cm.png', mname)));
        close(fig);

        % Per-subject accuracy bar
        fig2 = figure('Name', sprintf('PerSubj — %s', mname), 'Visible', 'off');
        bar(unique_subj, per_subj_acc, 0.6);
        hold on;
        yline(1/n_classes, '--r', sprintf('Chance (%.3f)', 1/n_classes));
        yline(mean_acc, '-b', sprintf('Mean (%.3f)', mean_acc));
        xlabel('Subject');  ylabel('Accuracy');
        title(sprintf('%s — Per-Subject LOSO Accuracy', mname));
        ylim([0, 1]);  grid on;
        saveas(fig2, fullfile(results_dir, sprintf('loso_%s_per_subj.png', mname)));
        close(fig2);
    end

    % Print summary table
    fprintf('\n%s\n', repmat('=', 1, 70));
    fprintf('LOSO SUMMARY\n');
    fprintf('%s\n', repmat('=', 1, 70));
    disp(summary);
    writetable(summary, fullfile(results_dir, 'loso_summary.csv'));

    loso_results = summary;
    fprintf('Results saved to %s\n', results_dir);
end
