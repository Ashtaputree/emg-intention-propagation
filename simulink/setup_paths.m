%% SETUP_PATHS.m
% =========================================================================
%  Run this FIRST to add all helper functions to the MATLAB path.
% =========================================================================

fprintf('Setting up MATLAB path for EMG Intention Propagation...\n');

% Add the simulink folder itself
this_dir = fileparts(mfilename('fullpath'));
addpath(this_dir);

fprintf('  Added: %s\n', this_dir);
fprintf('  Functions available:\n');
fprintf('    load_db7_subject()\n');
fprintf('    preprocess_emg()\n');
fprintf('    extract_channel_features()\n');
fprintf('    extract_segment_features()\n');
fprintf('    extract_all_features()\n');
fprintf('    gesture_to_joints()\n');
fprintf('    run_loso_evaluation()\n');
fprintf('    run_segment_comparison()\n');
fprintf('    generate_panel_figures()\n');
fprintf('    build_simulink_model()\n');
fprintf('    realtime_simulation\n');
fprintf('    main_simulink_pipeline\n');
fprintf('\nPath setup complete.\n');
