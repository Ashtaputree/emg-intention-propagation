function build_simulink_model()
%BUILD_SIMULINK_MODEL  Programmatically create the EMG Intention Simulink model.
%   build_simulink_model()
%
%   Creates 'emg_intention_sim.slx' with the full signal processing chain:
%     From Workspace (EMG) -> Buffer -> Feature Extraction -> Classifier -> Scopes
%
%   PREREQUISITES (must exist in base workspace before running simulation):
%       emg_ts        — timeseries of preprocessed EMG (N x 12)
%       label_ts      — timeseries of gesture labels (N x 1)
%       knn_model     — trained fitcknn model
%       scaler_mu     — (1 x D) feature means
%       scaler_sigma  — (1 x D) feature stds

    model_name = 'emg_intention_sim';

    % Close if already open
    if bdIsLoaded(model_name)
        close_system(model_name, 0);
    end
    if exist([model_name '.slx'], 'file')
        delete([model_name '.slx']);
    end

    fprintf('Building Simulink model: %s\n', model_name);
    new_system(model_name);

    % ================================================================
    %  SIMULATION PARAMETERS
    % ================================================================
    Fs = 2000;
    Ts = 1 / Fs;
    WIN_SAMPLES  = 400;   % 200 ms at 2000 Hz
    STEP_SAMPLES = 200;   % 50% overlap

    set_param(model_name, ...
        'SolverType',        'Fixed-step', ...
        'Solver',            'FixedStepDiscrete', ...
        'FixedStep',         num2str(Ts), ...
        'StopTime',          'inf', ...
        'SaveOutput',        'on', ...
        'SaveFormat',        'Dataset');

    % ================================================================
    %  BLOCK POSITIONS  (for tidy layout)
    % ================================================================
    %  [left top right bottom]
    pos_emg_src    = [50,  80,  200, 120];
    pos_lbl_src    = [50,  220, 200, 260];
    pos_buf_emg    = [280, 70,  380, 130];
    pos_buf_lbl    = [280, 210, 380, 270];
    pos_feat_fcn   = [460, 70,  600, 130];
    pos_class_fcn  = [680, 70,  820, 130];
    pos_scope_pred = [920, 50,  980, 90];
    pos_scope_emg  = [280, 330, 340, 370];
    pos_mux        = [850, 60,  870, 140];
    pos_scope_cmp  = [920, 150, 980, 190];
    pos_lbl_hold   = [680, 220, 820, 260];
    pos_disp       = [920, 220, 1000,260];
    pos_dashboard  = [460, 330, 600, 400];

    % ================================================================
    %  1. EMG SOURCE  (From Workspace — timeseries)
    % ================================================================
    add_block('simulink/Sources/From Workspace', ...
              [model_name '/EMG_Source'], ...
              'Position', pos_emg_src, ...
              'VariableName', 'emg_ts', ...
              'SampleTime', num2str(Ts), ...
              'Interpolate', 'off', ...
              'OutputAfterFinalValue', 'Holding final value');

    % ================================================================
    %  2. LABEL SOURCE  (From Workspace — timeseries)
    % ================================================================
    add_block('simulink/Sources/From Workspace', ...
              [model_name '/Label_Source'], ...
              'Position', pos_lbl_src, ...
              'VariableName', 'label_ts', ...
              'SampleTime', num2str(Ts), ...
              'Interpolate', 'off', ...
              'OutputAfterFinalValue', 'Holding final value');

    % ================================================================
    %  3. EMG BUFFER  (accumulates WIN_SAMPLES with STEP overlap)
    %     Using a MATLAB Function block as a portable alternative
    %     to the DSP System Toolbox Buffer block.
    % ================================================================
    add_block('simulink/User-Defined Functions/MATLAB Function', ...
              [model_name '/EMG_Buffer'], ...
              'Position', pos_buf_emg);

    % We will write the MATLAB Function code via a script file
    % (Simulink's programmatic API for MATLAB Function blocks
    %  requires the Stateflow API — we provide a fallback below).

    % ================================================================
    %  4. LABEL BUFFER  (majority vote over window)
    % ================================================================
    add_block('simulink/User-Defined Functions/MATLAB Function', ...
              [model_name '/Label_Buffer'], ...
              'Position', pos_buf_lbl);

    % ================================================================
    %  5. FEATURE EXTRACTION  (MATLAB Function)
    % ================================================================
    add_block('simulink/User-Defined Functions/MATLAB Function', ...
              [model_name '/Feature_Extraction'], ...
              'Position', pos_feat_fcn);

    % ================================================================
    %  6. CLASSIFIER  (MATLAB Function)
    % ================================================================
    add_block('simulink/User-Defined Functions/MATLAB Function', ...
              [model_name '/Classifier'], ...
              'Position', pos_class_fcn);

    % ================================================================
    %  7. SCOPES & DISPLAYS
    % ================================================================
    % Prediction scope
    add_block('simulink/Sinks/Scope', ...
              [model_name '/Prediction_Scope'], ...
              'Position', pos_scope_pred, ...
              'NumInputPorts', '1');

    % Comparison scope (predicted vs true)
    add_block('simulink/Sinks/Scope', ...
              [model_name '/Comparison_Scope'], ...
              'Position', pos_scope_cmp, ...
              'NumInputPorts', '2');

    % Raw EMG scope
    add_block('simulink/Sinks/Scope', ...
              [model_name '/Raw_EMG_Scope'], ...
              'Position', pos_scope_emg, ...
              'NumInputPorts', '1');

    % Display block for gesture name
    add_block('simulink/Sinks/Display', ...
              [model_name '/Gesture_Display'], ...
              'Position', pos_disp);

    % ================================================================
    %  8. WIRING
    % ================================================================
    % EMG Source -> Buffer -> Feature Extraction -> Classifier -> Scope
    add_line(model_name, 'EMG_Source/1',        'EMG_Buffer/1');
    add_line(model_name, 'EMG_Buffer/1',        'Feature_Extraction/1');
    add_line(model_name, 'Feature_Extraction/1','Classifier/1');
    add_line(model_name, 'Classifier/1',        'Prediction_Scope/1');
    add_line(model_name, 'Classifier/1',        'Comparison_Scope/1');

    % Label Source -> Label Buffer -> Comparison Scope (port 2)
    add_line(model_name, 'Label_Source/1',       'Label_Buffer/1');
    add_line(model_name, 'Label_Buffer/1',       'Comparison_Scope/2');
    add_line(model_name, 'Label_Buffer/1',       'Gesture_Display/1');

    % EMG Source -> Raw Scope (tap off)
    add_line(model_name, 'EMG_Source/1',         'Raw_EMG_Scope/1');

    % ================================================================
    %  9. ANNOTATIONS
    % ================================================================
    add_block('simulink/Annotations/Note', ...
              [model_name '/Title_Note'], ...
              'Position', [50, 10, 700, 40], ...
              'Text', 'EMG INTENTION PROPAGATION — Multi-Site Simulink Simulation');

    % ================================================================
    %  SAVE
    % ================================================================
    save_system(model_name);
    fprintf('\n========================================\n');
    fprintf('Model saved: %s.slx\n', model_name);
    fprintf('========================================\n');
    fprintf('\nIMPORTANT — Before running, you must:\n');
    fprintf('  1) Run main_simulink_pipeline.m to populate the workspace\n');
    fprintf('  2) Double-click each MATLAB Function block and paste the\n');
    fprintf('     code from the corresponding _block_*.m helper files\n');
    fprintf('     (or see the guide for copy-paste code).\n');
    fprintf('  3) Press the green Play button in Simulink.\n');

    open_system(model_name);
end
