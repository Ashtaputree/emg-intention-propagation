% =========================================================================
%  SIMULINK MATLAB FUNCTION BLOCK — CLASSIFIER
% =========================================================================
%  Paste this code inside the "Classifier" MATLAB Function block.
%
%  Takes a 1 x 172 feature vector, standardizes it, and predicts
%  the gesture class using the KNN model loaded from the base workspace.
%
%  NOTE: Since Simulink MATLAB Function blocks cannot call evalin() in
%  code-generation mode, we use the 'extrinsic' declaration to call
%  into MATLAB at runtime. This works for simulation (interpreted) mode.
% =========================================================================

function predicted_gesture = fcn(feat)
%#codegen

    % Declare workspace access as extrinsic (runs in MATLAB, not codegen)
    coder.extrinsic('evalin');
    coder.extrinsic('predict');

    % Retrieve trained model and scaler from base workspace
    knn_model    = evalin('base', 'knn_model');
    scaler_mu    = evalin('base', 'scaler_mu');
    scaler_sigma = evalin('base', 'scaler_sigma');

    % Standardize the feature vector
    feat_scaled = (feat - scaler_mu) ./ scaler_sigma;

    % Replace NaN/Inf from division-by-zero
    for k = 1:length(feat_scaled)
        if isnan(feat_scaled(k)) || isinf(feat_scaled(k))
            feat_scaled(k) = 0;
        end
    end

    % Predict gesture class
    label = predict(knn_model, feat_scaled);

    % predict() may return categorical or double — ensure double
    predicted_gesture = double(label);
end
