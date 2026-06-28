% =========================================================================
%  SIMULINK MATLAB FUNCTION BLOCK — EMG BUFFER
% =========================================================================
%  Paste this code inside the "EMG_Buffer" MATLAB Function block.
%
%  This block accumulates incoming EMG samples (1 x 12 per step) into
%  a sliding window of 400 samples (200 ms at 2000 Hz) with 50% overlap.
%  Outputs the buffered window every 200 steps.
%
%  Because Simulink MATLAB Function blocks require fixed-size outputs,
%  the output is always 400 x 12.  A 'ready' flag indicates when a
%  complete new window is available.
% =========================================================================

function [emg_window, ready] = fcn(emg_sample)
%#codegen

    persistent buf count
    WIN    = 400;   % window size in samples
    STEP   = 200;   % step size (50% overlap)
    N_CH   = 12;    % number of EMG channels

    if isempty(buf)
        buf   = zeros(WIN, N_CH);
        count = int32(0);
    end

    % Shift buffer left by 1 and append new sample at the end
    buf(1:end-1, :) = buf(2:end, :);
    buf(end, :)     = emg_sample;
    count = count + 1;

    % Output the window every STEP samples, after initial fill
    if count >= WIN && mod(count - WIN, STEP) == 0
        ready = true;
    else
        ready = false;
    end

    emg_window = buf;
end
