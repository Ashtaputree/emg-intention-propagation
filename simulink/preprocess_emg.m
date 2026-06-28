function emg_clean = preprocess_emg(emg_raw, Fs)
%PREPROCESS_EMG  Bandpass filter + 50 Hz notch on raw EMG.
%   emg_clean = preprocess_emg(emg_raw, Fs)
%
%   Applies a 4th-order Butterworth bandpass (20–450 Hz) and a
%   50 Hz IIR notch filter to each channel independently.
%
%   Inputs:
%       emg_raw — (N x C) raw EMG matrix
%       Fs      — sampling rate in Hz (2000 for DB7)
%   Output:
%       emg_clean — (N x C) filtered EMG matrix

    % ---- Bandpass: 20 – 450 Hz (4th-order Butterworth) ----
    [b_bp, a_bp] = butter(4, [20, 450] / (Fs/2), 'bandpass');

    % ---- 50 Hz Notch (Q ≈ 35) ----
    wo = 50 / (Fs/2);
    bw = wo / 35;
    [b_notch, a_notch] = iirnotch(wo, bw);

    [N, C] = size(emg_raw);
    emg_clean = zeros(N, C);

    for ch = 1:C
        x = filtfilt(b_bp, a_bp, double(emg_raw(:, ch)));
        x = filtfilt(b_notch, a_notch, x);
        emg_clean(:, ch) = x;
    end

    fprintf('  Preprocessing complete — %d channels, %d samples.\n', C, N);
end
