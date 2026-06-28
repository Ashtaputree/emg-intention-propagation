function feat = extract_channel_features(window, Fs)
%EXTRACT_CHANNEL_FEATURES  14 time+frequency+irregularity features from one EMG channel.
%   feat = extract_channel_features(window, Fs)
%
%   Replicates the Python extract_channel_features() exactly.
%
%   Features (14):
%     Time-domain:  MAV, RMS, WL, ZC, SSC, VAR, IEMG, LOG
%     Frequency:    MNF, MDF, PKF
%     Irregularity: Kurtosis, Skewness, AR1
%
%   Inputs:
%       window — (W x 1) column vector of one channel's data
%       Fs     — sampling rate in Hz
%   Output:
%       feat   — (1 x 14) feature row vector

    window = window(:);            % ensure column
    N = length(window);

    % ==================== Time-domain ====================
    MAV  = mean(abs(window));
    RMS  = sqrt(mean(window.^2));
    WL   = sum(abs(diff(window)));

    % Zero Crossings
    signs = sign(window);
    signs(signs == 0) = 1;
    ZC = sum(abs(diff(signs)) > 0);

    % Slope Sign Changes
    d   = diff(window);
    SSC = sum(abs(diff(sign(d))) > 0);

    VAR  = var(window, 1);         % population variance (matches numpy)
    IEMG = sum(abs(window));
    LOG  = exp(mean(log(abs(window) + 1e-10)));

    % ==================== Frequency-domain ====================
    nfft = min(N, 256);
    [psd, freqs] = pwelch(window, hamming(nfft), [], nfft, Fs);

    total_power = sum(psd);
    if total_power < 1e-10
        MNF = 0;  MDF = 0;  PKF = 0;
    else
        MNF = sum(freqs .* psd) / total_power;

        cum_power = cumsum(psd);
        mdf_idx   = find(cum_power >= total_power / 2, 1, 'first');
        MDF       = freqs(mdf_idx);

        [~, pk_idx] = max(psd);
        PKF = freqs(pk_idx);
    end

    % ==================== Irregularity ====================
    Kurt = kurtosis(window) - 3;   % Fisher (excess) kurtosis
    Skew = skewness(window);

    % AR(1) via autocorrelation
    x_c = window - mean(window);
    acf = xcorr(x_c, 1, 'biased');   % lags: [-1, 0, +1]
    r0  = acf(2);                      % lag-0 (center)
    r1  = acf(3);                      % lag-1
    if abs(r0) < 1e-10
        AR1 = 0;
    else
        AR1 = r1 / r0;
    end

    % ==================== Pack output ====================
    feat = [MAV, RMS, WL, ZC, SSC, VAR, IEMG, LOG, ...
            MNF, MDF, PKF, Kurt, Skew, AR1];

    feat(isnan(feat) | isinf(feat)) = 0;
end
