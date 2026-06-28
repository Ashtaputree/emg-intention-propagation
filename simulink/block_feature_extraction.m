% =========================================================================
%  SIMULINK MATLAB FUNCTION BLOCK — FEATURE EXTRACTION
% =========================================================================
%  Paste this code inside the "Feature_Extraction" MATLAB Function block.
%
%  Takes a 400 x 12 EMG window and returns a 1 x D feature vector
%  using the same 14 features per channel + inter-channel correlations
%  as multisite_features.py.
% =========================================================================

function feat = fcn(emg_window)
%#codegen

    Fs = 2000;

    % Segment definitions (1-indexed)
    forearm_ch  = 1:10;
    upper_arm_ch = 11:12;

    % ---- Forearm segment: 10 ch x 14 feat + 2 intercorr = 142 ----
    feat_f = zeros(1, 142);
    idx = 1;
    for ch = forearm_ch
        f = ch_features(emg_window(:, ch), Fs);
        feat_f(idx:idx+13) = f;
        idx = idx + 14;
    end
    % Inter-channel correlations for forearm
    [mc, sc] = inter_corr(emg_window, forearm_ch);
    feat_f(141) = mc;
    feat_f(142) = sc;

    % ---- Upper arm segment: 2 ch x 14 feat + 2 intercorr = 30 ----
    feat_u = zeros(1, 30);
    idx = 1;
    for ch = upper_arm_ch
        f = ch_features(emg_window(:, ch), Fs);
        feat_u(idx:idx+13) = f;
        idx = idx + 14;
    end
    [mc2, sc2] = inter_corr(emg_window, upper_arm_ch);
    feat_u(29) = mc2;
    feat_u(30) = sc2;

    % ---- Fused output ----
    feat = [feat_f, feat_u];   % 1 x 172
end


function f = ch_features(x, Fs)
    % 14 features for one channel (matches extract_channel_features.m)
    N = length(x);

    MAV  = mean(abs(x));
    RMS  = sqrt(mean(x.^2));
    WL   = sum(abs(diff(x)));

    signs = sign(x);
    signs(signs == 0) = 1;
    ZC = sum(abs(diff(signs)) > 0);

    d   = diff(x);
    SSC = sum(abs(diff(sign(d))) > 0);

    VAR  = sum((x - mean(x)).^2) / N;   % population variance
    IEMG = sum(abs(x));
    LOG  = exp(mean(log(abs(x) + 1e-10)));

    % Frequency features via simple FFT (pwelch not available in codegen)
    nfft = 256;
    if N < nfft, nfft = N; end
    X_fft = abs(fft(x .* hamming(N), nfft)).^2;
    X_fft = X_fft(1:floor(nfft/2)+1);
    freqs = linspace(0, Fs/2, length(X_fft))';

    tp = sum(X_fft);
    if tp < 1e-10
        MNF = 0; MDF = 0; PKF = 0;
    else
        MNF = sum(freqs .* X_fft) / tp;
        cp  = cumsum(X_fft);
        mi  = find(cp >= tp/2, 1, 'first');
        if isempty(mi), mi = 1; end
        MDF = freqs(mi);
        [~, pi2] = max(X_fft);
        PKF = freqs(pi2);
    end

    % Kurtosis (manual for codegen)
    xm = x - mean(x);
    s2 = sum(xm.^2) / N;
    if s2 < 1e-10
        Kurt = 0;
        Skew = 0;
    else
        Kurt = (sum(xm.^4) / N) / (s2^2) - 3;
        Skew = (sum(xm.^3) / N) / (s2^1.5);
    end

    % AR(1)
    xc = x - mean(x);
    r0 = sum(xc .* xc);
    if N > 1
        r1 = sum(xc(1:end-1) .* xc(2:end));
    else
        r1 = 0;
    end
    if abs(r0) < 1e-10
        AR1 = 0;
    else
        AR1 = r1 / r0;
    end

    f = [MAV, RMS, WL, double(ZC), double(SSC), VAR, IEMG, LOG, ...
         MNF, MDF, PKF, Kurt, Skew, AR1];

    for k = 1:14
        if isnan(f(k)) || isinf(f(k))
            f(k) = 0;
        end
    end
end


function [mc, sc] = inter_corr(data, chs)
    % Mean and std of pairwise correlations
    n = length(chs);
    n_pairs = n * (n - 1) / 2;
    corrs = zeros(1, max(n_pairs, 1));
    idx = 1;
    for i = 1:n
        for j = i+1:n
            x1 = data(:, chs(i));
            x2 = data(:, chs(j));
            mx1 = mean(x1);  mx2 = mean(x2);
            s1  = sqrt(sum((x1-mx1).^2));
            s2  = sqrt(sum((x2-mx2).^2));
            if s1 < 1e-10 || s2 < 1e-10
                r = 0;
            else
                r = sum((x1-mx1).*(x2-mx2)) / (s1 * s2);
            end
            if isnan(r), r = 0; end
            corrs(idx) = r;
            idx = idx + 1;
        end
    end
    mc = mean(corrs(1:n_pairs));
    sc = std(corrs(1:n_pairs));
end
