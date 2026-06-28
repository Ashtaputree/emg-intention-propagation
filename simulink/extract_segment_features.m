function feat = extract_segment_features(emg_window, channels, Fs)
%EXTRACT_SEGMENT_FEATURES  Features for a group of channels (segment).
%   feat = extract_segment_features(emg_window, channels, Fs)
%
%   Concatenates per-channel features for all channels in the segment,
%   then appends inter-channel mean/std correlation.
%
%   Inputs:
%       emg_window — (W x 12) windowed EMG matrix
%       channels   — vector of channel indices (1-indexed)
%       Fs         — sampling rate
%   Output:
%       feat — (1 x D) feature row for this segment

    % Per-channel features
    per_ch = [];
    for ch = channels
        f = extract_channel_features(emg_window(:, ch), Fs);
        per_ch = [per_ch, f]; %#ok<AGROW>
    end

    % Inter-channel pairwise correlations
    inter = [];
    if length(channels) >= 2
        pairs = nchoosek(channels, 2);
        corrs = zeros(size(pairs, 1), 1);
        for p = 1:size(pairs, 1)
            R = corrcoef(emg_window(:, pairs(p,1)), ...
                         emg_window(:, pairs(p,2)));
            r = R(1, 2);
            if isnan(r), r = 0; end
            corrs(p) = r;
        end
        inter = [mean(corrs), std(corrs)];
    end

    feat = [per_ch, inter];
end
