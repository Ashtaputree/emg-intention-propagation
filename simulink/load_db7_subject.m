function [emg, labels] = load_db7_subject(subject_num)
%LOAD_DB7_SUBJECT Load EMG + labels from one NinaPro DB7 subject.
%   [emg, labels] = load_db7_subject(subject_num)
%
%   Reads all .mat exercise files for the given subject, concatenates
%   the 'emg' and 'restimulus'/'stimulus' fields, and returns them.
%
%   Input:
%       subject_num — integer subject ID (1–22)
%   Output:
%       emg    — (N x 12) raw EMG matrix, 12 channels
%       labels — (N x 1) gesture label vector

    base_dir = fullfile('..', 'data', 'raw', 'ninapro_db7', ...
                        sprintf('Subject_%d', subject_num));

    % Auto-unzip if the folder doesn't exist yet
    zip_path = fullfile('..', 'data', 'raw', 'ninapro_db7', ...
                        sprintf('Subject_%d.zip', subject_num));
    if ~exist(base_dir, 'dir') && exist(zip_path, 'file')
        fprintf('  Unzipping %s ...\n', zip_path);
        unzip(zip_path, base_dir);
    end

    if ~exist(base_dir, 'dir')
        error('Subject_%d data not found. Place .zip in data/raw/ninapro_db7/', ...
              subject_num);
    end

    % Recursively find all .mat files
    mat_files = dir(fullfile(base_dir, '**', '*.mat'));

    all_emg    = [];
    all_labels = [];

    for k = 1:length(mat_files)
        fpath = fullfile(mat_files(k).folder, mat_files(k).name);
        data  = load(fpath);

        if isfield(data, 'emg')
            all_emg = [all_emg; data.emg]; %#ok<AGROW>
        end

        if isfield(data, 'restimulus')
            all_labels = [all_labels; data.restimulus(:)]; %#ok<AGROW>
        elseif isfield(data, 'stimulus')
            all_labels = [all_labels; data.stimulus(:)]; %#ok<AGROW>
        end
    end

    emg    = all_emg;
    labels = all_labels;

    fprintf('  Subject %d loaded — EMG: %s, Labels: %s\n', ...
            subject_num, mat2str(size(emg)), mat2str(size(labels)));
end
