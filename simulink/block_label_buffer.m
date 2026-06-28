% =========================================================================
%  SIMULINK MATLAB FUNCTION BLOCK — LABEL BUFFER
% =========================================================================
%  Paste this code inside the "Label_Buffer" MATLAB Function block.
%
%  Accumulates labels in a sliding window and outputs
%  the majority-vote label for the current window.
% =========================================================================

function win_label = fcn(label_sample)
%#codegen

    persistent buf count
    WIN  = 400;
    STEP = 200;

    if isempty(buf)
        buf   = zeros(WIN, 1);
        count = int32(0);
    end

    buf(1:end-1) = buf(2:end);
    buf(end)     = label_sample;
    count = count + 1;

    % Majority vote over the window
    if count >= WIN
        % Simple majority vote: find the most frequent integer label
        max_label = 0;
        max_count = 0;
        for g = 0:7
            c = sum(buf == g);
            if c > max_count
                max_count = c;
                max_label = g;
            end
        end
        win_label = double(max_label);
    else
        win_label = 0.0;
    end
end
