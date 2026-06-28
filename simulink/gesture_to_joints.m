function joint_angles = gesture_to_joints(gesture_id)
%GESTURE_TO_JOINTS  Map a gesture class to 5 finger joint angles.
%   joint_angles = gesture_to_joints(gesture_id)
%
%   Returns a 1x5 vector: [thumb, index, middle, ring, pinky]
%   Values are in radians — used by the 3D visualisation / VR Sink.
%
%   Gesture mapping (matches Python visualizer/script.js):
%     0 = Rest          4 = Ring Extension
%     1 = Index Ext     5 = Pinky Extension
%     2 = Peace         6 = Thumb Extension
%     3 = Middle Ext    7 = Grasp (full close)

    REST   = pi / 8;       % slight natural curl
    CLOSED = pi / 2.2;     % fully flexed
    OPEN   = 0;            % fully extended

    switch gesture_id
        case 0   % Rest
            joint_angles = [REST,   REST,   REST,   REST,   REST  ];
        case 1   % Index Extension
            joint_angles = [CLOSED, OPEN,   CLOSED, CLOSED, CLOSED];
        case 2   % Peace (Index + Middle)
            joint_angles = [CLOSED, OPEN,   OPEN,   CLOSED, CLOSED];
        case 3   % Middle Extension
            joint_angles = [CLOSED, CLOSED, OPEN,   CLOSED, CLOSED];
        case 4   % Ring Extension
            joint_angles = [CLOSED, CLOSED, CLOSED, OPEN,   CLOSED];
        case 5   % Pinky Extension
            joint_angles = [CLOSED, CLOSED, CLOSED, CLOSED, OPEN  ];
        case 6   % Thumb Extension
            joint_angles = [OPEN,   CLOSED, CLOSED, CLOSED, CLOSED];
        case 7   % Grasp (all closed)
            joint_angles = [CLOSED, CLOSED, CLOSED, CLOSED, CLOSED];
        otherwise
            joint_angles = [REST,   REST,   REST,   REST,   REST  ];
    end
end
