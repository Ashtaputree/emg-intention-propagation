import os
import numpy as np

FEATURE_DIR = os.path.join("data", "processed", "db7_features")
y = np.load(os.path.join(FEATURE_DIR, "y_db7_fused.npy"))
subjects = np.load(os.path.join(FEATURE_DIR, "subjects_db7_fused.npy"))

subj1_mask = subjects == 1
y_subj1 = y[subj1_mask]
split_idx = int(len(y_subj1) * 0.7)
y_test = y_subj1[split_idx:]

print("Unique classes in last 30% of Subject 1:")
unique, counts = np.unique(y_test, return_counts=True)
print(dict(zip(unique, counts)))
