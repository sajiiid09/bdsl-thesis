import numpy as np
from pathlib import Path

s06_dir = Path(r'C:/Users/T2430397/Downloads/BdSL-Thesis/data/extracted/test_S06')
files = sorted(s06_dir.glob('*.npz'))[:3]

for f in files:
    data = np.load(f, allow_pickle=True)
    print(f'File: {f.name}')
    for key in ['pose_sequence', 'left_hand', 'right_hand', 'face']:
        if key in data:
            arr = np.asarray(data[key])
            print(f'  {key}: shape={arr.shape}')
    print()
