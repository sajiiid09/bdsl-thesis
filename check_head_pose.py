import numpy as np
from pathlib import Path
from collections import defaultdict

root = Path(r'C:/Users/T2430397/Downloads/BdSL-Thesis/data/extracted')
folders = ['train_S02_S10', 'train_S03', 'train_S06',
           'train_S07', 'train_S12', 'test_S11']

stats = defaultdict(lambda: {
    'head_tilt': [], 'head_nod': [], 'head_forward': [],
    'abs_tilt': [], 'abs_nod': []
})

for folder in folders:
    for f in (root / folder).glob('*.npz'):
        emotion = f.stem.split('__')[-1]
        if emotion not in ['neutral','happy','sad','negation','question']:
            continue
        data = np.load(f, allow_pickle=True)
        pose = np.asarray(data['pose_sequence'], dtype=np.float32)
        nose = pose[:, 0, :]
        left_ear = pose[:, 7, :]
        right_ear = pose[:, 8, :]
        left_shoulder = pose[:, 11, :]
        right_shoulder = pose[:, 12, :]
        shoulder_mid = 0.5 * (left_shoulder + right_shoulder)

        head_tilt = left_ear[:, 1] - right_ear[:, 1]
        head_nod = nose[:, 1] - 0.5*(left_ear[:,1]+right_ear[:,1])
        head_forward = nose[:, 2] - shoulder_mid[:, 2]

        stats[emotion]['head_tilt'].append(np.max(np.abs(head_tilt)))
        stats[emotion]['head_nod'].append(np.max(np.abs(head_nod)))
        stats[emotion]['head_forward'].append(np.max(np.abs(head_forward)))
        stats[emotion]['abs_tilt'].append(np.mean(np.abs(head_tilt)))
        stats[emotion]['abs_nod'].append(np.mean(np.abs(head_nod)))

print('FEATURE STATISTICS PER EXPRESSION CLASS')
print('='*60)
for emotion in ['neutral','happy','sad','negation','question']:
    s = stats[emotion]
    print(f'\n{emotion} ({len(s["head_tilt"])} samples):')
    print(f'  max_abs_tilt: mean={np.mean(s["abs_tilt"]):.4f} std={np.std(s["abs_tilt"]):.4f}')
    print(f'  max_abs_nod:  mean={np.mean(s["abs_nod"]):.4f} std={np.std(s["abs_nod"]):.4f}')
    print(f'  peak_tilt:    mean={np.mean(s["head_tilt"]):.4f}')
    print(f'  peak_nod:     mean={np.mean(s["head_nod"]):.4f}')
    print(f'  peak_forward: mean={np.mean(s["head_forward"]):.4f}')
