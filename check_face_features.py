import numpy as np
from pathlib import Path
from collections import defaultdict

root = Path(r'C:/Users/T2430397/Downloads/BdSL-Thesis/data/extracted')
folders = ['train_S02_S10', 'train_S03', 'train_S06',
           'train_S07', 'train_S12', 'test_S11']

stats = defaultdict(lambda: {
    'lip_smile': [], 'eyebrow_raise': [],
    'lip_smile_max': [], 'eyebrow_max': []
})

for folder in folders:
    for f in (root / folder).glob('*.npz'):
        emotion = f.stem.split('__')[-1]
        if emotion not in ['neutral','happy','sad','negation','question']:
            continue
        data = np.load(f, allow_pickle=True)
        face = np.asarray(data['face'], dtype=np.float32)
        # face shape: (150, 478, 3)
        # y coordinate = index 1

        # Lip features
        lip_corner_left_y  = face[:, 61, 1]
        lip_corner_right_y = face[:, 291, 1]
        lip_top_y          = face[:, 13, 1]
        lip_bottom_y       = face[:, 14, 1]
        lip_center_y = (lip_top_y + lip_bottom_y) / 2
        lip_smile = (lip_corner_left_y + lip_corner_right_y) / 2 - lip_center_y

        # Eyebrow features
        eyebrow_left_y  = face[:, 70, 1]
        eyebrow_right_y = face[:, 300, 1]
        eye_left_y      = face[:, 159, 1]
        eye_right_y     = face[:, 386, 1]
        eyebrow_raise = ((eyebrow_left_y + eyebrow_right_y) / 2 -
                         (eye_left_y + eye_right_y) / 2)

        stats[emotion]['lip_smile'].append(float(np.mean(lip_smile)))
        stats[emotion]['lip_smile_max'].append(float(np.max(np.abs(lip_smile))))
        stats[emotion]['eyebrow_raise'].append(float(np.mean(eyebrow_raise)))
        stats[emotion]['eyebrow_max'].append(float(np.max(np.abs(eyebrow_raise))))

print('FACE FEATURE STATISTICS PER EXPRESSION CLASS')
print('='*60)
for emotion in ['neutral','happy','sad','negation','question']:
    s = stats[emotion]
    n = len(s['lip_smile'])
    print(f'\n{emotion} ({n} samples):')
    print(f'  lip_smile mean:      {np.mean(s["lip_smile"]):.4f}  std={np.std(s["lip_smile"]):.4f}')
    print(f'  lip_smile max_abs:   {np.mean(s["lip_smile_max"]):.4f}  std={np.std(s["lip_smile_max"]):.4f}')
    print(f'  eyebrow_raise mean:  {np.mean(s["eyebrow_raise"]):.4f}  std={np.std(s["eyebrow_raise"]):.4f}')
    print(f'  eyebrow_raise max:   {np.mean(s["eyebrow_max"]):.4f}  std={np.std(s["eyebrow_max"]):.4f}')
