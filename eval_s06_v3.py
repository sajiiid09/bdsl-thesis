import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
import torch

repo = Path(r'C:/Users/T2430397/Documents/bangla-sign-language-recognition-main/new model/BdSL-Enhanced-SignNet')
sys.path.insert(0, str(repo))
from src.models.signet_v2 import SignNetV2

ckpt_dir = repo / 'processed/checkpoints/model_S02_S03_S07_S10_S11_S12_v3'
label_map = json.loads((ckpt_dir / 'label_mapping.json').read_text(encoding='utf-8'))
word_to_label = label_map['word_to_label']
emotion_to_label = label_map['emotion_to_label']

def nfc(s): return unicodedata.normalize('NFC', s.strip())

s06_dir = Path(r'C:/Users/T2430397/Downloads/BdSL-Thesis/data/extracted/test_S06')
files = sorted(s06_dir.glob('*.npz'))
print(f'S06 files: {len(files)}')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

checkpoint = torch.load(ckpt_dir / 'best_model.pth', map_location=device)
config = checkpoint.get('config', {})

model = SignNetV2(
    num_classes=len(word_to_label),
    num_emotions=len(emotion_to_label),
    body_dim=config.get('body_dim', 99),
    hand_dim=config.get('hand_dim', 63),
    face_dim=config.get('face_dim', 1434),
    d_model=config.get('d_model', 256),
    num_encoder_layers=config.get('num_encoder_layers', 6),
    num_heads=config.get('num_heads', 8),
    d_ff=config.get('d_ff', 1024),
    dropout=0.2,
    max_seq_length=150,
    use_face=True,
    use_hands=True,
)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

TARGET_FACE_DIM = config.get('face_dim', 1434)

word_top1 = word_top5 = expr_top1 = total = 0
per_class_total = Counter()
per_class_correct = Counter()

with torch.inference_mode():
    for f in files:
        data = np.load(f, allow_pickle=True)
        pose = np.asarray(data['pose_sequence'], dtype=np.float32).reshape(150,-1)
        left = np.asarray(data['left_hand'], dtype=np.float32).reshape(150,-1)
        right = np.asarray(data['right_hand'], dtype=np.float32).reshape(150,-1)
        face = np.asarray(data['face'], dtype=np.float32).reshape(150,-1)

        if face.shape[1] < TARGET_FACE_DIM:
            pad = np.zeros((150, TARGET_FACE_DIM - face.shape[1]), dtype=np.float32)
            face = np.concatenate([face, pad], axis=1)

        raw_len = int(np.asarray(data['raw_length']).item())
        mask = np.zeros(150, dtype=np.float32)
        mask[:min(raw_len,150)] = 1.0

        pose_t = torch.tensor(pose).unsqueeze(0).to(device)
        left_t = torch.tensor(left).unsqueeze(0).to(device)
        right_t = torch.tensor(right).unsqueeze(0).to(device)
        face_t = torch.tensor(face).unsqueeze(0).to(device)
        mask_t = torch.tensor(mask).unsqueeze(0).to(device)

        word = nfc(f.stem.split('__')[0])
        emotion = nfc(f.stem.split('__')[-1])
        label = word_to_label.get(word)
        elabel = emotion_to_label.get(emotion, -1)

        logits, elogits = model.forward_with_aux(pose_t, left_t, right_t, face_t, mask_t)
        probs = torch.softmax(logits, dim=1)
        top1 = torch.argmax(probs, dim=1).item()
        top5 = torch.topk(probs, k=5, dim=1).indices[0].tolist()
        epred = torch.argmax(elogits, dim=1).item()

        total += 1
        if label is not None and top1 == label: word_top1 += 1
        if label is not None and label in top5: word_top5 += 1
        if elabel >= 0:
            per_class_total[elabel] += 1
            if epred == elabel:
                expr_top1 += 1
                per_class_correct[elabel] += 1

print(f'\nWord top-1: {word_top1}/{total} ({word_top1/total*100:.2f}%)')
print(f'Word top-5: {word_top5}/{total} ({word_top5/total*100:.2f}%)')
print(f'Expr top-1: {expr_top1}/{total} ({expr_top1/total*100:.2f}%)')
print('\nPer-class expression:')
for emotion, eidx in emotion_to_label.items():
    t = per_class_total[eidx]
    c = per_class_correct[eidx]
    print(f'  {emotion}: {c}/{t} ({c/t*100:.2f}%)' if t > 0 else f'  {emotion}: 0/0')

results = {
    'word_top1': word_top1/total,
    'word_top5': word_top5/total,
    'expr_top1': expr_top1/total,
    'per_class': {e: {'correct': int(per_class_correct[i]), 'total': int(per_class_total[i]), 'accuracy': per_class_correct[i]/per_class_total[i] if per_class_total[i] > 0 else 0} for e, i in emotion_to_label.items()}
}
out = Path(r'C:/Users/T2430397/Downloads/BdSL-Thesis/results/expression_recognition/model_v3_s06.json')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2))
print(f'\nSaved to: {out}')
