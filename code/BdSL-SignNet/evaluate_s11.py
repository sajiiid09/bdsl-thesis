import sys
sys.path.insert(0, r'C:/Users/T2430397/Documents/bangla-sign-language-recognition-main/new model/BdSL-Enhanced-SignNet')
import torch
import json
import numpy as np
from pathlib import Path
from src.data.preprocessing import DataConfig, SignLanguageDataset
from src.models.signet_v2 import SignNetV2

checkpoint_dir = Path(r'C:/Users/T2430397/Documents/bangla-sign-language-recognition-main/new model/BdSL-Enhanced-SignNet/processed/checkpoints/cleaned_raw_full_training')
test_dir = Path(r'C:/Users/T2430397/Documents/bangla-sign-language-recognition-main/new model/BdSL-Enhanced-SignNet/processed/s11_full')

print('Loading label mapping...')
with open(checkpoint_dir / 'label_mapping.json', encoding='utf-8') as f:
    label_map = json.load(f)
word_to_label = label_map['word_to_label']
label_to_word = {int(k): v for k, v in label_map['label_to_word'].items()}
emotion_to_label = label_map.get('emotion_to_label', {})
print(f'Classes: {len(word_to_label)}')

print('Loading model...')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
checkpoint = torch.load(checkpoint_dir / 'best_model.pth', map_location=device)
state_dict = checkpoint.get('model_state_dict', checkpoint)
state_dict = {k.replace('module.', '', 1): v for k, v in state_dict.items()}

model = SignNetV2(
    num_classes=len(word_to_label),
    num_emotions=len(emotion_to_label) if emotion_to_label else None,
    body_dim=99, hand_dim=63, face_dim=1434,
    d_model=256, num_encoder_layers=6, num_heads=8,
    d_ff=1024, dropout=0.2, max_seq_length=150,
    use_face=True, use_hands=True,
)
model.load_state_dict(state_dict, strict=True)
model = model.to(device)
model.eval()
print('Model loaded successfully')

print('Loading test samples...')
test_files = sorted(test_dir.glob('*.npz'))
print(f'Test files found: {len(test_files)}')

config = DataConfig(
    processed_dir=str(checkpoint_dir.parent),
    normalized_dir=str(test_dir),
    checkpoint_dir=str(checkpoint_dir),
    augmentation=False,
    loader_error_mode='skip',
)

correct_top1 = 0
correct_top5 = 0
total = 0
errors = 0
per_class = {}

print('Starting evaluation...')
for i, npz_path in enumerate(test_files):
    try:
        dataset = SignLanguageDataset(
            sample_paths=[str(npz_path)],
            word_to_label=word_to_label,
            emotion_to_label=emotion_to_label,
            normalized_dir=str(test_dir),
            config=config,
            augment=False,
            mode='test',
            use_hands=True,
            use_face=True,
        )
        item = dataset[0]
        with torch.no_grad():
            body = item['body_pose'].unsqueeze(0).to(device)
            left = item['left_hand'].unsqueeze(0).to(device) if 'left_hand' in item else None
            right = item['right_hand'].unsqueeze(0).to(device) if 'right_hand' in item else None
            face = item['face'].unsqueeze(0).to(device) if 'face' in item else None
            mask = item['attention_mask'].unsqueeze(0).to(device)
            logits = model(body, left, right, face, mask)
            probs = torch.softmax(logits, dim=-1)
            top5 = torch.topk(probs, 5, dim=-1).indices[0].tolist()
            pred = top5[0]
        true = int(item['label'].item())
        true_word = label_to_word.get(true, str(true))
        if true_word not in per_class:
            per_class[true_word] = {'correct': 0, 'total': 0}
        per_class[true_word]['total'] += 1
        if pred == true:
            correct_top1 += 1
            per_class[true_word]['correct'] += 1
        if true in top5:
            correct_top5 += 1
        total += 1
        if (i+1) % 50 == 0:
            print(f'Progress: {i+1}/{len(test_files)} | Top-1: {correct_top1/total*100:.1f}%')
    except Exception as e:
        errors += 1

print()
print('='*50)
print('EVALUATION COMPLETE')
print('='*50)
print(f'Total samples : {total}')
print(f'Errors skipped: {errors}')
print(f'Top-1 Accuracy: {correct_top1}/{total} = {correct_top1/total*100:.2f}%')
print(f'Top-5 Accuracy: {correct_top5}/{total} = {correct_top5/total*100:.2f}%')
print()
print('Best 10 classes:')
ranked = sorted(per_class.items(), key=lambda x: x[1]['correct']/max(x[1]['total'],1), reverse=True)
for word, stats in ranked[:10]:
    acc = stats['correct']/stats['total']*100
    print(f'  {word}: {stats["correct"]}/{stats["total"]} = {acc:.1f}%')
print()
print('Worst 10 classes:')
for word, stats in ranked[-10:]:
    acc = stats['correct']/stats['total']*100
    print(f'  {word}: {stats["correct"]}/{stats["total"]} = {acc:.1f}%')
