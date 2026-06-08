import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, 'C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet')
mapping_path = Path('C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet/processed/label_mapping_clean.json')
with open(mapping_path, encoding='utf-8') as f:
    mapping = json.load(f)
emotion_to_label = mapping['emotion_to_label']
word_to_label = mapping['word_to_label']
print('emotion_to_label:', emotion_to_label)
print('word classes:', len(word_to_label))
print('emotion unique values:', sorted(set(emotion_to_label.values())))
clean_dir = Path('C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet/processed/multimodal_6signers_clean')
files = list(clean_dir.glob('*.npz'))[:10]
for f in files:
    stem = f.stem
    parts = stem.split('_')
    emotion_str = parts[-1] if parts else 'unknown'
    word_str = parts[0] if parts else 'unknown'
    emotion_label = emotion_to_label.get(emotion_str, -1)
    word_label = word_to_label.get(word_str, -1)
    print(f"File: {stem[:50]:50s} | emotion={emotion_str:10s}→{emotion_label} | word={word_str}→{word_label}")
