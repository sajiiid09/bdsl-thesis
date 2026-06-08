# BdSL-NMM Dataset Cleanup Script v2
# Fixes:
# 1. Trailing space and Unicode variant word names
# 2. Merges neutral/happy/sad → class 2 in label_mapping ONLY
#    (filenames keep original emotion strings to avoid overwriting)
# 3. Skips 2 malformed files

import unicodedata, shutil, json
from pathlib import Path
from collections import defaultdict

SRC_DIR   = Path('C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet/processed/multimodal_6signers')
CLEAN_DIR = Path('C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet/processed/multimodal_6signers_clean')
MAPPING_OUT = Path('C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet/label_mapping_clean.json')

VALID_EMOTIONS = {'neutral', 'happy', 'sad', 'negation', 'question'}

def canonical_word(word):
    return unicodedata.normalize('NFC', word.strip())

def parse_stem(stem):
    parts = stem.split('__')
    if len(parts) == 5:
        return parts[0], parts[1], parts[2], parts[3], parts[4].strip()
    return None

def main():
    files = list(SRC_DIR.glob('*.npz'))
    print(f'Total source files: {len(files)}')

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped = []
    word_counts = defaultdict(int)
    emotion_counts = defaultdict(int)

    for f in files:
        parsed = parse_stem(f.stem)
        if parsed is None:
            skipped.append(f'PARSE_ERROR: {f.name}')
            continue
        word_raw, signer, session, rep, emotion = parsed

        if emotion not in VALID_EMOTIONS:
            skipped.append(f'BAD_EMOTION: {f.name} (emotion={emotion})')
            continue

        word_clean = canonical_word(word_raw)
        # Keep original emotion string in filename — do NOT rename to affective
        new_name = f'{word_clean}__{signer}__{session}__{rep}__{emotion}.npz'
        dst = CLEAN_DIR / new_name
        shutil.copy2(f, dst)
        word_counts[word_clean] += 1
        emotion_counts[emotion] += 1
        copied += 1

    print(f'Skipped: {len(skipped)}')
    for s in skipped:
        print(f'  {s}')
    print(f'Copied: {copied}')

    # Build label mapping
    # Word labels: sorted canonical words → 0..N
    canonical_words = sorted(word_counts.keys())
    word_to_label = {w: i for i, w in enumerate(canonical_words)}
    label_to_word = {str(v): k for k, v in word_to_label.items()}

    # Emotion labels: neutral/happy/sad → 2 (affective), negation → 0, question → 1
    emotion_to_label = {
        'negation': 0,
        'question': 1,
        'neutral':  2,
        'happy':    2,
        'sad':      2,
    }
    label_to_emotion = {
        '0': 'negation',
        '1': 'question',
        '2': 'affective',
    }

    mapping = {
        'word_to_label': word_to_label,
        'label_to_word': label_to_word,
        'emotion_to_label': emotion_to_label,
        'label_to_emotion': label_to_emotion
    }

    with open(MAPPING_OUT, 'w', encoding='utf-8') as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    print(f'\nWord classes: {len(canonical_words)}')
    print(f'\nEmotion distribution in source:')
    for e, c in sorted(emotion_counts.items()):
        print(f'  {e}: {c}')
    print(f'\nLabel mapping:')
    print(f'  negation → 0, question → 1')
    print(f'  neutral/happy/sad → 2 (affective)')
    print(f'\nSaved: {MAPPING_OUT}')

    # Verify clean dir
    clean_files = list(CLEAN_DIR.glob('*.npz'))
    print(f'\nVerification — files in clean dir: {len(clean_files)}')
    emo_check = defaultdict(int)
    for cf in clean_files:
        parts = cf.stem.split('__')
        if len(parts) == 5:
            emo_check[parts[4]] += 1
    print('Emotion strings in clean filenames:')
    for e, c in sorted(emo_check.items()):
        print(f'  {e}: {c}')

if __name__ == '__main__':
    main()
