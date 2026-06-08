════════════════════════════════════════════════════════
CANONICAL FINAL RESULTS
════════════════════════════════════════════════════════

DATASET:
- Clean dataset: multimodal_6signers_clean
- Word classes: 62 (deduplicated from original 74)
- Emotion classes: 5 (neutral, happy, sad, negation, question)
- Total files: 4,170
- Test signer: S11 (LOSO — never seen during training)
- Train+val signers: S02, S03, S06, S07, S10, S12
- Train: 3,214 | Val: 357 | Test: 601

WORD RECOGNITION (LOSO, S11, 62 classes):

Model                    | Top-1  | Top-5
Random chance            | 1.61%  | 8.06%
SingleStreamBaseline     | 43.59% | 82.03%
BdSL-SPOTER (reproduced) | 56.41% | 89.02%
SignNetV2 word-only      | 43.26% | 82.03%
SignNetV2 multitask      | 38.44% | 78.20%
SignNetV2 fine-tuned     | 24.79% | 60.57%

EXPRESSION RECOGNITION (SignNetV2 multitask, 5 classes):

Class      | Accuracy
Random     | 20.00%
Neutral    | 29.08%
Happy      | 0.00%
Sad        | 9.17%
Negation   | 0.00%
Question   | 60.50%
Overall    | 20.63%

Note: SignNetV2 fine-tuned expression collapsed to 
happy (95.80%) due to class imbalance under LOSO.
Expression results reported for multitask model only.

CHECKPOINTS (all in processed/checkpoints/):
- model_baseline_clean     → Baseline word-only
- model_spoter_clean       → SPOTER word-only
- model_signetv2_noemo     → SignNetV2 word-only (43.26%)
- model_signetv2_clean     → SignNetV2 multitask (38.44%)
- model_pretrain_clean     → Pretrain no S11 (5 emotions)
- model_finetuned_clean    → Fine-tuned LOSO

KEY FINDINGS:
- Multi-stream architecture matches baseline (43.26% vs 43.59%)
- Adding 5-class expression costs 4.82pp word accuracy
- Question recognition achieves 60.50% (3x above random 20%)
- Fine-tuned word accuracy limited by clean LOSO (no leakage)
- SPOTER remains strongest word-only reference at 56.41%

════════════════════════════════════════════════════════

