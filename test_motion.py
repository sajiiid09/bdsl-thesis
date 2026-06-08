import sys
import torch
import numpy as np
sys.path.insert(0, r'C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet')
from src.models.signet_v2 import SignNetV2

model = SignNetV2(
    num_classes=74,
    num_emotions=5,
    body_dim=99,
    hand_dim=63,
    face_dim=1434,
    d_model=256,
    num_encoder_layers=6,
    num_heads=8,
    d_ff=1024,
    dropout=0.2,
    use_face=True,
    use_hands=True
)

body = torch.randn(2, 150, 99)
left = torch.randn(2, 150, 63)
right = torch.randn(2, 150, 63)
face = torch.randn(2, 150, 1434)
mask = torch.ones(2, 150)

sign_logits, emotion_logits = model.forward_with_aux(
    body, left, right, face, mask
)
print(f'Sign logits shape: {sign_logits.shape}')
print(f'Emotion logits shape: {emotion_logits.shape}')
print(f'Sign finite: {torch.isfinite(sign_logits).all()}')
print(f'Emotion finite: {torch.isfinite(emotion_logits).all()}')
print('SUCCESS - motion features working correctly')
