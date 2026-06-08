import torch
from src.models.signet_v2 import SignNetV2

model = SignNetV2(
    num_classes=68,
    num_emotions=5,
    body_dim=99,
    hand_dim=63,
    face_dim=1434,
    d_model=64,
    num_encoder_layers=2,
    num_heads=8,
    d_ff=256,
    dropout=0.2,
    max_seq_length=150,
    use_face=True,
    use_hands=True,
)
model.eval()
body = torch.randn(2, 150, 99)
left = torch.randn(2, 150, 63)
right = torch.randn(2, 150, 63)
face = torch.randn(2, 150, 1434)
mask = torch.ones(2, 150)
with torch.no_grad():
    sign_logits, emotion_logits = model.forward_with_aux(body, left, right, face, mask)
print('sign_logits', tuple(sign_logits.shape))
print('emotion_logits', None if emotion_logits is None else tuple(emotion_logits.shape))
