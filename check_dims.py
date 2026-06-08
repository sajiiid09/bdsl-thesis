import torch
from pathlib import Path

ckpt_dir = Path(r'C:/Users/T2430397/Documents/bangla-sign-language-recognition-main/new model/BdSL-Enhanced-SignNet/processed/checkpoints/model_S02_S03_S07_S10_S11_S12_v3')
checkpoint = torch.load(ckpt_dir / 'best_model.pth', map_location='cpu')

print('Config:', checkpoint.get('config', 'NOT FOUND'))
print('Keys:', list(checkpoint.keys()))

# Find face projection dimensions from state dict
sd = checkpoint['model_state_dict']
for key in sd.keys():
    if 'face' in key and ('weight' in key or 'bias' in key):
        print(f'{key}: {sd[key].shape}')
