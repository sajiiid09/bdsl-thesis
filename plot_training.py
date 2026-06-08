import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ckpt = Path(r'C:/Users/T2430397/Documents/bangla-sign-language-recognition-main/new model/BdSL-Enhanced-SignNet/processed/checkpoints/model_S02_S03_S07_S10_S11_S12_v3')
h = json.loads((ckpt / 'training_history.json').read_text())

epochs = range(1, len(h['train_acc']) + 1)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('model_S02_S03_S07_S10_S11_S12_v3 Training Curves', fontsize=14, fontweight='bold')

axes[0,0].plot(epochs, [x*100 for x in h['train_acc']], label='Train', linewidth=2)
axes[0,0].plot(epochs, [x*100 for x in h['val_acc']], label='Val', linewidth=2)
axes[0,0].axhline(y=1.67, color='r', linestyle='--', label='Random (1.67%)')
axes[0,0].set_title('Word Accuracy')
axes[0,0].set_xlabel('Epoch')
axes[0,0].set_ylabel('Accuracy (%)')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(epochs, h['train_loss'], label='Train', linewidth=2)
axes[0,1].plot(epochs, h['val_loss'], label='Val', linewidth=2)
axes[0,1].set_title('Loss')
axes[0,1].set_xlabel('Epoch')
axes[0,1].set_ylabel('Loss')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

if 'emotion_train_acc' in h:
    axes[1,0].plot(epochs, [x*100 for x in h['emotion_train_acc']], label='Train', linewidth=2)
    axes[1,0].plot(epochs, [x*100 for x in h['emotion_val_acc']], label='Val', linewidth=2)
    axes[1,0].axhline(y=20, color='r', linestyle='--', label='Random (20%)')
    axes[1,0].set_title('Expression Accuracy')
    axes[1,0].set_xlabel('Epoch')
    axes[1,0].set_ylabel('Accuracy (%)')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
else:
    axes[1,0].text(0.5, 0.5, 'No emotion accuracy in history', ha='center', va='center', transform=axes[1,0].transAxes)
    axes[1,0].set_title('Expression Accuracy')

if 'learning_rates' in h:
    axes[1,1].plot(epochs, h['learning_rates'], linewidth=2, color='green')
    axes[1,1].set_title('Learning Rate')
    axes[1,1].set_xlabel('Epoch')
    axes[1,1].set_ylabel('LR')
    axes[1,1].grid(True, alpha=0.3)
else:
    axes[1,1].text(0.5, 0.5, 'No LR data', ha='center', va='center', transform=axes[1,1].transAxes)
    axes[1,1].set_title('Learning Rate')

plt.tight_layout()
out = Path(r'C:/Users/T2430397/Downloads/BdSL-Thesis/results/training_curves_v3.png')
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print('Saved to:', out)
print('Keys:', list(h.keys()))
print('Total epochs:', len(h['train_acc']))
print('Best val acc:', round(max(h['val_acc'])*100, 2), '%')
