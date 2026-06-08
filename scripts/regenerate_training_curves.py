import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

requested_path = Path(
    "C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet/processed/checkpoints/model_signetv2_clean/training_history.json"
)
output_path = Path(
    "C:/Users/T2430397/Downloads/BdSL-Thesis/images/training_curves.pdf"
)
output_path.parent.mkdir(parents=True, exist_ok=True)

if requested_path.exists():
    history_path = requested_path
    print(f"Using training history file: {history_path}")
else:
    search_root = requested_path.parents[2]
    print(f"Requested file not found. Searching under {search_root}...")
    candidates = sorted(search_root.rglob("training_history.json"))
    if not candidates:
        raise FileNotFoundError(
            f"No training_history.json found under {search_root}"
        )
    history_path = candidates[0]
    print(f"Found training history file: {history_path}")

with history_path.open("r", encoding="utf-8") as f:
    history = json.load(f)

print("Keys:", list(history.keys()))
for key, value in history.items():
    summary = f"type={type(value).__name__}"
    if hasattr(value, "__len__"):
        summary += f", len={len(value)}"
    print(f"  {key}: {summary}")

train_loss = history["train_loss"]
val_loss = history["val_loss"]
train_acc = [x * 100.0 for x in history["train_acc"]]
val_acc = [x * 100.0 for x in history["val_acc"]]

epochs = list(range(1, len(train_loss) + 1))

plt.rcParams.update({
    "font.size": 11,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica", "Liberation Sans"],
})

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
ax_loss, ax_acc = axes

ax_loss.plot(epochs, train_loss, color="#4472C4", linestyle="-", linewidth=2, label="Training Loss")
ax_loss.plot(epochs, val_loss, color="#ED7D31", linestyle="--", linewidth=2, label="Validation Loss")
ax_loss.set_title("Training and Validation Loss", fontsize=13)
ax_loss.set_xlabel("Epoch", fontsize=11)
ax_loss.set_ylabel("Loss", fontsize=11)
ax_loss.legend(loc="upper right", fontsize=10)
ax_loss.grid(True, alpha=0.3)

ax_acc.plot(epochs, train_acc, color="#4472C4", linestyle="-", linewidth=2, label="Training Accuracy")
ax_acc.plot(epochs, val_acc, color="#ED7D31", linestyle="--", linewidth=2, label="Validation Accuracy")
ax_acc.set_title("Training and Validation Accuracy", fontsize=13)
ax_acc.set_xlabel("Epoch", fontsize=11)
ax_acc.set_ylabel("Accuracy (%)", fontsize=11)
ax_acc.legend(loc="lower right", fontsize=10)
ax_acc.grid(True, alpha=0.3)

fig.suptitle(
    "SignNetV2 Training History\n(LOSO, 62 Classes)",
    fontsize=16,
    y=1.03,
)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(output_path, dpi=300, format="pdf")
print(f"Saved: {output_path}")
