import matplotlib.pyplot as plt
from pathlib import Path

output_path = Path("C:/Users/T2430397/Downloads/BdSL-Thesis/images/model_comparison.pdf")
output_path.parent.mkdir(parents=True, exist_ok=True)

models = [
    "SingleStreamBaseline",
    "BdSL-SPOTER (reprod.)",
    "SignNetV2 (proposed)",
]
values = [43.59, 56.41, 38.44]
colors = ["#4472C4", "#ED7D31", "#70AD47"]

plt.rcParams.update({
    "font.size": 12,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica", "Liberation Sans"],
})

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(models, values, color=colors, edgecolor="black", linewidth=0.8)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1.0,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontsize=11,
    )

ax.set_ylim(0, 65)
ax.set_ylabel("Word Top-1 Accuracy (%)", fontsize=12)
ax.set_title(
    "Word Recognition Accuracy under\nLeave-One-Signer-Out Evaluation",
    fontsize=14,
    pad=14,
)
ax.yaxis.grid(True, alpha=0.3)
ax.set_axisbelow(True)

random_value = 1.61
ax.axhline(random_value, color="gray", linestyle="--", linewidth=1.5)
ax.text(
    2.95,
    random_value + 1.2,
    "Random (1.61%)",
    color="gray",
    fontsize=11,
    ha="right",
    va="bottom",
)

fig.tight_layout()
fig.savefig(output_path, dpi=300, format="pdf")
print(f"Saved: {output_path}")
