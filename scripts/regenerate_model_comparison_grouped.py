import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

output_path = Path("C:/Users/T2430397/Downloads/BdSL-Thesis/images/model_comparison.pdf")
output_path.parent.mkdir(parents=True, exist_ok=True)

models = [
    "Single-Stream\nBaseline",
    "BdSL-SPOTER\n(Reproduced)",
    "SignNetV2\n(Proposed)",
]

top1 = [43.59, 56.41, 38.44]
top5 = [82.03, 89.02, 78.20]

x = range(len(models))
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


OUTPUT_PATH = Path(r'C:/Users/T2430397/Downloads/BdSL-Thesis/images/model_comparison.pdf')


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    models = [
        'Single-Stream\nBaseline',
        'BdSL-SPOTER\n(Reproduced)',
        'SignNetV2\n(Word-Only)',
        'SignNetV2\n(Multitask)',
    ]
    top1 = np.array([43.59, 56.41, 43.26, 38.44])
    top5 = np.array([82.03, 89.02, 82.03, 78.20])

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 9,
    })

    fig, ax = plt.subplots(figsize=(12, 6))

    bar_width = 0.30
    group_gap = 0.15
    centers = np.arange(len(models)) * (2 * bar_width + group_gap)
    top1_x = centers - bar_width / 2
    top5_x = centers + bar_width / 2

    bars_top1 = ax.bar(top1_x, top1, bar_width, label='Top-1 Accuracy', color='#2E75B6', zorder=3)
    bars_top5 = ax.bar(top5_x, top5, bar_width, label='Top-5 Accuracy', color='#70AD47', zorder=3)

    for bar in list(bars_top1) + list(bars_top5):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1.0,
            f'{height:.2f}%',
            ha='center',
            va='bottom',
            fontsize=8.5,
            rotation=0,
        )

    ax.axhline(1.61, color='#C00000', linestyle='--', linewidth=1.2, alpha=0.8, zorder=2)
    ax.axhline(8.06, color='#FF8C8C', linestyle='--', linewidth=1.2, alpha=0.8, zorder=2)
    ax.text(centers[0] - 0.80, 2.2, 'Random Top-1', color='#C00000', fontsize=8.5, va='bottom')
    ax.text(centers[0] - 0.80, 8.8, 'Random Top-5', color='#FF8C8C', fontsize=8.5, va='bottom')

    word_only_bar_x = top1_x[2]
    multitask_bar_x = top1_x[3]
    ax.annotate(
        '',
        xy=(multitask_bar_x + bar_width / 2, top1[3] + 1.6),
        xytext=(word_only_bar_x + bar_width / 2, top1[2] + 1.6),
        arrowprops=dict(arrowstyle='<->', color='#7030A0', lw=1.4),
    )
    ax.text(
        (word_only_bar_x + multitask_bar_x + bar_width) / 2,
        max(top1[2], top1[3]) + 7.0,
        'Multitask\ncost: 4.82pp',
        ha='center',
        va='bottom',
        fontsize=8,
        color='#7030A0',
        style='italic',
    )

    ax.set_xticks(centers)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title(
        'Word Recognition Performance under Leave-One-Signer-Out Evaluation (BdSL-NMM, 62 Classes)',
        fontsize=13,
        pad=14,
    )

    legend_handles = [
        Line2D([0], [0], color='#2E75B6', lw=8, label='Top-1 Accuracy'),
        Line2D([0], [0], color='#70AD47', lw=8, label='Top-5 Accuracy'),
    ]
    ax.legend(handles=legend_handles, loc='upper left', framealpha=0.9)

    fig.tight_layout(pad=1.5)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved to {OUTPUT_PATH}')


if __name__ == '__main__':
    main()
