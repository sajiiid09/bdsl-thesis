from __future__ import annotations

from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'font.family': 'DejaVu Sans',
})

BASE_DIR = Path(r'C:/Users/T2430397/Downloads/BdSL-Thesis')
RESULTS_DIR = BASE_DIR / 'results'
FIGURES_DIR = RESULTS_DIR / 'figures'
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

baseline_color = '#2196F3'
proposed_color = '#4CAF50'
finetuned_color = '#FF9800'
spoter_color = '#9C27B0'
random_color = '#F44336'
light_gray = '#f5f5f5'
mid_gray = '#e0e0e0'
header_gray = '#d9e6f2'
status_green = '#d9f2d9'


def save_fig(fig: plt.Figure, filename: str) -> Path:
    output_path = FIGURES_DIR / filename
    fig.tight_layout(pad=3.0)
    fig.savefig(output_path, dpi=150, bbox_inches='tight', pil_kwargs={'compress_level': 0})
    plt.close(fig)
    return output_path


def add_wrapped_text(ax, x, y, text, **kwargs):
    ax.text(x, y, fill(text, width=38), **kwargs)


def figure1_professor_requirements() -> Path:
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    ax.set_title('Professor Requirements — All Completed', fontsize=14, fontweight='bold', pad=18)

    col_labels = ['Requirement', 'What Professor Asked', 'Status']
    rows = [
        [
            'Baseline Model',
            fill('Train a standard reference model on same dataset and protocol', width=35),
            '✓ DONE',
        ],
        [
            'Proposed Model',
            fill('Your custom architecture, labeled separately', width=35),
            '✓ DONE',
        ],
        [
            'Separate Accuracy Tables',
            fill('No mixed results, clearly labeled tables', width=35),
            '✓ DONE',
        ],
        [
            'Fine-Tuning',
            fill('Show transfer learning improves over scratch training', width=35),
            '✓ DONE',
        ],
    ]

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        loc='center',
        cellLoc='left',
        colLoc='center',
        colWidths=[0.25, 0.50, 0.15],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 3.5)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#9e9e9e')
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor(header_gray)
            cell.set_text_props(weight='bold', ha='center', va='center')
        else:
            cell.set_facecolor('white' if row % 2 == 1 else light_gray)
            if col == 2:
                cell.set_facecolor(status_green)
                cell.set_text_props(weight='bold', ha='center')
            elif col == 0:
                cell.set_text_props(weight='bold')
            elif col == 1:
                cell.get_text().set_wrap(True)

    for cell in table.get_celld().values():
        cell.PAD = 0.08

    fig.text(0.5, 0.04, 'BRAC University — Thesis Group T2430397', ha='center', va='center', fontsize=11)
    return save_fig(fig, 'figure1_professor_requirements.png')


def figure2_word_recognition_comparison() -> Path:
    fig, ax = plt.subplots(figsize=(14, 8))
    models = [
        'Random Chance',
        'SingleStream Baseline',
        'SignNetV2 (scratch)',
        'BdSL-SPOTER (reproduced)',
        'SignNetV2 (fine-tuned)',
    ]
    values = [1.35, 25.12, 30.95, 48.25, 47.42]
    colors = [random_color, baseline_color, proposed_color, spoter_color, finetuned_color]

    y_pos = [i * 1.2 for i in range(len(models))]
    bars = ax.barh(y_pos, values, height=0.55, color=colors, edgecolor='black', linewidth=0.6)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlim(0, 65)
    ax.set_xlabel('Top-1 Accuracy (%)')
    ax.set_title('Word Recognition Top-1 Accuracy — LOSO Protocol (S11 Unseen Signer)', fontsize=14, fontweight='bold', pad=14)
    ax.tick_params(axis='y', pad=8)
    plt.subplots_adjust(left=0.30)

    for bar, value in zip(bars, values):
        text_x = value - 1 if value > 10 else value + 0.5
        ha = 'right' if value > 10 else 'left'
        ax.text(
            text_x,
            bar.get_y() + bar.get_height() / 2,
            f'{value:.2f}%',
            va='center',
            ha=ha,
            fontsize=10,
            color='white' if value > 10 else '#212121',
            fontweight='bold' if value > 10 else 'normal',
        )

    ax.axvline(1.35, color=random_color, linestyle='--', linewidth=1.5)
    ax.text(2.6, y_pos[0] - 0.55, 'Random Baseline (1.35%)', color=random_color, fontsize=10, fontweight='bold')

    # Gap annotation between BdSL-SPOTER and SignNetV2 fine-tuned
    y_gap = y_pos[3] + 0.8
    arrow = FancyArrowPatch((47.42, y_gap), (48.25, y_gap), arrowstyle='<->', mutation_scale=12, color='#424242', linewidth=1.5)
    ax.add_patch(arrow)
    ax.text(47.85, y_gap - 0.42, '0.83pp gap', ha='center', va='top', fontsize=10, fontweight='bold', color='#424242')

    legend_handles = [
        plt.Line2D([0], [0], color=baseline_color, lw=8, label='Blue = Internal Baseline'),
        plt.Line2D([0], [0], color=proposed_color, lw=8, label='Green = Proposed (scratch)'),
        plt.Line2D([0], [0], color=finetuned_color, lw=8, label='Orange = Proposed (fine-tuned)'),
        plt.Line2D([0], [0], color=spoter_color, lw=8, label='Purple = Published Baseline (BdSL-SPOTER)'),
        plt.Line2D([0], [0], color=random_color, lw=8, label='Red = Random chance'),
    ]
    ax.legend(handles=legend_handles, loc='lower right', frameon=True, framealpha=0.95)

    ax.text(
        0.98,
        0.90,
        'Evaluation: Leave-One-Signer-Out (LOSO)\nTest signer S11 never seen during training\n74 word classes | 601 test samples',
        transform=ax.transAxes,
        ha='right',
        va='top',
        fontsize=10,
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#9e9e9e', alpha=0.95),
    )

    ax.grid(axis='x', alpha=0.25)
    return save_fig(fig, 'figure2_word_recognition_comparison.png')


def figure3_transfer_learning() -> Path:
    fig, ax = plt.subplots(figsize=(14, 8))
    labels = ['Random Baseline', 'SignNetV2 (scratch)', 'SignNetV2 (fine-tuned)']
    values = [1.35, 30.95, 47.42]
    colors = [random_color, proposed_color, finetuned_color]
    x = [0, 2, 4]

    bars = ax.bar(x, values, width=0.8, color=colors, edgecolor='black', linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 60)
    ax.set_ylabel('Top-1 Accuracy (%)')
    ax.set_title('Transfer Learning Improves LOSO Word Recognition', fontsize=14, fontweight='bold', pad=14)
    fig.subplots_adjust(bottom=0.20, top=0.88)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f'{value:.2f}%',
            ha='center',
            va='bottom',
            fontsize=10,
        )

    ax.text(x[1], -0.12, 'Trained from\nscratch on LOSO', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=10)
    ax.text(x[2], -0.12, 'Pretrained on random\nsplit → fine-tuned on LOSO', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=10)

    ax.annotate(
        '+53% relative improvement\n+16.47pp absolute improvement',
        xy=(x[1] + 0.35, 36),
        xytext=(x[1] + 1.1, 53),
        arrowprops=dict(arrowstyle='->', color='#424242', linewidth=1.5),
        fontsize=10,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#9e9e9e'),
        ha='left',
        va='center',
    )

    ax.axhline(48.25, color=spoter_color, linestyle='--', linewidth=1.5)
    ax.text(4.45, 48.25 + 0.6, 'BdSL-SPOTER: 48.25%', color=spoter_color, fontsize=10, fontweight='bold', ha='left')

    ax.text(
        0.02,
        1.04,
        'Professor requirement: Show fine-tuning improves over scratch ✓\nResult: +53% relative gain from transfer learning',
        transform=ax.transAxes,
        ha='left',
        va='bottom',
        fontsize=10,
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#9e9e9e', alpha=0.95),
    )

    ax.grid(axis='y', alpha=0.25)
    return save_fig(fig, 'figure3_transfer_learning.png')


def figure4_expression_recognition() -> Path:
    fig, ax = plt.subplots(figsize=(16, 8))
    classes = ['neutral', 'happy', 'sad', 'negation', 'question']
    head_pose = [96.97, 7.21, 0.00, 0.00, 3.60]
    zscore = [0.00, 26.13, 0.00, 0.00, 77.48]

    x = list(range(len(classes)))
    group_gap = 0.9
    bar_width = 0.35
    positions = [i * (1 + group_gap) for i in x]
    bars1 = ax.bar([i - bar_width / 2 for i in positions], head_pose, width=bar_width, color=baseline_color, edgecolor='black', linewidth=0.6)
    bars2 = ax.bar([i + bar_width / 2 for i in positions], zscore, width=bar_width, color=finetuned_color, edgecolor='black', linewidth=0.6)

    ax.set_xticks(positions)
    ax.set_xticklabels(classes)
    ax.tick_params(axis='x', labelrotation=0)
    ax.set_ylim(0, 120)
    ax.set_ylabel('Recognition Accuracy (%)')
    ax.set_xlabel('Expression Class')
    ax.set_title('Expression Recognition Per-Class — Two Complementary Approaches (LOSO S11)', fontsize=14, fontweight='bold', pad=14)
    fig.subplots_adjust(bottom=0.25, top=0.88)

    ax.axhline(20.0, color=random_color, linestyle='--', linewidth=1.5)
    ax.text(positions[-1] + 0.55, 20.0 + 1.0, 'Random Baseline (20%)', color=random_color, fontsize=10, fontweight='bold', ha='left')

    for bars in (bars1, bars2):
        for bar in bars:
            value = bar.get_height()
            if value >= 1:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 2.0,
                    f'{value:.2f}%',
                    ha='center',
                    va='bottom',
                    fontsize=10,
                )

    ax.legend(
        [bars1, bars2],
        ['Head Pose Model (Overall: 24.91%)', 'Z-Score Model (Overall: 20.46%)'],
        loc='upper right',
        frameon=True,
        framealpha=0.95,
    )

    ax.text(
        0.02,
        -0.17,
        'Key finding: Z-score normalization enables question recognition\n(77.48%) by removing person-specific face geometry offsets.\nTrade-off: neutral recognition eliminated (0.00%) because\nneutral is defined by absence of movement — which normalizes away.\n10 systematic approaches investigated across this project.',
        transform=ax.transAxes,
        ha='left',
        va='bottom',
        fontsize=10,
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#9e9e9e', alpha=0.95),
    )

    ax.grid(axis='y', alpha=0.25)
    return save_fig(fig, 'figure4_expression_recognition.png')


def main() -> None:
    outputs = [
        figure1_professor_requirements(),
        figure2_word_recognition_comparison(),
        figure3_transfer_learning(),
        figure4_expression_recognition(),
    ]

    print('Generated figures:')
    for path in outputs:
        size_kb = path.stat().st_size / 1024
        print(f'{path.name} - {size_kb:.1f} KB')
    print('All figures generated successfully. Ready for professor meeting.')


if __name__ == '__main__':
    main()
