#!/usr/bin/env python3
"""
Gera o boxplot de confiança por classificação em PNG a 300 dpi.

Uso: python3 figs/gerar_confianca_por_classificacao.py
Dependências: matplotlib e numpy.
Lê os scores guardados em ch5_plot_data.json; não executa modelos nem altera notas.
Cada ponto mantém o score real. Só a posição horizontal recebe deslocamento aleatório, com seed fixa, para tornar visíveis observações sobrepostas.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def generate(data_path, output, dpi):
    rows = json.loads(data_path.read_text(encoding='utf-8'))['qwen']
    keys = [(row['article'], row['field']) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate article–field records.')
    for row in rows:
        if row['grade'] not in (1, 0.5, 0, None):
            raise ValueError(f'Unexpected grade: {row}')
        if not math.isfinite(row['confidence']) or not 0 <= row['confidence'] <= 1:
            raise ValueError(f'Invalid confidence: {row}')

    grades = [1, 0.5, 0, None]
    names = ['Full credit', 'Partial', 'Incorrect', 'Failed']
    groups = [[row['confidence'] for row in rows if row['grade'] == grade]
              for grade in grades]
    if not all(groups):
        raise ValueError('Every plotted outcome must contain at least one record.')
    if any(groups[-1]):
        raise ValueError('Failed-field confidence is no longer uniformly zero; revise the caption.')

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.labelsize': 12})
    fig, ax = plt.subplots(figsize=(7.3, 4.1), layout='constrained')
    boxes = ax.boxplot(
        groups, positions=range(4), widths=0.48, whis=1.5,
        patch_artist=True, showfliers=False,
        medianprops={'color': '#172D43', 'linewidth': 1.8},
        whiskerprops={'color': '#607181', 'linewidth': 1},
        capprops={'color': '#607181', 'linewidth': 1},
        boxprops={'edgecolor': '#607181', 'linewidth': 1},
    )
    for box, colour in zip(boxes['boxes'], ['#0072B2', '#ED8B23', '#8A4DA7', '#A6C9E5']):
        box.set_facecolor(colour)
        box.set_alpha(0.42)
    rng = np.random.default_rng(42)
    for index, values in enumerate(groups):
        ax.scatter(index + rng.uniform(-0.13, 0.13, len(values)), values,
                   s=15, color='#253D55', alpha=0.55, linewidths=0, zorder=3)
    ax.set_xticks(range(4), [f'{name}\n(n={len(values)})'
                            for name, values in zip(names, groups)])
    ax.tick_params(axis='x', length=0, pad=9)
    ax.set_ylim(-0.04, 1.04)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel('Recorded final confidence')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#E8ECF0', linewidth=0.8)
    for edge in ['top', 'right']:
        ax.spines[edge].set_visible(False)
    for edge in ['left', 'bottom']:
        ax.spines[edge].set_color('#A6B3BD')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format='png', dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'PNG: {output}')
    for name, values in zip(names, groups):
        print(f'{name}: n={len(values)}, median={statistics.median(values):.4f}, '
              f'range={min(values):.4f}–{max(values):.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dados', type=Path,
                        default=ROOT/'figs/ch5_plot_data.json')
    parser.add_argument('--saida', type=Path, default=ROOT/'figs/ch5_ar_confidence_grades.png')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error('--dpi deve ser positivo.')
    generate(args.dados, args.saida, args.dpi)
