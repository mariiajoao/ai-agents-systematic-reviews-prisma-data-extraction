#!/usr/bin/env python3
"""
Gera os PNGs de distribuição por modelo e de notas por artigo/campo.

Uso: python3 figs/gerar_paineis_resultados.py
Dependências: matplotlib e numpy.
Não executa modelos nem altera classificações.
As contagens e notas são a cópia identificada em ch5_plot_data.json.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
COLOURS = ['#1E777E', '#E6B85C', '#B54752', '#C4CBD2']
TEXT = '#243447'


def model_distribution(data):
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 4.6), layout='constrained')
    for ax, count, title in zip(axes, [5, 2],
                                ['(a) Five articles: 45 targets per model',
                                 '(b) Two matched articles: 18 targets per model']):
        rows = [r for r in data['model_outcomes'] if r['n_articles'] == count]
        y = np.arange(len(rows))
        left = np.zeros(len(rows))
        for column, colour in enumerate(COLOURS):
            counts = np.array([r['counts'][column] for r in rows])
            widths = counts * 100 / (count * 9)
            ax.barh(y, widths, left=left, height=0.55, color=colour,
                    edgecolor='white', linewidth=0.6)
            for pos, number, start, width in zip(y, counts, left, widths):
                if number:
                    ax.text(start + width / 2, pos, str(number),
                            ha='center', va='center', fontsize=11,
                            color='white' if column in (0, 2) else TEXT)
            left += widths
        assert np.allclose(left, 100)
        ax.set_yticks(y, [r['label'] for r in rows])
        ax.set_ylim(len(rows) - 0.45, -0.6)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'])
        ax.tick_params(axis='y', length=0, pad=8)
        ax.tick_params(axis='x', length=0, labelsize=11)
        ax.set_title(title, fontsize=12, pad=30)
        ax.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(
            COLOURS, ['Full credit', 'Partial credit', 'Incorrect', 'Failed'])],
            loc='lower center', bbox_to_anchor=(0.5, 1), ncol=4,
            frameon=False, fontsize=10, columnspacing=1, handlelength=1)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(HERE/'ch5_model_comparison.png', dpi=300, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)


def article_fields(data):
    fields = ['year', 'age', 'ethnicity', 'cohort', 'mr_design',
              'genetic_instrument', 'exposure', 'sample_size', 'findings']
    labels = ['Year', 'Age', 'Ethnicity', 'Cohort', 'MR\ndesign',
              'Genetic\ninstrument', 'Exposure', 'Sample\nsize', 'Findings']
    lookup = {(int(r['article'].replace('sample_', '')), r['field']): r['grade']
              for r in data['qwen']}
    articles = sorted({a for a, _ in lookup})
    assert len(lookup) == 171 and len(articles) == 19
    codes = {1: 0, 0.5: 1, 0: 2, None: 3}
    matrix = [[codes[lookup[(a, f)]] for f in fields] for a in articles]
    fig, ax = plt.subplots(figsize=(7.5, 5.9), layout='constrained')
    ax.imshow(matrix, cmap=ListedColormap(COLOURS),
              norm=BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4), aspect='auto',
              interpolation='nearest')
    for y, article in enumerate(articles):
        for x, field in enumerate(fields):
            grade = lookup[(article, field)]
            label = 'F' if grade is None else f'{grade:g}'
            ax.text(x, y, label, ha='center', va='center', fontsize=11.5,
                    color='white' if grade in (1, 0) else TEXT)
    ax.set_xticks(range(9), labels, fontsize=9.8)
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', length=0, pad=9)
    ax.set_yticks(range(19), articles)
    ax.tick_params(axis='y', length=0, pad=8)
    ax.set_ylabel('Study')
    ax.set_xticks(np.arange(-.5, 9, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 19, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.8)
    ax.tick_params(which='minor', length=0)
    ax.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(
        COLOURS, ['1', '0.5', '0', 'F'])], loc='upper center',
        bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(HERE/'ch5_article_field_scores.png', dpi=300, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.labelsize': 12, 'text.color': TEXT})
    data = json.loads((HERE/'ch5_plot_data.json').read_text(encoding='utf-8'))
    model_distribution(data)
    article_fields(data)
    print('PNG: ch5_model_comparison.png; ch5_article_field_scores.png')
