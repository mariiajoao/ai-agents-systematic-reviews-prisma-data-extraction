#!/usr/bin/env python3
"""
Gera em PNG a comparação A/B/final por campo e as transições.

Uso: python3 figs/gerar_extratores_por_campo.py
Dependências: matplotlib e numpy.
Os valores são calculados a partir das classificações em ch5_plot_data.json.
Falhas/ausências não são classificadas como respostas incorretas.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ['year', 'age', 'sample_size', 'cohort', 'genetic_instrument',
          'ethnicity', 'mr_design', 'exposure', 'findings']
LABELS = ['Year', 'Age', 'Sample size', 'Cohort', 'Genetic instrument',
          'Ethnicity', 'MR design', 'Exposure', 'Findings']

# Panel (a): distinct blue, orange and purple hues.
COLOURS = {'A': '#0072B2', 'B': '#ED8B23', 'Final': '#8A4DA7'}


def generate(data_path, output, dpi):
    data = json.loads(data_path.read_text(encoding='utf-8'))
    stages = {'A': {}, 'B': {}, 'Final': {}}
    for row in data['ab']:
        key = (row['article'], row['field'])
        stage = stages[row['agent']]
        if key in stage:
            raise ValueError(f'Duplicate initial target: {row["agent"]}, {key}')
        stage[key] = row['grade']
    for row in data['qwen']:
        key = (row['article'], row['field'])
        if key in stages['Final']:
            raise ValueError(f'Duplicate final target: {key}')
        stages['Final'][key] = row['grade']
    targets = set(stages['Final'])
    if any(set(stage) != targets for stage in stages.values()):
        raise ValueError('A, B and final must cover the same expected targets.')
    for stage in stages.values():
        if any(grade not in (None, 0, 0.5, 1) for grade in stage.values()):
            raise ValueError('Unexpected assessment grade.')
    totals = Counter(field for _, field in targets)
    if set(totals) != set(FIELDS) or set(totals.values()) != {19}:
        raise ValueError('Expected 19 targets for each of the nine fields.')

    transitions = Counter()
    for key in targets:
        available = [stages[agent][key] for agent in ['A', 'B']
                     if stages[agent][key] is not None]
        final = stages['Final'][key]
        if available and final is not None:
            best = max(available)
            label = 'same_grade' if final == best else 'improved' if final > best else 'lower_grade'
        elif final is not None:
            label = 'answer_gained'
        elif available:
            label = 'answer_lost'
        else:
            label = 'neither_answered'
        transitions[label] += 1

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.titlesize': 12.5, 'axes.labelsize': 12})
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(8.2, 5.3), layout='constrained',
        gridspec_kw={'width_ratios': [1.5, 1], 'wspace': 0.12})
    y = np.arange(len(FIELDS))
    height = 0.23
    for offset, name in [(-height, 'A'), (0, 'B'), (height, 'Final')]:
        values = [100 * sum(field == f and grade == 1
                           for (_, field), grade in stages[name].items()) / totals[f]
                  for f in FIELDS]
        ax.barh(y + offset, values, height=height, color=COLOURS[name], label=name)
    ax.set_yticks(y, LABELS)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel('Full-credit targets (%)', labelpad=8)
    ax.set_title('(a) Initial and final answers\nby field', pad=48)
    ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.01),
              frameon=False, handlelength=1.3)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#E8ECF0', linewidth=0.8)
    ax.tick_params(axis='y', length=0, pad=8)

    names = ['Same grade', 'Improved', 'Lower grade', 'Answer gained',
             'Answer lost', 'Neither answered']
    keys = ['same_grade', 'improved', 'lower_grade', 'answer_gained',
            'answer_lost', 'neither_answered']
    numbers = [transitions[key] for key in keys]
    bx.barh(range(len(keys)), numbers, height=0.56,
            color=['#7189B6', '#7656A6', '#B579AE', '#8EADF0', '#A497CC', '#C5B7DE'])
    bx.set_yticks(range(len(keys)), names)
    bx.invert_yaxis()
    bx.set_xlim(0, max(numbers) * 1.17)
    for index, number in enumerate(numbers):
        bx.text(number + 2, index, str(number), va='center', color='#203343')
    bx.set_xticks([0, 50, 100, 150])
    bx.set_xlabel('Article–field targets', labelpad=8)
    bx.set_title('(b) Final vs best available\ninitial answer', pad=48)
    bx.tick_params(axis='y', length=0, pad=8)
    for axis in [ax, bx]:
        for edge in ['top', 'right', 'left']:
            axis.spines[edge].set_visible(False)
        axis.spines['bottom'].set_color('#A6B3BD')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format='png', dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'PNG: {output}')
    print(f'Targets: {len(targets)}; transitions: {dict(transitions)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dados', type=Path,
                        default=ROOT/'figs/ch5_plot_data.json')
    parser.add_argument('--saida', type=Path, default=ROOT/'figs/ch5_ar_extractor_fields.png')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error('--dpi deve ser positivo.')
    generate(args.dados, args.saida, args.dpi)
