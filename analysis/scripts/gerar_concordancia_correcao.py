#!/usr/bin/env python3
"""
Gera em PNG a comparação entre concordância e correção inicial.

Uso: python3 figs/gerar_concordancia_correcao.py
Dependências: matplotlib e numpy.
O painel (a) usa as notas iniciais em ch5_plot_data.json;
o painel (b) usa as métricas publicadas por Khan, conservadas na mesma cópia de dados.
As tarefas e definições são diferentes: os painéis não são um ranking.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLUE = '#0072B2'
ORANGE = '#ED8B23'


def generate(data_path, literature_path, output, dpi):
    groups = json.loads(data_path.read_text(encoding='utf-8'))['agreement']
    literature = json.loads(literature_path.read_text(encoding='utf-8'))
    sources = literature.get('literature', literature)['sources']
    source = next(s for s in sources if s['cite_key'] == 'Khan2025_CollaborativeLLM')
    published = source['values']
    labels = ['concordância', 'discordância']
    for label in labels:
        group = groups[label]
        if group['n'] <= 0 or any(not 0 <= group[k] <= group['n'] for k in ['A_full', 'B_full']):
            raise ValueError(f'Invalid counts: {label}')
    for key in ['concordant_accuracy', 'discordant_gpt_accuracy', 'discordant_claude_accuracy']:
        if not 0 <= published[key] <= 1:
            raise ValueError(f'Invalid published accuracy: {key}')

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.labelsize': 12, 'axes.titlesize': 12.5})
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.7), layout='constrained')
    x = np.arange(2)
    width = 0.32

    def bars(ax, series):
        for offset, (name, values, colour) in zip([-width/2, width/2], series):
            ax.bar(x + offset, values, width, color=colour, label=name)
            for pos, value in zip(x + offset, values):
                ax.text(pos, value + 1.5, f'{value:.1f}', ha='center', va='bottom',
                        fontsize=12, color='#203343')
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E8ECF0', linewidth=0.8)
        ax.tick_params(axis='x', length=0, pad=9)
        for edge in ['top', 'right', 'left']:
            ax.spines[edge].set_visible(False)
        ax.spines['bottom'].set_color('#A6B3BD')
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2,
                  frameon=False, handlelength=1, columnspacing=0.8, fontsize=10.5)

    ax, bx = axes
    bars(ax, [(agent, [100*groups[g][f'{agent}_full']/groups[g]['n'] for g in labels], colour)
              for agent, colour in [('A', BLUE), ('B', ORANGE)]])
    ax.set_xticks(x, [f'Textual agreement\n(n={groups[labels[0]]["n"]})',
                      f'Textual difference\n(n={groups[labels[1]]["n"]})'])
    ax.set_ylabel('Full-credit initial answers (%)')
    ax.set_title('(a) This evaluation', pad=48)

    bars(bx, [
        ('GPT-4-turbo', [100*published['concordant_accuracy'],
                         100*published['discordant_gpt_accuracy']], BLUE),
        ('Claude-3-Opus', [100*published['concordant_accuracy'],
                           100*published['discordant_claude_accuracy']], ORANGE),
    ])
    # These published sample counts are stated in the source's verified sample
    # description; they are not estimates derived from the rounded accuracy.
    bx.set_xticks(x, ['Concordant\n(n=342)', 'Discordant\n(n=49)'])
    bx.set_ylabel('Reported mean accuracy (%)')
    bx.set_title('(b) Khan et al.', pad=48)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format='png', dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'PNG: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dados', type=Path,
                        default=ROOT/'figs/ch5_plot_data.json')
    parser.add_argument('--literatura', type=Path,
                        default=ROOT/'figs/ch5_plot_data.json')
    parser.add_argument('--saida', type=Path, default=ROOT/'figs/ch5_ar_agreement_context.png')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error('--dpi deve ser positivo.')
    generate(args.dados, args.literatura, args.saida, args.dpi)
