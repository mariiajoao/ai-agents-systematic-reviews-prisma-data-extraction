#!/usr/bin/env python3
"""
Gera a comparação de recuperação por campo e por caso em PNG a 300 dpi.

Uso: python3 figs/gerar_recuperacao_por_campo.py
Dependências: matplotlib e numpy.
Os dados são os conjuntos de evidência de AVALIACAO_RECUPERACAO_6_ARTIGOS.csv.
As classificações dos seis artigos foram verificadas e confirmadas pela autora em 27 de outubro de 2026, seguindo o mesmo protocolo.
Este script não atribui novas notas nem faz chamadas aos modelos.
Aceita também o snapshot JSON vanterior com --dados.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import statistics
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
MODES = ['lexical_only', 'dense_only', 'hybrid']


def load_rows(data_path):
    if data_path.suffix.lower() == '.csv':
        with data_path.open(encoding='utf-8-sig', newline='') as stream:
            source = list(csv.DictReader(stream, delimiter=';'))
        rows = []
        for row in source:
            raw = row['coverage_1_0.5_0_or_not_reported'].strip()
            if raw not in {'0', '0.5', '1', 'not_reported'}:
                raise ValueError(f'Unassessed or invalid coverage: {row["case_id"]}, {raw}')
            rows.append({'article': row['article'], 'field': row['field'],
                         'agent': row['agent'], 'mode': row['mode'],
                         'grade': None if raw == 'not_reported' else float(raw)})
        return rows
    return json.loads(data_path.read_text(encoding='utf-8'))['retrieval']


def generate(data_path, output, dpi=300):
    rows = load_rows(data_path)
    cases = {}
    for row in rows:
        key = (row['article'], row['field'], row['agent'])
        case = cases.setdefault(key, {})
        if row['mode'] in case:
            raise ValueError(f'Duplicate case: {key}, {row["mode"]}')
        case[row['mode']] = row['grade']
    for key, case in cases.items():
        if set(case) != set(MODES):
            raise ValueError(f'Missing retrieval mode: {key}')
        if any(g is None for g in case.values()) and not all(g is None for g in case.values()):
            raise ValueError(f'Unequal applicability between modes: {key}')
    applicable = [case for case in cases.values() if case['hybrid'] is not None]
    if not applicable:
        raise ValueError('No applicable matched cases.')

    matrix, denominators = [], {}
    for field in FIELDS:
        values = []
        for mode in MODES:
            grades = [r['grade'] for r in rows
                      if r['field'] == field and r['mode'] == mode and r['grade'] is not None]
            if not grades or any(g not in (0, 0.5, 1) for g in grades):
                raise ValueError(f'Invalid or missing grades: {field}, {mode}')
            if field in denominators and denominators[field] != len(grades):
                raise ValueError(f'Unequal denominators between modes: {field}')
            denominators[field] = len(grades)
            values.append(statistics.mean(grades))
        matrix.append(values)
    paired = []
    for mode in MODES[:2]:
        paired.append([
            sum(c['hybrid'] > c[mode] for c in applicable),
            sum(c['hybrid'] == c[mode] for c in applicable),
            sum(c['hybrid'] < c[mode] for c in applicable),
        ])

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.titlesize': 12.5, 'axes.labelsize': 12})
    fig = plt.figure(figsize=(8.2, 5.1), layout='constrained')
    grid = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=0.12)
    ax = fig.add_subplot(grid[0, 0])
    bx = fig.add_subplot(grid[0, 1])
    heat = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1,
                     aspect='auto', interpolation='nearest')
    ax.set_yticks(range(len(FIELDS)), LABELS)
    ax.set_xticks(range(3), ['Lexical', 'Semantic', 'Hybrid'])
    ax.tick_params(axis='both', length=0, pad=8)
    ax.set_title('(a) Mean evidence coverage\nby field', pad=14)
    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(FIELDS), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='minor', bottom=False, left=False)
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            ax.text(x, y, f'{value:.2f}', ha='center', va='center',
                    fontsize=12, color='white' if value >= 0.65 else '#203343')
    for spine in ax.spines.values():
        spine.set_visible(False)
    colourbar = fig.colorbar(heat, ax=ax, orientation='horizontal',
                            fraction=0.055, pad=0.07, ticks=[0, 0.5, 1])
    colourbar.set_label('Mean coverage (0–1)', labelpad=5)
    colourbar.outline.set_visible(False)

    colours = ['#39816F', '#D9E1E7', '#B56A48']
    left = np.zeros(2)
    for column, (label, colour) in enumerate(zip(['Higher', 'Equal', 'Lower'], colours)):
        counts = np.array([row[column] for row in paired])
        bx.barh([0, 1], counts, left=left, height=0.42,
                color=colour, edgecolor='white', linewidth=1.2, label=label)
        for y, (count, start) in enumerate(zip(counts, left)):
            if count:
                # Small rightmost segments are labelled outside the bar.
                label_x = len(applicable) + 1 if column == 2 else start + count / 2
                bx.text(label_x, y, str(count),
                        ha='left' if column == 2 else 'center', va='center',
                        fontsize=12, color='#203343' if column in (1, 2) else 'white')
        left += counts
    bx.set_yticks([0, 1], ['vs lexical', 'vs semantic'])
    bx.invert_yaxis()
    bx.set_ylim(1.65, -0.65)
    bx.set_xlim(0, len(applicable) + 5)
    tick_step = 20 if len(applicable) > 60 else 10
    ticks = list(range(0, len(applicable), tick_step))
    if ticks and len(applicable) - ticks[-1] < tick_step / 2:
        ticks.pop()
    bx.set_xticks(ticks + [len(applicable)])
    bx.set_xlabel('Matched cases', labelpad=8)
    bx.set_title('(b) Hybrid coverage relative to\neach standalone mode', pad=14)
    bx.tick_params(axis='y', length=0, pad=8)
    for edge in ['top', 'left', 'right']:
        bx.spines[edge].set_visible(False)
    bx.spines['bottom'].set_color('#A6B3BD')
    bx.legend(loc='upper center', bbox_to_anchor=(0.5, -0.20),
              ncol=3, frameon=False, handlelength=0.8, columnspacing=0.6, fontsize=10.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format='png', dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    # Sidecar documents the exact data, denominators and plotted counts. It is
    # deliberately separate from the image and the reviewed scientific records.
    summary = {
        'source': str(data_path.relative_to(ROOT)) if data_path.is_relative_to(ROOT) else str(data_path),
        'source_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'assessment_status': 'Six-article assessment verified and confirmed by the thesis author on 2026-10-27.',
        'articles': sorted({r['article'] for r in rows}, key=int),
        'rows': len(rows), 'applicable_cases_per_mode': len(applicable),
        'denominators_by_field': denominators,
        'mean_coverage_by_field': {field: dict(zip(MODES, values)) for field, values in zip(FIELDS, matrix)},
        'paired_hybrid_vs_standalone': {mode: dict(zip(['higher', 'equal', 'lower'], counts))
                                       for mode, counts in zip(MODES[:2], paired)},
        'counts_by_mode': {mode: {str(grade): count for grade, count in Counter(
            r['grade'] for r in rows if r['mode'] == mode).items()} for mode in MODES},
    }
    output.with_suffix('.sources.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'PNG: {output}')
    print(f'Applicable cases per mode: {len(applicable)}; higher/equal/lower: {paired}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dados', type=Path,
                        default=ROOT/'AVALIACAO_RECUPERACAO_6_ARTIGOS.csv')
    parser.add_argument('--saida', type=Path, default=ROOT/'figs/ch5_ar_retrieval_by_field.png')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error('--dpi deve ser positivo.')
    generate(args.dados, args.saida, args.dpi)
