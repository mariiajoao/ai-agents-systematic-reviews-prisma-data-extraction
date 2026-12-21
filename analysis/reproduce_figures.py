#!/usr/bin/env python3
"""
Render six author-created results plots from the archived assessment data.

Requires Matplotlib and NumPy.
Writes only to the explicitly selected output directory.
It does not open source PDFs, render article images or call models.
"""
from pathlib import Path
import argparse
import importlib.util
import sys

# Keep generated import caches out of the immutable release tree.
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def load(name):
    path = HERE / 'scripts' / (name + '.py')
    spec = importlib.util.spec_from_file_location('thesis_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='Directory outside the release repository for generated plots.')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(REPO):
        parser.error('Choose an output directory outside the release repository to preserve its checksums.')
    if args.dpi <= 0:
        parser.error('--dpi must be positive.')
    output.mkdir(parents=True, exist_ok=True)
    data = HERE / 'data/ch5_plot_data.json'
    load('gerar_qualidade_tempo').generate(data, output / 'ch5_ar_quality_time.png', args.dpi)
    retrieval = load('gerar_recuperacao_por_campo')
    retrieval.ROOT = REPO
    retrieval.generate(REPO / 'assessments/supplementary/AVALIACAO_RECUPERACAO_6_ARTIGOS.csv',
                       output / 'ch5_ar_retrieval_by_field.png', args.dpi)
    load('gerar_extratores_por_campo').generate(data, output / 'ch5_ar_extractor_fields.png', args.dpi)
    load('gerar_concordancia_correcao').generate(data, data, output / 'ch5_ar_agreement_context.png', args.dpi)
    load('gerar_confianca_por_classificacao').generate(data, output / 'ch5_ar_confidence_grades.png', args.dpi)
    panels = load('gerar_paineis_resultados')
    panels.HERE = output
    import json
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.labelsize': 12, 'text.color': panels.TEXT})
    panels.article_fields(json.loads(data.read_text(encoding='utf-8')))
    print('PNG: ' + str(output / 'ch5_article_field_scores.png'))


if __name__ == '__main__':
    main()
