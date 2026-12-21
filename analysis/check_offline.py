#!/usr/bin/env python3
"""
Recompute saved assessment statistics using only the Python standard library.

No inference, source-PDF access, network access or changes to grades.
Run from any directory: python3 /path/to/repository/analysis/check_offline.py
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import statistics

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path, delimiter=','):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def grade(value):
    try:
        result = float(str(value).strip().replace(',', '.'))
        return result if result in (0, 0.5, 1) else None
    except (ValueError, TypeError):
        return None


def indexed(records, article, field, value):
    result = {}
    for row in records:
        key = (str(row[article]).replace('sample_', ''), row[field])
        require(key not in result, 'Duplicate assessment target: ' + str(key))
        result[key] = grade(row[value])
    return result


def sign_p(wins, losses):
    n = wins + losses
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


def fisher_p(a, b, c, d):
    total, row, column = a + b + c + d, a + b, a + c

    def probability(x):
        return math.comb(column, x) * math.comb(total - column, row - x) / math.comb(total, row)

    observed = probability(a)
    return sum(probability(x) for x in range(max(0, row - (total - column)), min(row, column) + 1)
               if probability(x) <= observed + 1e-14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Optional JSON output; default is stdout only.')
    args = parser.parse_args()
    manifest = json.loads((HERE / 'exports_manifest.json').read_text())
    for entry in manifest['exports']:
        path = REPO / entry['path']
        require(path.is_file(), 'Missing analysis file: ' + entry['path'])
        require(hashlib.sha256(path.read_bytes()).hexdigest() == entry['published_sha256'],
                'Changed analysis file: ' + entry['path'])

    data = json.loads((HERE / 'data/ch5_plot_data.json').read_text())
    final = indexed(data['qwen'], 'article', 'field', 'grade')
    canonical = indexed(rows(REPO / 'assessments/primary/avaliacao_qwen3_final.csv', ';'),
                        'Artigo', 'Campo', 'Nota para contas')
    require(len(final) == 171 and final == canonical, 'Plot final grades differ from the 171 canonical grades.')
    require(Counter(final.values()) == {1: 144, 0.5: 10, 0: 2, None: 15}, 'Unexpected final-grade distribution.')
    require(len({a for a, _ in final}) == 19 and len({f for _, f in final}) == 9, 'Unexpected schema scope.')

    ab = {}
    expected = {'A': {1: 129, 0.5: 14, 0: 2, None: 26},
                'B': {1: 125, 0.5: 11, 0: 1, None: 34}}
    workbook_ab = rows(HERE / 'assessments/T08_AB.csv')
    require(len(data['ab']) == len(workbook_ab) == 342, 'Expected 342 initial-extractor ratings.')
    for agent in ('A', 'B'):
        ab[agent] = indexed([r for r in data['ab'] if r['agent'] == agent], 'article', 'field', 'grade')
        exported = indexed([r for r in workbook_ab if r['Agente'] == agent],
                           'Artigo', 'Campo', 'Classificação consolidada')
        require(set(ab[agent]) == set(final), 'Incomplete initial-extractor target scope.')
        require(ab[agent] == exported, 'Plot initial grades differ from the selected workbook export.')
        require(Counter(ab[agent].values()) == expected[agent], 'Unexpected initial-extractor distribution.')

    transitions = Counter()
    for key, result in final.items():
        available = [ab[a][key] for a in ('A', 'B') if ab[a][key] is not None]
        if available and result is not None:
            best = max(available)
            label = 'same_grade' if result == best else 'improved' if result > best else 'lower_grade'
        elif result is not None:
            label = 'answer_gained'
        elif available:
            label = 'answer_lost'
        else:
            label = 'neither_answered'
        transitions[label] += 1
    require(sum(transitions.values()) == 171, 'Incomplete transition analysis.')

    agreement = rows(HERE / 'assessments/T09_Acordo.csv')
    require(len(agreement) == 171, 'Expected 171 agreement records.')
    by_group = {}
    for name in ('concordância', 'discordância'):
        subset = [r for r in agreement if r['Acordo textual registado'] == name]
        require(len(subset) == 65, 'Expected 65 pairs in each eligible agreement group.')
        for r in subset:
            key = (r['Artigo'].replace('sample_', ''), r['Campo'])
            require(grade(r['Nota final']) == final[key], 'Agreement-row final grade differs.')
        by_group[name] = {'n': len(subset),
                          'A_full': sum(grade(r['Nota A']) == 1 for r in subset),
                          'B_full': sum(grade(r['Nota B']) == 1 for r in subset),
                          'final_full': sum(grade(r['Nota final']) == 1 for r in subset)}
        for key in ('n', 'A_full', 'B_full'):
            require(by_group[name][key] == data['agreement'][name][key], 'Plot agreement summary differs.')
    require(by_group['concordância']['final_full'] == 62 and by_group['discordância']['final_full'] == 57,
            'Unexpected final answer totals by agreement group.')

    retrieval = rows(REPO / 'assessments/supplementary/AVALIACAO_RECUPERACAO_6_ARTIGOS.csv', ';')
    require(len(retrieval) == len(data['retrieval']) == 324, 'Expected the canonical six-article retrieval scope.')
    plot_retrieval = {(str(r['article']), r['field'], r['agent'], r['mode']): grade(r['grade'])
                      for r in data['retrieval']}
    source_retrieval = {(str(r['article']), r['field'], r['agent'], r['mode']):
                        grade(r['coverage_1_0.5_0_or_not_reported']) for r in retrieval}
    require(len(plot_retrieval) == len(source_retrieval) == 324 and plot_retrieval == source_retrieval,
            'Retrieval plot differs from the canonical six-article CSV.')
    expected_retrieval = {'lexical_only': {1: 74, 0.5: 24, 0: 4, None: 6},
                          'dense_only': {1: 66, 0.5: 27, 0: 9, None: 6},
                          'hybrid': {1: 80, 0.5: 19, 0: 3, None: 6}}
    retrieval_counts = {}
    for mode, counts in expected_retrieval.items():
        values = [v for k, v in source_retrieval.items() if k[3] == mode]
        require(Counter(values) == counts, 'Unexpected retrieval counts for ' + mode)
        retrieval_counts[mode] = {'full': counts[1], 'partial': counts[0.5], 'none': counts[0],
                                  'excluded': counts[None], 'applicable': len(values) - counts[None]}
    pairs = defaultdict(dict)
    for (article, field, agent, mode), value in source_retrieval.items():
        pairs[article, field, agent][mode] = value
    paired = {}
    for mode in ('lexical_only', 'dense_only'):
        valid = [p for p in pairs.values() if p[mode] is not None and p['hybrid'] is not None]
        wins = sum(p['hybrid'] > p[mode] for p in valid)
        losses = sum(p['hybrid'] < p[mode] for p in valid)
        paired[mode] = {'higher': wins, 'equal': len(valid) - wins - losses, 'lower': losses,
                         'two_sided_exact_sign_p': sign_p(wins, losses)}
    require((paired['lexical_only']['higher'], paired['lexical_only']['lower']) == (9, 3), 'Lexical paired counts differ.')
    require((paired['dense_only']['higher'], paired['dense_only']['lower']) == (16, 2), 'Semantic paired counts differ.')

    summary = {'status': 'verified', 'analysis_files_checked': len(manifest['exports']),
               'primary': {'targets': 171, 'returned': 156, 'full_credit': 144, 'partial_credit': 10,
                           'incorrect': 2, 'failed': 15},
               'initial_extractors': {a: {'full': expected[a][1], 'partial': expected[a][0.5],
                                         'incorrect': expected[a][0], 'no_answer': expected[a][None]} for a in expected},
               'best_primary_to_final_transitions': dict(transitions), 'textual_agreement_groups': by_group,
               'fisher_final_full_credit_p': fisher_p(62, 3, 57, 8),
               'retrieval_counts': retrieval_counts, 'paired_retrieval': paired,
               'confidence_median_by_value_grade': {str(g): statistics.median(r['confidence'] for r in data['qwen'] if grade(r['grade']) == g)
                                                     for g in (1, 0.5, 0, None)},
               'scope': 'Saved assessment statistics only; no new extraction or grading.'}
    output = json.dumps(summary, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding='utf-8')
    print(output, end='')


if __name__ == '__main__':
    main()
