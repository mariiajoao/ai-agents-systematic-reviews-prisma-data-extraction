#!/usr/bin/env python3
"""Verify the frozen retry snapshot and counts without model calls."""
from pathlib import Path
import collections
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data = json.loads((ROOT / 'resumo_retoma_avaliada.json').read_text())
    original = ROOT / 'avaliacao_original_171.csv'
    expected_assessment = data.get('published_assessment_sha256', data['historical_assessment_sha256'])
    assert sha(original) == expected_assessment
    with original.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter=';'))
    grades = {}
    for row in rows:
        value = row['Nota para contas']
        grades[row['Artigo'], row['Campo']] = None if value == 'failed' else float(value)
    assert len(grades) == 171
    assert collections.Counter(grades.values()) == {1: 144, .5: 10, 0: 2, None: 15}
    retried = set()
    for row in data['records']:
        key = row['article'], row['field']
        assert key not in retried and grades[key] is None
        retried.add(key)
        checkpoint = ROOT / 'registos' / row['article'] / row['field'] / 'field_final.json'
        assert sha(checkpoint) == row['checkpoint_sha256']
        final = json.loads(checkpoint.read_text())
        assert final['field_name'] == row['field']
        assert final['status'] == row['retry_status']
        assert final['final_value'] == row['retry_value']
        assert (final['status'] == 'failed') == (row['retry_grade'] is None)
        grades[key] = row['retry_grade']
    assert len(retried) == 15
    counts = collections.Counter(grades.values())
    assert counts == {1: 148, .5: 11, 0: 3, None: 9}
    returned = sum(grade is not None for grade in grades.values())
    combined = data['combined_after_retry_171']
    assert returned == combined['returned'] == 162
    assert counts[1] == combined['full_credit'] == 148
    assert math.isclose(returned / 171 * 100, combined['answer_coverage_percent'])
    assert math.isclose(counts[1] / 171 * 100, combined['full_credit_task_coverage_percent'])
    assert math.isclose(counts[1] / returned * 100, combined['full_credit_returned_percent'])
    assert math.isclose(sum(g for g in grades.values() if g is not None) / returned,
                        combined['mean_credit_returned'])
    conditions = list((ROOT / 'condicoes').glob('*/condicoes_retoma.json'))
    assert len(conditions) == 11
    for path in conditions:
        cfg = json.loads(path.read_text())
        assert cfg['timeout_seconds'] == 3600 and cfg['context_tokens'] == 16384
        assert cfg['missing_result_guard_fixed_in_memory']
        assert cfg['context_diagnostic_probe_skipped']
        marker = json.loads((path.parent / 'retoma_concluida.json').read_text())
        assert marker['preserved_fields_unchanged']
    print('Verified: 15 retried fields; 4 full-credit, 1 partial, 1 incorrect, 9 failed.')
    print('Combined: 162 returned; 148 full credit; answer coverage 94.74%; task coverage 86.55%.')
    print('Original grades and frozen retry checkpoints preserved. No model calls were made.')


if __name__ == '__main__':
    main()
