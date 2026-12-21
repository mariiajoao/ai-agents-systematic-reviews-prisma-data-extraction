#!/usr/bin/env python3
"""
Recompute the reported full-text comparison from saved outputs and adopted grades.
"""
from pathlib import Path
import argparse, csv, hashlib, json
from collections import Counter
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('/tmp/prisma-baseline-check.json'))
    args=parser.parse_args()
    records=json.loads((HERE/'avaliacao_final.json').read_text())
    archived=json.loads((HERE/'resumo_avaliacao.json').read_text())
    with (ROOT/'assessments/primary/avaliacao_qwen3_final.csv').open(encoding='utf-8-sig',newline='') as f:
        primary={(r['Artigo'],r['Campo']):r for r in csv.DictReader(f,delimiter=';')}
    baseline=Counter();workflow=Counter();seen=set()
    for r in records:
        key=(int(r['article']),r['field']);assert key not in seen;seen.add(key)
        candidates=list((ROOT/'runs/fulltext_baseline/calls'/f"sample_{key[0]}").glob(f"*_{key[1]}/result.json"))
        assert len(candidates)==1
        source=candidates[0]
        assert hashlib.sha256(source.read_bytes()).hexdigest()==r['result_sha256']
        result=json.loads(source.read_text())
        assert result['status']==r['status']
        if r['answer'] is not None:assert result['answer']['final_value']==r['answer']
        author=primary[(f"sample_{key[0]}",key[1])]
        grade=None if author['Nota para contas']=='failed' else float(author['Nota para contas'])
        assert grade==r['workflow_grade']
        baseline[r['grade']]+=1;workflow[grade]+=1
    assert len(records)==45
    assert baseline=={1:38,.5:5,None:2} and workflow=={1:38,.5:2,None:5}
    assert archived['baseline']['full']==38 and archived['workflow_historical']['full']==38
    summary={'targets':45,'baseline':{'returned':43,'full_credit':38,'partial_credit':5,'abstentions':2},
             'workflow':{'returned':40,'full_credit':38,'partial_credit':2,'execution_failures':5},
             'scope':'Saved outputs and adopted author grades; no new model calls or grading.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
