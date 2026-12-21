#!/usr/bin/env python3
"""Compare saved repeated runs, author grades, timings and execution contracts."""
from pathlib import Path
from collections import Counter
import argparse, csv, json
ROOT=Path(__file__).resolve().parents[2]

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('/tmp/prisma-repeated-runs.json'))
    args=parser.parse_args()
    with (ROOT/'assessments/primary/avaliacao_qwen3_final.csv').open(encoding='utf-8-sig',newline='') as f:
        grades={(r['Artigo'],r['Campo']):r for r in csv.DictReader(f,delimiter=';')}
    output=[];matched=0
    for article in ['18','22']:
        bases=[ROOT/'runs/evaluation_workspace'/f'sample_{article}{suffix}'/'models/qwen3_30b' for suffix in ['', '_run_repeated']]
        folders=[base/f'sample_{article}' for base in bases]
        finals=[read(folder/'final_response.json') for folder in folders]
        fields=[{f['field_name']:f for f in final['final_fields']} for final in finals]
        schemas=[read(base/'schema_used.json') for base in bases]
        contracts=[read(folder/'execution_contract.json') for folder in folders]
        assert contracts[0]==contracts[1] and schemas[0]==schemas[1]
        names=[f['field_name'] for f in schemas[0]['fields']]
        assert len(names)==9 and all(set(x)==set(names) for x in fields)
        counts=Counter();same_records=0;differences=[]
        for name in names:
            a,b=fields[0][name],fields[1][name]
            assert a['final_value']==b['final_value']
            value=a['final_value'] if isinstance(a['final_value'],str) else json.dumps(a['final_value'],ensure_ascii=False)
            reference=grades[(f'sample_{article}',name)]
            assert value==reference['Valor final guardado']
            counts[reference['Nota para contas']]+=1;matched+=1
            for folder,record in zip(folders,[a,b]):
                paths=list((folder/'fields').glob(f'*_{name}/field_final.json'))
                assert len(paths)==1 and read(paths[0])==record
            same_records+=a==b
            if a!=b:differences.append({'field':name,'changed_keys':sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))})
        timings=[read(folder/'timings.json')['agents'] for folder in folders]
        assert all(t['fields'][name]['total']['status']=='completed' for t in timings for name in names)
        seconds=[t['total_seconds'] for t in timings]
        output.append({'article':article,'matching_final_values':9,'grade_counts_in_each_run':dict(counts),
                       'identical_complete_final_records':same_records,'changed_final_records':differences,
                       'seconds_original':seconds[0],'seconds_repeat':seconds[1],
                       'time_change_percent':100*(seconds[1]-seconds[0])/seconds[0]})
    assert matched==18
    summary={'additional_runs':2,'matched_targets':matched,'identical_final_values':matched,
             'assessment_basis':'Author grades reapplied to literally identical final values; no regrading.',
             'articles':output,'scope':'Published outputs/contracts/timings; original log identities remain in the archived summary, while full logs are omitted.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
