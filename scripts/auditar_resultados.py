#!/usr/bin/env python3
"""Recount the thesis assessment and final/checkpoint statuses (stdlib).

Publication repository:
  python3 scripts/auditar_resultados.py --root . --output assessments/audit

Also supports the original thesis workspace layout.

Reads the assessment CSVs and saved model outputs without making model calls.
Counts `status` only at explicitly named levels: final field; materialised A/B;
raw adjudication; A/B fallback in adjudication_sources. Nested diagnostic copies,
.history, prompt payloads and serialized alternatives are not counted again.
"""
from pathlib import Path
import argparse, csv, json, collections, hashlib, re


def rows(path, delimiter):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def parse_json(path):
    text = path.read_text(encoding='utf-8')
    text = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', text.strip())
    return json.loads(text)


def dump_csv(path, records):
    if not records:
        return
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('audit'))
    args = parser.parse_args()
    root = args.root.resolve(); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    base = root / 'assessments/primary'
    if not base.exists():base=root/'rascunhos/verificação_final_de_resultados'
    def checkpoint_path(raw):
        path=Path(raw)
        if not path.is_absolute():path=root/path
        if path.exists():return path
        path=Path(str(path).replace('/escrita_tese/revisao_avaliacao/', '/escrita_tese/rascunhos/revisao_avaliacao/'))
        if path.exists():return path
        raise FileNotFoundError(raw)
    def display_path(path):
        try:return path.relative_to(root).as_posix()
        except ValueError:return str(path)
    data = [('qwen3_171', rows(base/'avaliacao_qwen3_final.csv',';')),
            ('models_153_includes_135_main', rows(base/'comparacao_modelos_ampliada.csv',','))]
    finals=[]; intermediate=[]; sources_coverage=[]
    for scope, records in data:
        for row in records:
            path=checkpoint_path(row['Ficheiro final'])
            raw = parse_json(path)
            article = row['Artigo'].replace('sample_','')
            model = row.get('Modelo','qwen3:30b')
            grade = row['Nota para contas']
            finals.append(dict(scope=scope,model=model,article=article,field=row['Campo'],status=raw.get('status'),selected_source=raw.get('selected_source'),grade=grade,final_value=raw.get('final_value'),citation_grade=row.get('Nota proveniência',row.get('Nota citação','')),page_grade=row.get('Nota páginas',row.get('Nota página','')),section_grade=row.get('Nota secção',''),checkpoint=display_path(path),checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            for name in ['task_2a_extractor_a.json','task_2b_extractor_b.json','task_3_adjudication_raw.json']:
                stage = path.parent/name
                if not stage.exists():continue
                try:record=parse_json(stage)
                except json.JSONDecodeError:continue
                if not isinstance(record,dict):continue
                for fld in record.get('fields',[]):
                    if fld.get('field_name')!=row['Campo']:continue
                    intermediate.append(dict(scope=scope,model=model,article=article,field=row['Campo'],stage=name,status=fld.get('status'),checkpoint=display_path(stage)))
            source_path = path.parent/'adjudication_sources.json'
            sources_coverage.append(dict(scope=scope,model=model,article=article,field=row['Campo'],available=source_path.exists()))
            if source_path.exists():
                source=parse_json(source_path)
                for role in ['A_fallback','B_fallback']:
                    block=source.get(role)
                    if not isinstance(block,dict):continue
                    fields=[block] if 'status'in block else [v for v in block.values() if isinstance(v,dict) and 'status'in v]
                    for fld in fields:
                        if fld.get('field_name')!=row['Campo']:continue
                        intermediate.append(dict(scope=scope,model=model,article=article,field=row['Campo'],stage=role,status=fld['status'],checkpoint=display_path(source_path)))
    summary={}
    for scope in sorted(set(r['scope']for r in finals)):
        subset=[r for r in finals if r['scope']==scope]
        summary[scope]={}
        for model in sorted(set(r['model']for r in subset)):
            fs=[r for r in subset if r['model']==model]
            ins=[r for r in intermediate if r['scope']==scope and r['model']==model]
            nr_fb=[r for r in ins if r['stage']in ['A_fallback','B_fallback'] and r['status']=='not_reported']
            summary[scope][model]=dict(n=len(fs),final_statuses=dict(collections.Counter(r['status']for r in fs)),retained_fallback_not_reported_proposals=len(nr_fb),retained_fallback_not_reported_targets=len(set((r['article'],r['field'])for r in nr_fb)),raw_adjudication_not_reported=sum(r['status']=='not_reported'and r['stage']=='task_3_adjudication_raw.json'for r in ins),adjudication_sources_available=sum(r['available']for r in sources_coverage if r['scope']==scope and r['model']==model))
    dump_csv(output/'final_statuses.csv', finals)
    dump_csv(output/'intermediate_statuses.csv', intermediate)
    dump_csv(output/'not_reported_intermediate.csv',[r for r in intermediate if r['status']=='not_reported'])
    dump_csv(output/'visual_outputs.csv',[r for r in finals if r['scope']=='qwen3_171' and r['selected_source']=='VLM'])
    def absence_explanation(record):
        if record['status']=='failed':
            return 'No usable final result; execution error, not a validated absence assertion.'
        return ('Grade 1 follows the reference-matching rule: Norwegian appears in the review Ethnicity column. '
                'Retrieval completeness required explicit ethnicity or ancestry in the primary article; '
                'Norwegian citizens does not satisfy that source-scope criterion. Citizenship is not treated as genetic ancestry.')
    dump_csv(output/'source_absence_cases.csv',[
        dict(article=r['article'],field=r['field'],status=r['status'],value=r['final_value'],
             grade=r['grade'],correct_final_abstention=False,explanation=absence_explanation(r))
        for r in finals if r['scope']=='qwen3_171'
        and (r['article'],r['field'])in {('19','age'),('24','age'),('26','ethnicity')}])
    assert summary['qwen3_171']['qwen3:30b']['final_statuses']=={'found':149,'failed':15,'inferred':7}
    assert summary['qwen3_171']['qwen3:30b']['retained_fallback_not_reported_proposals']==26
    assert summary['qwen3_171']['qwen3:30b']['retained_fallback_not_reported_targets']==15
    assert all(v['final_statuses'].get('not_reported',0)==0 for scope in summary.values() for v in scope.values())
    assert summary['qwen3_171']['qwen3:30b']['adjudication_sources_available']==130
    primary=[r for r in finals if r['scope']=='qwen3_171']
    ethnicity26=[r for r in primary if (r['article'],r['field'])==('26','ethnicity')]
    assert len(ethnicity26)==1 and float(ethnicity26[0]['grade'])==1
    values=[None if r['grade']=='failed' else float(r['grade']) for r in primary]
    counts=collections.Counter(values)
    returned=sum(v is not None for v in values)
    primary_counts=dict(targets=len(values),returned=returned,full_credit=counts[1.0],
        partial_credit=counts[0.5],incorrect=counts[0.0],failed=counts[None],
        full_credit_all_targets_percent=100*counts[1.0]/len(values),
        full_credit_returned_percent=100*counts[1.0]/returned,
        mean_credit_returned=sum(v for v in values if v is not None)/returned)
    assert (primary_counts['full_credit'],primary_counts['partial_credit'],primary_counts['incorrect'],primary_counts['failed'])==(144,10,2,15)
    summary['primary_assessment']=primary_counts
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
