#!/usr/bin/env python3
"""Verify the curated research artefact and optionally make its release ZIP (stdlib)."""
from pathlib import Path
import argparse, csv, hashlib, json, os, re, subprocess, sys, zipfile
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
CHECKSUMS=ROOT/'provenance/checksums.sha256'

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def excluded_path(relative):
    """Exclude installed/build/runtime files while retaining research data trees."""
    relative=Path(relative)
    parts=relative.parts
    if not parts:
        return False
    ignored_parts={'.git','__pycache__','node_modules','.venv','venv','.pytest_cache',
                   '.mypy_cache','.ruff_cache','.cache','.npm','.tox','.nox',
                   '.runtime','.aws','.codex','.agents'}
    if any(part in ignored_parts for part in parts):
        return True
    if parts[:3]==('code','frontend','dist') or parts[:2]==('frontend','dist'):
        return True
    # These are the application's local inputs, database and downloaded assets.
    # Do not exclude analysis/data, runs/*/models, or fixture data under tests/.
    local_code_dirs={'data','pdfs','evaluation_workspace','nemotron-page-elements-v3','models','cache'}
    if len(parts)>=2 and parts[0]=='code' and (parts[1] in local_code_dirs or parts[1].startswith('outputs_')):
        return True
    name=parts[-1]
    if name in {'verification-local.json','.DS_Store','.coverage'}:
        return True
    if name=='.env' or (name.startswith('.env.') and name!='.env.example'):
        return True
    return relative.suffix in {'.pyc','.pyo'}

def files():
    result=[]
    # Prune dependencies before visiting them; a local node_modules tree must
    # not enter the checksums, scientific checks or release archive.
    for current,dirs,names in os.walk(ROOT,topdown=True,followlinks=False):
        current=Path(current)
        dirs[:]=sorted(d for d in dirs if not excluded_path((current/d).relative_to(ROOT)))
        for name in sorted(names):
            path=current/name
            if path.is_file() and not excluded_path(path.relative_to(ROOT)):
                result.append(path)
    return sorted(result)

def require(condition,message):
    if not condition: raise ValueError(message)
def read_csv(name,delimiter=','):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f,delimiter=delimiter))
def verify_retrieval_rankings():
    """Check the text-free structural rankings against all canonical cases."""
    manifest=json.loads((ROOT/'analysis/retrieval_rankings/manifest.json').read_text())
    assessment=manifest['assessment']
    require(sha(ROOT/assessment['path'])==assessment['sha256'],'Retrieval assessment CSV differs from ranking-export provenance')
    canonical=read_csv(assessment['path'],assessment['delimiter'])
    require(len(canonical)==assessment['rows']==324,'Expected 324 canonical retrieval cases')
    canonical_by_id={row[assessment['case_id_field']]:row for row in canonical}
    require(len(canonical_by_id)==324,'Duplicate canonical retrieval case ID')
    index_info=manifest['case_index']
    require(sha(ROOT/index_info['path'])==index_info['published_sha256'],'Retrieval case index changed')
    case_index=read_csv(index_info['path'])
    require(len(case_index)==index_info['rows']==324,'Expected 324 portable retrieval cases')
    index_by_id={row['case_id']:row for row in case_index}
    require(set(index_by_id)==set(canonical_by_id),'Portable retrieval case IDs differ from the canonical assessment')
    grade_field=assessment['grade_field']
    for case_id,row in index_by_id.items():
        source=canonical_by_id[case_id]
        require(all(row[key]==source[key] for key in ['article','field','agent','mode',grade_field,'seed_count']),f'Retrieval case values differ: {case_id}')
        require(row['canonical_rankings_path']==source['rankings_path'] and row['original_rankings_sha256']==source['rankings_sha256'],f'Retrieval case source identity differs: {case_id}')
    exports=manifest['exports']
    require(len(exports)==6 and {row['article'] for row in exports}=={'18','19','22','24','26','35'},'Expected six article ranking exports')
    counts=Counter(); windows=0; seeds=0
    def no_source_text(value):
        if isinstance(value,dict):
            require(not ({'text','table_headers','table_notes'} & set(value)),'Source article text found in a structural ranking export')
            for item in value.values():no_source_text(item)
        elif isinstance(value,list):
            for item in value:no_source_text(item)
    for item in exports:
        require(sha(ROOT/item['path'])==item['published_sha256'],f'Retrieval ranking export changed: {item["path"]}')
        article_cases=[row for row in case_index if row['article']==item['article']]
        require(len(article_cases)==item['assessment_cases'],'Ranking-export case scope differs')
        for row in article_cases:
            require(row['exported_rankings_path']==item['path'] and row['canonical_rankings_path'] in item['canonical_rankings_paths'],'Ranking-export path mapping differs')
            require(row['original_rankings_sha256']==item['source_sha256'],'Ranking-export original source hash differs')
        article_seeds=0; article_windows=0
        with (ROOT/item['path']).open(encoding='utf-8') as stream:
            for line_number,line in enumerate(stream,1):
                record=json.loads(line)
                no_source_text(record)
                case_id=record['case_id']
                require(case_id in index_by_id,'Unknown case in a ranking export')
                row=index_by_id[case_id]
                require(row['article']==item['article'],'Ranking export contains another article')
                require(str(record['document_id']).replace('sample_','')==row['article'] and record['field_name']==row['field'] and record['agent']==row['agent'] and record['mode']==row['mode'],'Ranking record identity differs from its assessment case')
                require('rank' in record and 'chunk_id' in record,'Ranking record lost its original rank or chunk ID')
                counts[case_id]+=1
                article_seeds+=1
                article_windows+=len(record.get('evidence_window') or [])
        require(article_seeds==item['seed_records'] and article_windows==item['evidence_window_records'],'Ranking-export record totals differ')
        seeds+=article_seeds; windows+=article_windows
    for case_id,row in index_by_id.items():
        require(counts[case_id]==int(row['seed_count'])==int(row['exported_seed_count']),f'Retrieval seed count differs: {case_id}')
    totals=manifest['totals']
    require(seeds==totals['seed_records']==3847 and windows==totals['evidence_window_records']==7431,'Retrieval ranking totals differ')
    require(totals['assessment_cases']==324 and totals['source_files']==6 and totals['generated_fallback_identifiers']==0,'Unexpected retrieval-ranking export scope')
    return {'exports':len(exports),'cases':len(case_index),'seeds':seeds,'evidence_windows':windows}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update-checksums',action='store_true',help='Refresh the release checksums after intentional edits')
    parser.add_argument('--archive',type=Path,help='Build a ZIP after all integrity checks pass')
    parser.add_argument('--ready',action='store_true',help='Also require real public repository URL, reserved version DOI and publication date')
    parser.add_argument('--inputs',type=Path,help='Optional directory containing the original sample_N.pdf files')
    args=parser.parse_args()
    if args.update_checksums:
        CHECKSUMS.parent.mkdir(exist_ok=True)
        CHECKSUMS.write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in files() if p!=CHECKSUMS))
    require(CHECKSUMS.is_file(),'No checksum manifest: run --update-checksums once after preparing the package.')
    checked=set()
    for line in CHECKSUMS.read_text().splitlines():
        digest,relative=line.split('  ',1); path=ROOT/relative
        require(not excluded_path(relative),f'Release manifest includes excluded runtime file: {relative}; regenerate the checksums.')
        require(path.is_file(),f'Missing file: {relative}')
        require(sha(path)==digest,f'Changed file: {relative}; review intentional edits, then use --update-checksums.')
        checked.add(relative)
    actual={p.relative_to(ROOT).as_posix() for p in files() if p!=CHECKSUMS}
    require(actual==checked,f'Files differ from release manifest: new={sorted(actual-checked)[:5]}, missing={sorted(checked-actual)[:5]}')
    format_rows=json.loads((ROOT/'provenance/raw_response_formats.json').read_text())
    formats={row['path']:row for row in format_rows}
    require(len(formats)==len(format_rows),'Duplicate saved-response format entry')
    require(all(row['format'] in {'historical_malformed_json','markdown_fenced_json'} for row in format_rows),'Unrecognised saved-response format exception')
    json_count=0; malformed=0; fenced=0
    for p in files():
        if p.suffix=='.json':
            record=formats.get(p.relative_to(ROOT).as_posix())
            if record:
                require(sha(p)==record['sha256'],f'Changed saved raw record: {p.relative_to(ROOT)}')
            if record and record['format']=='historical_malformed_json':
                malformed+=1
                continue
            try:
                raw=p.read_text(encoding='utf-8-sig')
                if record and record['format']=='markdown_fenced_json':
                    raw=re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$','',raw.strip()); fenced+=1
                json.loads(raw)
            except Exception as e: raise ValueError(f'Invalid JSON {p.relative_to(ROOT)}: {e}') from e
            json_count+=1
        elif p.suffix=='.py':
            compile(p.read_bytes(),str(p),'exec')
    manifest=json.loads((ROOT/'provenance/source_manifest.json').read_text())
    for row in manifest:
        p=ROOT/row['path']; require(p.is_file(),f'Missing source export: {row["path"]}')
        require(sha(p)==row['published_sha256'],f'Export differs from recorded published hash: {row["path"]}')
    analysis_manifest=json.loads((ROOT/'analysis/exports_manifest.json').read_text())
    for item in analysis_manifest['exports']:
        require(item['path'].startswith('analysis/'),'Analysis export must stay within analysis/')
        require(sha(ROOT/item['path'])==item['published_sha256'],f'Changed analysis export: {item["path"]}')
    analysis_check=subprocess.run([sys.executable,str(ROOT/'analysis/check_offline.py')],capture_output=True,text=True)
    require(analysis_check.returncode==0,'Intermediate analysis checks failed: '+analysis_check.stderr.strip())
    analysis_summary=json.loads(analysis_check.stdout)
    require(analysis_summary['status']=='verified','Intermediate analysis counts did not verify')
    bibliography=json.loads((ROOT/'external_inputs/bibliographic_provenance.json').read_text())
    require(bibliography['document_count']==19 and len(bibliography['records'])==19,'Expected 19 bibliographic input identities')
    for item in bibliography['outputs']:
        require(sha(ROOT/item['path'])==item['sha256'],f'Changed bibliographic export: {item["path"]}')
    input_docs=read_csv('external_inputs/documents.csv')
    require(len(input_docs)==19,'Expected 19 input-document records')
    by_article={r['article']:r for r in input_docs}
    for item in bibliography['records']:
        row=by_article[item['article']]
        require(row['file_name']==item['file_name'] and row['source_sha256']==item['source_sha256'],'Bibliographic update changed a source PDF identity')
        require(row['bibkey']==item['bibkey'] and row['doi']==item['doi'],'Bibliographic mapping differs from its recorded provenance')
        require(all(row.get(k) for k in ['title','authors','doi','year','journal','doi_url','publisher_url']),'Incomplete bibliographic input metadata')
    ranking_check=verify_retrieval_rankings()
    identity=json.loads((ROOT/'provenance/code_identity.json').read_text())
    identity_entries=identity['files']
    require(len(identity_entries)==41 and len({row['path'] for row in identity_entries})==41,'Expected 41 historical code identities')
    require(len(identity['recorded_contracts'])==26,'Expected 26 recorded code contracts')
    code_checks=0
    for row in identity_entries:
        require(row['path'].startswith('code/'),'Code identity must use the executable distribution')
        actual_sha=sha(ROOT/row['path'])
        require(actual_sha==row['published_sha256'],f'Published source identity differs: {row["path"]}')
        require(row['matches_recorded']==(actual_sha==row['recorded_sha256']),'Incorrect historical equality flag')
    for contract_path in identity['recorded_contracts']:
        contract=json.loads((ROOT/contract_path).read_text())
        recorded=contract['code']
        for row in identity_entries:
            require(recorded[row['path'][len('code/'):]]==row['recorded_sha256'],f'Historical code hash differs: {contract_path} {row["path"]}')
            code_checks+=1
    require(code_checks==identity['recorded_identity_checks']==1066,'Expected 1,066 recorded code identities')
    reference_source=json.loads((ROOT/'code/evaluation/reference_source.json').read_text())
    reference_csv=Path('code')/reference_source['gold_csv']
    require(reference_csv.as_posix()=='code/evaluation/gold_values.csv','Unexpected working reference CSV path')
    reference_csv_sha=sha(ROOT/reference_csv)
    require(reference_csv_sha==reference_source['gold_csv_sha256'],'Working reference metadata does not identify the actual gold CSV')
    require(len(read_csv(reference_csv))==19,'Expected 19 reference-review rows in the working gold CSV')
    primary=read_csv('assessments/primary/avaliacao_qwen3_final.csv',';')
    require(len(primary)==171,'Primary rating table must have 171 targets')
    counts=Counter(r['Nota para contas'] for r in primary)
    numeric=Counter()
    for value,n in counts.items():
        try: numeric[float(value.replace(',','.'))]+=n
        except ValueError: numeric[value]+=n
    require(numeric[1.0]==144 and numeric[0.5]==10 and numeric[0.0]==2 and numeric['failed']==15,f'Unexpected primary grade counts: {numeric}')
    audit=json.loads((ROOT/'assessments/audit/summary.json').read_text())
    primary_counts=audit['primary_assessment']
    expected_primary={'targets':171,'returned':156,'full_credit':144,'partial_credit':10,'incorrect':2,'failed':15}
    require(all(primary_counts.get(k)==v for k,v in expected_primary.items()),f'Unexpected primary counts: {primary_counts}')
    states=audit['qwen3_171']['qwen3:30b']
    require(states['final_statuses']=={'found':149,'failed':15,'inferred':7},'Primary final status counts changed')
    require(states['retained_fallback_not_reported_proposals']==26,'Expected 26 intermediate absence proposals')
    require(states['retained_fallback_not_reported_targets']==15,'Expected 15 targets with intermediate absence proposals')
    require(states['adjudication_sources_available']==130,'Expected 130 available adjudication-source records')
    require(len(read_csv('assessments/audit/visual_outputs.csv'))==7,'Expected seven visual answers')
    absence_cases=read_csv('assessments/audit/source_absence_cases.csv')
    require(len(absence_cases)==3,'Expected the three documented missing-information cases')
    ethnicity26=[r for r in absence_cases if r['article']=='26' and r['field']=='ethnicity']
    require(len(ethnicity26)==1 and float(ethnicity26[0]['grade'])==1,'Article 26 ethnicity must have grade 1 under the reference-matching criterion')
    age_cases=[r for r in absence_cases if r['article'] in {'19','24'} and r['field']=='age']
    require(len(age_cases)==2 and all(r['status']=='failed' for r in age_cases),'Age fields 19 and 24 must be failed executions')
    references=0
    for table in [primary, read_csv('assessments/primary/comparacao_modelos_ampliada.csv')]:
        for row in table:
            path=row.get('Ficheiro final','')
            if not path or path in {'-','NA'}: continue
            require(not Path(path).is_absolute(),f'Non-portable assessment path: {path}')
            require((ROOT/path).is_file(),f'Unresolved final-field reference: {path}')
            references+=1
    baseline=json.loads((ROOT/'supplementary/baseline_mesma_ingestao/avaliacao_2026-10-27/resumo_avaliacao.json').read_text())
    require(baseline['baseline']['full']==38 and baseline['baseline']['targets']==45,'Baseline full-credit result changed')
    require(baseline['workflow_historical']['full']==38 and baseline['workflow_historical']['targets']==45,'Paired workflow result changed')
    second=json.loads((ROOT/'supplementary/avaliacao_independente/resultados_concordancia.json').read_text())
    require(second['targets']==27 and second['exact_agreements']==24,'Second assessment counts changed')
    require(abs(second['cohen_kappa_unweighted']-14/41)<1e-12,'Second assessment kappa changed')
    if args.inputs:
        for row in read_csv('external_inputs/documents.csv'):
            p=args.inputs/row['file_name']; require(p.is_file(),f'Missing input PDF {p}')
            require(sha(p)==row['source_sha256'],f'Wrong input PDF {p}')
    release=json.loads((ROOT/'metadata/release.json').read_text())
    pending=[key for key in ['repository_url','version_doi','publication_date'] if not release.get(key)]
    if args.ready:
        require(not pending,'Complete real release metadata first: '+', '.join(pending))
        require(re.match(r'https://[^\s]+',release['repository_url']) is not None,'Invalid repository URL')
        require(re.fullmatch(r'10\.5281/zenodo\.\d+',release['version_doi']) is not None,'Use a real reserved Zenodo version DOI')
        require(re.fullmatch(r'\d{4}-\d{2}-\d{2}',release['publication_date']) is not None,'Publication date must use YYYY-MM-DD')
    archive=None
    if args.archive:
        archive=args.archive.resolve(); require(not archive.is_relative_to(ROOT),'Archive output must be outside repositorio/')
        archive.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9,allowZip64=True) as z:
            for p in files():
                info=zipfile.ZipInfo('repositorio/'+p.relative_to(ROOT).as_posix(),date_time=(2026,1,1,0,0,0))
                info.compress_type=zipfile.ZIP_DEFLATED; info.external_attr=(0o755 if p.suffix=='.sh' else 0o644)<<16
                z.writestr(info,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
        sidecar=archive.with_suffix(archive.suffix+'.sha256'); sidecar.write_text(f'{sha(archive)}  {archive.name}\n')
    print(json.dumps({'status':'verified','files':len(actual)+1,'json_files_parsed':json_count,'saved_fenced_responses':fenced,'malformed_checkpoints_preserved':malformed,'source_export_files':len(manifest),'analysis_exports_checked':len(analysis_manifest['exports']),'analysis_statistics_verified':analysis_summary['status'],'bibliographic_records':len(input_docs),'retrieval_ranking_exports':ranking_check['exports'],'retrieval_ranking_cases':ranking_check['cases'],'retrieval_ranking_seeds':ranking_check['seeds'],'retrieval_evidence_windows':ranking_check['evidence_windows'],'historical_code_identities':len(identity_entries),'historical_contract_hashes_checked':code_checks,'current_source_files_matching_historical':sum(row['matches_recorded'] for row in identity_entries),'working_reference_csv_sha256':reference_csv_sha,'primary_assessment_csv_sha256':sha(ROOT/'assessments/primary/avaliacao_qwen3_final.csv'),'canonical_final_references':references,'primary_targets':171,'primary_returned':156,'primary_full_credit':144,'primary_partial_credit':10,'primary_incorrect':2,'primary_failed':15,'paired_full_credit':'38/45 in both conditions','second_assessment':'24/27 agreements; kappa 14/41','release_metadata_pending':pending,'archive':str(archive) if archive else None},ensure_ascii=False,indent=2))
if __name__=='__main__':
    try: main()
    except (ValueError,FileNotFoundError) as error: sys.exit(str(error))
