#!/usr/bin/env python3
"""
Compare delivered human ratings with the frozen author ratings.

Uses only the Python standard library. No model calls or changes to ratings.
Run from the repository root: python3 supplementary/avaliacao_independente/analisar_avaliacao.py
"""
from pathlib import Path
from fractions import Fraction
import collections, csv, hashlib, json, re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
INPUT=ROOT/'assessments/second/Avaliar_preenchido.xlsx'
AUTHOR=ROOT/'assessments/primary/avaliacao_qwen3_final.csv'
PAIRED=HERE/'comparacao_27_respostas.csv'
LABELS=['0','0.5','1']
NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def score(s):
    n=Fraction(str(s).strip().replace(',','.'))
    if n not in (0,Fraction(1,2),1):raise ValueError('Unexpected rating: '+str(s))
    return str(float(n)) if n==Fraction(1,2) else str(int(n))

def worksheet(path):
    with ZipFile(path) as z:
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            shared=[''.join(si.itertext()) for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('s:si',NS)]
        relationships={r.attrib['Id']:r.attrib['Target'] for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        sheets=ET.fromstring(z.read('xl/workbook.xml')).findall('s:sheets/s:sheet',NS)
        assert len(sheets)==1
        target=relationships[sheets[0].attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']]
        target=target.lstrip('/') if target.startswith('/') else 'xl/'+target
        rows=[]
        for row in ET.fromstring(z.read(target)).findall('s:sheetData/s:row',NS):
            values={}
            for cell in row.findall('s:c',NS):
                assert cell.find('s:f',NS) is None,'Formulas require an explicit cached-value check'
                v=cell.find('s:v',NS);v=v.text if v is not None else ''
                if cell.attrib.get('t')=='s':v=shared[int(v)] if v else ''
                elif cell.attrib.get('t')=='inlineStr':v=''.join(cell.find('s:is',NS).itertext())
                values[re.sub(r'\d+$','',cell.attrib['r'])]=v
            rows.append((int(row.attrib['r']),values))
    assert [rows[0][1].get(x,'') for x in 'ABCDEF']==[
        'PDF','Field','Resposta a Avaliar','Referência','Nota dada','Notas de justificação (opcional)']
    return rows[1:]

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('/tmp/prisma-second-assessment'))
    args=parser.parse_args()
    with AUTHOR.open(encoding='utf-8-sig',newline='') as f:
        author={(r['Artigo']+'.pdf',r['Campo']):r for r in csv.DictReader(f,delimiter=';')}
    with PAIRED.open(encoding='utf-8-sig',newline='') as f:
        frozen={(r['PDF'],r['Field']):r for r in csv.DictReader(f,delimiter=';')}
    matrix=[[0]*3 for _ in range(3)];records=[];seen=set()
    for line,r in worksheet(INPUT):
        if not any(r.values()):continue
        key=r['A'],r['B'];assert key not in seen;seen.add(key)
        original=author[key];prior=frozen[key]
        assert r['C']==original['Valor final guardado']==prior['Resposta a Avaliar']
        assert r['D']==prior['Referência']
        first=score(original['Nota para contas']);second=score(r['E'])
        assert first==score(prior['Nota autora']) and second==score(prior['Nota segundo avaliador'])
        matrix[LABELS.index(first)][LABELS.index(second)]+=1
        records.append({'PDF':key[0],'Field':key[1],'author_grade':first,'second_grade':second})
    assert len(records)==27 and seen==set(frozen)
    n=len(records);row_totals=list(map(sum,matrix));col_totals=[sum(row[j] for row in matrix) for j in range(3)]
    po=Fraction(sum(matrix[i][i] for i in range(3)),n)
    pe=Fraction(sum(a*b for a,b in zip(row_totals,col_totals)),n*n)
    kappa=(po-pe)/(1-pe)
    assert matrix==[[0,0,0],[0,1,1],[0,2,23]] and kappa==Fraction(14,41)
    summary={'targets':n,'exact_agreements':int(po*n),'disagreements':n-int(po*n),
             'observed_agreement':float(po),'cohen_kappa_unweighted':float(kappa),
             'kappa_exact_fraction':str(kappa),'matrix_rows_author_columns_second':matrix,
             'scope':'Recomputed from the delivered worksheet and author grades; neither set of grades was changed.'}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'resultados_concordancia.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
