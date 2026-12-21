"""
Tests for matched inputs and single-call execution using an HTTP test double.
"""
import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1]/'baseline_mesma_ingestao.py'
spec = importlib.util.spec_from_file_location('matched_baseline', SCRIPT)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
MODEL = 'qwen3:30b'
DIGEST = 'same-model-digest'


class MatchedIngestionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.root = self.folder/'project'
        self.output = self.folder/'frozen'
        self.paper = self.root/'pdfs/pdfs_mendelian_randomization_studies/sample_16'
        self.paper.mkdir(parents=True)
        self.pdf = self.paper.with_suffix('.pdf')
        self.pdf.write_bytes(b'PDF identity is hashed, never reparsed for this variant.')
        self.fields = [
            {'field_name':'year','description':'Publication year.',
             'normalisation_rules':'Use journal year.',
             'validation_constraints':{'type':'integer'}},
            {'field_name':'age','description':'Participant ages.',
             'normalisation_rules':'Preserve reported range.',
             'validation_constraints':{'type':'string'}},
        ]
        self.schema = {'schema_name':'test-schema','version':'1','model':MODEL,'fields':self.fields}
        baseline.write_json(self.root/'extract.json', self.schema)
        baseline.write_json(self.root/'evaluation_workspace/sample_16/dataset/schema_used.json', self.schema)
        payloads = {
            'text.txt': b'=== Page 1 ===\nJournal 2020.\n  Exact  whitespace.\n',
            'metadata.json': json.dumps({'page_count':2,'sha256':baseline.file_sha(self.pdf),'title':'Article title'}).encode(),
            'sections.json': b'[{"title":"Methods","start_page":1,"end_page":2}]',
            'tables/index.json': b'[{"table_id":"t1","page":2}]',
            'tables/table_001_detector.json': b'{"page":2,"data":[["Age","Value"],["Cases","37-73"]],"needs_vlm":true}',
        }
        for name, data in payloads.items():
            path=self.paper/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        self.contract_file=self.root/'evaluation_workspace/sample_16/reference/sample_16/execution_contract.json'
        baseline.write_json(self.contract_file, {'fingerprint':'historical-identity','contract':{
            'pdf_sha256':baseline.file_sha(self.pdf),
            'source':{name:baseline.sha_bytes(data) for name,data in payloads.items()},
            'models':{MODEL:{'digest':DIGEST,'verified':True}},
        }})
        (self.root/'gold_values.csv').write_text('GOLD_MUST_NOT_ENTER_THE_PROMPT')
        self.args=baseline.parser().parse_args(['prepare','--project-root',str(self.root),
                                               '--output',str(self.output),'--samples','16'])

    def prepare(self):
        with patch.object(baseline.urllib.request,'urlopen', side_effect=AssertionError('No network during prepare')), redirect_stdout(io.StringIO()):
            baseline.prepare(self.args)
        return baseline.load_manifest(self.output)

    def test_exact_artefacts_and_complete_context_without_gold(self):
        manifest=self.prepare();document=manifest['documents'][0]
        self.assertEqual(len(manifest['jobs']),2)
        text=(self.output/document['text']).read_text()
        for name, record in document['artefacts'].items():
            source=(self.paper/name).read_bytes()
            self.assertEqual((self.output/record['snapshot']).read_bytes(),source)
            self.assertIn(source.decode(),text)
        self.assertIn('37-73',text)
        self.assertIn('  Exact  whitespace.',text)
        for job, field in zip(manifest['jobs'],self.fields):
            body=baseline.request_body(MODEL,self.schema,field,text,manifest['options'])
            self.assertEqual(baseline.object_sha(body),job['request_sha256'])
            self.assertNotIn('GOLD_MUST_NOT_ENTER_THE_PROMPT',json.dumps(body))
            self.assertNotIn('tools',body)
            self.assertFalse(body['truncate']);self.assertFalse(body['shift'])
            self.assertEqual(body['options'],{'temperature':0,'num_ctx':65536})

    def test_changed_source_is_rejected_instead_of_reextracting(self):
        (self.paper/'text.txt').write_text('Different narrative')
        with self.assertRaisesRegex(ValueError,'differs from the historical run'):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_missing_or_extra_table_is_rejected(self):
        table=self.paper/'tables/table_001_detector.json';original=table.read_bytes()
        table.unlink()
        with self.assertRaisesRegex(ValueError,'table files differ'):self.prepare()
        table.write_bytes(original)
        (self.paper/'tables/table_002_extra.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'table files differ'):self.prepare()

    def test_changed_pdf_or_schema_is_rejected(self):
        pdf=self.pdf.read_bytes();self.pdf.write_bytes(b'Another PDF')
        with self.assertRaisesRegex(ValueError,'PDF differs'):self.prepare()
        self.pdf.write_bytes(pdf)
        changed=copy.deepcopy(self.schema);changed['fields'][0]['description']='Other question'
        baseline.write_json(self.root/'extract.json',changed)
        with self.assertRaisesRegex(ValueError,'form differs'):self.prepare()

    def test_frozen_artefact_mutation_is_rejected_before_runtime(self):
        manifest=self.prepare();record=manifest['documents'][0]['artefacts']['tables/table_001_detector.json']
        (self.output/record['snapshot']).write_text('{}')
        with self.assertRaisesRegex(ValueError,'Frozen ingestion artefact changed'):
            baseline.load_manifest(self.output)

    def test_context_cannot_be_replaced_even_with_updated_context_hash(self):
        manifest=self.prepare();document=manifest['documents'][0]
        text=self.output/document['text'];text.write_text('Substitute selected passages')
        document['text_sha256']=baseline.file_sha(text)
        manifest.pop('manifest_sha256');manifest['manifest_sha256']=baseline.object_sha(manifest)
        baseline.write_json(self.output/'manifest.json',manifest)
        with self.assertRaisesRegex(ValueError,'does not match the verified ingestion'):
            baseline.load_manifest(self.output)

    def test_portable_inputs_do_not_need_original_project(self):
        self.prepare();shutil.rmtree(self.root)
        self.assertEqual(len(baseline.load_manifest(self.output)['jobs']),2)

    def test_one_call_per_field_resume_and_unresolved_separate_from_failure(self):
        manifest=self.prepare();chats=[]
        def fake_api(base_url, endpoint, payload=None, timeout=30):
            if endpoint=='/api/version':return {'version':'0.23.2'}
            if endpoint=='/api/tags':return {'models':[{'name':MODEL,'digest':DIGEST}]}
            if endpoint=='/api/show':return {'model_info':{'test.context_length':65536}}
            if endpoint=='/api/ps':return {'models':[{'digest':DIGEST,'context_length':65536}]}
            self.assertEqual(endpoint,'/api/chat');chats.append(payload)
            field=payload['format']['properties']['field_name']['enum'][0]
            answer={'field_name':field,'status':'found' if field=='year' else 'not_found',
                    'final_value':2020 if field=='year' else None,'evidence':[],'explanation':'Fixture'}
            return {'done':True,'done_reason':'stop','message':{'content':json.dumps(answer)}}
        args=baseline.parser().parse_args(['run','--output',str(self.output),'--base-url','http://test'])
        with patch.object(baseline,'api',fake_api), redirect_stdout(io.StringIO()):
            self.assertEqual(baseline.run(args),0)
            self.assertEqual(baseline.run(args),0)
        self.assertEqual(len(chats),2)
        results=[baseline.read_json(baseline.job_path(self.output,j)/'result.json') for j in manifest['jobs']]
        self.assertEqual([r['status'] for r in results],['returned','unresolved'])
        self.assertNotIn('manual_grade',results[0])


if __name__=='__main__':
    unittest.main()
