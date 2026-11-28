import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('ablation',ROOT/'experiments/source_obscured_ablation.py')
m=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(m)
FIXTURE=ROOT/'experiments/fixtures/source_obscured_v1.json'

class AblationTests(unittest.TestCase):
 def setUp(self):
  self.data=json.loads(FIXTURE.read_text());self.row=self.data['sources'][0]
 def test_complete_factorial_no_fake_results(self):
  result=m.compile_experiment(self.data)
  self.assertEqual(len(result['jobs']),8)
  for family in self.data['sources']:
   jobs=[j for j in result['jobs'] if j['family_id']==family['family_id']]
   self.assertEqual({j['arm'] for j in jobs},set(m.ARMS))
   for job in jobs:
    self.assertEqual(job['generation_status'],'not-run')
    self.assertEqual(job['target_status'],'not-measured')
    self.assertEqual(job['ledger_review_status'],'pending')
    self.assertFalse(job['generation_ready'])
    self.assertEqual(job['authorization'],'not-granted')
    self.assertEqual(job['prompt_sha256'],m.digest(job['prompt']))
 def test_original_surface_not_in_hidden_prompt(self):
  for row in self.data['sources']:
   p=m.prompt(row,'obscured-original')
   self.assertNotIn(row['source'],p)
   for c in row['claims']:
    self.assertNotIn(c['source_quote'],p)
   self.assertNotIn('source_span',p)
   self.assertEqual(m.copied_ngrams(row['source'],json.dumps(m.writer_payload(row,row['original_order']))),[])
 def test_exposure_is_only_treatment_difference(self):
  for order in ('original','alternative'):
   hidden=m.prompt(self.row,'obscured-'+order)
   visible=m.prompt(self.row,'visible-'+order)
   self.assertEqual(visible,hidden+'\nORIGINAL PROSE (same facts):\n'+self.row['source'])
 def test_order_treatment_preserves_all_slots(self):
  a=m.writer_payload(self.row,self.row['original_order'])['ordered_facts']
  b=m.writer_payload(self.row,self.row['alternative_order'])['ordered_facts']
  self.assertNotEqual(a,b)
  self.assertEqual(sorted(map(lambda x:json.dumps(x,sort_keys=True),a)),sorted(map(lambda x:json.dumps(x,sort_keys=True),b)))
  self.assertTrue(all('id' not in record for record in a))
 def test_source_hash_corruption(self):
  self.row['source']+=' altered'
  with self.assertRaises(ValueError):m.validate(self.row)
 def test_false_quote(self):
  self.row['claims'][0]['source_quote']='forged'
  with self.assertRaises(ValueError):m.validate(self.row)
 def test_missing_negation_slot(self):
  del self.row['claims'][0]['slots']['polarity']
  with self.assertRaises(ValueError):m.validate(self.row)
 def test_extra_writer_field_rejected(self):
  self.row['claims'][0]['slots']['original_prose']=self.row['source']
  with self.assertRaises(ValueError):m.validate(self.row)
 def test_duplicate_claim(self):
  self.row['claims'][1]['id']='c1'
  with self.assertRaises(ValueError):m.validate(self.row)
 def test_plan_omission_and_precedence(self):
  self.row['alternative_order']=['c1','c2','c5','c4','c3']
  with self.assertRaises(ValueError):m.validate(self.row)
  self.row['alternative_order']=['c1','c2','c3','c4']
  with self.assertRaises(ValueError):m.validate(self.row)
 def test_no_review_by_boolean(self):
  self.row['ledger_review']={'status':'reviewed'}
  with self.assertRaises(ValueError):m.validate(self.row)
 def test_semantic_omission_is_not_machine_verified(self):
  # Important limitation: a structurally valid false ledger still passes.
  # Thus structural checks must NEVER be presented as fidelity checks.
  self.row['claims'][3]['slots']['object']='requested count=9; delivery confirmation=present'
  self.assertIs(m.validate(self.row),self.row)
  self.assertEqual(m.compile_experiment(self.data)['jobs'][0]['ledger_review_status'],'pending')
 def test_literal_sentence_ledger_detected_as_exposure(self):
  prose=' '.join(c['source_quote'] for c in self.row['claims'])
  self.assertGreater(len(m.copied_ngrams(self.row['source'],prose)),0)
 def test_duplicate_family(self):
  self.data['sources'].append(copy.deepcopy(self.row))
  with self.assertRaises(ValueError):m.compile_experiment(self.data)
 def test_cli(self):
  result=subprocess.run([sys.executable,str(ROOT/'experiments/source_obscured_ablation.py'),str(FIXTURE)],capture_output=True,text=True)
  self.assertEqual(result.returncode,0,result.stderr)
  self.assertEqual(len(json.loads(result.stdout)['jobs']),8)
 def test_review_invalidated_by_any_writer_change(self):
  for mutation in ('slot','order','genre'):
   row=copy.deepcopy(self.row)
   row['ledger_review']={'status':'reviewed','source_sha256':row['source_sha256'],
                         'ledger_sha256':m.review_digest(row),'reviewer':'independent reviewer'}
   m.validate(row)
   if mutation=='slot':row['claims'][0]['slots']['object']='999 invented patients'
   elif mutation=='order':row['alternative_order']=['c1','c4','c2','c5','c3']
   else:row['genre']='archive report'
   with self.assertRaises(ValueError):m.validate(row)
 def test_writer_metadata_cannot_leak_source(self):
  row=copy.deepcopy(self.row);row['genre']=row['source']
  with self.assertRaises(ValueError):m.validate(row)
  row=copy.deepcopy(self.row);old=row['claims'][0]['id'];new=row['source']
  row['claims'][0]['id']=new
  for key in ('original_order','alternative_order'):row[key]=[new if x==old else x for x in row[key]]
  row['precedence']=[[new if x==old else x for x in edge] for edge in row['precedence']]
  self.assertNotIn(new,m.prompt(row,'obscured-original'))
 def test_review_is_not_compute_authorization(self):
  for row in self.data['sources']:
   row['ledger_review']={'status':'reviewed','source_sha256':row['source_sha256'],
                        'ledger_sha256':m.review_digest(row),'reviewer':'declared reviewer'}
  self.assertTrue(all(not j['generation_ready'] and j['authorization']=='not-granted' for j in m.compile_experiment(self.data)['jobs']))
 def test_top_level_type(self):
  for value in ([],None,1,'string'):
   with self.assertRaises(ValueError):m.compile_experiment(value)
 def test_unknown_arm(self):
  with self.assertRaises(ValueError):m.prompt(self.row,'detector-win')

if __name__=='__main__':unittest.main()
