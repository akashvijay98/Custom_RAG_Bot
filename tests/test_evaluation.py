import unittest
import json
import tempfile
from pathlib import Path
from evaluation.summarize import summarize
from types import SimpleNamespace
from evaluation.compare import run_one
from evaluation.metrics import answer_scores, evidence_coverage
from evaluation.ingest import load_chunks


class EvaluationTests(unittest.TestCase):
    def test_normalization_and_yes_no_guard(self):
        self.assertEqual(answer_scores('The Eiffel Tower.','Eiffel Tower'),{'exact_match':1.0,'token_f1':1.0})
        self.assertEqual(answer_scores('yes indeed','yes')['token_f1'],0)
        self.assertAlmostEqual(answer_scores('red blue','red green')['token_f1'],0.5)
        self.assertEqual(answer_scores('','Paris')['token_f1'],0)

    def test_evidence_uses_full_sentence(self):
        facts=[{'text':'The sky is blue.'},{'text':'Water is wet.'}]
        self.assertEqual(evidence_coverage(['Title\nThe sky is blue.'],facts),0.5)
        self.assertEqual(evidence_coverage(['The sky'],facts),0)
        self.assertIsNone(evidence_coverage([],[]))

    def test_baseline_and_failures_do_not_hide_errors(self):
        class Store:
            def similarity_search(self,q,k):
                self.k=k
                return [SimpleNamespace(page_content='Evidence')]
        class Model:
            def invoke(self,*args):
                return SimpleNamespace(content='Paris',usage_metadata={'input_tokens':5,'output_tokens':1})
        store,model=Store(),Model()
        backend=SimpleNamespace(vector_store=store,llm=model)
        backend.generate_response=lambda state:{'final_answer':backend.llm.invoke('prompt').content}
        backend.fallback_response=lambda state:{'final_answer':'No evidence'}
        row={'question':'Capital?','reference_answer':'Paris','supporting_facts':[{'text':'Evidence'}]}
        result=run_one(backend,row,'baseline')
        self.assertEqual(store.k,3)
        self.assertEqual(result['exact_match'],1)
        self.assertEqual(result['llm_calls'],1)
        self.assertEqual(result['retrieval_calls'],1)
        self.assertEqual(result['reported_input_tokens'],5)
        self.assertIs(backend.llm,model)
        self.assertIs(backend.vector_store,store)
        class BrokenGraph:
            def invoke(self,state): raise RuntimeError('service unavailable')
        backend.rag_graph=BrokenGraph()
        failed=run_one(backend,row,'agentic')
        self.assertIn('service unavailable',failed['error'])
        self.assertEqual(failed['exact_match'],0)
        self.assertIs(backend.vector_store,store)

    def test_summary_keeps_failures_in_denominator(self):
        common=dict(latency_seconds=1,llm_calls=1,retrieval_calls=1,final_context_evidence_coverage=1)
        record=dict(id='one',category='bridge',
                    A=dict(**common,mode='baseline',error=None,exact_match=1,token_f1=1),
                    B=dict(**common,mode='agentic',error='failure',exact_match=0,token_f1=0))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'results.jsonl'
            path.write_text(json.dumps(record)+'\n')
            summary=summarize(path)
        self.assertEqual(summary['all']['agentic']['errors'],1)
        self.assertEqual(summary['all']['exact_match_paired_delta']['mean'],-1)
        self.assertEqual(summary['all']['baseline']['count'],1)

    def test_chunks_are_reproducible_and_have_no_labels(self):
        chunks,fingerprint=load_chunks()
        again,other=load_chunks()
        self.assertEqual(chunks,again)
        self.assertEqual(fingerprint,other)
        self.assertEqual(len(chunks),len({c['id'] for c in chunks}))
        for chunk in chunks:
            self.assertLessEqual(len(chunk['page_content']),1800)
            self.assertEqual(set(chunk),{'id','page_content','metadata'})
            self.assertNotIn('reference_answer',chunk['metadata'])


if __name__=='__main__': unittest.main()
