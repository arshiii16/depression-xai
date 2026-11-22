import unittest
import pandas as pd
from src.prepare_data import audit_and_split, text_key

class PrepareDataTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(text_key('  Hi   THERE\n'), 'hi there')

    def test_dedup_and_no_overlap(self):
        tr = pd.DataFrame({'text': [f'normal example {i}' for i in range(20)] + [f'depression example {i}' for i in range(20)] + ['same post', 'SAME   POST'],
                           'status': ['Normal']*20+['Depression']*20+['Normal','Depression']})
        te = pd.DataFrame({'text':['normal example 1','new normal','new depressed'], 'status':['Normal','Normal','Depression']})
        out, audit = audit_and_split(tr,te)
        self.assertEqual(audit['source_train_conflicting_unique_texts'],1)
        self.assertEqual(audit['cross_split_exact_overlap_unique_texts'],1)
        keys = {n:set(d.text.map(text_key)) for n,d in out.items()}
        self.assertFalse(keys['train'] & keys['dev'])
        self.assertFalse(keys['train'] & keys['test'])
        self.assertFalse(keys['dev'] & keys['test'])

if __name__ == '__main__': unittest.main()
