import unittest
import numpy as np
from ctg.cross_validation import make_folds, compact


class CVTests(unittest.TestCase):
    def test_each_record_once_out_of_fold_and_no_leakage(self):
        y=np.repeat([0,1,2],[190,216,62]); ids=np.arange(len(y))+1000
        folds=make_folds(y,ids)
        repeated=make_folds(y,ids)
        test_ids=[]
        for fold,again in zip(folds,repeated):
            fit,val,test=fold['train'],fold['validation'],fold['test']
            self.assertFalse(set(fit)&set(val) or set(fit)&set(test) or set(val)&set(test))
            for name,ix in fold.items():
                np.testing.assert_array_equal(ix,again[name])
                self.assertEqual(set(y[ix]),{0,1,2})
            test_ids.extend(ids[test])
        self.assertEqual(sorted(test_ids),ids.tolist())
        with self.assertRaises(ValueError): make_folds(y,np.ones(len(y)))

    def test_false_positive_denominator(self):
        y=np.array([0,0,1,1,2,2])
        p=np.eye(3)[[2,0,2,1,2,1]]
        m=compact(y,p)
        self.assertEqual(m['pathological_tp'],1)
        self.assertEqual(m['pathological_fn'],1)
        self.assertEqual(m['pathological_fp'],2)
        self.assertEqual(m['pathological_fpr'],.5)
