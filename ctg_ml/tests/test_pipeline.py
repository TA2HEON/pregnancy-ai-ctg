import csv
import tempfile
import unittest
import io
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

from ctg.data import WINDOW, annotation_votes, consensus, preprocess, step2_bounds
from ctg.features import extract_features
from ctg.model import TinyCTGCNN
from ctg.pipeline import make_splits
from xgboost import XGBClassifier, Booster, DMatrix


class DataTests(unittest.TestCase):
    def test_stage_boundary_not_delivery_end(self):
        self.assertEqual(step2_bounds(19200,14400),(7200,14400,'Pos. II.st.'))
        self.assertEqual(step2_bounds(19200,-1),(12000,19200,'record_end_no_stage2'))
        for position in [7000,20000,-2,float('nan')]:
            with self.assertRaises(ValueError):step2_bounds(19200,position)

    def test_missingness_not_fetal_death(self):
        raw=np.zeros((WINDOW,2),np.float32)
        raw[:400,0]=140;raw[:,1]=20
        x,q=preprocess(raw)
        self.assertTrue(np.all(x[0]==0))
        self.assertEqual(int(x[2].sum()),400)
        self.assertEqual(q['uc_valid_fraction'],1.)
        self.assertAlmostEqual(q['fhr_valid_fraction'],400/WINDOW)

    def test_uc_zeros_are_not_all_missing(self):
        raw=np.zeros((WINDOW,2),np.float32);raw[:,0]=140
        _,q=preprocess(raw);self.assertEqual(q['uc_valid_fraction'],0)
        raw[10,1]=20
        _,q=preprocess(raw);self.assertEqual(q['uc_valid_fraction'],1)

    def test_invalid_shapes_and_nonfinite(self):
        with self.assertRaises(ValueError):preprocess(np.ones((100,2)))
        raw=np.full((WINDOW,2),np.nan)
        x,q=preprocess(raw)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(q['fhr_valid_fraction'],0)

    def test_consensus_ambiguity(self):
        self.assertEqual(consensus({1:4,2:3,3:2},'plurality',5),(0,'included'))
        self.assertEqual(consensus({1:4,2:3,3:2},'strict_majority',5),(None,'no_strict_majority'))
        self.assertEqual(consensus({1:4,2:4,3:1},'plurality',5),(None,'vote_tie'))
        self.assertEqual(consensus({1:2,-1:7},'plurality',5),(None,'too_few_valid_experts'))

    def test_repeat_does_not_double_vote(self):
        text='rec_id,expert_id,eval_step2\n1001,1,1\n1001,1,3\n1001,2,2\n'
        with patch('builtins.open',side_effect=lambda *a,**k:io.StringIO(text)):
            self.assertEqual(dict(annotation_votes('unused','first')[1001]),{1:1,2:1})
            self.assertEqual(dict(annotation_votes('unused','last')[1001]),{3:1,2:1})

    def test_features_do_not_bridge_missing_gap(self):
        raw=np.full((WINDOW,2),20,dtype=np.float32);raw[:,0]=140
        raw[:200,0]=0
        x,_=preprocess(raw)
        f,names=extract_features(x)
        self.assertEqual(float(f[names.index('fhr_successive_difference_rms')]),0)
        self.assertEqual(float(f[names.index('below_median_event_count_proxy')]),0)
        self.assertFalse(any(s in ' '.join(names) for s in ['pH','Apgar','record_id']))

    def test_splits_disjoint_and_repeatable(self):
        y=np.repeat([0,1,2],[198,231,71])
        a=make_splits(y,42);b=make_splits(y,42)
        self.assertEqual(sum(len(v) for v in a.values()),len(y))
        self.assertEqual(len(set(np.concatenate(list(a.values())))),len(y))
        for k in a:np.testing.assert_array_equal(a[k],b[k])

    def test_cnn_batch_one_shape_and_size(self):
        model=TinyCTGCNN().eval()
        with torch.inference_mode():out=model(torch.zeros(1,4,WINDOW))
        self.assertEqual(tuple(out.shape),(1,3))
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(sum(p.numel() for p in model.parameters()),100000)

    def test_xgboost_json_bytes_roundtrip(self):
        # In-memory load avoids the native Windows non-ASCII path failure.
        x=np.arange(60,dtype=np.float32).reshape(30,2)
        y=np.repeat([0,1,2],10)
        model=XGBClassifier(n_estimators=3,max_depth=2,n_jobs=1).fit(x,y)
        restored=Booster()
        restored.load_model(model.get_booster().save_raw(raw_format='json'))
        np.testing.assert_allclose(restored.predict(DMatrix(x)),model.predict_proba(x),atol=1e-6)


if __name__=='__main__':unittest.main()
