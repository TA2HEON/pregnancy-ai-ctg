import unittest
import numpy as np
import torch
from ctg.binary_resnet import build_model
from ctg.hybrid import BinaryCTGModel
from evaluate_neural_local import validate_folds

class LocalCVTests(unittest.TestCase):
    def test_signal_matches_existing_and_resnet_gradients(self):
        torch.set_num_threads(2);x=torch.randn(2,4,7200)
        old=BinaryCTGModel('signal').eval();new=build_model('cnn').eval();new.load_state_dict(old.state_dict())
        torch.testing.assert_close(old(x,None),new(x))
        m=build_model('resnet');o=m(x);self.assertEqual(tuple(o.shape),(2,));o.sum().backward()
        self.assertTrue(all(p.grad is not None for p in m.parameters()))
    def test_folds_reject_leakage(self):
        ids=np.arange(10);folds=[]
        for k in range(5):
            test=[k*2,k*2+1];val=[(k*2+2)%10,(k*2+3)%10]
            folds.append({'test':test,'validation':val,'train':[int(j) for j in ids if j not in test+val]})
        self.assertEqual(len(validate_folds(ids,folds)),5)
        folds[0]['train'][0]=folds[0]['test'][0]
        with self.assertRaises(ValueError):validate_folds(ids,folds)
