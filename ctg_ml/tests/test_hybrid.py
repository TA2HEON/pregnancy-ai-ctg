import unittest
import numpy as np
import torch
from ctg.hybrid import render_ctg,BinaryCTGModel


class HybridTests(unittest.TestCase):
    def test_image_mask_no_gap_bridging_and_determinism(self):
        x=np.zeros((4,7200),np.float32);x[2:]=1;x[1]=.2
        x[2:,2400:4800]=0
        a=render_ctg(x)
        self.assertEqual(a.shape,(128,512))
        self.assertTrue(np.all(a[:,180:330]==0))
        self.assertGreater(a[:,:150].sum(),0)
        x[:2,2400:4800]=999
        np.testing.assert_array_equal(a,render_ctg(x))
        x[2:]=0
        self.assertFalse(render_ctg(x).any())

    def test_modes_and_hybrid_branch_gradients(self):
        torch.set_num_threads(2)
        x=torch.randn(2,4,7200);im=torch.rand(2,1,128,512)
        for mode in ['signal','image','hybrid']:
            m=BinaryCTGModel(mode).eval()
            output=m(x,im);self.assertEqual(tuple(output.shape),(2,))
            output.sum().backward()
            if m.signal is not None:self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in m.signal.parameters()))
            if m.image is not None:self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in m.image.parameters()))
            if mode=='signal':torch.testing.assert_close(m(x,im),m(x,torch.zeros_like(im)))
            if mode=='image':torch.testing.assert_close(m(x,im),m(torch.zeros_like(x),im))
