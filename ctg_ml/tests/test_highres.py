import unittest
import numpy as np
import torch
from ctg.highres import render_patches, HighResCTG


class HighResTests(unittest.TestCase):
    def test_mask_resolution_and_order(self):
        x=np.zeros((4,7200),np.float32);x[2:]=1
        x[2:,300:600]=0
        x[0,1200:2400]=1
        images=render_patches(x)
        self.assertEqual(images.shape,(6,128,1200))
        self.assertFalse(images[0,:,305:595].any())
        self.assertFalse(np.array_equal(images[0],images[1]))
        x[:2,300:600]=999
        np.testing.assert_array_equal(images,render_patches(x))
        x[2:]=0
        self.assertFalse(render_patches(x).any())

    def test_record_output_and_sequence_gradients(self):
        torch.set_num_threads(2)
        model=HighResCTG().eval()
        images=torch.rand(1,6,1,128,1200)
        output=model(images)
        self.assertEqual(tuple(output.shape),(1,))
        output.sum().backward()
        for component in [model.encoder,model.sequence,model.head]:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in component.parameters()))
        with torch.no_grad():
            self.assertFalse(torch.equal(output,model(images.flip(1))))
