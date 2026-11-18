import unittest
import numpy as np
from ctg.hierarchical import route,evaluate


class HierarchicalTests(unittest.TestCase):
    def test_hard_gate_and_boundary(self):
        np.testing.assert_array_equal(route([.1,.49,.5,.9],[np.nan,.99,.49,.5]),[0,0,1,2])
        with self.assertRaises(ValueError): route([.8],[np.nan])

    def test_end_to_end_counts_include_gate_misses(self):
        y=np.array([0,1,2,2,2])
        pred=route([.9,.9,.1,.9,.9],[.9,.1,np.nan,.1,.9])
        m=evaluate(y,pred)
        self.assertEqual(m['pathological_tp'],1)
        self.assertEqual(m['pathological_fn'],2)
        self.assertEqual(m['pathological_fp'],1)
        self.assertAlmostEqual(m['pathological_recall'],1/3)
