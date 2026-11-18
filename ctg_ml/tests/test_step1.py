import unittest
from unittest.mock import mock_open, patch
import numpy as np
from ctg.data import annotation_votes
from ctg.step1 import step1_bounds, training_additions


class Step1Tests(unittest.TestCase):
    def test_bounds_nonoverlap_and_incomplete(self):
        self.assertEqual(step1_bounds(18000, 14400)[:2], (0, 7200))
        self.assertEqual(step1_bounds(21600, 18000)[:2], (3600, 10800))
        with self.assertRaises(ValueError):
            step1_bounds(16000, 14399)
        self.assertEqual(step1_bounds(14400, -1), (0,7200,'record_end_no_stage2'))

    def test_each_step_uses_own_label_with_same_dedup(self):
        text = 'rec_id,expert_id,eval_step1,eval_step2,eval_step3,eval_step4\n1001,1,1,3,2,1\n1001,1,2,1,2,1\n'
        with patch('builtins.open', mock_open(read_data=text)):
            path = 'synthetic_votes.csv'
            self.assertEqual(annotation_votes(path, step=1)[1001][1], 1)
            self.assertEqual(annotation_votes(path)[1001][3], 1)
            self.assertEqual(annotation_votes(path, repeat_policy='last', step=1)[1001][2], 1)
            with self.assertRaises(ValueError):
                annotation_votes(path, step=4)

    def test_only_training_records_are_added(self):
        ids = np.array([1,2,3,4])
        fold = {'train':[1,4], 'validation':[2], 'test':[3]}
        np.testing.assert_array_equal(ids[training_additions(ids, fold)], [1,4])
        with self.assertRaises(ValueError):
            training_additions(ids, {'train':[1,2], 'validation':[2], 'test':[3,4]})
