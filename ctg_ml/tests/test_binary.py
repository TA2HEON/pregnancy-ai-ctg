import unittest
from evaluate_binary import evaluate


class BinaryTests(unittest.TestCase):
    def test_positive_class_and_threshold(self):
        m=evaluate([0,0,1,1],[.1,.5,.4,.9])
        self.assertEqual(m['confusion_matrix_true_rows_pred_columns'],[[1,1],[1,1]])
        self.assertEqual(m['review_recall'],.5)
        self.assertEqual(m['normal_fpr'],.5)

    def test_no_predicted_positive(self):
        m=evaluate([0,1],[.1,.2])
        self.assertEqual(m['review_precision'],0)
        self.assertEqual(m['normal_specificity'],1)
