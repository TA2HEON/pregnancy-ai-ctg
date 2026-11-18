import unittest
import numpy as np

from ctg.temporal_features import event_features, temporal_features, trailing_reference
from evaluate_temporal import threshold_at_fpr


def signal():
    x = np.zeros((4, 7200), np.float32)
    x[1] = .1
    x[2:] = 1
    return x


class TemporalTests(unittest.TestCase):
    def test_recovery_and_missing_are_distinct(self):
        x = signal()
        x[0, 600*4:630*4] = -.6
        f = event_features(x)
        self.assertEqual(f['event_count_proxy'], 1)
        self.assertEqual(f['event_max_seconds_proxy'], 30)
        self.assertEqual(f['event_recovered_count_proxy'], 1)
        self.assertEqual(f['event_censored_count_proxy'], 0)
        x[2, 630*4:631*4] = 0
        f = event_features(x)
        self.assertEqual(f['event_recovered_count_proxy'], 0)
        self.assertEqual(f['event_censored_count_proxy'], 1)

    def test_gap_does_not_join_two_short_dips(self):
        x = signal()
        x[0, 600*4:621*4] = -.6
        x[2, 610*4:611*4] = 0
        self.assertEqual(event_features(x)['event_count_proxy'], 0)

    def test_reference_does_not_use_future(self):
        fhr = np.full(1800, 140.)
        before = trailing_reference(fhr, np.ones(1800, bool))
        fhr[1000:] = 90
        after = trailing_reference(fhr, np.ones(1800, bool))
        np.testing.assert_array_equal(before[:1001], after[:1001])

    def test_temporal_direction_and_empty_signal(self):
        x = signal()
        x[0, -2400:] = -.4
        self.assertAlmostEqual(temporal_features(x)['last10_minus_first10_fhr_p50'], -20)
        x[2:] = 0
        f = event_features(x)
        self.assertEqual(f['event_count_proxy'], 0)
        self.assertEqual(f['event_reference_coverage'], 0)
        self.assertTrue(np.isnan(f['event_mean_recovery_seconds_proxy']))

    def test_threshold_ties_never_exceed_cap_on_validation(self):
        y = np.array([0]*10+[2, 2])
        p = np.array([.1]*8+[.6, .6, .7, .8])
        threshold = threshold_at_fpr(y, p)
        self.assertEqual(threshold, .7)
        self.assertLessEqual(np.mean(p[y != 2] >= threshold), .1)


if __name__ == '__main__':
    unittest.main()
