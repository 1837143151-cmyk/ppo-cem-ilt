import unittest
import numpy as np
import torch
from ilt.cem import combine, diverse_elite_indices, binary_mask_key
from ilt.matched import prefix

SCALES = dict(l2=1, epe=1, pvband=1)


class Search(unittest.TestCase):
    def test_mask_cache(self):
        a = torch.zeros(8, 8)
        b = a.clone()
        b[0, 1] = 1
        self.assertNotEqual(binary_mask_key(a), binary_mask_key(b))
        self.assertEqual(binary_mask_key(a), binary_mask_key(a.byte()))

    def test_feasible_elites(self):
        ranks = [(False, 0), (False, 1), (False, 2), (True, 0)]
        self.assertEqual(
            diverse_elite_indices(range(4), ranks, ["a", "a", "b", "c"], 3), [0, 2, 1]
        )

    def test_selection(self):
        initial = dict(l2=5, epe=0, pvband=40)

        def row(loss, pv, hit=False):
            return dict(cache_hit=hit, metrics=dict(l2=loss, epe=0, pvband=pv))

        history = [row(5, 40, True), row(0, 42), row(1, 41), row(0, 40)]
        self.assertEqual(prefix(initial, history, 1, SCALES), initial)
        self.assertEqual(prefix(initial, history, 2, SCALES)["l2"], 1)
        with self.assertRaises(ValueError):
            prefix(initial, history, 4, SCALES)

    def test_adaptive_donors(self):
        donors = [
            (torch.ones(4, 4), np.array([[0, 0, 5]] * 4)),
            (torch.zeros(4, 4), np.array([[1, 0, 1]] * 4)),
        ]
        for cap, expected in [(20, 16), (4, 0), (3, 0)]:
            mask, _ = combine(donors, cap, SCALES, "balanced", None, tiles=2)
            self.assertEqual(int(mask.sum()), expected)
