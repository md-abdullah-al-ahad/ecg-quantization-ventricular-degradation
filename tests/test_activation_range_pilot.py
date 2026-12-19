"""Checks for calibration reconstruction error and validation-only selection."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from activation_range_pilot import fit_range, choose


class ActivationRangeTests(unittest.TestCase):
    def test_mse_can_clip_rare_outlier_and_preserves_max_as_candidate(self):
        values = torch.cat([torch.tensor([-1., 0., 1.]).repeat(1000), torch.tensor([10.])])
        policy = {"method": "mse", "ratios": [.1, .2, .5, 1.]}
        quantizer, diagnostic = fit_range(values, policy, torch.device("cpu"))
        _, max_diagnostic = fit_range(values, {"method": "max"}, torch.device("cpu"))
        self.assertLessEqual(diagnostic["reconstruction_mse"], max_diagnostic["reconstruction_mse"])
        self.assertLess(diagnostic["threshold"], 10.)
        self.assertGreater(diagnostic["rounded_overflow_fraction"], 0.)
        self.assertEqual(quantizer.qmax, 7)

    def test_endpoint_occupancy_is_not_clipping(self):
        _, diagnostic = fit_range(torch.tensor([-7., 0., 7.]), {"method": "max"}, torch.device("cpu"))
        self.assertEqual(diagnostic["outside_representable_range_fraction"], 0.)
        self.assertEqual(diagnostic["rounded_overflow_fraction"], 0.)

    def test_selection_cannot_use_test_metrics(self):
        def item(ap, test_ap):
            return {"validation": {"class_v_pr_auc": ap, "f1": {"V": .2}, "macro_f1": .2}, "test": {"class_v_pr_auc": test_ap}}
        candidates = {"max": item(.6, .1), "mse": item(.5, .99)}
        self.assertEqual(choose(candidates), "max")
        candidates["max"]["test"]["class_v_pr_auc"] = 0.
        self.assertEqual(choose(candidates), "max")


if __name__ == "__main__":
    unittest.main()
