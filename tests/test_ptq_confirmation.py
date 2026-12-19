"""Coverage and cross-seed selection checks for the confirmation study."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import get_model
from per_channel_ptq_pilot import PerChannelWeightWrapper
from ptq_confirmation import policy_names, selection_summary
from quantization_contract import QUANTIZED_WEIGHT_MODULES


class ConfirmationTests(unittest.TestCase):
    def test_unsigned_policy_is_only_offered_for_the_matched_cnn_graph(self):
        self.assertIn("unsigned_mse", policy_names("cnn"))
        self.assertNotIn("unsigned_mse", policy_names("tcn"))
        self.assertNotIn("unsigned_mse", policy_names("transformer"))

    def test_selection_uses_architecture_mean_not_best_seed_or_test(self):
        def metric(ap):
            return {"validation": {"class_v_pr_auc": ap, "f1": {"V": .4}, "macro_f1": .3}, "test": {"class_v_pr_auc": 1-ap}}
        runs = {"42": {"candidates": {"max": metric(.99), "mse": metric(.7)}},
                "43": {"candidates": {"max": metric(.1), "mse": metric(.7)}}}
        winner, summary = selection_summary(runs, ("max", "mse"))
        self.assertEqual(winner, "mse")
        self.assertAlmostEqual(summary["max"]["v_ap"]["mean"], .545)
        for run in runs.values():
            run["candidates"]["max"]["test"]["class_v_pr_auc"] = 1.
        self.assertEqual(selection_summary(runs, ("max", "mse"))[0], "mse")

    def test_per_channel_weight_axes_cover_all_three_architectures(self):
        for architecture in ("cnn", "tcn", "transformer"):
            with self.subTest(architecture=architecture):
                torch.manual_seed(21)
                wrapped = PerChannelWeightWrapper(get_model(architecture).eval())
                for name, module in wrapped.model.named_modules():
                    if isinstance(module, QUANTIZED_WEIGHT_MODULES):
                        scales = wrapped.weight_quantizers[f"{name}.weight"].scale
                        self.assertEqual(scales.shape[0], module.weight.shape[0])
                        self.assertEqual(scales.numel(), module.weight.shape[0])


if __name__ == "__main__":
    unittest.main()
