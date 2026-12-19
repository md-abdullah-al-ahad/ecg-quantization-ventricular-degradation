"""Quantization accounting and isolated, reversible precision interventions."""
from pathlib import Path
import json
import sys
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantization_mechanisms import DiagnosticModel, STAT_NAMES, build_diagnostic, quantize_and_measure


class MechanismTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_signed_boundary_occupancy_is_distinct_from_actual_clamping(self):
        x = torch.tensor([[-8., -7.2, -7., -.4, 0., .4, 7., 7.2, 8.]])
        reconstructed, values = quantize_and_measure(x, {"scale": 1., "qmin": -7, "qmax": 7})
        stats = dict(zip(STAT_NAMES, values[0].tolist()))
        self.assertAlmostEqual(stats["outside_range_fraction"], 4/9, places=6)
        self.assertAlmostEqual(stats["rounded_overflow_fraction"], 2/9, places=6)
        self.assertAlmostEqual(stats["edge_code_fraction"], 6/9, places=6)
        self.assertAlmostEqual(stats["new_zero_fraction"], 2/9, places=6)
        self.assertTrue(torch.equal(reconstructed, torch.tensor([[-7., -7., -7., 0., 0., 0., 7., 7., 7.]])))

    def test_unsigned_relu_zeros_are_not_counted_as_clamping(self):
        x = torch.tensor([[0., .1, 15., 15.4, 15.6, 20.]])
        _, values = quantize_and_measure(x, {"scale": 1., "qmin": 0, "qmax": 15})
        stats = dict(zip(STAT_NAMES, values[0].tolist()))
        self.assertAlmostEqual(stats["edge_code_fraction"], 1.)
        self.assertAlmostEqual(stats["outside_range_fraction"], 3/6, places=6)
        self.assertAlmostEqual(stats["rounded_overflow_fraction"], 2/6, places=6)
        self.assertAlmostEqual(stats["zero_code_fraction"], 2/6, places=6)
        self.assertAlmostEqual(stats["new_zero_fraction"] / stats["nonzero_input_fraction"], 1/5, places=6)

    def test_observers_match_real_saved_models_and_contexts_restore_after_errors(self):
        prior = ROOT / "results/ptq_confirmation"
        read = lambda p: json.loads(p.read_text())
        spec, development = read(prior / "protocol.json"), read(prior / "development.json")
        selection = read(prior / "selection.json")["architectures"]
        qat_dev = read(ROOT / "results/matched_qat/development.json")
        qat_eval = read(ROOT / "results/matched_qat/evaluation.json")
        for arch in ("cnn", "tcn", "transformer"):
            for variant in ("legacy", "selected_ptq", "qat"):
                with self.subTest(architecture=arch, variant=variant):
                    model, reference = build_diagnostic(ROOT, spec, development, selection, qat_dev, qat_eval, arch, 42, variant)
                    torch.manual_seed(34)
                    x, rr = torch.randn(5, 198), torch.randn(5, 2)
                    with torch.inference_mode():
                        expected = reference(x, rr)
                        self.assertTrue(torch.equal(model(x, rr), expected))
                        model.start_collection(True)
                        self.assertTrue(torch.equal(model(x, rr), expected))
                        self.assertTrue(all(len(v) == 1 and v[0].shape == (5, len(STAT_NAMES)) for v in model.records.values()))
                        model.start_collection(False)
                        source = model.specifications[0]["source"]
                        modules = dict(model.network.named_modules())
                        original = {n: p.detach().clone() for n, p in model.network.named_parameters()}
                        for kind in ("activation", "weight", "both"):
                            with self.assertRaisesRegex(RuntimeError, "intentional"):
                                with model.restore([source], kind):
                                    self.assertEqual(source in model.disabled, kind in ("activation", "both"))
                                    if kind in ("weight", "both"):
                                        self.assertTrue(torch.equal(modules[source].weight, model.shadow_weights[source]))
                                    for name, parameter in model.network.named_parameters():
                                        if name != source + ".weight":
                                            self.assertTrue(torch.equal(parameter, original[name]))
                                    raise RuntimeError("intentional")
                            self.assertFalse(model.disabled)
                            self.assertTrue(all(torch.equal(p, original[n]) for n, p in model.network.named_parameters()))
                            self.assertTrue(torch.equal(model(x, rr), expected))


if __name__ == "__main__":
    unittest.main()
