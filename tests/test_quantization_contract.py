"""Regression tests for the evaluator/exporter precision contract."""

import os
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from export_c_model import (  # noqa: E402
    export_model_to_c,
    pack_int4_weights,
    quantize_symmetric,
    unpack_int4_weights,
)
from models import get_model  # noqa: E402
from quantization_contract import (  # noqa: E402
    PRECISION_CONFIGS,
    fold_batchnorm1d,
    quantized_weight_names,
)
from quantize_eval import (  # noqa: E402
    PRIMARY_CALIBRATION_STRATEGIES,
    QuantizedModelWrapper,
    build_calibration_dataset,
    compute_metrics,
)
from training_seed_audit import METRICS, REGIMES, aggregate_seed_metrics  # noqa: E402


class QuantizationContractTests(unittest.TestCase):
    def test_precision_definitions_are_decoupled(self):
        self.assertEqual(PRECISION_CONFIGS["W8A8"], (8, 8))
        self.assertEqual(PRECISION_CONFIGS["W4A8"], (4, 8))
        self.assertEqual(PRECISION_CONFIGS["W4A4"], (4, 4))

    def test_stratified_is_primary_and_n_only_is_explicit_stress_key(self):
        self.assertEqual(
            PRIMARY_CALIBRATION_STRATEGIES,
            ("stratified", "n_only_stress"),
        )
        data = {
            "X_train": np.zeros((8, 198), dtype=np.float32),
            "rr_train": np.zeros((8, 2), dtype=np.float32),
            "y_train": np.array([0, 0, 0, 0, 0, 1, 2, 3]),
        }
        _, _, labels = build_calibration_dataset(
            data, "n_only_stress", num_samples=4, random_seed=42
        )
        self.assertTrue(np.all(labels == 0))
        with self.assertRaises(ValueError):
            build_calibration_dataset(data, "nomi" + "nal", num_samples=4)

    def test_batchnorm_folding_is_fp32_equivalent(self):
        torch.manual_seed(7)
        expected_pairs = {"cnn": 3, "tcn": 7, "transformer": 0}
        x = torch.randn(8, 198)
        rr = torch.randn(8, 2)
        for model_name, pair_count in expected_pairs.items():
            with self.subTest(model=model_name):
                model = get_model(model_name).eval()
                with torch.no_grad():
                    reference = model(x, rr)
                folded, pairs = fold_batchnorm1d(model)
                with torch.no_grad():
                    actual = folded(x, rr)
                self.assertEqual(len(pairs), pair_count)
                self.assertFalse(any(isinstance(m, nn.BatchNorm1d) for m in folded.modules()))
                torch.testing.assert_close(reference, actual, rtol=1e-5, atol=2e-6)

    def test_only_conv_and_linear_weights_are_low_bit(self):
        for model_name in ("cnn", "tcn", "transformer"):
            with self.subTest(model=model_name):
                wrapped = QuantizedModelWrapper(
                    get_model(model_name).eval(), weight_bits=4, activation_bits=8
                )
                allowed = quantized_weight_names(wrapped.model)
                self.assertEqual(set(wrapped.weight_quantizers), allowed)
                parameter_names = dict(wrapped.model.named_parameters())
                for name in allowed:
                    self.assertTrue(name.endswith(".weight"))
                    self.assertIn(name, parameter_names)
                forbidden = {
                    name for name in parameter_names
                    if name.endswith(".bias") or "ln" in name or "pos_embed" in name
                }
                self.assertTrue(forbidden.isdisjoint(wrapped.weight_quantizers))

    def test_int4_pack_round_trip_preserves_signed_values(self):
        values = np.array([-3.2, -1.1, 0.0, 0.8, 2.9], dtype=np.float32)
        packed, original_count, scale = pack_int4_weights(values)
        expected, _ = quantize_symmetric(values, bits=4, scale=scale)
        actual = unpack_int4_weights(packed, original_count)
        self.assertEqual(original_count, values.size)
        np.testing.assert_array_equal(actual, expected)

    def test_export_size_counts_every_stored_array_and_scale(self):
        for precision, weight_bits in (("W4A8", 4), ("W8A8", 8)):
            with self.subTest(precision=precision), tempfile.TemporaryDirectory() as directory:
                model = nn.Sequential(nn.Conv1d(1, 1, 3), nn.Linear(3, 2)).eval()
                wrapper = QuantizedModelWrapper(
                    model, weight_bits=weight_bits, activation_bits=8
                )
                # Reuse calibrated quantizers as scale metadata; no dataset is needed.
                wrapper.act_quantizers = dict(wrapper.weight_quantizers)
                with patch("export_c_model.FIRMWARE_DIR", directory), patch(
                    "export_c_model.prepare_ptq_export_model", return_value=wrapper
                ):
                    _, reported_bytes = export_model_to_c("cnn", precision)
                stem = f"cnn_{precision.lower()}_stratified"
                header = Path(directory, stem + "_weights.h").read_text()
                manifest = json.loads(Path(directory, stem + "_manifest.json").read_text())
                sizes = {"float": 4, "uint8_t": 1, "int8_t": 1}
                array_bytes = sum(
                    sizes[ctype] * int(count)
                    for ctype, count in re.findall(
                        r"static const (float|uint8_t|int8_t) \w+\[(\d+)\]", header
                    )
                )
                scalar_bytes = 4 * len(re.findall(r"static const float \w+ =", header))
                self.assertEqual(scalar_bytes, 8)
                self.assertEqual(reported_bytes, array_bytes + scalar_bytes)
                self.assertEqual(manifest["summary"]["weight_scale_bytes"], scalar_bytes)
                self.assertEqual(manifest["summary"]["serialized_model_bytes"], reported_bytes)

    def test_training_seed_aggregation_uses_sample_sd(self):
        per_seed = {
            "1": {regime: {metric: 0.1 for metric in METRICS} for regime in REGIMES},
            "2": {regime: {metric: 0.3 for metric in METRICS} for regime in REGIMES},
        }
        aggregate = aggregate_seed_metrics(per_seed)
        self.assertAlmostEqual(aggregate["FP32"]["accuracy"]["mean"], 0.2)
        self.assertAlmostEqual(
            aggregate["FP32"]["accuracy"]["sd"], np.std([0.1, 0.3], ddof=1)
        )

    def test_class_v_pr_auc_uses_scores_not_hard_labels(self):
        y_true = np.array([0, 2, 0, 2])
        y_pred = np.array([0, 0, 0, 0])
        scores = np.array([
            [0.8, 0.0, 0.2, 0.0, 0.0],
            [0.1, 0.0, 0.9, 0.0, 0.0],
            [0.9, 0.0, 0.1, 0.0, 0.0],
            [0.2, 0.0, 0.8, 0.0, 0.0],
        ])
        metrics = compute_metrics(y_true, y_pred, scores)
        self.assertEqual(metrics["sensitivity"]["V"], 0.0)
        self.assertEqual(metrics["class_v_pr_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
