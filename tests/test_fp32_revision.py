"""Leakage and objective checks for the FP32 revision experiment."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fp32_revision as study
from train import evaluate


class DevelopmentAccessTests(unittest.TestCase):
    def test_preparation_never_reads_test_arrays(self):
        real_load = np.load
        has_real_data = study.DATA.exists()

        class DevelopmentOnlyArchive:
            def __enter__(self):
                if has_real_data:
                    self.archive = real_load(study.DATA, allow_pickle=False)
                else:
                    n_tr = len(study.TRAIN_RECORDS)
                    n_va = len(study.VAL_RECORDS)
                    self.archive = {
                        "X_train": np.zeros((n_tr, 198), dtype=np.float32),
                        "rr_train": np.zeros((n_tr, 2), dtype=np.float32),
                        "y_train": np.zeros(n_tr, dtype=np.int64),
                        "record_ids_train": np.array(study.TRAIN_RECORDS),
                        "X_val": np.zeros((n_va, 198), dtype=np.float32),
                        "rr_val": np.zeros((n_va, 2), dtype=np.float32),
                        "y_val": np.zeros(n_va, dtype=np.int64),
                        "record_ids_val": np.array(study.VAL_RECORDS),
                    }
                return self

            def __getitem__(self, key):
                if key.endswith("_test"):
                    raise AssertionError(f"Forbidden test access: {key}")
                return self.archive[key]

            def __exit__(self, *args):
                if has_real_data:
                    self.archive.close()

        with patch.object(study.np, "load", return_value=DevelopmentOnlyArchive()):
            data = study.development_data()
        if has_real_data:
            self.assertEqual(len(data["y_train"]), 71004)
            self.assertEqual(len(data["y_val"]), 10451)
        self.assertEqual(set(data["record_ids_val"]), {"111", "200", "213", "222"})
        self.assertTrue({"109", "201", "202"} <= set(data["record_ids_train"]))


class LossAggregationTests(unittest.TestCase):
    def test_weighted_validation_loss_is_invariant_to_batching(self):
        class FixedModel(torch.nn.Module):
            def forward(self, x, rr):
                return x

        logits = torch.tensor([[4., 0., 0., 0., 0.], [0., 0., 0., 4., 0.],
                               [3., 0., 0., 0., 0.], [0., 0., 4., 0., 0.],
                               [0., 4., 0., 0., 0.]])
        y = torch.tensor([0, 3, 3, 2, 1])
        weights = torch.tensor([0.5, 4., 1.7, 5., 5.])
        expected = float(torch.nn.functional.cross_entropy(logits, y, weight=weights))
        dataset = TensorDataset(logits, torch.zeros(5, 2), y)
        for batch_size in (1, 2, 3, 5):
            metrics = evaluate(FixedModel(), DataLoader(dataset, batch_size=batch_size),
                               torch.nn.CrossEntropyLoss(weight=weights), torch.device("cpu"))
            self.assertAlmostEqual(metrics["loss"], expected, places=6)


if __name__ == "__main__":
    unittest.main()
