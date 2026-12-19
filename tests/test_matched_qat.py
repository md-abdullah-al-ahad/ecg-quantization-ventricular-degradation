"""Check the numerical contract, gradients, and reloadable inference topology."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from matched_qat import ClippedSTE, FakeWeight, MatchedModel, checkpoint_key, train_arm
from models import get_model
from ptq_confirmation import build_model


class MatchedQATTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(51)

    def test_clipped_ste_forward_grid_and_backward_saturation(self):
        x = torch.tensor([-3., -1., -.3, .3, 1., 3.], requires_grad=True)
        output = ClippedSTE.apply(x, torch.tensor(.25), -7, 7)
        self.assertTrue(torch.equal(output, torch.tensor([-1.75, -1., -.25, .25, 1., 1.75])))
        output.sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.tensor([0., 1., 1., 1., 1., 0.])))

    def test_real_checkpoint_ptq_equivalence_gradients_and_materialization(self):
        development = json.loads((ROOT / "results/ptq_confirmation/development.json").read_text())
        policies = json.loads((ROOT / "results/ptq_confirmation/selection.json").read_text())["architectures"]
        for architecture in ("cnn", "tcn", "transformer"):
            with self.subTest(architecture=architecture):
                base = get_model(architecture).eval()
                base.load_state_dict(torch.load(ROOT / f"checkpoints/{architecture}_fp32_best.pth", weights_only=True))
                prior, policy = development[architecture]["42"], policies[architecture]["selected_overall"]
                ranges = prior["candidates"]["mse" if policy == "unsigned_mse" else policy]["ranges"]
                qat = MatchedModel(base, ranges, policy).eval()
                reference = build_model(base, policy, prior, "cpu")
                x, rr = torch.randn(8, 198), torch.randn(8, 2)
                self.assertTrue(torch.equal(qat(x, rr), reference(x, rr)))
                self.assertFalse(any(isinstance(m, nn.BatchNorm1d) for m in qat.modules()))
                initial_scales = [q.scale.clone() for q in qat.activations]
                optimizer = torch.optim.Adam(qat.parameters(), lr=2e-4)
                qat.train()
                nn.functional.cross_entropy(qat(x, rr), torch.arange(8) % 5).backward()
                weights = [m.operation.weight for m in qat.modules() if isinstance(m, FakeWeight)]
                self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all() for w in weights))
                self.assertTrue(any(torch.count_nonzero(w.grad) for w in weights))
                optimizer.step()
                self.assertTrue(all(torch.equal(s, q.scale) for s, q in zip(initial_scales, qat.activations)))
                qat.eval()
                materialized = qat.materialize()
                self.assertFalse(any(isinstance(m, FakeWeight) for m in materialized.modules()))
                self.assertTrue(torch.equal(qat(x, rr), materialized(x, rr)))
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "best.pth"
                    torch.save(qat.state_dict(), path)
                    restored = MatchedModel(base, ranges, policy).eval()
                    restored.load_state_dict(torch.load(path, weights_only=True))
                    self.assertTrue(torch.equal(qat(x, rr), restored(x, rr)))
                fp32 = MatchedModel(base, ranges, policy, quantized=False).eval()
                self.assertEqual(len(fp32.activations), 0)
                torch.testing.assert_close(fp32(x, rr), base(x, rr), atol=2e-5, rtol=2e-5)

    def test_validation_selection_includes_epoch_zero_and_ignores_other_fields(self):
        def metric(ap, f1=.4, macro=.2):
            return {"class_v_pr_auc": ap, "f1": {"V": f1}, "macro_f1": macro, "test_ap": 1-ap}
        history = [metric(.8), metric(.7), metric(.6)]
        self.assertEqual(max(range(len(history)), key=lambda e: checkpoint_key(history[e])), 0)
        history = [metric(.8, .3), metric(.8, .4)]
        self.assertEqual(max(range(len(history)), key=lambda e: checkpoint_key(history[e])), 1)

    def test_training_smoke_persists_selected_state_and_validation_scores(self):
        base = get_model("cnn").eval()
        model = MatchedModel(base, {}, "mse", quantized=False)
        x, rr, y = torch.randn(20, 198), torch.randn(20, 2), torch.arange(20) % 5
        train = {"X_train": x, "rr_train": rr, "y_train": y}
        validation = {"X_val": x.numpy(), "rr_val": rr.numpy(), "y_val": y.numpy()}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "fits/cnn_42/fp32_finetune"
            result = train_arm(model, "fp32_finetune", 42, train, validation,
                               {"epochs": 1, "batch_size": 8, "learning_rate": 2e-4},
                               output, "cpu", {"architecture": "synthetic_cnn", "seed": 42})
            self.assertEqual(len(result["history"]), 2)
            best = max(range(2), key=lambda e: checkpoint_key(result["history"][e]["validation"]))
            self.assertEqual(result["best_epoch"], best)
            self.assertTrue((Path(tmp) / result["checkpoint"]).exists())
            with np.load(Path(tmp) / result["validation_score_path"]) as saved:
                self.assertEqual(saved["scores"].shape, (20, 5))


if __name__ == "__main__":
    unittest.main()
