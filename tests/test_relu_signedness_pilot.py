"""Signed placement equivalence and unsigned-hook coverage controls."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import get_model
from quantize_eval import SymmetricAffineQuantizer
from relu_signedness_pilot import RELU_MAP, ReluPlacementWrapper, UnsignedReluQuantizer


class ReluSignednessTests(unittest.TestCase):
    def test_unsigned_uses_all_sixteen_nonnegative_levels(self):
        q = UnsignedReluQuantizer(15.)
        values = torch.arange(16, dtype=torch.float32)
        self.assertTrue(torch.equal(q.quantize_dequantize(values), values))
        self.assertEqual((q.qmin, q.qmax), (0, 15))
        self.assertEqual(float(q.quantize_dequantize(torch.tensor(20.))), 15.)

    def test_signed_quantization_commutes_with_relu(self):
        q = SymmetricAffineQuantizer(bits=4)
        q.scale = .3
        values = torch.linspace(-5, 5, 1001)
        torch.testing.assert_close(torch.relu(q.quantize_dequantize(values)),
                                   q.quantize_dequantize(torch.relu(values)), rtol=0, atol=0)

    def test_full_network_equivalence_and_signed_final_head(self):
        torch.manual_seed(17)
        base = get_model("cnn").eval()
        ranges = {name: {"scale": .31} for name in (*RELU_MAP, "classifier.3")}
        pre = ReluPlacementWrapper(base, ranges, "signed_pre_relu").eval()
        post = ReluPlacementWrapper(base, ranges, "signed_post_relu").eval()
        unsigned = ReluPlacementWrapper(base, ranges, "unsigned_post_relu").eval()
        x, rr = torch.randn(5, 198), torch.randn(5, 2)
        with torch.inference_mode():
            torch.testing.assert_close(pre(x, rr), post(x, rr), rtol=0, atol=0)
        for source, destination in RELU_MAP.items():
            self.assertIsInstance(dict(unsigned.model.named_modules())[destination], torch.nn.ReLU)
            self.assertEqual(unsigned.act_quantizers[destination].qmin, 0)
            self.assertAlmostEqual(unsigned.placement[source]["upper_bound"], pre.placement[source]["upper_bound"])
        self.assertEqual(unsigned.act_quantizers["classifier.3"].qmin, -7)
        for key, value in pre.model.state_dict().items():
            torch.testing.assert_close(value, unsigned.model.state_dict()[key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
