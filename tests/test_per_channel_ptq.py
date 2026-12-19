"""Guard the weight-axis choice and fresh-FP32 quantization in the pilot."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import get_model
from per_channel_ptq_pilot import PerOutputChannelQuantizer, PerChannelWeightWrapper
from quantization_contract import fold_batchnorm1d, QUANTIZED_WEIGHT_MODULES


class PerChannelTests(unittest.TestCase):
    def test_small_output_channels_and_zero_channel(self):
        weights = torch.tensor([[7., -3.5], [.014, -.007], [0., 0.]])
        q = PerOutputChannelQuantizer(bits=4)
        q.calibrate(weights)
        actual = q.quantize_dequantize(weights)
        self.assertEqual(q.scale.shape, (3, 1))
        self.assertGreater(float(actual[1, 0]), 0)
        self.assertTrue(torch.equal(actual[2], torch.zeros(2)))
        self.assertTrue(torch.all((actual - weights).abs() <= q.scale / 2 + 1e-7))
        torch.testing.assert_close(q.scale[:2, 0], torch.tensor([1., .002]))

    def test_wrapper_quantizes_fresh_folded_weights_and_preserves_biases(self):
        torch.manual_seed(19)
        base = get_model("cnn").eval()
        snapshot = {k: v.clone() for k, v in base.state_dict().items()}
        folded, _ = fold_batchnorm1d(base)
        original = dict(folded.named_modules())
        wrapped = PerChannelWeightWrapper(base)
        for name, module in wrapped.model.named_modules():
            if isinstance(module, QUANTIZED_WEIGHT_MODULES):
                source = original[name]
                scale = source.weight.detach().abs().flatten(1).amax(1) / 7
                scale = scale.clamp_min(1e-8).reshape((-1,) + (1,) * (source.weight.ndim - 1))
                expected = (source.weight.detach() / scale).round().clamp(-7, 7) * scale
                torch.testing.assert_close(module.weight, expected, rtol=0, atol=0)
                if source.bias is not None:
                    torch.testing.assert_close(module.bias, source.bias, rtol=0, atol=0)
        for key, value in base.state_dict().items():
            torch.testing.assert_close(value, snapshot[key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
