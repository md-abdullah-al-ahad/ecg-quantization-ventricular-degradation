"""CNN seed-42 pilot: change weight granularity, retain existing PTQ rules.

Uses a prepared NPZ with the fixed calibration sample and original validation
and test partitions. No training, threshold search, or checkpoint selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from models import get_model
from quantization_contract import QUANTIZED_WEIGHT_MODULES, fold_batchnorm1d
from quantize_eval import QuantizedModelWrapper, SymmetricAffineQuantizer, compute_metrics


class PerOutputChannelQuantizer(SymmetricAffineQuantizer):
    """Signed narrow-range max quantization along weight output axis 0."""

    def calibrate(self, tensor):
        if tensor.ndim < 2:
            raise ValueError("Per-output-channel quantization requires Conv/Linear weights")
        axes = tuple(range(1, tensor.ndim))
        self.scale = (tensor.detach().abs().amax(dim=axes, keepdim=True) / self.qmax).clamp_min(1e-8)


class PerChannelWeightWrapper(QuantizedModelWrapper):
    """Reuse activation observer/placement, quantize fresh folded weights by row.

    Replacing weights from a fresh FP32 fold is essential: never per-channel
    quantize weights already rounded by the parent's per-tensor constructor.
    """

    def __init__(self, base_model):
        super().__init__(base_model, weight_bits=4, activation_bits=4, percentile=100.0)
        original, pairs = fold_batchnorm1d(base_model)
        assert pairs == self.folded_batch_norms
        destination = dict(self.model.named_modules())
        for name, module in original.named_modules():
            if isinstance(module, QUANTIZED_WEIGHT_MODULES):
                quantizer = PerOutputChannelQuantizer(bits=4)
                quantizer.calibrate(module.weight)
                with torch.no_grad():
                    destination[name].weight.copy_(quantizer.quantize_dequantize(module.weight))
                self.weight_quantizers[f"{name}.weight"] = quantizer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def infer(model, data, split, device):
    loader = DataLoader(TensorDataset(torch.from_numpy(data[f"X_{split}"]),
                                    torch.from_numpy(data[f"rr_{split}"])), batch_size=256)
    predictions, probabilities = [], []
    model.eval()
    with torch.inference_mode():
        for x, rr in loader:
            logits = model(x.to(device), rr.to(device))
            predictions.append(logits.argmax(1).cpu().numpy())
            probabilities.append(logits.softmax(1).cpu().numpy())
    return compute_metrics(data[f"y_{split}"], np.concatenate(predictions), np.concatenate(probabilities))


def quantizer_metadata(wrapper, base_model):
    original, _ = fold_batchnorm1d(base_model)
    original_modules = dict(original.named_modules())
    weights = {}
    for name, module in wrapper.model.named_modules():
        if not isinstance(module, QUANTIZED_WEIGHT_MODULES):
            continue
        quantizer = wrapper.weight_quantizers[f"{name}.weight"]
        scales = torch.as_tensor(quantizer.scale).detach().cpu()
        reference = original_modules[name].weight.detach().cpu()
        actual = module.weight.detach().cpu()
        weights[name] = {"shape": list(actual.shape), "scales": scales.flatten().tolist(),
                         "scale_shape": list(scales.shape), "scale_count": scales.numel(),
                         "mse": float(torch.mean((actual - reference).square()))}
    return {"weights": weights, "activation_scales": {name: float(q.scale) for name, q in wrapper.act_quantizers.items()},
            "weight_scale_count": sum(v["scale_count"] for v in weights.values()),
            "folded_batch_norms": wrapper.folded_batch_norms}


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU available; refusing silent CPU fallback")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    data = dict(np.load(args.data, allow_pickle=False))
    protocol = json.loads(Path(args.protocol).read_text())
    assert sha(args.checkpoint) == protocol["checkpoint_sha256"]
    assert sha(args.data) == protocol["pilot_data_sha256"]
    for relative, expected in protocol["source_hashes"].items():
        assert sha(Path(__file__).resolve().parents[1] / relative) == expected, relative
    assert len(data["calibration_indices"]) == 500
    base = get_model("cnn").eval()
    base.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    result = {"complete": False, "protocol_sha256": sha(args.protocol),
              "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()},
              "checkpoint_sha256": sha(args.checkpoint), "data_sha256": sha(args.data),
              "calibration_indices": data["calibration_indices"].tolist(),
              "calibration_counts": np.bincount(data["y_calibration"], minlength=5).tolist(), "arms": {}}
    started = time.monotonic()
    for name in ("FP32", "W4A4_per_tensor", "W4A4_per_channel"):
        if name == "FP32":
            model = get_model("cnn").eval()
            model.load_state_dict(base.state_dict())
        elif name == "W4A4_per_tensor":
            model = QuantizedModelWrapper(base, weight_bits=4, activation_bits=4, percentile=100.0)
        else:
            model = PerChannelWeightWrapper(base)
        model = model.to(device).eval()
        arm = {}
        if name != "FP32":
            model.record_activations(torch.from_numpy(data["X_calibration"]).to(device),
                                     torch.from_numpy(data["rr_calibration"]).to(device))
            model.finalize_calibration()
            arm["quantization"] = quantizer_metadata(model, base)
        for split in ("val", "test"):
            arm[split] = infer(model, data, split, device)
            m = arm[split]
            print(name, split, "accuracy", round(m["accuracy"] * 100, 3),
                  "V recall", round(m["sensitivity"]["V"] * 100, 3),
                  "V precision", round(m["precision"]["V"] * 100, 3),
                  "V AP", round(m["class_v_pr_auc"] * 100, 3), flush=True)
        result["arms"][name] = arm
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    result.update(complete=True, elapsed_seconds=time.monotonic() - started)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print("PILOT COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(parser.parse_args())
