"""Matched post-ReLU signed/unsigned A4 pilot with frozen numerical ranges.

Signed-before -> signed-after is an equivalence control at identical scales.
Unsigned-after changes the nonnegative code budget at the same upper bound;
the final Linear logits remain signed. No refitting or selection in this pilot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from models import get_model
from per_channel_ptq_pilot import PerChannelWeightWrapper, sha
from quantize_eval import SymmetricAffineQuantizer, compute_metrics

RELU_MAP = {
    "stage1.0": "stage1.2",
    "stage2.0": "stage2.2",
    "stage3.0": "stage3.2",
    "rr_fc.0": "rr_fc.1",
    "classifier.0": "classifier.1",
}
ARMS = ("FP32", "signed_pre_relu", "signed_post_relu", "unsigned_post_relu")


class UnsignedReluQuantizer(SymmetricAffineQuantizer):
    def __init__(self, upper_bound):
        super().__init__(bits=4)
        self.qmin, self.qmax = 0, 15
        self.scale = max(float(upper_bound) / self.qmax, 1e-8)


class ReluPlacementWrapper(PerChannelWeightWrapper):
    def __init__(self, base_model, ranges, mode):
        if mode not in ARMS[1:]:
            raise ValueError(mode)
        super().__init__(base_model)
        assert set(ranges) == set(RELU_MAP) | {"classifier.3"}
        modules = dict(self.model.named_modules())
        self.placement = {}
        self.act_quantizers = {}
        for source, diagnostic in ranges.items():
            after_relu = source in RELU_MAP and mode != "signed_pre_relu"
            destination = RELU_MAP[source] if after_relu else source
            unsigned = after_relu and mode == "unsigned_post_relu"
            if after_relu:
                assert isinstance(modules[destination], torch.nn.ReLU)
            if unsigned:
                # Reuse the original positive representable bound, not a new
                # calibration range. This isolates code utilization/signedness.
                bound = 7 * diagnostic["scale"]
                assert bound >= 15e-8, "Scale floor would break the matched bound"
                quantizer = UnsignedReluQuantizer(bound)
            else:
                quantizer = SymmetricAffineQuantizer(bits=4)
                quantizer.scale = diagnostic["scale"]
            self.act_quantizers[destination] = quantizer
            self.placement[source] = {"hook": destination, "qmin": quantizer.qmin, "qmax": quantizer.qmax,
                                      "scale": quantizer.scale, "upper_bound": quantizer.qmax * quantizer.scale,
                                      "unsigned": unsigned}
        assert self.act_quantizers["classifier.3"].qmin == -7


def score(model, data, split, device):
    dataset = TensorDataset(torch.from_numpy(data[f"X_{split}"]), torch.from_numpy(data[f"rr_{split}"]))
    logits, probabilities = [], []
    model.eval()
    with torch.inference_mode():
        for x, rr in DataLoader(dataset, batch_size=256):
            z = model(x.to(device), rr.to(device))
            logits.append(z.cpu().numpy())
            probabilities.append(z.softmax(1).cpu().numpy())
    logits, probabilities = np.concatenate(logits), np.concatenate(probabilities)
    predictions = logits.argmax(1)
    return compute_metrics(data[f"y_{split}"], predictions, probabilities), predictions, probabilities, logits


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no silent CPU fallback")
    spec = json.loads(Path(args.protocol).read_text())
    assert sha(args.data) == spec["pilot_data_sha256"]
    assert sha(args.checkpoint) == spec["checkpoint_sha256"]
    assert sha(args.ranges) == spec["range_reference_sha256"]
    for relative, expected in spec["source_hashes"].items():
        assert sha(Path(__file__).resolve().parents[1] / relative) == expected
    reference = json.loads(Path(args.ranges).read_text())
    assert reference["selected_policy"] == "mse"
    ranges = reference["candidates"]["mse"]["ranges"]
    data = dict(np.load(args.data, allow_pickle=False))
    base = get_model("cnn").eval()
    base.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    result = {"complete": False, "protocol_sha256": sha(args.protocol),
              "range_reference_sha256": sha(args.ranges), "checkpoint_sha256": sha(args.checkpoint),
              "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "versions": {"torch": torch.__version__, "numpy": np.__version__},
              "arms": {}, "equivalence": {}}
    arrays = {}
    started = time.monotonic()
    for name in ARMS:
        if name == "FP32":
            model = get_model("cnn").eval()
            model.load_state_dict(base.state_dict())
            details = {}
        else:
            model = ReluPlacementWrapper(base, ranges, name)
            details = {"placement": model.placement}
        model = model.to(device).eval()
        for split in ("val", "test"):
            metrics, predictions, probabilities, logits = score(model, data, split, device)
            details[split] = metrics
            for key, value in (("predictions", predictions), ("scores", probabilities), ("logits", logits)):
                arrays[f"{split}_{name}_{key}"] = value
            print(name, split, "V AP", round(metrics["class_v_pr_auc"] * 100, 3),
                  "V recall", round(metrics["sensitivity"]["V"] * 100, 3),
                  "V precision", round(metrics["precision"]["V"] * 100, 3), flush=True)
        result["arms"][name] = details
    for split in ("val", "test"):
        pre = arrays[f"{split}_signed_pre_relu_logits"]
        post = arrays[f"{split}_signed_post_relu_logits"]
        result["equivalence"][split] = {"max_abs_logit_difference": float(np.max(np.abs(pre - post))),
                                        "exact_logits": bool(np.array_equal(pre, post)),
                                        "exact_predictions": bool(np.array_equal(pre.argmax(1), post.argmax(1)))}
        assert result["equivalence"][split]["exact_logits"], "Signed placement control must be equivalent"
        arrays[f"{split}_labels"] = data[f"y_{split}"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    score_path = output.with_suffix(".npz")
    np.savez_compressed(score_path, **arrays)
    result.update(complete=True, elapsed_seconds=time.monotonic() - started,
                  score_file_sha256=sha(score_path))
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("RELU PILOT COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "checkpoint", "protocol", "ranges", "output"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(parser.parse_args())
