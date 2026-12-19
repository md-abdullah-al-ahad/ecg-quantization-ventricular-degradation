"""Training-calibrated activation ranges; choose policy on validation before test.

Retains original CNN seed 42, per-channel W4 weights, and signed A4 output
placement. Calibration MSE uses no labels. CPU verification reuses GPU choice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from models import get_model
from per_channel_ptq_pilot import PerChannelWeightWrapper, sha
from quantize_eval import SymmetricAffineQuantizer, compute_metrics

POLICIES = {
    "max": {"method": "max"},
    "percentile_99": {"method": "percentile", "percentile": 99.0},
    "percentile_99_5": {"method": "percentile", "percentile": 99.5},
    "percentile_99_9": {"method": "percentile", "percentile": 99.9},
    "percentile_99_99": {"method": "percentile", "percentile": 99.99},
    "mse": {"method": "mse", "ratios": [round(0.2 + i * 0.01, 2) for i in range(81)]},
}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2) + "\n")
    temporary.replace(path)


def fit_range(tensor, policy, device):
    values = tensor.detach().flatten()
    maximum = float(values.abs().max())
    method = policy["method"]
    search = []
    if method == "max":
        threshold = maximum
    elif method == "percentile":
        threshold = float(torch.quantile(values.abs(), policy["percentile"] / 100, interpolation="linear"))
    elif method == "mse":
        candidates = []
        work = values.to(device)
        with torch.inference_mode():
            for ratio in policy["ratios"]:
                bound = maximum * ratio
                scale = max(bound / 7, 1e-8)
                reconstructed = torch.clamp(torch.round(work / scale), -7, 7) * scale
                error = float((work - reconstructed).square().mean())
                search.append({"max_ratio": ratio, "threshold": bound, "mse": error})
                # Prefer the wider range for exact reconstruction-error ties.
                candidates.append((error, -bound, bound))
        threshold = min(candidates)[2]
    else:
        raise ValueError(method)
    quantizer = SymmetricAffineQuantizer(bits=4)
    quantizer.scale = max(threshold / 7, 1e-8)
    represented_bound = 7 * quantizer.scale
    with torch.inference_mode():
        reconstructed = quantizer.quantize_dequantize(values)
        rounded = torch.round(values / quantizer.scale)
        diagnostics = {"threshold": represented_bound, "scale": quantizer.scale,
                       "calibration_max_abs": maximum,
                       "reconstruction_mse": float((reconstructed - values).square().mean()),
                       "outside_representable_range_fraction": float((values.abs() > represented_bound).float().mean()),
                       "rounded_overflow_fraction": float((rounded.abs() > 7).float().mean()),
                       "search": search}
    return quantizer, diagnostics


def fit_policy(records, policy, device):
    quantizers, diagnostics = {}, {}
    for name, values in records.items():
        quantizers[name], diagnostics[name] = fit_range(values, policy, device)
    return quantizers, diagnostics


def score(model, data, split, device):
    dataset = TensorDataset(torch.from_numpy(data[f"X_{split}"]), torch.from_numpy(data[f"rr_{split}"]))
    predictions, scores = [], []
    model.eval()
    with torch.inference_mode():
        for x, rr in DataLoader(dataset, batch_size=256):
            logits = model(x.to(device), rr.to(device))
            predictions.append(logits.argmax(1).cpu().numpy())
            scores.append(logits.softmax(1).cpu().numpy())
    predictions, scores = np.concatenate(predictions), np.concatenate(scores)
    return compute_metrics(data[f"y_{split}"], predictions, scores), predictions, scores


def choose(candidates):
    return max(candidates, key=lambda name: (
        candidates[name]["validation"]["class_v_pr_auc"],
        candidates[name]["validation"]["f1"]["V"],
        candidates[name]["validation"]["macro_f1"],
        -list(POLICIES).index(name),
    ))


def load_split(archive, split):
    return {f"{k}_{split}": archive[f"{k}_{split}"] for k in ("X", "rr", "y")}


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device; no silent CPU fallback")
    protocol = json.loads(Path(args.protocol).read_text())
    assert protocol["policies"] == POLICIES
    assert sha(args.checkpoint) == protocol["checkpoint_sha256"]
    assert sha(args.data) == protocol["pilot_data_sha256"]
    for relative, expected in protocol["source_hashes"].items():
        assert sha(Path(__file__).resolve().parents[1] / relative) == expected
    archive = np.load(args.data, allow_pickle=False)
    data = load_split(archive, "val")
    base = get_model("cnn").eval()
    base.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model = PerChannelWeightWrapper(base).to(device).eval()
    model.record_activations(torch.from_numpy(archive["X_calibration"]).to(device),
                             torch.from_numpy(archive["rr_calibration"]).to(device))
    records = {name: torch.cat(values, dim=0) for name, values in model.activation_records.items()}
    model.activation_records.clear()
    result = {"complete": False, "protocol_sha256": sha(args.protocol),
              "checkpoint_sha256": sha(args.checkpoint), "data_sha256": sha(args.data),
              "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "versions": {"torch": torch.__version__, "numpy": np.__version__},
              "candidates": {}, "test": {}}
    frozen = json.loads(Path(args.selection_from).read_text()) if args.selection_from else None
    if frozen:
        assert frozen["protocol_sha256"] == result["protocol_sha256"]
        result["verification_reference_sha256"] = sha(args.selection_from)
        result["range_origin"] = "GPU-fitted numerical ranges reused; calibration diagnostics are from the GPU reference"
    else:
        result["range_origin"] = "Fitted from training calibration activations on this runtime"
    arrays = {}
    banks = {}
    started = time.monotonic()
    for name, policy in POLICIES.items():
        if frozen:
            diagnostics = frozen["candidates"][name]["ranges"]
            quantizers = {}
            for layer, diagnostic in diagnostics.items():
                quantizer = SymmetricAffineQuantizer(bits=4)
                quantizer.scale = diagnostic["scale"]
                quantizers[layer] = quantizer
        else:
            quantizers, diagnostics = fit_policy(records, policy, device)
        banks[name] = quantizers
        model.act_quantizers = quantizers
        metrics, predictions, probabilities = score(model, data, "val", device)
        result["candidates"][name] = {"policy": policy, "ranges": diagnostics, "validation": metrics}
        arrays[f"validation_{name}_predictions"] = predictions
        arrays[f"validation_{name}_scores"] = probabilities
        print("VALIDATION", name, "V AP", round(100 * metrics["class_v_pr_auc"], 3),
              "V F1", round(100 * metrics["f1"]["V"], 3), flush=True)
    if args.selection_from:
        selected = frozen["selected_policy"]
        assert selected in POLICIES
        selection_origin = "Frozen GPU selection reused for CPU verification; no reselection"
    else:
        selected = choose(result["candidates"])
        selection_origin = "Validation V AP, then V F1, then five-class Macro-F1; exact ties prefer policy order"
    selection = {"selected_policy": selected, "criterion": selection_origin,
                 "protocol_sha256": sha(args.protocol), "test_accessed": False,
                 "validation_objectives": {k: {"v_ap": v["validation"]["class_v_pr_auc"],
                                                 "v_f1": v["validation"]["f1"]["V"],
                                                 "macro_f1": v["validation"]["macro_f1"]} for k, v in result["candidates"].items()}}
    selection_path = Path(args.output).with_name(Path(args.output).stem + "_selection.json")
    write(selection_path, selection)
    result.update(selected_policy=selected, selection_sha256=sha(selection_path))
    # The test arrays are requested only after the selection artifact is saved.
    data = load_split(archive, "test")
    base = base.to(device)
    for name in dict.fromkeys(("FP32", "max", selected)):
        if name == "FP32":
            candidate = base
        else:
            model.act_quantizers = banks[name]
            candidate = model
        metrics, predictions, probabilities = score(candidate, data, "test", device)
        result["test"][name] = metrics
        arrays[f"test_{name}_predictions"] = predictions
        arrays[f"test_{name}_scores"] = probabilities
        print("TEST", name, "V AP", round(100 * metrics["class_v_pr_auc"], 3),
              "V F1", round(100 * metrics["f1"]["V"], 3), flush=True)
    arrays["validation_labels"] = archive["y_val"]
    arrays["test_labels"] = archive["y_test"]
    score_path = Path(args.output).with_suffix(".npz")
    np.savez_compressed(score_path, **arrays)
    result.update(complete=True, elapsed_seconds=time.monotonic() - started,
                  score_file_sha256=sha(score_path), score_file=score_path.name)
    write(Path(args.output), result)
    archive.close()
    print("ACTIVATION PILOT COMPLETE", selected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "checkpoint", "protocol", "output"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--selection-from")
    run(parser.parse_args())
