"""Post-hoc layer diagnostics and fixed precision restorations; no training.

Existing checkpoints, ranges, and policy choices remain frozen. All five seeds
receive N/V diagnostics and global factorial precision controls. Prespecified
failure cases additionally receive every single-site activation/weight/both
restoration; no final model is selected from these diagnostic test results.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from activation_range_pilot import write
from matched_qat import ActivationModel, FakeWeight, MatchedModel
from per_channel_ptq_pilot import sha
from ptq_confirmation import ARCHITECTURES, SEEDS, build_model, load_base
from quantization_contract import QUANTIZED_WEIGHT_MODULES, fold_batchnorm1d
from quantize_eval import compute_metrics
from relu_signedness_pilot import score as canonical_score

VARIANTS = ("legacy", "selected_ptq", "qat")
RESTORATIONS = ("activation", "weight", "both")
FOCUS = (("cnn", 42, "legacy"), ("transformer", 42, "legacy"),
         ("transformer", 45, "legacy"), ("tcn", 45, "selected_ptq"), ("tcn", 45, "qat"))
STAT_NAMES = ("outside_range_fraction", "rounded_overflow_fraction", "zero_code_fraction",
              "new_zero_fraction", "nonzero_input_fraction", "mse", "energy",
              "mean_abs_over_step", "max_abs_over_bound", "edge_code_fraction")
FEATURE_NAMES = ("z_beat_max_abs", "z_beat_peak_to_peak", "z_beat_mean_abs_difference",
                 "z_beat_max_abs_difference", "normalized_pre_rr", "normalized_post_rr")


def quantize_and_measure(output, specification):
    scale, lower, upper = specification["scale"], specification["qmin"], specification["qmax"]
    normalized = output / scale  # Same Python-scalar division as original PTQ.
    rounded = torch.round(normalized)
    codes = rounded.clamp(lower, upper)
    reconstructed = codes * scale
    values = output.flatten(1)
    flattened_codes = codes.flatten(1)
    mean = lambda x: x.flatten(1).float().mean(1)
    statistics = torch.stack((
        mean((output < lower * scale) | (output > upper * scale)),
        mean((rounded < lower) | (rounded > upper)),
        mean(codes == 0), mean((output != 0) & (codes == 0)), mean(output != 0),
        mean((reconstructed - output).square()), mean(output.square()),
        values.abs().mean(1) / scale, values.abs().amax(1) / (upper * scale),
        ((flattened_codes == lower) | (flattened_codes == upper)).float().mean(1)), dim=1)
    return reconstructed, statistics


class DiagnosticModel(nn.Module):
    def __init__(self, network, specifications, shadow_weights):
        super().__init__()
        self.network = network
        self.specifications = specifications
        self.shadow_weights = shadow_weights
        self.disabled = set()
        self.collect = False
        self.records = {}
        modules = dict(network.named_modules())
        assert len({s["source"] for s in specifications}) == len(specifications)
        for specification in specifications:
            source = specification["source"]
            assert isinstance(modules[source], QUANTIZED_WEIGHT_MODULES)
            assert modules[source].weight.shape == shadow_weights[source].shape
            def hook(module, inputs, output, specification=specification, source=source):
                if self.collect:
                    reconstructed, statistics = quantize_and_measure(output, specification)
                    self.records[source].append(statistics.cpu().numpy())
                elif source not in self.disabled:
                    codes = torch.round(output / specification["scale"]).clamp(specification["qmin"], specification["qmax"])
                    reconstructed = codes * specification["scale"]
                return output if source in self.disabled else reconstructed
            modules[specification["hook"]].register_forward_hook(hook)

    def forward(self, x, rr):
        return self.network(x, rr)

    def start_collection(self, enabled):
        self.collect = enabled
        self.records = {s["source"]: [] for s in self.specifications}

    @contextmanager
    def restore(self, sources, kind):
        if kind not in RESTORATIONS:
            raise ValueError(kind)
        assert not self.disabled
        modules = dict(self.network.named_modules())
        original = {}
        try:
            if kind in ("activation", "both"):
                self.disabled = set(sources)
            if kind in ("weight", "both"):
                with torch.no_grad():
                    for source in sources:
                        weight = modules[source].weight
                        original[source] = weight.detach().clone()
                        weight.copy_(self.shadow_weights[source].to(weight.device))
            yield self
        finally:
            with torch.no_grad():
                for source, weight in original.items():
                    modules[source].weight.copy_(weight)
            self.disabled.clear()


def predict(model, split, device, collect=False):
    model.eval()
    model.start_collection(collect)
    logits, probabilities = [], []
    dataset = TensorDataset(torch.from_numpy(split["X"]), torch.from_numpy(split["rr"]))
    with torch.inference_mode():
        for x, rr in DataLoader(dataset, batch_size=256):
            output = model(x.to(device), rr.to(device))
            assert torch.isfinite(output).all()
            logits.append(output.cpu().numpy())
            probabilities.append(output.softmax(1).cpu().numpy())
    logits, probabilities = np.concatenate(logits), np.concatenate(probabilities)
    predictions = logits.argmax(1)
    statistics = {source: np.concatenate(records) for source, records in model.records.items()} if collect else {}
    if collect:
        assert all(values.shape == (len(split["y"]), len(STAT_NAMES)) and np.isfinite(values).all()
                   for values in statistics.values())
    model.collect = False
    return {"metrics": compute_metrics(split["y"], predictions, probabilities),
            "predictions": predictions, "scores": probabilities, "logits": logits, "statistics": statistics}


def group_masks(labels, predictions):
    return {"N": labels == 0, "S": labels == 1, "V": labels == 2, "F": labels == 3, "Q": labels == 4,
            "V_correct": (labels == 2) & (predictions == 2), "V_missed": (labels == 2) & (predictions != 2),
            "N_correct": (labels == 0) & (predictions == 0), "N_false_V": (labels == 0) & (predictions == 2)}


def summarize_statistics(statistics, labels, predictions):
    result = {}
    for source, matrix in statistics.items():
        result[source] = {}
        for group, mask in group_masks(labels, predictions).items():
            selected = matrix[mask].astype(np.float64)
            count = int(mask.sum())
            if not count:
                result[source][group] = {"beats": 0}
                continue
            means = selected.mean(0)
            value = {"beats": count, **dict(zip(STAT_NAMES, map(float, means)))}
            value["new_zero_given_nonzero_fraction"] = float(means[3] / means[4]) if means[4] > 0 else None
            value["error_energy_ratio"] = float(means[5] / means[6]) if means[6] > 0 else None
            result[source][group] = value
    return result


def build_diagnostic(root, specification, development, selection, qat_development, qat_evaluation, arch, seed, variant):
    base = load_base(root, specification, arch, seed)
    prior = development[arch][str(seed)]
    policy = selection[arch]["selected_overall"]
    if variant == "qat":
        fit = qat_development[arch][str(seed)]["arms"]["qat"]
        checkpoint = root / "results/matched_qat" / fit["checkpoint"]
        assert sha(checkpoint) == fit["checkpoint_sha256"]
        ranges = prior["candidates"]["mse" if policy == "unsigned_mse" else policy]["ranges"]
        trained = MatchedModel(base, ranges, policy).eval()
        trained.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        shadow = {name: module.operation.weight.detach().clone() for name, module in trained.model.named_modules()
                  if isinstance(module, FakeWeight)}
        export = qat_evaluation["architectures"][arch][str(seed)]["export_equivalence"]["qat"]
        path = root / "results/matched_qat" / export["path"]
        assert sha(path) == export["sha256"]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        network, _ = fold_batchnorm1d(base)
        network.load_state_dict(saved["model"])
        specifications = saved["activations"]
        canonical = ActivationModel(copy.deepcopy(network), specifications).eval()
    else:
        name = "legacy_tensor_max" if variant == "legacy" else policy
        canonical = build_model(base, name, prior, "cpu")
        network = copy.deepcopy(canonical.model)
        original, _ = fold_batchnorm1d(base)
        shadow = {name: module.weight.detach().clone() for name, module in original.named_modules()
                  if isinstance(module, QUANTIZED_WEIGHT_MODULES)}
        specifications = []
        for hook, quantizer in canonical.act_quantizers.items():
            source = next((name for name, p in canonical.placement.items() if p["hook"] == hook), hook) if hasattr(canonical, "placement") else hook
            specifications.append({"source": source, "hook": hook, "scale": float(quantizer.scale),
                                   "qmin": quantizer.qmin, "qmax": quantizer.qmax})
    assert set(shadow) == {s["source"] for s in specifications}
    return DiagnosticModel(network, specifications, shadow).eval(), canonical


def store_prediction(arrays, name, result, statistics=True):
    for key in ("predictions", "scores", "logits"):
        arrays[f"{name}_{key}"] = result[key]
    if statistics:
        for index, values in enumerate(result["statistics"].values()):
            arrays[f"{name}_layer{index}"] = values


def atomic_npz(path, arrays):
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def main(args):
    root = Path(__file__).resolve().parents[1]
    output = root / "results/quantization_mechanisms"
    specification = json.loads((output / "protocol.json").read_text())
    for relative, expected in specification["source_hashes"].items():
        assert sha(root / relative) == expected, relative
    for relative, expected in specification["reference_hashes"].items():
        assert sha(root / relative) == expected, relative
    data_path = root / "data/revision_qat_inputs/pilot_data.npz"
    assert sha(data_path) == specification["pilot_data_sha256"]
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("Use CUDA for the full diagnostic; no CPU fallback")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    archive = np.load(data_path, allow_pickle=False)
    splits = {}
    metadata = {}
    for split in ("calibration", "val", "test"):
        splits[split] = {key: archive[f"{key}_{split}"] for key in ("X", "rr", "y")}
        x, rr = splits[split]["X"], splits[split]["rr"]
        differences = np.abs(np.diff(x, axis=1))
        metadata[f"{split}_features"] = np.column_stack((np.abs(x).max(1), np.ptp(x, axis=1),
            differences.mean(1), differences.max(1), rr[:, 0], rr[:, 1])).astype(np.float32)
        for key in ("y", "record_ids", "subject_ids"):
            metadata[f"{split}_{key}"] = archive[f"{key}_{split}"]
    atomic_npz(output / "beat_metadata.npz", metadata)
    prior_dir, qat_dir = root / "results/ptq_confirmation", root / "results/matched_qat"
    prior_spec = json.loads((prior_dir / "protocol.json").read_text())
    development = json.loads((prior_dir / "development.json").read_text())
    selection = json.loads((prior_dir / "selection.json").read_text())["architectures"]
    qat_development = json.loads((qat_dir / "development.json").read_text())
    qat_evaluation = json.loads((qat_dir / "evaluation.json").read_text())
    references = {"ptq_val": np.load(prior_dir / "validation_scores.npz", allow_pickle=False),
                  "ptq_test": np.load(prior_dir / "test_scores.npz", allow_pickle=False),
                  "qat_test": np.load(qat_dir / "test_scores.npz", allow_pickle=False)}
    run_dir = output / "runs"
    run_dir.mkdir(exist_ok=True)
    started, completed = time.monotonic(), 0
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            for variant in VARIANTS:
                name = f"{arch}_{seed}_{variant}"
                result_path, array_path = run_dir / (name + ".json"), run_dir / (name + ".npz")
                if result_path.exists():
                    old = json.loads(result_path.read_text())
                    compatible = {sha(output / "protocol.json"), *specification.get("compatible_protocol_sha256", [])}
                    assert old["complete"] and old["protocol_sha256"] in compatible
                    assert sha(array_path) == old["arrays_sha256"]
                    completed += 1
                    continue
                model, canonical = build_diagnostic(root, prior_spec, development, selection, qat_development, qat_evaluation, arch, seed, variant)
                model, canonical = model.to(device).eval(), canonical.to(device).eval()
                calibration = splits["calibration"]
                with torch.inference_mode():
                    x, rr = torch.from_numpy(calibration["X"]).to(device), torch.from_numpy(calibration["rr"]).to(device)
                    reference_logits, observed_logits = canonical(x, rr), model(x, rr)
                    assert torch.equal(reference_logits, observed_logits), name
                del canonical, x, rr, observed_logits, reference_logits
                result = {"complete": False, "protocol_sha256": sha(output / "protocol.json"), "architecture": arch,
                          "seed": seed, "variant": variant, "specifications": model.specifications,
                          "canonical_calibration_logits_exact": True, "baseline": {}, "shadow_fp32": {},
                          "restorations": {}, "reference_checks": {}}
                arrays = {}
                for split, dataset in splits.items():
                    baseline = predict(model, dataset, device, collect=True)
                    store_prediction(arrays, "baseline_" + split, baseline)
                    result["baseline"][split] = {"metrics": baseline["metrics"],
                        "statistics": summarize_statistics(baseline["statistics"], dataset["y"], baseline["predictions"])}
                    if split != "calibration":
                        if variant == "qat" and split == "val":
                            fit = qat_development[arch][str(seed)]["arms"]["qat"]
                            ref = np.load(qat_dir / fit["validation_score_path"], allow_pickle=False)
                            pred_ref, score_ref = ref["predictions"], ref["scores"]
                        else:
                            chosen = selection[arch]["selected_overall"]
                            ref_name = "legacy_tensor_max" if variant == "legacy" else chosen
                            ref_key = f"{arch}_{seed}_{ref_name}"
                            ref = references["ptq_val" if split == "val" else "ptq_test"]
                            if split == "test" and variant != "legacy":
                                ref = references["qat_test"]
                                ref_key = f"{arch}_{seed}_{'qat' if variant == 'qat' else 'selected_PTQ'}"
                            pred_ref, score_ref = ref[ref_key + "_predictions"], ref[ref_key + "_scores"]
                        assert np.array_equal(baseline["predictions"], pred_ref), (name, split, "predictions differ")
                        difference = float(np.max(np.abs(baseline["scores"] - score_ref)))
                        result["reference_checks"][split] = {"predictions_exact": True, "max_probability_difference": difference}
                        if difference > 1e-5:
                            # Low-bit rounding can amplify device/software
                            # numerical differences. Verify the ORIGINAL
                            # evaluator on this GPU rather than silently
                            # interpreting them as observer-induced changes.
                            _, current_canonical = build_diagnostic(root, prior_spec, development, selection,
                                qat_development, qat_evaluation, arch, seed, variant)
                            canonical_data = {f"{key}_{split}": dataset[key] for key in ("X", "rr", "y")}
                            _, _, _, current_logits = canonical_score(current_canonical.to(device), canonical_data, split, device)
                            assert np.array_equal(baseline["logits"], current_logits), (name, split, "observer differs from canonical")
                            result["reference_checks"][split].update(current_device_canonical_logits_exact=True,
                                changed_probability_beats=int((np.max(np.abs(baseline["scores"]-score_ref), axis=1) > 1e-5).sum()))
                            del current_canonical, current_logits
                    sources = [s["source"] for s in model.specifications]
                    with model.restore(sources, "both"):
                        shadow = predict(model, dataset, device, collect=True)
                    store_prediction(arrays, "shadow_fp32_" + split, shadow)
                    result["shadow_fp32"][split] = {"metrics": shadow["metrics"],
                        "statistics": summarize_statistics(shadow["statistics"], dataset["y"], shadow["predictions"])}
                interventions = [("global_" + kind, sources, kind) for kind in ("activation", "weight")]
                if (arch, seed, variant) in FOCUS:
                    interventions += [(f"layer{index}_{kind}", [source], kind)
                                      for index, source in enumerate(sources) for kind in RESTORATIONS]
                for intervention, sites, kind in interventions:
                    result["restorations"][intervention] = {"sources": sites, "kind": kind}
                    for split in ("val", "test"):
                        with model.restore(sites, kind):
                            restored = predict(model, splits[split], device)
                        result["restorations"][intervention][split] = restored["metrics"]
                        store_prediction(arrays, intervention + "_" + split, restored, statistics=False)
                # Mutation contexts must leave the complete baseline unchanged.
                check = predict(model, splits["calibration"], device)
                assert np.array_equal(check["logits"], arrays["baseline_calibration_logits"]), name
                result["post_restoration_baseline_exact"] = True
                atomic_npz(array_path, arrays)
                result.update(complete=True, arrays_sha256=sha(array_path))
                write(result_path, result)
                completed += 1
                write(output / "progress.json", {"stage": "diagnostics", "completed_models": completed,
                                                "last_model": name, "elapsed_seconds": time.monotonic() - started})
                print("MECHANISM COMPLETE", name, completed, "/45", flush=True)
                del model, arrays, baseline, shadow, restored, check
    write(output / "completion.json", {"complete": True, "models": completed, "protocol_sha256": sha(output / "protocol.json"),
          "beat_metadata_sha256": sha(output / "beat_metadata.npz"), "gpu": torch.cuda.get_device_name(0),
          "torch": torch.__version__, "elapsed_seconds_this_invocation": time.monotonic() - started})
    write(output / "progress.json", {"stage": "complete", "models": completed})
    print("QUANTIZATION MECHANISMS COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    main(parser.parse_args())
