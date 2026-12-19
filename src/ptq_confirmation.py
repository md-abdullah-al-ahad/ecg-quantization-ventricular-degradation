"""Five-seed, three-architecture W4A4 controls with validation-only selection.

All development evaluations finish and an architecture-level selection file is
saved before any test arrays are requested. Existing paper checkpoints/splits
are retained. CNN-only unsigned MSE is a separately identified extra candidate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from activation_range_pilot import POLICIES, fit_policy, load_split, write
from models import get_model
from per_channel_ptq_pilot import PerChannelWeightWrapper, sha
from quantize_eval import QuantizedModelWrapper
from relu_signedness_pilot import ReluPlacementWrapper, score

ARCHITECTURES = ("cnn", "tcn", "transformer")
SEEDS = (42, 43, 44, 45, 46)


def policy_names(architecture):
    if architecture not in ARCHITECTURES:
        raise ValueError(architecture)
    return tuple(POLICIES) + (("unsigned_mse",) if architecture == "cnn" else ())


def selection_summary(per_seed, names):
    summary = {}
    for name in names:
        metrics = [run["candidates"][name]["validation"] for run in per_seed.values()]
        summary[name] = {}
        for key, getter in (("v_ap", lambda m: m["class_v_pr_auc"]),
                            ("v_f1", lambda m: m["f1"]["V"]),
                            ("macro_f1", lambda m: m["macro_f1"])):
            values = [getter(m) for m in metrics]
            summary[name][key] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "values": values}
    winner = max(names, key=lambda name: (summary[name]["v_ap"]["mean"], summary[name]["v_f1"]["mean"],
                                          summary[name]["macro_f1"]["mean"], -names.index(name)))
    return winner, summary


def load_base(root, specification, architecture, seed):
    info = specification["checkpoints"][architecture][str(seed)]
    path = root / info["path"]
    assert sha(path) == info["sha256"]
    model = get_model(architecture).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def install_ranges(model, diagnostics):
    from quantize_eval import SymmetricAffineQuantizer
    model.act_quantizers = {}
    for name, d in diagnostics.items():
        q = SymmetricAffineQuantizer(bits=4)
        q.scale = d["scale"]
        model.act_quantizers[name] = q


def build_model(base, name, run, device):
    if name == "FP32":
        return base.to(device).eval()
    if name == "legacy_tensor_max":
        model = QuantizedModelWrapper(base, weight_bits=4, activation_bits=4, percentile=100.)
        install_ranges(model, run["legacy_ranges"])
    elif name == "unsigned_mse":
        model = ReluPlacementWrapper(base, run["candidates"]["mse"]["ranges"], "unsigned_post_relu")
    else:
        model = PerChannelWeightWrapper(base)
        install_ranges(model, run["candidates"][name]["ranges"])
    return model.to(device).eval()


def aggregate(per_seed):
    arms = tuple(next(iter(per_seed.values()))["arms"])
    result = {}
    for name in arms:
        result[name] = {}
        for label, getter in (("accuracy", lambda m: m["accuracy"]), ("macro_f1", lambda m: m["macro_f1"]),
                              ("v_ap", lambda m: m["class_v_pr_auc"]), ("v_sensitivity", lambda m: m["sensitivity"]["V"]),
                              ("v_precision", lambda m: m["precision"]["V"]), ("v_f1", lambda m: m["f1"]["V"])):
            values = [getter(run["arms"][name]) for run in per_seed.values()]
            result[name][label] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "values": values}
    return result


def run(args):
    root = Path(__file__).resolve().parents[1]
    specification = json.loads(Path(args.protocol).read_text())
    for relative, expected in specification["source_hashes"].items():
        assert sha(root / relative) == expected, relative
    assert sha(args.data) == specification["pilot_data_sha256"]
    assert specification["policies"] == POLICIES
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU confirmation requires CUDA; no CPU fallback")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    archive = np.load(args.data, allow_pickle=False)
    validation = load_split(archive, "val")
    cal_x = torch.from_numpy(archive["X_calibration"]).to(device)
    cal_rr = torch.from_numpy(archive["rr_calibration"]).to(device)
    development, validation_arrays = {}, {"labels": validation["y_val"]}
    started = time.monotonic()
    for architecture in ARCHITECTURES:
        development[architecture] = {}
        for seed in SEEDS:
            base = load_base(root, specification, architecture, seed)
            result = {"checkpoint": specification["checkpoints"][architecture][str(seed)], "candidates": {}}
            model = PerChannelWeightWrapper(base).to(device).eval()
            model.record_activations(cal_x, cal_rr)
            records = {name: torch.cat(values) for name, values in model.activation_records.items()}
            model.activation_records.clear()
            for name, policy in POLICIES.items():
                model.act_quantizers, diagnostics = fit_policy(records, policy, device)
                metrics, predictions, probabilities, _ = score(model, validation, "val", device)
                result["candidates"][name] = {"validation": metrics, "ranges": diagnostics}
                key = f"{architecture}_{seed}_{name}"
                validation_arrays[f"{key}_predictions"] = predictions
                validation_arrays[f"{key}_scores"] = probabilities
            if architecture == "cnn":
                ranges = result["candidates"]["mse"]["ranges"]
                pre = ReluPlacementWrapper(base, ranges, "signed_pre_relu").to(device).eval()
                post = ReluPlacementWrapper(base, ranges, "signed_post_relu").to(device).eval()
                with torch.inference_mode():
                    assert torch.equal(pre(cal_x, cal_rr), post(cal_x, cal_rr)), "CNN signed relocation control differs"
                unsigned = ReluPlacementWrapper(base, ranges, "unsigned_post_relu").to(device).eval()
                metrics, predictions, probabilities, _ = score(unsigned, validation, "val", device)
                result["candidates"]["unsigned_mse"] = {"validation": metrics, "signed_source_policy": "mse"}
                key = f"{architecture}_{seed}_unsigned_mse"
                validation_arrays[f"{key}_predictions"] = predictions
                validation_arrays[f"{key}_scores"] = probabilities
                result["signed_relocation_calibration_exact"] = True
            legacy = QuantizedModelWrapper(base, weight_bits=4, activation_bits=4, percentile=100.).to(device).eval()
            legacy.record_activations(cal_x, cal_rr)
            legacy.finalize_calibration()
            result["legacy_ranges"] = {name: {"scale": float(q.scale)} for name, q in legacy.act_quantizers.items()}
            for name, candidate in (("FP32", base.to(device)), ("legacy_tensor_max", legacy)):
                metrics, predictions, probabilities, _ = score(candidate, validation, "val", device)
                result[name + "_validation"] = metrics
                key = f"{architecture}_{seed}_{name}"
                validation_arrays[f"{key}_predictions"] = predictions
                validation_arrays[f"{key}_scores"] = probabilities
            development[architecture][str(seed)] = result
            write(output / "development.json", development)
            write(output / "progress.json", {"stage": "development", "architecture": architecture, "seed": seed,
                                              "completed_models": sum(len(x) for x in development.values())})
            print("DEVELOPMENT COMPLETE", architecture, seed, flush=True)
            del model, legacy, base, records
            if architecture == "cnn":
                del pre, post, unsigned
    selection = {"protocol_sha256": sha(args.protocol), "test_accessed": False, "architectures": {}}
    for architecture in ARCHITECTURES:
        selected_signed, summary = selection_summary(development[architecture], tuple(POLICIES))
        selected_overall, _ = selection_summary(development[architecture], policy_names(architecture))
        if architecture == "cnn":
            _, summary = selection_summary(development[architecture], policy_names(architecture))
        selection["architectures"][architecture] = {"selected_signed": selected_signed, "selected_overall": selected_overall,
                                                   "validation": summary}
    write(output / "selection.json", selection)
    validation_path = output / "validation_scores.npz"
    np.savez_compressed(validation_path, **validation_arrays)
    del validation_arrays, validation
    # No test arrays are requested until all 15 models' validation and the
    # shared architecture-level selection record have been completed.
    test = load_split(archive, "test")
    test_arrays = {"labels": test["y_test"]}
    evaluation = {"complete": False, "protocol_sha256": sha(args.protocol),
                  "selection_sha256": sha(output / "selection.json"), "development_sha256": sha(output / "development.json"),
                  "validation_scores_sha256": sha(validation_path), "gpu": torch.cuda.get_device_name(0),
                  "versions": {"torch": torch.__version__, "numpy": np.__version__}, "architectures": {}}
    for architecture in ARCHITECTURES:
        choice = selection["architectures"][architecture]
        arms = list(dict.fromkeys(("FP32", "legacy_tensor_max", "max", "mse", choice["selected_signed"], choice["selected_overall"],
                                   *(("unsigned_mse",) if architecture == "cnn" else ()))))
        per_seed = {}
        for seed in SEEDS:
            base = load_base(root, specification, architecture, seed)
            run_record = development[architecture][str(seed)]
            result = {"checkpoint": run_record["checkpoint"], "arms": {}}
            for name in arms:
                # Keep the reference base on CPU so every quantized condition
                # folds/rounds weights on CPU, matching the original protocol.
                candidate = build_model(base, name, run_record, device)
                metrics, predictions, probabilities, _ = score(candidate, test, "test", device)
                result["arms"][name] = metrics
                key = f"{architecture}_{seed}_{name}"
                test_arrays[f"{key}_predictions"] = predictions
                test_arrays[f"{key}_scores"] = probabilities
                if name == "FP32":
                    base = base.cpu()
                del candidate
            per_seed[str(seed)] = result
            write(output / "progress.json", {"stage": "test", "architecture": architecture, "seed": seed})
            print("TEST COMPLETE", architecture, seed, flush=True)
        evaluation["architectures"][architecture] = {"selection": choice, "per_seed": per_seed, "aggregate": aggregate(per_seed)}
        write(output / "evaluation.json", evaluation)
    test_path = output / "test_scores.npz"
    np.savez_compressed(test_path, **test_arrays)
    evaluation.update(complete=True, test_scores_sha256=sha(test_path), elapsed_seconds=time.monotonic() - started)
    write(output / "evaluation.json", evaluation)
    write(output / "progress.json", {"stage": "complete", "elapsed_seconds": evaluation["elapsed_seconds"]})
    archive.close()
    print("CONFIRMATION COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "protocol", "output"):
        parser.add_argument(f"--{key}", required=True)
    run(parser.parse_args())
