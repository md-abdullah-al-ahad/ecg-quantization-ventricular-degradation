"""Evaluate the frozen MIT-BIH W4A4 arms on INCART and SVDB."""
from __future__ import annotations

from contextlib import ExitStack
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from activation_range_pilot import load_split, write
from matched_qat import ActivationModel, activation_specifications
from per_channel_ptq_pilot import sha
from ptq_confirmation import ARCHITECTURES, SEEDS, aggregate, build_model, load_base
from quantization_contract import fold_batchnorm1d
from quantization_mechanisms import atomic_npz
from quantize_eval import compute_metrics
from relu_signedness_pilot import score

PTQ = ROOT / "results/ptq_confirmation"
QAT = ROOT / "results/matched_qat"
OUTPUT = ROOT / "results/external_mitigation"
LOCAL = ROOT / "data/revision_external_inference"
COHORTS = {"incart": (175757, 20000), "svdb": (184427, None)}
ARMS = ("FP32", "legacy_tensor_max", "selected_PTQ", "qat")
EXTERNAL_BATCH_SIZE = 1024
COMPARISONS = (
    ("legacy_tensor_max", "FP32"),
    ("selected_PTQ", "FP32"),
    ("selected_PTQ", "legacy_tensor_max"),
    ("qat", "FP32"),
    ("qat", "legacy_tensor_max"),
    ("qat", "selected_PTQ"),
)


def read(path):
    return json.loads(path.read_text())


def artifact(directory, name, digest):
    path = directory / name
    assert sha(path) == digest, path
    return path


def load_qat_export(base, ranges, policy, export, device):
    assert export["exact_test_logits"] and export["max_abs_difference"] == 0
    path = artifact(QAT, export["path"], export["sha256"])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["activations"] == activation_specifications(ranges, policy)
    folded, _ = fold_batchnorm1d(base)
    folded.load_state_dict(saved["model"])
    return ActivationModel(folded, saved["activations"]).to(device).eval()


def paired_deltas(aggregated):
    paired = {}
    for arm, control in COMPARISONS:
        comparison = {}
        for metric, values in aggregated[arm].items():
            gaps = np.subtract(values["values"], aggregated[control][metric]["values"])
            comparison[metric] = {
                "mean": float(gaps.mean()), "sd": float(gaps.std(ddof=1)), "values": gaps.tolist(),
            }
        paired[f"{arm}_minus_{control}"] = comparison
    return paired


def score_external(model, inputs, labels):
    outputs = []
    with torch.inference_mode():
        for x, rr in zip(*(tensor.split(EXTERNAL_BATCH_SIZE) for tensor in inputs)):
            outputs.append(model(x, rr))
        logits = torch.cat(outputs)
        probabilities = logits.softmax(1).cpu().numpy()
        predictions = logits.argmax(1).cpu().numpy()
        assert torch.isfinite(logits).all() and np.isfinite(probabilities).all()
    return compute_metrics(labels, predictions, probabilities), predictions, probabilities[:, 2].copy()


def verify_internal(key, predictions, probabilities, reference, local_reference, discrepancy):
    assert np.array_equal(predictions, reference[key + "_predictions"]), (key, "MIT-BIH prediction mismatch")
    delta = np.abs(probabilities - reference[key + "_scores"])
    difference = float(delta.max())
    result = {"mitbih_predictions_exact": True, "max_mitbih_score_difference": difference}
    if key == "transformer_46_legacy_tensor_max":
        assert np.array_equal(probabilities, local_reference["baseline_test_scores"])
        assert np.flatnonzero(delta.max(1) > 1e-5).tolist() == discrepancy["affected_test_indices"]
        assert difference == discrepancy["max_probability_change"]
        result["local_reference_scores_exact"] = True
        result["documented_cross_gpu_score_difference_beats"] = len(discrepancy["affected_test_indices"])
    else:
        assert difference <= 0.002, (key, "MIT-BIH score mismatch", difference)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate frozen MIT-BIH FP32/PTQ/QAT models on INCART and SVDB."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require MIT-BIH .npz reference caches and verify their SHA-256 hashes.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device for inference (default: cuda if available, else cpu).",
    )
    args = parser.parse_args(argv)

    start = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    device = torch.device(args.device)
    ptq_eval = read(PTQ / "evaluation.json")
    qat_eval = read(QAT / "evaluation.json")
    assert ptq_eval["complete"] and qat_eval["complete"]
    specification = read(artifact(PTQ, "protocol.json", ptq_eval["protocol_sha256"]))
    selection = read(artifact(PTQ, "selection.json", ptq_eval["selection_sha256"]))
    development = read(artifact(PTQ, "development.json", ptq_eval["development_sha256"]))
    qat_spec = read(artifact(QAT, "protocol.json", qat_eval["protocol_sha256"]))
    qat_selection = read(artifact(QAT, "selection.json", qat_eval["selection_sha256"]))
    assert qat_spec["ptq_development_sha256"] == ptq_eval["development_sha256"]
    assert qat_spec["ptq_selection_sha256"] == ptq_eval["selection_sha256"]
    assert specification["checkpoints"] == qat_spec["checkpoints"]
    assert not selection["test_accessed"] and not qat_selection["test_accessed"]
    policies = {arch: selection["architectures"][arch]["selected_overall"] for arch in ARCHITECTURES}
    assert policies == qat_spec["selected_policies"]

    pilot_data = ROOT / "data/revision_qat_inputs/pilot_data.npz"
    mitbih_path = pilot_data if pilot_data.exists() else ROOT / "data/mitbih_processed.npz"
    if pilot_data.exists():
        artifact(ROOT, "data/revision_qat_inputs/pilot_data.npz", specification["pilot_data_sha256"])
    elif args.strict:
        raise FileNotFoundError(
            f"Missing MIT-BIH pilot data cache required by --strict: {pilot_data}"
        )
    else:
        print(
            f"WARNING: {pilot_data.relative_to(ROOT)} not found; falling back to "
            f"{mitbih_path.relative_to(ROOT)} without pilot_data SHA-256 check.",
            file=sys.stderr,
        )

    inputs = {"mitbih": mitbih_path}
    inputs.update({cohort: ROOT / "data" / f"{cohort}_processed.npz" for cohort in COHORTS})

    mechanism_dir = ROOT / "results/quantization_mechanisms"
    discrepancy = read(mechanism_dir / "device_reproduction_check.json")
    assert discrepancy["case"] == "transformer_46_legacy"
    local_case = read(mechanism_dir / "runs/transformer_46_legacy.json")

    npz_specs = {
        "legacy_tensor_max": (PTQ, "test_scores.npz", ptq_eval["test_scores_sha256"]),
        "matched": (QAT, "test_scores.npz", qat_eval["score_file_sha256"]),
        "local_reference": (mechanism_dir, "runs/transformer_46_legacy.npz", local_case["arrays_sha256"]),
    }
    missing_npz = [
        str((directory / name).relative_to(ROOT))
        for directory, name, _ in npz_specs.values()
        if not (directory / name).exists()
    ]
    verify_mitbih_npz = len(missing_npz) == 0
    if missing_npz:
        msg = (
            "Missing MIT-BIH .npz reference caches: "
            + ", ".join(missing_npz)
            + ". Regenerate via src/ptq_confirmation.py, src/matched_qat.py, and "
              "src/quantization_mechanisms.py to enable SHA-256 MIT-BIH cross-checks."
        )
        if args.strict:
            raise FileNotFoundError(f"--strict enabled: {msg}")
        print(
            f"WARNING: {msg} Skipping MIT-BIH .npz SHA-256 cross-checks (pass --strict to require them).",
            file=sys.stderr,
        )
        reference_paths = {}
        local_reference_path = None
    else:
        reference_paths = {
            key: artifact(*npz_specs[key]) for key in ("legacy_tensor_max", "matched")
        }
        local_reference_path = artifact(*npz_specs["local_reference"])

    device_name = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    report = {
        "scope": "Forward inference only. All selection and activation range fitting use the frozen MIT-BIH artifacts. "
                 "INCART and SVDB were previously examined with the original seed-42 models.",
        "seeds": list(SEEDS), "arms": list(ARMS), "mitbih_batch_size": 256,
        "external_batch_size": EXTERNAL_BATCH_SIZE,
        "device": device_name, "torch": str(torch.__version__),
        "input_sha256": {key: sha(path) for key, path in inputs.items()},
        "ptq_selection_sha256": ptq_eval["selection_sha256"],
        "qat_selection_sha256": qat_eval["selection_sha256"],
        "mitbih_npz_crosscheck_verified": verify_mitbih_npz,
        "selected_policies": policies, "cohorts": {},
    }
    datasets = {}
    for cohort, path in inputs.items():
        with np.load(path, allow_pickle=False) as archive:
            data = load_split(archive, "test")
        beats = len(data["y_test"])
        assert data["X_test"].shape == (beats, 198) and data["rr_test"].shape == (beats, 2)
        for key in ("X_test", "rr_test"):
            assert data[key].dtype == np.float32 and np.isfinite(data[key]).all(), (cohort, key)
        assert data["y_test"].shape == (beats,) and np.all(np.isin(data["y_test"], range(5)))
        counts = np.bincount(data["y_test"], minlength=5)
        datasets[cohort] = data
        if cohort in COHORTS:
            expected_beats, expected_v = COHORTS[cohort]
            assert beats == expected_beats and (expected_v is None or counts[2] == expected_v)
            report["cohorts"][cohort] = {
                "counts_N_S_V_F_Q": counts.tolist(),
                "architectures": {arch: {"per_seed": {}} for arch in ARCHITECTURES},
            }

    identity = {key: value for key, value in report.items() if key != "cohorts"}
    identity["runner_sha256"] = sha(Path(__file__))
    run_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    partials = LOCAL / "partials" / run_key
    partials.mkdir(parents=True, exist_ok=True)
    external_inputs = {cohort: tuple(torch.from_numpy(datasets[cohort][key]).to(device)
                                     for key in ("X_test", "rr_test")) for cohort in COHORTS}
    external_scores = {cohort: {"labels": datasets[cohort]["y_test"].astype(np.uint8)}
                       for cohort in COHORTS}
    preflight = {}
    with ExitStack() as stack:
        references = {key: stack.enter_context(np.load(path, allow_pickle=False))
                      for key, path in reference_paths.items()}
        local_reference = (
            stack.enter_context(np.load(local_reference_path, allow_pickle=False))
            if local_reference_path is not None else None
        )
        internal = datasets["mitbih"]
        if verify_mitbih_npz:
            assert all(np.array_equal(ref["labels"], internal["y_test"]) for ref in references.values())
        for arch in ARCHITECTURES:
            policy = policies[arch]
            for seed in SEEDS:
                record = partials / f"{arch}_{seed}.json"
                scores_path = record.with_suffix(".npz")
                if record.exists():
                    completed = read(record)
                    with np.load(artifact(partials, scores_path.name, completed["score_file_sha256"]),
                                 allow_pickle=False) as saved:
                        for cohort, item in completed["cohorts"].items():
                            report["cohorts"][cohort]["architectures"][arch]["per_seed"][str(seed)] = item
                            prefix = cohort + "_"
                            external_scores[cohort].update({key[len(prefix):]: saved[key] for key in saved.files
                                                             if key.startswith(prefix)})
                    preflight.update(completed["MIT_BIH_reproduction"])
                    print("Restored", arch, seed, flush=True)
                    continue
                base = load_base(ROOT, specification, arch, seed)
                prior = development[arch][str(seed)]
                ranges = prior["candidates"]["mse" if policy == "unsigned_mse" else policy]["ranges"]
                fit = qat_selection["checkpoints"][arch][str(seed)]["qat"]
                artifact(QAT, fit["checkpoint"], fit["checkpoint_sha256"])
                export = qat_eval["architectures"][arch][str(seed)]["export_equivalence"]["qat"]
                entries = {cohort: {"qat_selected_epoch": fit["best_epoch"], "arms": {}} for cohort in COHORTS}
                checks, arrays = {}, {}
                for arm in ARMS:
                    if arm == "FP32":
                        model = copy.deepcopy(base).to(device).eval()
                    elif arm == "qat":
                        model = load_qat_export(base, ranges, policy, export, device)
                    else:
                        model = build_model(base, policy if arm == "selected_PTQ" else arm, prior, device)
                    key = f"{arch}_{seed}_{arm}"
                    if verify_mitbih_npz:
                        _, predictions, probabilities, _ = score(model, internal, "test", device)
                        reference = references["legacy_tensor_max" if arm == "legacy_tensor_max" else "matched"]
                        checks[key] = verify_internal(
                            key, predictions, probabilities, reference, local_reference, discrepancy
                        )
                    else:
                        checks[key] = {
                            "mitbih_predictions_exact": None,
                            "skipped_reason": "missing_npz_reference_cache",
                        }
                    for cohort in COHORTS:
                        metrics, hard, v_scores = score_external(
                            model, external_inputs[cohort], datasets[cohort]["y_test"])
                        entries[cohort]["arms"][arm] = metrics
                        for suffix, values in (("_predictions", hard.astype(np.uint8)), ("_v_scores", v_scores)):
                            external_scores[cohort][key + suffix] = values
                            arrays[f"{cohort}_{key}{suffix}"] = values
                    del model
                del base
                for cohort, item in entries.items():
                    report["cohorts"][cohort]["architectures"][arch]["per_seed"][str(seed)] = item
                preflight.update(checks)
                atomic_npz(scores_path, arrays)
                write(record, {"cohorts": entries, "MIT_BIH_reproduction": checks,
                               "score_file_sha256": sha(scores_path)})
                print("Completed", arch, seed, "on INCART and SVDB", flush=True)

    report["MIT_BIH_reproduction"] = preflight
    for cohort, results in report["cohorts"].items():
        for architecture in results["architectures"].values():
            architecture["aggregate"] = aggregate(architecture["per_seed"])
            architecture["paired_deltas"] = paired_deltas(architecture["aggregate"])
        path = LOCAL / f"{cohort}_scores.npz"
        atomic_npz(path, external_scores[cohort])
        results["score_file"] = str(path.relative_to(ROOT))
        results["score_file_sha256"] = sha(path)
    report["completed_conditions"] = len(COHORTS) * len(ARCHITECTURES) * len(SEEDS) * len(ARMS)
    report["runner_sha256"] = identity["runner_sha256"]
    report["elapsed_seconds"] = time.monotonic() - start
    write(OUTPUT / "evaluation.json", report)


if __name__ == "__main__":
    main()
