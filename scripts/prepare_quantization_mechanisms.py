"""Freeze a descriptive mechanism analysis on existing models; no fitting."""
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from per_channel_ptq_pilot import sha
from models import get_model
from quantization_contract import QUANTIZED_WEIGHT_MODULES
from quantization_mechanisms import ARCHITECTURES, SEEDS, VARIANTS, FOCUS, STAT_NAMES, FEATURE_NAMES, RESTORATIONS

out = ROOT / "results/quantization_mechanisms"
out.mkdir(parents=True, exist_ok=True)
qat = ROOT / "results/matched_qat"
prior = json.loads((qat / "protocol.json").read_text())
sources = {**prior["source_hashes"], "src/quantization_mechanisms.py": sha(ROOT / "src/quantization_mechanisms.py")}
reference_paths = [f"results/ptq_confirmation/{name}" for name in
                   ("protocol.json", "development.json", "selection.json", "evaluation.json", "validation_scores.npz", "test_scores.npz")]
reference_paths += [f"results/matched_qat/{name}" for name in
                    ("protocol.json", "development.json", "selection.json", "evaluation.json", "test_scores.npz")]
development = json.loads((qat / "development.json").read_text())
evaluation = json.loads((qat / "evaluation.json").read_text())
for arch in ARCHITECTURES:
    for seed in map(str, SEEDS):
        checkpoint = prior["checkpoints"][arch][seed]
        assert sha(ROOT / checkpoint["path"]) == checkpoint["sha256"]
        reference_paths.append(checkpoint["path"])
        fit = development[arch][seed]["arms"]["qat"]
        for name in ("checkpoint", "validation_score_path"):
            reference_paths.append("results/matched_qat/" + fit[name])
        reference_paths.append("results/matched_qat/" + evaluation["architectures"][arch][seed]["export_equivalence"]["qat"]["path"])
specification = {
    "study": "Reviewer 7: class-dependent activation distortion and fixed precision restorations",
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "source_hashes": sources, "reference_hashes": {name: sha(ROOT / name) for name in reference_paths},
    "pilot_data_sha256": prior["pilot_data_sha256"], "original_dataset_sha256": prior["original_dataset_sha256"],
    "architectures": list(ARCHITECTURES), "seeds": list(SEEDS), "variants": list(VARIANTS),
    "focus_cases": [list(case) for case in FOCUS], "restoration_kinds": list(RESTORATIONS),
    "site_names": {arch: [name for name, m in get_model(arch).named_modules() if isinstance(m, QUANTIZED_WEIGHT_MODULES)] for arch in ARCHITECTURES},
    "statistics": list(STAT_NAMES), "beat_features": list(FEATURE_NAMES),
    "partitions": "Same 500 original-training calibration beats, full validation, and full test partitions. No retraining, range refit, seed exclusion, threshold/model/policy/checkpoint selection, or manuscript edits.",
    "observation": "Measure quantizer-input activations in the actual W4A4 stream, and prospectively apply the same grids to activations of its unrounded FP32 shadow stream without changing that FP32 stream. QAT shadow weights are from its selected trained checkpoint, not the original FP32 checkpoint. Other FP32 parameters/biases remain unchanged.",
    "definitions": "Outside-range: x below qmin*S or above qmax*S. Actual rounded overflow: round(x/S) outside integer bounds. Edge-code occupancy is NOT a clipping count; unsigned zero is an edge code. New zeroing requires x!=0 and output code=0. Report new-zero/nonzero pooled ratio separately from natural ReLU zeros. Relative error energy is summed per-beat MSE divided by summed per-beat input energy. Group rates average per beat; fixed layer shape makes these element-weighted rates equivalent within that layer.",
    "interventions": "All 45 models receive global activation-only, weight-only, and combined FP32 restorations (a fixed 2x2 precision factorial). Each of five prespecified failure cases additionally receives ALL eligible single-site activation-only, weight-only, and combined restorations on BOTH validation and test. Activation placement and every numeric scale stay frozen; biases/auxiliaries untouched; context restores the exact original weights and hooks after every intervention.",
    "failure_cases": "Cases were selected descriptively from already inspected results: original CNN42 false-V collapse, original Transformer42/45 degradation, and selected-PTQ versus QAT TCN45 failure/recovery. These are post-hoc controlled inference ablations, not an independent untouched confirmatory benchmark. Report every site/outcome, including harmful restorations, and do not promote a test-winning intervention to a proposed final model.",
    "features": "ECG inputs are per-beat z-score normalized, so waveform features describe standardized shape, not physiological voltage or raw R-wave amplitude. RR inputs are the existing clipped per-record-median-normalized pre/post RR values. Descriptive feature/distortion correlations are within class and do not establish morphology causation.",
    "uncertainty": "Summaries across five original training checkpoints on one fixed subject split and one calibration draw; not patient/record confidence intervals. N/V group comparisons use class-normalized rates, not raw sample counts. Correct/missed groups are defined separately by each stream's own predictions.",
    "artifacts": "Persist per-beat layer statistics and all baseline/shadow/restoration logits, predictions, probabilities and complete five-class metrics per model; save class/error-group summaries, immutable hashes, restoration definitions, prior-output reproduction checks and post-restoration equivalence. Save each completed model atomically to survive environment interruptions.",
    "compute": "Inference-only local CUDA analysis on the available GPU; do not start CPU training or require a new cloud allocation.",
}
path = out / "protocol.json"
if path.exists():
    old = json.loads(path.read_text())
    for key in ("compatible_protocol_sha256", "verification_amendments", "provenance_hashes"):
        if key in old:
            specification[key] = old[key]
    assert {k: v for k, v in old.items() if k != "created_utc"} == {k: v for k, v in specification.items() if k != "created_utc"}, "Do not silently change a frozen protocol"
    specification = old
path.write_text(json.dumps(specification, indent=2) + "\n")
print(path)
