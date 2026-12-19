"""Package original 15 checkpoints and freeze the cross-seed PTQ comparison."""
from pathlib import Path
import json
import shutil
import sys
import tarfile
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from activation_range_pilot import POLICIES
from per_channel_ptq_pilot import sha
from ptq_confirmation import ARCHITECTURES, SEEDS
from quantize_eval import get_calibration_indices

OUT = ROOT / "results/ptq_confirmation"
OUT.mkdir(parents=True, exist_ok=True)
existing_protocol = json.loads((OUT / "protocol.json").read_text()) if (OUT / "protocol.json").exists() else None
dataset_path = ROOT / "data/mitbih_processed.npz"
stage = Path(tempfile.mkdtemp(prefix="ptq-confirm-"))
bundle = stage / "ptq-confirm"
(bundle / "src").mkdir(parents=True)
(bundle / "checkpoints").mkdir()

source_files = [
    "src/models.py",
    "src/quantization_contract.py",
    "src/quantize_eval.py",
    "src/per_channel_ptq_pilot.py",
    "src/activation_range_pilot.py",
    "src/relu_signedness_pilot.py",
    "src/ptq_confirmation.py",
]
source_hashes = {}
for relative in source_files:
    source_hashes[relative] = sha(ROOT / relative)
    shutil.copy2(ROOT / relative, bundle / relative)

# Build pilot_data.npz from data/mitbih_processed.npz (or reuse persistent cache if present)
cached_pilot = ROOT / "data/revision_qat_inputs/pilot_data.npz"
if cached_pilot.exists():
    shutil.copy2(cached_pilot, bundle / "pilot_data.npz")
else:
    with np.load(dataset_path, allow_pickle=False) as raw:
        cal_idx = get_calibration_indices(raw["y_train"], num_samples=500, strategy="stratified", seed=42)
        np.savez_compressed(
            bundle / "pilot_data.npz",
            X_cal=raw["X_train"][cal_idx],
            rr_cal=raw["rr_train"][cal_idx],
            y_cal=raw["y_train"][cal_idx],
            X_val=raw["X_val"],
            rr_val=raw["rr_val"],
            y_val=raw["y_val"],
            X_test=raw["X_test"],
            rr_test=raw["rr_test"],
            y_test=raw["y_test"],
            record_ids_test=raw["record_ids_test"],
        )

checkpoints = {}
for architecture in ARCHITECTURES:
    checkpoints[architecture] = {}
    for seed in SEEDS:
        name = f"{architecture}_fp32_best.pth" if seed == 42 else f"{architecture}_fp32_seed{seed}_best.pth"
        source = ROOT / "checkpoints" / name
        relative = f"checkpoints/{name}"
        checkpoints[architecture][str(seed)] = {"path": relative, "sha256": sha(source)}
        shutil.copy2(source, bundle / relative)
spec = {
    "study": "Original CNN/TCN/Transformer checkpoints, seeds 42--46: stronger W4A4 PTQ follow-up",
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "source_hashes": source_hashes,
    "original_dataset_sha256": sha(dataset_path) if dataset_path.exists() else (existing_protocol or {}).get("original_dataset_sha256", ""),
    "pilot_data_sha256": sha(bundle / "pilot_data.npz"),
    "checkpoints": checkpoints,
    "architectures": list(ARCHITECTURES), "seeds": list(SEEDS), "policies": POLICIES,
    "calibration": (existing_protocol or {}).get("calibration", {"num_samples": 500, "strategy": "stratified", "seed": 42}),
    "fixed": "Original paper checkpoints and subject-disjoint splits; 500 fixed uniformly sampled original-training calibration beats; signed [-7,7] W4A4; BatchNorm folding and original Conv1d/Linear output coverage; FP32 auxiliaries/normalization/pooling/softmax; TF32 disabled and deterministic cuDNN inference",
    "range_rules": "Same max, 99/99.5/99.9/99.99 percentiles, and 81-point [0.2,1.0]*max calibration-MSE grid as the prior pilot. Each seed fits its layer scales without labels from its own weight-quantized calibration activations. PC candidate records are shared across policies within each checkpoint.",
    "unsigned": "Extra CNN-only unsigned-after-ReLU candidate at signed-MSE-derived positive bounds; final head remains signed. Signed relocation equality checked on all 500 calibration beats per CNN seed. No unsigned conversion of Transformer GELU or TCN shared-ReLU/residual blocks is attempted.",
    "selection": "One shared policy per architecture: maximize the mean validation Class-V AP across all five seeds; ties use mean V F1, then mean five-class Macro-F1, then fixed policy order. Record both best common signed policy and best overall policy (CNN adds unsigned_mse). Complete all 15 development runs and save selection before loading any test arrays.",
    "test_arms": "FP32; original per-tensor/max W4A4; per-channel/max; per-channel/MSE; validation-selected signed and overall policy; CNN unsigned_mse extra control. Deduplicate identical policies. No other percentile candidate receives test evaluation.",
    "metric_scope": "Mean and sample SD (ddof=1) across paired training seeds, on one fixed subject split and one calibration draw; not patient confidence intervals or calibration/split uncertainty. Selection uses these same development seeds, so seed SD is conditional on the selected policy.",
    "scope": "No retraining, QAT, W8A8/W4A8 update, external dataset evaluation, integer-only deployment, or manuscript replacement. Follow-up motivated by inspected pilot data and pre-existing checkpoints, not an independent new untouched benchmark.",
}
path = OUT / "protocol.json"
if path.exists():
    existing = json.loads(path.read_text())
    assert {k: v for k, v in existing.items() if k != "created_utc"} == {k: v for k, v in spec.items() if k != "created_utc"}
    spec = existing
path.write_text(json.dumps(spec, indent=2) + "\n")
shutil.copy2(path, bundle / "protocol.json")
archive = stage / "iccit-confirm.tar.gz"
with tarfile.open(archive, "w:gz") as tar:
    tar.add(bundle, arcname=bundle.name)
(OUT / "local_bundle.json").write_text(json.dumps({"bundle_root": str(bundle), "archive": str(archive), "archive_sha256": sha(archive)}, indent=2) + "\n")
print(json.dumps({"bundle": str(bundle), "archive": str(archive), "bytes": archive.stat().st_size}))
