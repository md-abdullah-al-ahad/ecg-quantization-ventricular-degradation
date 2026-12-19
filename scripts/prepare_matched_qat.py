"""Freeze the paired QAT protocol and package original data for Colab."""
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
from per_channel_ptq_pilot import sha

OUT = ROOT / "results/matched_qat"
OUT.mkdir(parents=True, exist_ok=True)
prior_dir = ROOT / "results/ptq_confirmation"
prior = json.loads((prior_dir / "protocol.json").read_text())
metadata = json.loads((prior_dir / "local_bundle.json").read_text())
pilot = Path(metadata["bundle_root"]) / "pilot_data.npz"
if not pilot.exists():
    pilot = ROOT / "data/revision_qat_inputs/pilot_data.npz"
assert pilot.exists() and sha(pilot) == prior["pilot_data_sha256"]
original = ROOT / "data/mitbih_processed.npz"
assert sha(original) == prior["original_dataset_sha256"]
stage = Path(tempfile.mkdtemp(prefix="iccit-matched-qat-"))
bundle = stage / "iccit-matched-qat"
(bundle / "src").mkdir(parents=True)
(bundle / "checkpoints").mkdir()
files = {**prior["source_hashes"], "src/matched_qat.py": sha(ROOT / "src/matched_qat.py")}
for relative, expected in files.items():
    assert sha(ROOT / relative) == expected
    shutil.copy2(ROOT / relative, bundle / relative)
for architectures in prior["checkpoints"].values():
    for checkpoint in architectures.values():
        source = ROOT / checkpoint["path"]
        assert sha(source) == checkpoint["sha256"]
        shutil.copy2(source, bundle / checkpoint["path"])
with np.load(original, allow_pickle=False) as data:
    assert len(data["y_train"]) == 71073
    train_subjects = set(data["subject_ids_train"])
    assert not train_subjects & set(data["subject_ids_val"])
    assert not train_subjects & set(data["subject_ids_test"])
    arrays = {key: data[key] for key in ("X_train", "rr_train", "y_train")}
    np.savez_compressed(bundle / "training_data.npz", **arrays)
    counts = np.bincount(arrays["y_train"], minlength=5).tolist()
shutil.copy2(pilot, bundle / "pilot_data.npz")
for name in ("development.json", "selection.json"):
    shutil.copy2(prior_dir / name, bundle / ("ptq_" + name))
protocol = {
    "study": "Matched selected-recipe W4A4 QAT versus equal-budget FP32 fine-tuning, 3 architectures x 5 original seeds",
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "source_hashes": files, "checkpoints": prior["checkpoints"],
    "original_dataset_sha256": prior["original_dataset_sha256"],
    "training_data_sha256": sha(bundle / "training_data.npz"), "pilot_data_sha256": sha(pilot),
    "ptq_development_sha256": sha(bundle / "ptq_development.json"),
    "ptq_selection_sha256": sha(bundle / "ptq_selection.json"),
    "architectures": prior["architectures"], "seeds": prior["seeds"], "training_counts_N_S_V_F_Q": counts,
    "selected_policies": {a: p["selected_overall"] for a, p in json.loads((prior_dir / "selection.json").read_text())["architectures"].items()},
    "training": {"epochs": 5, "learning_rate": 0.0002, "batch_size": 256,
                 "optimizer": "Adam, default betas/epsilon, no weight decay/scheduler/gradient clipping",
                 "loss": "weighted cross entropy; sqrt inverse class frequency, clipped to [0.5,5], training labels only"},
    "matched_contract": "Inference BatchNorm folded before BOTH arms; no running BN updates. QAT weights Conv1d/Linear only, axis-0 max [-7,7], recomputed from FP32 shadow weights each forward with detached scales. Activation numeric scales/placements are frozen from selected PTQ, no EMA, range refitting, or learned scales. CNN hidden unsigned 0..15 after ReLU; final head and all TCN/Transformer activations signed [-7,7]. Biases, positional embeddings, LayerNorm and auxiliary arithmetic remain FP32 and trainable as applicable. No autocast or TF32. Float64 intermediates reproduce CPU float32 weight-scale/grid division; convolution/linear weights, network arithmetic, and gradients stay float32. Activation divisors retain original PTQ Python-scalar arithmetic.",
    "gradient": "Clipped straight-through derivative equals 1 within [qmin*scale,qmax*scale], zero outside; no scale gradients.",
    "paired_control": "Same original checkpoint, folded topology, 5 epochs, optimizer, training loss, seed, minibatch order, and dropout RNG initialization for QAT/FP32 fine-tuning. No architecture/loss/hyperparameter search. FP32 control quantization disabled. All original train beats used each epoch.",
    "checkpoint_selection": "Per arm/seed maximize validation V AP, ties V F1 then five-class Macro-F1; retain earlier epoch on exact tie. Epoch 0 eligible, so validation may choose no fine-tuning. Finish and save all 30 checkpoint selections before loading test arrays. Also report complete development curves, including final-epoch validation metrics.",
    "checks": "Preflight ALL 15 initial QAT models before any new training: quantized weights and full validation logits must exactly equal selected PTQ. Activation buffers fixed through training; best QAT and FP32 test logits must exactly equal materialized inference models. Save original and materialized checkpoints and all selected validation/test probabilities and predictions.",
    "test_arms": ["original_FP32", "selected_PTQ", "fp32_finetune", "qat"],
    "limits": "Fixed original subject-disjoint split and one calibration draw; mean/sample SD across five paired training seeds conditional on previously validation-selected quantizer. Existing data/test inspected in earlier studies; not a new untouched holdout. QAT is frozen-range selected-recipe fine-tuning, not a reproduction of legacy per-tensor/EMA QAT or comprehensive optimizer search; no external datasets/integer kernels/manuscript replacement. Original checkpoint recipe inconsistencies remain inherited.",
}
path = OUT / "protocol.json"
if path.exists():
    old = json.loads(path.read_text())
    if "amendments" in old:
        protocol["amendments"] = old["amendments"]
    assert {k: v for k, v in old.items() if k != "created_utc"} == {k: v for k, v in protocol.items() if k != "created_utc"}, "Do not silently change a frozen protocol"
    protocol = old
path.write_text(json.dumps(protocol, indent=2) + "\n")
shutil.copy2(path, bundle / "protocol.json")
if (OUT / "protocol_v1.json").exists():
    shutil.copy2(OUT / "protocol_v1.json", bundle / "protocol_v1.json")
if (OUT / "protocol_v2.json").exists():
    shutil.copy2(OUT / "protocol_v2.json", bundle / "protocol_v2.json")
archive = stage / "iccit-matched-qat.tar.gz"
with tarfile.open(archive, "w:gz") as tar:
    tar.add(bundle, arcname=bundle.name)
(OUT / "local_bundle.json").write_text(json.dumps({"bundle_root": str(bundle), "archive": str(archive), "archive_sha256": sha(archive)}, indent=2) + "\n")
print(json.dumps({"bundle": str(bundle), "archive": str(archive), "bytes": archive.stat().st_size}))
