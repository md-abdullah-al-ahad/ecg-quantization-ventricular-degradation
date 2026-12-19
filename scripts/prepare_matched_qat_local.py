"""Recreate hash-identical frozen inputs on persistent disk for CUDA resume."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/revision_qat_inputs"
OUT.mkdir(parents=True, exist_ok=True)
protocol = json.loads((ROOT / "results/matched_qat/protocol.json").read_text())
source = ROOT / "data/mitbih_processed.npz"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert sha(source) == protocol["original_dataset_sha256"]
with np.load(source, allow_pickle=False) as data:
    indices = np.random.RandomState(42).choice(len(data["y_train"]), 500, replace=False)
    pilot = {f"{key}_calibration": data[f"{key}_train"][indices]
             for key in ("X", "rr", "y", "record_ids", "subject_ids")}
    pilot.update({f"{key}_{split}": data[f"{key}_{split}"] for split in ("val", "test")
                  for key in ("X", "rr", "y", "record_ids", "subject_ids")})
    pilot["calibration_indices"] = indices
    np.savez_compressed(OUT / "pilot_data.npz", **pilot)
    np.savez_compressed(OUT / "training_data.npz", **{key: data[key] for key in ("X_train", "rr_train", "y_train")})
assert sha(OUT / "pilot_data.npz") == protocol["pilot_data_sha256"]
assert sha(OUT / "training_data.npz") == protocol["training_data_sha256"]
print("Persistent training/calibration/validation/test input hashes match the frozen protocol:", OUT)
