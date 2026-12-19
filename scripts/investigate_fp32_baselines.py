"""Read current FP32 evidence without retraining or changing paper artifacts.

Run: python -B scripts/investigate_fp32_baselines.py
Outputs are written to results/fp32_baseline_investigation.json. Test-set breakdowns are exploratory.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
import torch.nn.functional as F
import wfdb
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import AAMI_MAPPING, CLASS_NAMES, RECORD_TO_SUBJECT
from models import get_model

OUT = ROOT / "results/fp32_baseline_investigation.json"
torch.set_num_threads(4)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(y, pred):
    cm = confusion_matrix(y, pred, labels=np.arange(5))
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = cm.diagonal()
    return {
        "support": support.tolist(),
        "predicted_counts": predicted.tolist(),
        "confusion_matrix": cm.tolist(),
        "accuracy": float(np.mean(y == pred)),
        "macro_f1": float(f1_score(y, pred, labels=np.arange(5), average="macro", zero_division=0)),
        "recall": dict(zip(CLASS_NAMES, np.divide(tp, support, out=np.zeros(5), where=support != 0).tolist())),
        "precision": dict(zip(CLASS_NAMES, np.divide(tp, predicted, out=np.zeros(5), where=predicted != 0).tolist())),
        "f1": dict(zip(CLASS_NAMES, f1_score(y, pred, labels=np.arange(5), average=None, zero_division=0).tolist())),
        "false_v_predictions": int(cm[:, 2].sum() - cm[2, 2]),
    }


def main():
    started = time.monotonic()
    data_path = ROOT / "data/mitbih_processed.npz"
    data = dict(np.load(data_path, allow_pickle=False))
    weights = np.clip(np.sqrt(len(data["y_train"]) / (5 * np.bincount(data["y_train"], minlength=5))), 0.5, 5).astype(np.float32)
    report = {
        "scope": "Current 15 FP32 checkpoints; no training, tuning, checkpoint replacement, or paper edits. Held-out breakdowns are exploratory.",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "wfdb": wfdb.__version__},
        "hashes": {str(p.relative_to(ROOT)): sha256(p) for p in [data_path, ROOT / "src/train.py", ROOT / "src/data_loader.py", ROOT / "src/models.py"]},
        "class_weights": weights.tolist(),
        "data": {},
        "models": {},
    }
    symbols_by_split = {}
    for split in ("train", "val", "test"):
        y, ids = data[f"y_{split}"], data[f"record_ids_{split}"]
        symbols = np.full(len(y), "", dtype="<U1")
        records = {}
        for rec in np.unique(ids):
            prefix = str(ROOT / "data/mitbih" / rec)
            header = wfdb.rdheader(prefix)
            ann = wfdb.rdann(prefix, "atr")
            for suffix in (".hea", ".atr"):
                raw_path = Path(prefix + suffix)
                report["hashes"][str(raw_path.relative_to(ROOT))] = sha256(raw_path)
            valid = [(int(s), sym) for s, sym in zip(ann.sample, ann.symbol) if sym in AAMI_MAPPING]
            samples = np.array([s for s, _ in valid])
            raw_symbols = np.array([sym for _, sym in valid])
            middle = np.arange(1, len(samples) - 1)
            middle = middle[(samples[middle] >= 99) & (samples[middle] + 99 <= header.sig_len)]
            raw_symbols = raw_symbols[middle]
            mask = ids == rec
            assert len(raw_symbols) == int(mask.sum()), (split, rec, "beat count")
            assert np.array_equal(np.array([AAMI_MAPPING[s] for s in raw_symbols]), y[mask]), (split, rec, "label order")
            median_rr = np.median(np.diff(samples) / header.fs)
            rr = np.stack([(samples[middle] - samples[middle - 1]) / header.fs,
                           (samples[middle + 1] - samples[middle]) / header.fs], axis=1)
            expected_rr = np.clip(2 * (rr / median_rr - 1), -2, 2).astype(np.float32)
            rr_error = float(np.max(np.abs(expected_rr - data[f"rr_{split}"][mask])))
            assert rr_error < 1e-6, (split, rec, "RR mismatch", rr_error)
            symbols[mask] = raw_symbols
            lead = header.sig_name.index("MLII") if "MLII" in header.sig_name else 0
            records[rec] = {"counts": np.bincount(y[mask], minlength=5).tolist(),
                            "symbols": {s: int(np.sum(raw_symbols == s)) for s in np.unique(raw_symbols)},
                            "lead": header.sig_name[lead], "max_rr_reconstruction_error": rr_error}
        symbols_by_split[split] = symbols
        x, rr = data[f"X_{split}"], data[f"rr_{split}"]
        assert np.isfinite(x).all() and np.isfinite(rr).all()
        assert x.shape == (len(y), 198) and rr.shape == (len(y), 2)
        assert np.array_equal(data[f"subject_ids_{split}"], np.array([RECORD_TO_SUBJECT[r] for r in ids]))
        means, stds = x.mean(axis=1), x.std(axis=1)
        report["data"][split] = {
            "beats": len(y), "records": records,
            "counts": np.bincount(y, minlength=5).tolist(),
            "symbols": {s: int(np.sum(symbols == s)) for s in np.unique(symbols)},
            "subject_ids": sorted(set(data[f"subject_ids_{split}"])),
            "finite_inputs": True, "raw_annotation_labels_and_rr_match": True,
            "max_abs_beat_mean": float(np.max(np.abs(means))),
            "max_abs_beat_std_minus_one": float(np.max(np.abs(stds - 1))),
            "rr_class_quantiles_p10_p50_p90": {
                c: np.quantile(rr[y == i], [0.1, 0.5, 0.9], axis=0).tolist()
                for i, c in enumerate(CLASS_NAMES) if np.any(y == i)
            },
            "always_n": describe(y, np.zeros_like(y)),
            "v_prevalence": float(np.mean(y == 2)),
        }
        print("DATA", split, report["data"][split]["counts"], report["data"][split]["symbols"], flush=True)
    subjects = [set(report["data"][s]["subject_ids"]) for s in ("train", "val", "test")]
    assert not any(subjects[i] & subjects[j] for i in range(3) for j in range(i + 1, 3))
    report["subject_disjointness_verified"] = True
    reference = json.loads((ROOT / "results/training_seed_uncertainty.json").read_text())
    for arch in ("cnn", "tcn", "transformer"):
        report["models"][arch] = {}
        for seed in range(42, 47):
            stem = f"{arch}_fp32" + ("" if seed == 42 else f"_seed{seed}")
            checkpoint = ROOT / "checkpoints" / f"{stem}_best.pth"
            saved = json.loads((ROOT / "results" / f"{stem}_results.json").read_text())
            best = min(saved["history"], key=lambda row: row["val_loss"])
            result = {"checkpoint": str(checkpoint.relative_to(ROOT)), "sha256": sha256(checkpoint),
                      "history_selected_epoch": best["epoch"], "history_best": best,
                      "history_last": saved["history"][-1], "splits": {}}
            model = get_model(arch).eval()
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            for split in ("train", "val", "test"):
                y = data[f"y_{split}"]
                x, rr = torch.from_numpy(data[f"X_{split}"]), torch.from_numpy(data[f"rr_{split}"])
                with torch.inference_mode():
                    logits = torch.cat([model(x[i:i + 256], rr[i:i + 256]) for i in range(0, len(y), 256)])
                    probabilities = logits.softmax(dim=1).numpy()
                    losses = F.cross_entropy(logits, torch.from_numpy(y), weight=torch.from_numpy(weights), reduction="none").numpy()
                pred = logits.argmax(dim=1).numpy()
                metrics = describe(y, pred)
                metrics["weighted_cross_entropy"] = float(losses.sum(dtype=np.float64) / weights[y].sum(dtype=np.float64))
                metrics["weighted_loss_fraction_by_class"] = {
                    c: float(losses[y == i].sum(dtype=np.float64) / losses.sum(dtype=np.float64))
                    for i, c in enumerate(CLASS_NAMES)
                }
                # Historical evaluator incorrectly averaging weighted batch means
                # by sample count (batch 512), rather than sum of target weights.
                legacy_loss = sum(float(losses[i:i + 512].sum(dtype=np.float64)
                                        / weights[y[i:i + 512]].sum(dtype=np.float64))
                                  * len(y[i:i + 512]) for i in range(0, len(y), 512)) / len(y)
                metrics["legacy_sample_weighted_batch_loss_512"] = legacy_loss
                metrics["pr_auc"] = {c: float(average_precision_score(y == i, probabilities[:, i])) if np.any(y == i) else None for i, c in enumerate(CLASS_NAMES)}
                metrics["per_record"] = {rec: describe(y[mask], pred[mask]) for rec in np.unique(data[f"record_ids_{split}"]) if (mask := data[f"record_ids_{split}"] == rec).any()}
                symbols = symbols_by_split[split]
                metrics["per_symbol"] = {s: describe(y[symbols == s], pred[symbols == s]) for s in np.unique(symbols)}
                result["splits"][split] = metrics
                if split == "test":
                    assert metrics["confusion_matrix"] == saved["confusion_matrix"], (arch, seed, "saved confusion mismatch")
                    ref = reference["architectures"][arch]["per_seed"][str(seed)]["FP32"]
                    for key, value in {"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                                       "class_v_sensitivity": metrics["recall"]["V"], "class_v_precision": metrics["precision"]["V"],
                                       "class_v_pr_auc": metrics["pr_auc"]["V"]}.items():
                        assert abs(value - ref[key]) < 1e-6, (arch, seed, key, value, ref[key])
                    result["saved_confusion_and_five_seed_metrics_reproduced"] = True
                if split == "val":
                    result["selected_history_val_accuracy_matches"] = abs(metrics["accuracy"] - best["val_acc"]) < 1e-9
                    result["val_loss_history_minus_current"] = best["val_loss"] - metrics["weighted_cross_entropy"]
                    result["val_loss_history_minus_legacy_aggregation"] = best["val_loss"] - legacy_loss
                print(arch, seed, split, "acc", round(100 * metrics["accuracy"], 2),
                      "macroF1", round(100 * metrics["macro_f1"], 2),
                      "Vrec", round(100 * metrics["recall"]["V"], 2),
                      "Srec", round(100 * metrics["recall"]["S"], 2), flush=True)
            report["models"][arch][str(seed)] = result
            OUT.write_text(json.dumps(report, indent=2) + "\n")
    report["elapsed_seconds"] = time.monotonic() - started
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print("COMPLETE", OUT, "seconds", round(report["elapsed_seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
