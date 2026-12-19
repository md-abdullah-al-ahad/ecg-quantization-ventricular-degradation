"""Train and evaluate the five-seed ECG TinyML uncertainty audit.

Training seeds measure optimization variability and are intentionally distinct
from patient-cluster bootstrap uncertainty. Each trained checkpoint is
evaluated on the same held-out MIT-BIH test partition. PTQ uses one fixed
primary random calibration sample (seed 42) so the reported standard
deviation isolates training variability rather than calibration resampling.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data_loader import CLASS_NAMES, load_data
from models import get_model
from quantization_contract import PRECISION_CONFIGS
from quantize_eval import (
    QuantizedModelWrapper,
    build_calibration_dataset,
    compute_metrics,
    run_inference_with_scores,
)
from train import train_model


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
ARCHITECTURES = ("cnn", "tcn", "transformer")
REGIMES = ("FP32", "W8A8", "W4A8", "W4A4")
METRICS = (
    "accuracy",
    "macro_f1",
    "class_v_sensitivity",
    "class_v_precision",
    "class_v_pr_auc",
)


def parse_csv(value: str, cast=str):
    return tuple(cast(item.strip()) for item in value.split(",") if item.strip())


def checkpoint_path(model_name: str, seed: int) -> str:
    seeded = os.path.join(
        CHECKPOINT_DIR, f"{model_name}_fp32_seed{seed}_best.pth"
    )
    if os.path.exists(seeded):
        return seeded
    # The original repository checkpoints were deterministically trained with
    # hard-coded seed 42. Reuse them without duplicating or overwriting files.
    if seed == 42:
        legacy = os.path.join(CHECKPOINT_DIR, f"{model_name}_fp32_best.pth")
        if os.path.exists(legacy):
            return legacy
    return seeded


def select_metrics(metrics: Dict) -> Dict[str, float]:
    return {
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "class_v_sensitivity": float(metrics["sensitivity"]["V"]),
        "class_v_precision": float(metrics["precision"]["V"]),
        "class_v_pr_auc": float(metrics["class_v_pr_auc"]),
    }


def aggregate_seed_metrics(per_seed: Dict[str, Dict]) -> Dict[str, Dict]:
    """Return sample mean and sample SD across training seeds."""
    aggregate = {}
    for regime in REGIMES:
        aggregate[regime] = {}
        for metric in METRICS:
            values = np.asarray(
                [per_seed[str(seed)][regime][metric] for seed in sorted(map(int, per_seed))],
                dtype=np.float64,
            )
            aggregate[regime][metric] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                "values": values.tolist(),
            }
    return aggregate


def train_missing(
    architectures: Iterable[str],
    seeds: Iterable[int],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    threads: int,
) -> None:
    for seed in seeds:
        for model_name in architectures:
            path = checkpoint_path(model_name, seed)
            if os.path.exists(path):
                print(
                    f"[Seed audit] Reusing {model_name} seed {seed}: {path}",
                    flush=True,
                )
                continue
            train_model(
                model_name,
                epochs=epochs,
                batch_size=batch_size,
                lr=learning_rate,
                num_threads=threads,
                seed=seed,
            )


def write_latex_table(results: Dict) -> str:
    labels = {
        "cnn": "1D CNN",
        "tcn": "TCN",
        "transformer": "Tiny Transformer",
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Training-seed uncertainty on the 19,190-beat MIT-BIH test set. Values are mean$\pm$sample SD across five independently trained models (seeds 42--46). PTQ uses the same primary random calibration sample for every seed.}",
        r"\label{tab:training_seed_uncertainty}",
        r"\resizebox{0.92\textwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Architecture} & \textbf{Precision} & \textbf{Accuracy (\%)} & \textbf{Macro-F1 (\%)} & \textbf{Sens(V) (\%)} & \textbf{Prec(V) (\%)} & \textbf{PR-AUC(V) (\%)} \\",
        r"\midrule",
    ]
    for architecture in ARCHITECTURES:
        aggregate = results["architectures"][architecture]["aggregate"]
        for index, regime in enumerate(REGIMES):
            cells = []
            for metric in METRICS:
                item = aggregate[regime][metric]
                cells.append(f"{item['mean'] * 100:.2f}$\\pm${item['sd'] * 100:.2f}")
            architecture_label = labels[architecture] if index == 0 else ""
            lines.append(
                f"{architecture_label} & {regime} & " + " & ".join(cells) + r" \\"
            )
        if architecture != ARCHITECTURES[-1]:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    output = "\n".join(lines)
    path = os.path.join(RESULTS_DIR, "table_training_seed_uncertainty.tex")
    with open(path, "w") as output_file:
        output_file.write(output)
    print(f"Saved training-seed table to: {path}", flush=True)
    return path


def run_seed_audit(
    architectures: Iterable[str] = ARCHITECTURES,
    seeds: Iterable[int] = DEFAULT_SEEDS,
    *,
    calibration_samples: int = 500,
    calibration_seed: int = 42,
    batch_size: int = 512,
    epochs: int = 15,
    learning_rate: float = 2e-3,
    threads: int = 8,
    train_missing_checkpoints: bool = False,
) -> Dict:
    architectures = tuple(architectures)
    seeds = tuple(sorted(seeds))
    unknown = set(architectures) - set(ARCHITECTURES)
    if unknown:
        raise ValueError(f"Unknown architectures: {sorted(unknown)}")
    if len(seeds) < 2:
        raise ValueError("At least two training seeds are required to estimate sample SD")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    if train_missing_checkpoints:
        train_missing(
            architectures,
            seeds,
            epochs=epochs,
            batch_size=256,
            learning_rate=learning_rate,
            threads=threads,
        )

    missing = [
        checkpoint_path(model_name, seed)
        for model_name in architectures
        for seed in seeds
        if not os.path.exists(checkpoint_path(model_name, seed))
    ]
    if missing:
        raise FileNotFoundError(
            "Missing seeded checkpoints; rerun with --train-missing:\n" + "\n".join(missing)
        )

    torch.set_num_threads(threads)
    data = load_data()
    calibration_x, calibration_rr, _ = build_calibration_dataset(
        data,
        strategy="stratified",
        num_samples=calibration_samples,
        random_seed=calibration_seed,
    )
    y_test = data["y_test"]
    test_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(data["X_test"]),
            torch.from_numpy(data["rr_test"]),
            torch.from_numpy(y_test),
        ),
        batch_size=batch_size,
        shuffle=False,
    )

    results = {
        "description": "Training-seed uncertainty with fixed random PTQ calibration",
        "metric_scale": "fraction",
        "training": {
            "seeds": list(seeds),
            "epochs": epochs,
            "checkpoint_selection": "minimum validation loss",
            "sd_definition": "sample standard deviation (ddof=1)",
        },
        "calibration": {
            "strategy": "stratified",
            "samples": calibration_samples,
            "seed": calibration_seed,
            "held_fixed_across_training_seeds": True,
        },
        "architectures": {},
    }

    for model_name in architectures:
        print(f"\n[Seed audit] Evaluating {model_name.upper()}", flush=True)
        per_seed = {}
        for seed in seeds:
            path = checkpoint_path(model_name, seed)
            base_model = get_model(model_name, num_classes=len(CLASS_NAMES))
            base_model.load_state_dict(
                torch.load(path, weights_only=True, map_location="cpu")
            )
            base_model.eval()

            seed_results = {"checkpoint": os.path.relpath(path, PROJECT_ROOT)}
            predictions, scores = run_inference_with_scores(base_model, test_loader)
            seed_results["FP32"] = select_metrics(
                compute_metrics(y_test, predictions, scores)
            )
            for regime, (weight_bits, activation_bits) in PRECISION_CONFIGS.items():
                quantized = QuantizedModelWrapper(
                    base_model,
                    weight_bits=weight_bits,
                    activation_bits=activation_bits,
                    percentile=100.0,
                )
                quantized.record_activations(calibration_x, calibration_rr)
                quantized.finalize_calibration()
                predictions, scores = run_inference_with_scores(quantized, test_loader)
                seed_results[regime] = select_metrics(
                    compute_metrics(y_test, predictions, scores)
                )

            per_seed[str(seed)] = seed_results
            print(
                f"  seed {seed}: "
                + " | ".join(
                    f"{regime} Acc={seed_results[regime]['accuracy']*100:.2f}% "
                    f"Sens(V)={seed_results[regime]['class_v_sensitivity']*100:.2f}%"
                    for regime in REGIMES
                ),
                flush=True,
            )

        results["architectures"][model_name] = {
            "per_seed": per_seed,
            "aggregate": aggregate_seed_metrics(per_seed),
        }

    output_path = os.path.join(RESULTS_DIR, "training_seed_uncertainty.json")
    with open(output_path, "w") as output_file:
        json.dump(results, output_file, indent=2)
    print(f"\nSaved training-seed audit to: {output_path}", flush=True)
    write_latex_table(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Five-seed ECG TinyML uncertainty audit")
    parser.add_argument("--models", default=",".join(ARCHITECTURES))
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--train-missing", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--calibration-samples", type=int, default=500)
    parser.add_argument("--calibration-seed", type=int, default=42)
    args = parser.parse_args()

    run_seed_audit(
        architectures=parse_csv(args.models),
        seeds=parse_csv(args.seeds, int),
        calibration_samples=args.calibration_samples,
        calibration_seed=args.calibration_seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        threads=args.threads,
        train_missing_checkpoints=args.train_missing,
    )
