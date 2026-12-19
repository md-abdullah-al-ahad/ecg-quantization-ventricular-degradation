"""Prespecified development-only FP32 revision study; preserves published evidence.

Run with .venv/bin/python -B src/fp32_revision.py all --jobs 3.
Individual stages: prepare, pilot, select, final, evaluate. Training never loads
test arrays. Only evaluate reads test beats, after selection and all 15 fits.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data_loader import CLASS_NAMES, RECORD_TO_SUBJECT, TEST_RECORDS, TRAIN_RECORDS, VAL_RECORDS
from models import get_model
from train import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/fp32_revision"
CHECKPOINTS = ROOT / "checkpoints/fp32_revision"
DATA = ROOT / "data/mitbih_processed.npz"
ARCHITECTURES = ("transformer", "tcn", "cnn")
SEEDS = (42, 43, 44, 45, 46)
RECIPES = {
    "reference": {"optimizer": "Adam", "lr": 0.002, "weight_decay": 0.0,
                  "epochs": 15, "rr_mask_probability": 0.0, "waveform_noise_sd": 0.0},
    "regularized": {"optimizer": "AdamW", "lr": 0.0005, "weight_decay": 0.01,
                    "epochs": 20, "rr_mask_probability": 0.25, "waveform_noise_sd": 0.02},
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def development_data():
    # Deliberately accesses only development arrays from the compressed file.
    # np.load is lazy: no test arrays are requested here.
    with np.load(DATA, allow_pickle=False) as data:
        arrays = {key: np.concatenate([data[f"{key}_train"], data[f"{key}_val"]])
                  for key in ("X", "rr", "y", "record_ids")}
    validation_records = sorted((set(VAL_RECORDS) - {"109"}) | {"200"})
    validation = np.isin(arrays["record_ids"], validation_records)
    result = {f"{key}_{split}": value[mask] for key, value in arrays.items()
              for split, mask in (("train", ~validation), ("val", validation))}
    for split in ("train", "val"):
        ids = set(result[f"record_ids_{split}"])
        assert not ids & set(TEST_RECORDS)
        subjects = {RECORD_TO_SUBJECT[r] for r in ids}
        assert not subjects & {RECORD_TO_SUBJECT[r] for r in TEST_RECORDS}
    assert not set(result["record_ids_train"]) & set(result["record_ids_val"])
    assert {"201", "202", "109"} <= set(result["record_ids_train"])
    assert "200" in set(result["record_ids_val"])
    return result


def protocol():
    return json.loads((OUTPUT / "protocol.json").read_text())


def verify_sources():
    specification = protocol()
    for relative, expected in specification["source_hashes"].items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError(f"Source changed since protocol freeze: {relative}")
    if digest(DATA) != specification["dataset_sha256"]:
        raise RuntimeError("Processed dataset changed since protocol freeze")
    return specification


def prepare():
    data = development_data()
    spec = {
        "study": "ICCIT 2844 FP32 baseline revision, version 1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_hashes": {f"src/{name}": digest(ROOT / "src" / name) for name in
                          ("fp32_revision.py", "models.py", "train.py", "data_loader.py", "quantize_eval.py", "quantization_contract.py")},
        "dataset_sha256": digest(DATA),
        "split_change": "Swap development records 109 (validation to training) and 200 (training to validation). Test records are unchanged.",
        "split_rationale": "Include raw L annotation examples in training and validation using development records; retain validation V coverage. New protocol, not a new seed of the old split.",
        "partitions": {split: {"records": sorted(set(data[f"record_ids_{split}"])),
                               "subjects": sorted({RECORD_TO_SUBJECT[r] for r in data[f"record_ids_{split}"]}),
                               "beats": len(data[f"y_{split}"]),
                               "counts_N_S_V_F_Q": np.bincount(data[f"y_{split}"], minlength=5).tolist()}
                       for split in ("train", "val")},
        "test_records": sorted(TEST_RECORDS),
        "recipes": RECIPES,
        "architecture_changes": "None; use existing models.py including existing classifier dropout probabilities.",
        "batch_size": 256, "threads_per_job": 2, "pilot_seed": 42, "final_seeds": list(SEEDS),
        "class_weights": "sqrt inverse training frequency clipped to [0.5,5], recomputed for revised training partition",
        "checkpoint_selection": "Maximum validation five-class Macro-F1; ties broken by Class-V average precision, then lower weighted validation loss.",
        "recipe_selection": "Choose separately per architecture by pilot seed-42 selected checkpoint on the same validation set; exact ties prefer reference.",
        "scheduler": {"reference": "ReduceLROnPlateau on global weighted validation cross-entropy, factor 0.5, patience 3",
                      "regularized": "CosineAnnealingLR to lr/20 over 20 epochs"},
        "early_stopping": "None: complete the fixed epoch budget; keep best checkpoint by prespecified validation objective.",
        "loss_aggregation": "Sum weighted cross-entropy numerators divided by sum of target class weights, consistently for all seeds.",
        "ptq": "After all fits: existing folded per-tensor symmetric max quantizer, W8A8/W4A8/W4A4; fixed uniform random 500-beat revised-training calibration sample, seed 42.",
        "test_policy": "No test arrays in preparation, training, or selection. Test evaluation only after all 15 selected-recipe fits. Test has been inspected previously; revised results are not a newly untouched holdout. No retuning after test evaluation.",
        "comparison_scope": "Split and recipe can both change; comparison with original results does not isolate one causal training improvement. Seed 42 participates in recipe selection and the final five-seed summary.",
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
    }
    path = OUTPUT / "protocol.json"
    if path.exists():
        verify_sources()
        print("Existing frozen protocol verified", flush=True)
        return
    write_json(path, spec)
    print("FROZEN", path, spec["partitions"], flush=True)


def run_path(arch, recipe, seed):
    return OUTPUT / "runs" / f"{arch}_{recipe}_seed{seed}.json"


def checkpoint_path(arch, recipe, seed, objective="macro"):
    return CHECKPOINTS / f"{arch}_{recipe}_seed{seed}_{objective}_best.pth"


def objective(metrics):
    return metrics["macro_f1"], metrics["class_v_pr_auc"], -metrics["loss"]


def train_one(arch, recipe, seed):
    spec = verify_sources()
    path = run_path(arch, recipe, seed)
    if path.exists() and json.loads(path.read_text()).get("complete"):
        result = json.loads(path.read_text())
        for key in ("macro_checkpoint", "loss_checkpoint"):
            assert digest(ROOT / result[key]["path"]) == result[key]["sha256"]
        print("REUSE", arch, recipe, seed, flush=True)
        return
    torch.set_num_threads(spec["threads_per_job"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = development_data()
    config = spec["recipes"][recipe]
    loaders = {split: DataLoader(TensorDataset(*(torch.from_numpy(data[f"{k}_{split}"]) for k in ("X", "rr", "y"))),
                                 batch_size=spec["batch_size"] if split == "train" else 512,
                                 shuffle=split == "train", num_workers=0)
               for split in ("train", "val")}
    counts = np.maximum(np.bincount(data["y_train"], minlength=5), 1)
    weights = np.clip(np.sqrt(len(data["y_train"]) / (5 * counts)), 0.5, 5).astype(np.float32)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
    model = get_model(arch)
    if recipe == "reference":
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    else:
        decay = [p for p in model.parameters() if p.ndim > 1]
        no_decay = [p for p in model.parameters() if p.ndim <= 1]
        optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": config["weight_decay"]},
                                       {"params": no_decay, "weight_decay": 0.0}], lr=config["lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=config["lr"] / 20)
    history = []
    best_macro = best_loss = None
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        loss_numerator = weight_denominator = 0.0
        correct = total = 0
        epoch_start = time.monotonic()
        for x, rr, y in loaders["train"]:
            if config["rr_mask_probability"]:
                rr = rr * (torch.rand(len(rr), 1) >= config["rr_mask_probability"])
            if config["waveform_noise_sd"]:
                x = x + torch.randn_like(x) * config["waveform_noise_sd"]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, rr)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            denominator = float(criterion.weight[y].sum())
            loss_numerator += float(loss.detach()) * denominator
            weight_denominator += denominator
            correct += int((logits.argmax(1) == y).sum())
            total += len(y)
        validation = evaluate(model, loaders["val"], criterion, torch.device("cpu"))
        if not np.isfinite(validation["loss"]):
            raise RuntimeError(f"Nonfinite loss in {arch} {recipe} seed {seed}")
        row = {"epoch": epoch, "train_loss": loss_numerator / weight_denominator,
               "train_accuracy": correct / total, "learning_rate": optimizer.param_groups[0]["lr"],
               "validation": validation, "seconds": time.monotonic() - epoch_start}
        history.append(row)
        if best_macro is None or objective(validation) > objective(best_macro["validation"]):
            best_macro = row
            torch.save(model.state_dict(), checkpoint_path(arch, recipe, seed))
        if best_loss is None or validation["loss"] < best_loss["validation"]["loss"]:
            best_loss = row
            torch.save(model.state_dict(), checkpoint_path(arch, recipe, seed, "loss"))
        if recipe == "reference":
            scheduler.step(validation["loss"])
        else:
            scheduler.step()
        result = {"architecture": arch, "recipe": recipe, "seed": seed, "config": config,
                  "protocol_sha256": digest(OUTPUT / "protocol.json"), "class_weights": weights.tolist(),
                  "history": history, "selected": best_macro, "minimum_loss": best_loss,
                  "complete": False}
        write_json(path, result)
        print(arch, recipe, seed, "epoch", epoch, "trainAcc", round(correct / total * 100, 2),
              "valAcc", round(validation["accuracy"] * 100, 2), "valMacroF1", round(validation["macro_f1"] * 100, 2),
              "valVAP", round(validation["class_v_pr_auc"] * 100, 2), flush=True)
    for label, name in (("macro", "macro_checkpoint"), ("loss", "loss_checkpoint")):
        checkpoint = checkpoint_path(arch, recipe, seed, label)
        result[name] = {"path": str(checkpoint.relative_to(ROOT)), "sha256": digest(checkpoint)}
    result.update(complete=True, elapsed_seconds=time.monotonic() - started)
    write_json(path, result)
    print("COMPLETE", arch, recipe, seed, "selected epoch", best_macro["epoch"], flush=True)


def parallel_train(tasks, jobs):
    logs = OUTPUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def launch(task):
        arch, recipe, seed = task
        with (logs / f"{arch}_{recipe}_seed{seed}.log").open("a") as log:
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "train", "--architecture", arch,
                            "--recipe", recipe, "--seed", str(seed)], stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
        print("FINISHED", arch, recipe, seed, flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(launch, task) for task in tasks]
        for future in as_completed(futures):
            future.result()


def select():
    verify_sources()
    selection = {"criterion": protocol()["recipe_selection"], "architectures": {}}
    for arch in ARCHITECTURES:
        runs = {recipe: json.loads(run_path(arch, recipe, 42).read_text()) for recipe in RECIPES}
        assert all(run["complete"] for run in runs.values())
        winner = max(RECIPES, key=lambda recipe: objective(runs[recipe]["selected"]["validation"]))
        selection["architectures"][arch] = {
            "recipe": winner,
            "candidates": {recipe: {"epoch": run["selected"]["epoch"], "validation": run["selected"]["validation"],
                                     "run_sha256": digest(run_path(arch, recipe, 42))} for recipe, run in runs.items()}}
    path = OUTPUT / "selection.json"
    if path.exists():
        assert json.loads(path.read_text()) == selection, "Frozen recipe selection differs"
    else:
        write_json(path, selection)
    print("SELECTION", {a: d["recipe"] for a, d in selection["architectures"].items()}, flush=True)


def final_train(jobs):
    selection = json.loads((OUTPUT / "selection.json").read_text())
    tasks = [(arch, selection["architectures"][arch]["recipe"], seed) for arch in ARCHITECTURES for seed in SEEDS]
    parallel_train(tasks, jobs)


def evaluate_final():
    spec = verify_sources()
    selection = json.loads((OUTPUT / "selection.json").read_text())
    runs = {}
    for arch in ARCHITECTURES:
        recipe = selection["architectures"][arch]["recipe"]
        for seed in SEEDS:
            run = json.loads(run_path(arch, recipe, seed).read_text())
            assert run["complete"] and digest(ROOT / run["macro_checkpoint"]["path"]) == run["macro_checkpoint"]["sha256"]
            runs[(arch, seed)] = run
    # Evaluation is permitted only after every selected-recipe fit is complete.
    from quantize_eval import QuantizedModelWrapper, build_calibration_dataset, compute_metrics, run_inference_with_scores
    from quantization_contract import PRECISION_CONFIGS
    torch.set_num_threads(4)
    data = development_data()
    with np.load(DATA, allow_pickle=False) as source:
        test = {key: source[f"{key}_test"] for key in ("X", "rr", "y", "record_ids")}
    loader = DataLoader(TensorDataset(torch.from_numpy(test["X"]), torch.from_numpy(test["rr"]), torch.from_numpy(test["y"])), batch_size=256)
    calibration_x, calibration_rr, calibration_y = build_calibration_dataset(data, "stratified", num_samples=500, random_seed=42)
    cal_indices = np.random.RandomState(42).choice(len(data["y_train"]), size=500, replace=False)
    assert np.array_equal(data["y_train"][cal_indices], calibration_y)
    result = {"protocol_sha256": digest(OUTPUT / "protocol.json"), "selection_sha256": digest(OUTPUT / "selection.json"),
              "scope": spec["test_policy"], "calibration": {"seed": 42, "samples": 500, "strategy": "uniform random without replacement",
                      "training_indices": cal_indices.tolist(), "counts_N_S_V_F_Q": np.bincount(calibration_y, minlength=5).tolist()},
              "architectures": {}}
    for arch in ARCHITECTURES:
        per_seed = {}
        for seed in SEEDS:
            run = runs[(arch, seed)]
            model = get_model(arch).eval()
            model.load_state_dict(torch.load(ROOT / run["macro_checkpoint"]["path"], map_location="cpu", weights_only=True))
            values = {"recipe": run["recipe"], "selected_epoch": run["selected"]["epoch"], "checkpoint": run["macro_checkpoint"], "regimes": {}}
            for regime, bits in (("FP32", None), *PRECISION_CONFIGS.items()):
                candidate = model
                if bits is not None:
                    candidate = QuantizedModelWrapper(model, weight_bits=bits[0], activation_bits=bits[1], percentile=100.0)
                    candidate.record_activations(calibration_x, calibration_rr)
                    candidate.finalize_calibration()
                predictions, scores = run_inference_with_scores(candidate, loader)
                values["regimes"][regime] = compute_metrics(test["y"], predictions, scores)
                print("TEST", arch, seed, regime, "accuracy", round(100 * values["regimes"][regime]["accuracy"], 2),
                      "macroF1", round(100 * values["regimes"][regime]["macro_f1"], 2), flush=True)
            per_seed[str(seed)] = values
        aggregate = {}
        for regime in ("FP32", *PRECISION_CONFIGS):
            aggregate[regime] = {}
            for metric in ("accuracy", "macro_f1", "class_v_pr_auc"):
                numbers = [d["regimes"][regime][metric] for d in per_seed.values()]
                aggregate[regime][metric] = {"mean": float(np.mean(numbers)), "sd": float(np.std(numbers, ddof=1)), "values": numbers}
            for metric in ("sensitivity", "precision", "f1"):
                aggregate[regime][metric] = {c: {"mean": float(np.mean(numbers := [d["regimes"][regime][metric][c] for d in per_seed.values()])),
                                                   "sd": float(np.std(numbers, ddof=1)), "values": numbers} for c in CLASS_NAMES}
        result["architectures"][arch] = {"per_seed": per_seed, "aggregate": aggregate}
        write_json(OUTPUT / "evaluation.json", result)
    result["complete"] = True
    write_json(OUTPUT / "evaluation.json", result)
    print("EVALUATION COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "prepare", "pilot", "select", "final", "evaluate", "train"))
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--architecture", choices=ARCHITECTURES)
    parser.add_argument("--recipe", choices=tuple(RECIPES))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        prepare()
    if args.stage == "train":
        train_one(args.architecture, args.recipe, args.seed)
    if args.stage in ("pilot", "all"):
        parallel_train([(arch, recipe, 42) for arch in ARCHITECTURES for recipe in RECIPES], args.jobs)
    if args.stage in ("select", "all"):
        select()
    if args.stage in ("final", "all"):
        final_train(args.jobs)
    if args.stage in ("evaluate", "all"):
        evaluate_final()


if __name__ == "__main__":
    main()
