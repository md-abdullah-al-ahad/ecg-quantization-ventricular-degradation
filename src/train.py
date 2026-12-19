"""
train.py - Training Pipeline for Microcontroller 1D Arrhythmia Baselines

Trains FP32 baseline models on the preprocessed MIT-BIH dataset:
- TinyTransformer (Busia et al. replica, 6.6k params)
- ECG1DCNN (~12k params)
- ECGTCN (~12k params)

Computes full disaggregated metrics (Overall Accuracy, Per-Class Sensitivity, Precision, F1).
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import random

import warnings
warnings.filterwarnings("ignore", message=".*CUDA initialization.*")

import argparse
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import average_precision_score, confusion_matrix

from models import get_model, count_parameters
from data_loader import load_data, CLASS_NAMES

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def evaluate(model, data_loader, criterion, device):
    """Evaluate model on DataLoader and return loss, accuracy, and detailed per-class metrics."""
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    all_preds = []
    all_targets = []
    all_scores = []

    with torch.no_grad():
        for x_b, rr_b, y_b in data_loader:
            x_b = x_b.to(device)
            rr_b = rr_b.to(device)
            y_b = y_b.to(device)

            logits = model(x_b, rr_b)
            loss = criterion(logits, y_b)
            batch_weight = criterion.weight[y_b].sum().item() if getattr(criterion, 'weight', None) is not None else float(len(y_b))
            total_loss += loss.item() * batch_weight
            total_weight += batch_weight

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y_b.cpu().numpy())
            all_scores.append(torch.softmax(logits, dim=1).cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    avg_loss = total_loss / max(total_weight, 1e-8)
    acc = np.mean(all_preds == all_targets)

    # Compute confusion matrix and sensitivity per class
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(len(CLASS_NAMES))))
    sensitivity = {}
    precision = {}
    f1 = {}
    for i, cname in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        sens = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1_score = (2 * sens * prec / (sens + prec)) if (sens + prec) > 0 else 0.0
        sensitivity[cname] = float(sens)
        precision[cname] = float(prec)
        f1[cname] = float(f1_score)

    macro_f1 = float(np.mean(list(f1.values())))
    scores = np.concatenate(all_scores, axis=0)
    pr_auc = {
        cname: float(average_precision_score((all_targets == i).astype(int), scores[:, i]))
        for i, cname in enumerate(CLASS_NAMES)
        if np.any(all_targets == i)
    }

    return {
        "loss": float(avg_loss),
        "accuracy": float(acc),
        "macro_f1": macro_f1,
        "sensitivity": sensitivity,
        "precision": precision,
        "f1": f1,
        "pr_auc": pr_auc,
        "class_v_pr_auc": pr_auc["V"],
        "confusion_matrix": cm.tolist()
    }


def train_model(
    model_name: str,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 2e-3,
    num_threads: int = 8,
    seed: int = 42,
):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Deterministic seeding for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cpu")
    torch.set_num_threads(num_threads)

    print(f"\n{'='*65}", flush=True)
    print(
        f"Training FP32 Baseline: {model_name.upper()} | seed={seed} "
        f"| CPU ({num_threads} threads)",
        flush=True,
    )
    print(f"{'='*65}", flush=True)

    # Load preprocessed data
    data = load_data()
    train_dataset = TensorDataset(
        torch.from_numpy(data['X_train']),
        torch.from_numpy(data['rr_train']),
        torch.from_numpy(data['y_train'])
    )
    val_dataset = TensorDataset(
        torch.from_numpy(data['X_val']),
        torch.from_numpy(data['rr_val']),
        torch.from_numpy(data['y_val'])
    )
    test_dataset = TensorDataset(
        torch.from_numpy(data['X_test']),
        torch.from_numpy(data['rr_test']),
        torch.from_numpy(data['y_test'])
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size * 2, shuffle=False, num_workers=0)

    model = get_model(model_name, num_classes=5).to(device)
    print(f"Model: {model_name} | Total trainable parameters: {count_parameters(model):,}", flush=True)

    # Compute class weights (smoothed square-root inverse frequency clipped to [0.5, 5.0])
    y_train = data['y_train']
    class_counts = np.bincount(y_train, minlength=5).astype(np.float64)
    class_counts = np.maximum(class_counts, 1.0)  # avoid division by zero
    raw_weights = len(y_train) / (5.0 * class_counts)
    class_weights = np.clip(np.sqrt(raw_weights), 0.5, 5.0).astype(np.float32)
    class_weights_tensor = torch.from_numpy(class_weights).float().to(device)
    print(f"Class weights: {dict(zip(CLASS_NAMES, [f'{w:.3f}' for w in class_weights]))}", flush=True)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    best_val_loss = float('inf')
    best_ckpt_path = os.path.join(
        CHECKPOINT_DIR, f"{model_name}_fp32_seed{seed}_best.pth"
    )

    history = []
    total_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        train_weight = 0.0
        correct = 0
        total = 0

        for batch_idx, (x_b, rr_b, y_b) in enumerate(train_loader):
            x_b = x_b.to(device)
            rr_b = rr_b.to(device)
            y_b = y_b.to(device)

            optimizer.zero_grad()
            logits = model(x_b, rr_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

            batch_weight = criterion.weight[y_b].sum().item() if getattr(criterion, 'weight', None) is not None else float(len(y_b))
            train_loss += loss.item() * batch_weight
            train_weight += batch_weight
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y_b).sum().item()
            total += len(y_b)

        epoch_train_loss = train_loss / max(train_weight, 1e-8)
        epoch_train_acc = correct / total
        epoch_time = time.time() - t0

        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_metrics["loss"])

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch [{epoch:2d}/{epochs:2d}] ({epoch_time:4.1f}s) | "
              f"Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc*100:5.2f}% | "
              f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']*100:5.2f}% | "
              f"Sens(V): {val_metrics['sensitivity']['V']*100:5.2f}%, Sens(S): {val_metrics['sensitivity']['S']*100:5.2f}% | "
              f"lr: {current_lr:.1e}", flush=True)

        history.append({
            "epoch": epoch,
            "train_loss": epoch_train_loss,
            "train_acc": epoch_train_acc,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_sens_V": val_metrics["sensitivity"]["V"],
            "val_sens_S": val_metrics["sensitivity"]["S"],
            "val_sens_F": val_metrics["sensitivity"]["F"],
        })

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(model.state_dict(), best_ckpt_path)

    total_time = time.time() - total_start
    print(f"\nTraining completed in {total_time/60:.1f} minutes.", flush=True)

    # Load best checkpoint for test evaluation
    print(f"[Evaluation] Evaluating best model on hold-out test set ({len(test_dataset):,} beats)...", flush=True)
    model.load_state_dict(torch.load(best_ckpt_path, weights_only=True))
    test_metrics = evaluate(model, test_loader, criterion, device)

    print(f"\n{'='*65}", flush=True)
    print(f"FINAL TEST SET RESULTS: {model_name.upper()} (FP32 BASELINE)", flush=True)
    print(f"{'='*65}", flush=True)
    print(f"Overall Test Accuracy: {test_metrics['accuracy']*100:.2f}%", flush=True)
    print(f"Macro F1-Score:        {test_metrics['macro_f1']*100:.2f}%", flush=True)
    print("\nDisaggregated Per-Class Performance:", flush=True)
    for cname in CLASS_NAMES:
        print(f"  Class {cname:2s} | Recall (Sens): {test_metrics['sensitivity'][cname]*100:6.2f}% | "
              f"Precision: {test_metrics['precision'][cname]*100:6.2f}% | F1: {test_metrics['f1'][cname]*100:6.2f}%", flush=True)

    print("\nConfusion Matrix (Rows: Ground Truth, Columns: Prediction):", flush=True)
    print("      " + " ".join([f"{c:>7}" for c in CLASS_NAMES]), flush=True)
    for i, row in enumerate(test_metrics["confusion_matrix"]):
        row_str = " ".join([f"{val:7d}" for val in row])
        print(f"  {CLASS_NAMES[i]:2s} [{row_str}]", flush=True)

    # Save test results
    res_path = os.path.join(
        RESULTS_DIR, f"{model_name}_fp32_seed{seed}_results.json"
    )
    test_metrics["history"] = history
    test_metrics["model_name"] = model_name
    test_metrics["training_seed"] = seed
    test_metrics["epochs"] = epochs
    test_metrics["parameters"] = count_parameters(model)
    test_metrics["total_training_time_s"] = total_time
    with open(res_path, "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"\nSaved test metrics to: {res_path}", flush=True)

    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FP32 baseline on MIT-BIH")
    parser.add_argument("--model", type=str, default="transformer", choices=["transformer", "cnn", "tcn", "all"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    models_to_train = ["cnn", "tcn", "transformer"] if args.model == "all" else [args.model]
    for m in models_to_train:
        train_model(
            m,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            num_threads=args.threads,
            seed=args.seed,
        )
