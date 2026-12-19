"""
quantize_eval.py - Floating-Point Fake-Quantization & Calibration Disaggregated Evaluation Suite

Evaluates microcontroller-class models under decoupled weight/activation
Post-Training Quantization (PTQ) simulation.
Note: This implements floating-point simulate-quantize-dequantize (fake-quantization) evaluation:
  - Conv1d/Linear weights and their output activations are quantized and
    dequantized using symmetric affine grids:
    - INT8 grid: signed [-127, 127] (255 discrete levels)
    - INT4 grid: signed [-7, 7] (15 discrete levels)
  - Inference BatchNorm is folded into the preceding Conv1d before PTQ.
    Folded/linear biases, positional embeddings, LayerNorm parameters,
    normalization operations, and pooling operations remain floating point.
  - Does not model integer-only accumulator overflow, requantization multipliers, or fixed-point hardware intrinsics.

Primary precision configurations:
  - W8A8: 8-bit Conv1d/Linear weights, 8-bit activations
  - W4A8: 4-bit Conv1d/Linear weights, 8-bit activations
  - W4A4: 4-bit Conv1d/Linear weights, 4-bit activations

Evaluates 3 Calibration Strategies:
  1. Stratified Calibration: Natural training set distribution (~91% N, 7% V, 1% S, 1% F).
  2. N-only Stress Calibration: 100% Normal beats (Class N); not a natural benchmark.
  3. Tail-Enriched Calibration: Deliberately enriched with Class V (40%) and Class S (30%) extremes.

Outputs:
  - results/quantization_precision_audit.json
  - A comparison table containing accuracy, macro-F1, Class-V sensitivity,
    Class-V precision, and score-based Class-V PR-AUC (average precision).
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import average_precision_score, confusion_matrix

from models import get_model, count_parameters
from data_loader import load_data, CLASS_NAMES
from quantization_contract import (
    PRECISION_CONFIGS,
    QUANTIZED_WEIGHT_MODULES,
    fold_batchnorm1d,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

PRIMARY_CALIBRATION_STRATEGIES = ("stratified", "n_only_stress")
CALIBRATION_LABELS = {
    "stratified": "Stratified",
    "n_only_stress": "N-only stress",
    "tail_enriched": "Tail-enriched",
}


class SymmetricAffineQuantizer:
    """
    Symmetric affine quantizer (floating-point fake-quantization simulation):
    - INT8: range [-127, +127] (255 levels), scale S = max(|x|) / 127
    - INT4: range [-7, +7] (15 levels), scale S = max(|x|) / 7
    """
    def __init__(self, bits: int = 8, percentile: float = 100.0):
        self.bits = bits
        self.qmax = 2 ** (bits - 1) - 1
        self.qmin = -self.qmax
        self.percentile = percentile
        self.scale = None

    def calibrate(self, tensor: torch.Tensor):
        with torch.no_grad():
            abs_t = torch.abs(tensor.detach())
            if self.percentile < 100.0:
                k = max(1, int((1.0 - self.percentile / 100.0) * abs_t.numel()))
                max_val = torch.kthvalue(abs_t.flatten(), abs_t.numel() - k).values.item()
            else:
                max_val = torch.max(abs_t).item()
            self.scale = max(max_val / self.qmax, 1e-8)

    def quantize_dequantize(self, tensor: torch.Tensor):
        if self.scale is None:
            return tensor
        q = torch.clamp(torch.round(tensor / self.scale), self.qmin, self.qmax)
        dq = q * self.scale
        return dq

    def count_saturation(self, tensor: torch.Tensor):
        """Returns fraction of elements clamped at saturation thresholds [-qmax, +qmax]."""
        if self.scale is None:
            return 0.0
        scaled = torch.round(tensor / self.scale)
        saturated = (scaled <= self.qmin) | (scaled >= self.qmax)
        return float(torch.mean(saturated.float()).item())


class QuantizedModelWrapper(nn.Module):
    """
    Wraps an FP32 PyTorch model with layer-wise integer quantization on weights and activations.
    Tracks activation saturation rates disaggregated by heartbeat class.
    """
    def __init__(
        self,
        base_model: nn.Module,
        bits: int = None,
        percentile: float = 100.0,
        weight_bits: int = None,
        activation_bits: int = None,
    ):
        super().__init__()

        # ``bits`` is retained for compatibility with existing evaluation
        # scripts. New code should specify weight_bits and activation_bits.
        if bits is not None:
            if weight_bits is not None or activation_bits is not None:
                raise ValueError(
                    "Use either legacy bits= or weight_bits=/activation_bits=, not both."
                )
            weight_bits = bits
            activation_bits = bits

        self.weight_bits = 8 if weight_bits is None else weight_bits
        self.activation_bits = 8 if activation_bits is None else activation_bits
        if self.weight_bits not in (4, 8) or self.activation_bits not in (4, 8):
            raise ValueError("Only 4-bit and 8-bit weights/activations are supported.")

        # BatchNorm is folded before weight calibration so the simulated
        # low-bit tensors match the inference/export topology. LayerNorm is
        # deliberately not folded and remains FP32.
        self.model, self.folded_batch_norms = fold_batchnorm1d(base_model)
        # Preserve the legacy attribute as the activation precision because it
        # formerly controlled activation calibration.
        self.bits = self.activation_bits
        self.percentile = percentile
        self.weight_quantizers = {}
        self.act_quantizers = {}
        self.activation_records = {}

        # Quantize only Conv1d/Linear weight tensors. BatchNorm is already
        # folded; biases, LayerNorm affine parameters, and positional
        # embeddings stay FP32.
        for module_name, module in self.model.named_modules():
            if isinstance(module, QUANTIZED_WEIGHT_MODULES):
                weight_name = f"{module_name}.weight" if module_name else "weight"
                q = SymmetricAffineQuantizer(bits=self.weight_bits, percentile=100.0)
                q.calibrate(module.weight.data)
                module.weight.data.copy_(q.quantize_dequantize(module.weight.data))
                self.weight_quantizers[weight_name] = q

    def record_activations(self, x_batch: torch.Tensor, rr_batch: torch.Tensor):
        """Pass calibration data through model and calibrate activation quantizers."""
        self.model.eval()
        hooks = []

        def get_hook(name):
            def hook(module, input, output):
                tensor_out = output[0] if isinstance(output, tuple) else output
                if name not in self.activation_records:
                    self.activation_records[name] = []
                self.activation_records[name].append(tensor_out.detach().cpu())
            return hook

        for name, module in self.model.named_modules():
            if isinstance(module, QUANTIZED_WEIGHT_MODULES):
                hooks.append(module.register_forward_hook(get_hook(name)))

        with torch.no_grad():
            self.model(x_batch, rr_batch)

        for h in hooks:
            h.remove()

    def finalize_calibration(self):
        """Compute activation scale factors from recorded calibration activations."""
        for name, act_list in self.activation_records.items():
            all_acts = torch.cat(act_list, dim=0)
            q = SymmetricAffineQuantizer(bits=self.activation_bits, percentile=self.percentile)
            q.calibrate(all_acts)
            self.act_quantizers[name] = q
        self.activation_records.clear()

    def forward(self, x: torch.Tensor, rr: torch.Tensor):
        # We hook activation quantizers on forward
        hooks = []
        for name, module in self.model.named_modules():
            if name in self.act_quantizers:
                q = self.act_quantizers[name]
                def make_hook(quantizer):
                    def hook_fn(mod, inp, outp):
                        if isinstance(outp, tuple):
                            return (quantizer.quantize_dequantize(outp[0]),) + outp[1:]
                        return quantizer.quantize_dequantize(outp)
                    return hook_fn
                hooks.append(module.register_forward_hook(make_hook(q)))

        out = self.model(x, rr)

        for h in hooks:
            h.remove()
        return out


def build_calibration_dataset(data, strategy: str, num_samples: int = 500, random_seed: int = 42):
    """
    Constructs calibration dataset based on chosen strategy:
    - 'n_only_stress': 100% Class N (Normal beats), used only as a stress test
    - 'stratified': Natural training distribution
    - 'tail_enriched': 40% Class V, 30% Class S, 10% Class F, 20% Class N
    """
    np.random.seed(random_seed)
    X_train = data['X_train']
    rr_train = data['rr_train']
    y_train = data['y_train']

    if strategy == "n_only_stress":
        n_indices = np.where(y_train == 0)[0]
        selected = np.random.choice(n_indices, size=num_samples, replace=False)

    elif strategy == "stratified":
        selected = np.random.choice(len(y_train), size=num_samples, replace=False)

    elif strategy == "tail_enriched":
        # Target: V=200, S=150, F=50, N=100 (total 500)
        v_idx = np.where(y_train == 2)[0]
        s_idx = np.where(y_train == 1)[0]
        f_idx = np.where(y_train == 3)[0]
        n_idx = np.where(y_train == 0)[0]

        n_v = min(200, len(v_idx))
        n_s = min(150, len(s_idx))
        n_f = min(50, len(f_idx))
        n_n = num_samples - (n_v + n_s + n_f)

        sel_v = np.random.choice(v_idx, size=n_v, replace=False)
        sel_s = np.random.choice(s_idx, size=n_s, replace=False)
        sel_f = np.random.choice(f_idx, size=n_f, replace=False)
        sel_n = np.random.choice(n_idx, size=n_n, replace=False)

        selected = np.concatenate([sel_v, sel_s, sel_f, sel_n])
        np.random.shuffle(selected)

    else:
        raise ValueError(f"Unknown calibration strategy: {strategy}")

    return (
        torch.from_numpy(X_train[selected]),
        torch.from_numpy(rr_train[selected]),
        y_train[selected]
    )


def compute_metrics(y_true, y_pred, y_score=None):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    acc = np.mean(y_true == y_pred)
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
    # Class V False Negative Rate (Safety-Critical Arrhythmia missed)
    fnr_v = 1.0 - sensitivity['V']

    metrics = {
        "accuracy": float(acc),
        "macro_f1": macro_f1,
        "fnr_v": float(fnr_v),
        "sensitivity": sensitivity,
        "precision": precision,
        "f1": f1,
        "confusion_matrix": cm.tolist()
    }
    if y_score is not None:
        y_score = np.asarray(y_score)
        if y_score.shape != (len(y_true), len(CLASS_NAMES)):
            raise ValueError(
                f"Expected score shape {(len(y_true), len(CLASS_NAMES))}, got {y_score.shape}"
            )
        metrics["pr_auc"] = {
            cname: float(average_precision_score((y_true == index).astype(int), y_score[:, index]))
            for index, cname in enumerate(CLASS_NAMES)
            if np.any(y_true == index)
        }
        metrics["class_v_pr_auc"] = metrics["pr_auc"]["V"]
    return metrics


def run_inference(model, test_loader):
    """Return class predictions for a model on a deterministic test loader."""
    predictions = []
    model.eval()
    with torch.no_grad():
        for x_batch, rr_batch, _ in test_loader:
            logits = model(x_batch, rr_batch)
            predictions.extend(torch.argmax(logits, dim=1).cpu().numpy())
    return np.asarray(predictions)


def run_inference_with_scores(model, test_loader):
    """Return hard predictions and softmax scores for score-based metrics."""
    predictions = []
    scores = []
    model.eval()
    with torch.no_grad():
        for x_batch, rr_batch, _ in test_loader:
            logits = model(x_batch, rr_batch)
            probabilities = torch.softmax(logits, dim=1)
            predictions.extend(torch.argmax(logits, dim=1).cpu().numpy())
            scores.append(probabilities.cpu().numpy())
    return np.asarray(predictions), np.concatenate(scores, axis=0)


def select_precision_audit_metrics(metrics):
    """Keep the metrics required by the precision audit."""
    selected = {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "class_v_sensitivity": metrics["sensitivity"]["V"],
        "class_v_precision": metrics["precision"]["V"],
        "sensitivity": metrics["sensitivity"],
        "fnr_v": metrics["fnr_v"],
    }
    if "class_v_pr_auc" in metrics:
        selected["class_v_pr_auc"] = metrics["class_v_pr_auc"]
    return selected


def print_precision_audit_table(audit_results):
    """Print a compact percentage comparison table, stratified calibration first."""
    architecture_labels = {
        "cnn": "1D CNN",
        "tcn": "TCN",
        "transformer": "Tiny Transformer",
    }
    header = (
        f"{'Calibration':<14} {'Architecture':<17} {'Precision':<9} "
        f"{'Accuracy':>10} {'Macro-F1':>10} {'Sens(V)':>10} {'Prec(V)':>10} "
        f"{'PR-AUC(V)':>10}"
    )
    separator = "-" * len(header)

    print("\nECG TINYML POST-TRAINING QUANTIZATION PRECISION AUDIT")
    print("Metrics are percentages; stratified calibration is the primary condition.")
    print(separator)
    print(header)
    print(separator)
    for strategy in PRIMARY_CALIBRATION_STRATEGIES:
        for model_name in ("cnn", "tcn", "transformer"):
            for precision_name in PRECISION_CONFIGS:
                metrics = audit_results["architectures"][model_name][precision_name][strategy]
                print(
                    f"{CALIBRATION_LABELS[strategy]:<14} "
                    f"{architecture_labels[model_name]:<17} "
                    f"{precision_name:<9} "
                    f"{metrics['accuracy'] * 100:>9.2f}% "
                    f"{metrics['macro_f1'] * 100:>9.2f}% "
                    f"{metrics['class_v_sensitivity'] * 100:>9.2f}% "
                    f"{metrics['class_v_precision'] * 100:>9.2f}% "
                    f"{metrics['class_v_pr_auc'] * 100:>9.2f}%"
                )
        if strategy != PRIMARY_CALIBRATION_STRATEGIES[-1]:
            print(separator)
    print(separator)


def evaluate_precision_audit(
    calibration_samples: int = 500,
    calibration_seed: int = 42,
    batch_size: int = 512,
):
    """
    Evaluate CNN, TCN, and Tiny Transformer under W8A8, W4A8, and
    W4A4 PTQ using stratified (primary) and N-only stress calibration.
    """
    device = torch.device("cpu")
    torch.set_num_threads(8)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    data = load_data()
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
    calibration_sets = {
        strategy: build_calibration_dataset(
            data,
            strategy=strategy,
            num_samples=calibration_samples,
            random_seed=calibration_seed,
        )
        for strategy in PRIMARY_CALIBRATION_STRATEGIES
    }

    audit_results = {
        "description": "PTQ precision audit with decoupled weight and activation bit-widths",
        "metric_scale": "fraction",
        "calibration": {
            "primary_strategy": "stratified",
            "strategies": list(PRIMARY_CALIBRATION_STRATEGIES),
            "num_samples": calibration_samples,
            "random_seed": calibration_seed,
        },
        "precision_configurations": {
            name: {
                "weight_bits": bits[0],
                "activation_bits": bits[1],
                "quantized_tensors": "Conv1d/Linear weights and outputs",
                "fp32_tensors": "biases, LayerNorm parameters, positional embeddings",
                "batchnorm": "folded into preceding Conv1d before quantization",
            }
            for name, bits in PRECISION_CONFIGS.items()
        },
        "architectures": {},
    }

    for model_name in ("cnn", "tcn", "transformer"):
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_fp32_best.pth")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}. Train the FP32 baseline first."
            )

        base_model = get_model(model_name, num_classes=len(CLASS_NAMES))
        base_model.load_state_dict(
            torch.load(checkpoint_path, weights_only=True, map_location=device)
        )
        base_model.eval()

        fp32_predictions, fp32_scores = run_inference_with_scores(base_model, test_loader)
        fp32_metrics = compute_metrics(y_test, fp32_predictions, fp32_scores)
        model_results = {
            "fp32_baseline": select_precision_audit_metrics(fp32_metrics),
        }

        for precision_name, (weight_bits, activation_bits) in PRECISION_CONFIGS.items():
            model_results[precision_name] = {}
            for strategy in PRIMARY_CALIBRATION_STRATEGIES:
                calibration_x, calibration_rr, _ = calibration_sets[strategy]
                quantized_model = QuantizedModelWrapper(
                    base_model,
                    weight_bits=weight_bits,
                    activation_bits=activation_bits,
                    percentile=100.0,
                )
                quantized_model.record_activations(calibration_x, calibration_rr)
                quantized_model.finalize_calibration()

                predictions, scores = run_inference_with_scores(quantized_model, test_loader)
                metrics = compute_metrics(y_test, predictions, scores)
                model_results[precision_name][strategy] = select_precision_audit_metrics(metrics)

        audit_results["architectures"][model_name] = model_results

    output_path = os.path.join(RESULTS_DIR, "quantization_precision_audit.json")
    with open(output_path, "w") as output_file:
        json.dump(audit_results, output_file, indent=2)

    print_precision_audit_table(audit_results)
    print(f"Saved precision audit to: {output_path}")
    return audit_results


def evaluate_quantization(model_name: str, bits: int = 8):
    device = torch.device("cpu")
    torch.set_num_threads(8)

    ckpt_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_fp32_best.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Train the baseline first.")

    # Load baseline model
    base_model = get_model(model_name, num_classes=5)
    base_model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=device))
    base_model.eval()

    # Load test data
    data = load_data()
    X_test = torch.from_numpy(data['X_test'])
    rr_test = torch.from_numpy(data['rr_test'])
    y_test = data['y_test']

    test_loader = DataLoader(
        TensorDataset(X_test, rr_test, torch.from_numpy(y_test)),
        batch_size=512, shuffle=False
    )

    print(f"\n{'='*75}")
    print(f"QUANTIZATION AUDIT: {model_name.upper()} | Precision: INT{bits}")
    print(f"{'='*75}")

    # 1. FP32 Baseline Evaluation
    with torch.no_grad():
        fp32_preds = []
        for xb, rrb, _ in test_loader:
            out = base_model(xb, rrb)
            fp32_preds.extend(torch.argmax(out, dim=1).numpy())
    fp32_metrics = compute_metrics(y_test, np.array(fp32_preds))

    print(f"Baseline FP32  | Accuracy: {fp32_metrics['accuracy']*100:.2f}% | "
          f"Sens(V): {fp32_metrics['sensitivity']['V']*100:.2f}% | "
          f"FNR(V): {fp32_metrics['fnr_v']*100:.2f}% | Sens(S): {fp32_metrics['sensitivity']['S']*100:.2f}%")

    # 2. Calibration Strategy Evaluations
    strategies = ["stratified", "n_only_stress", "tail_enriched"]
    results = {
        "model_name": model_name,
        "bits": bits,
        "fp32_baseline": fp32_metrics,
        "quantized": {}
    }

    for strat in strategies:
        calib_x, calib_rr, _ = build_calibration_dataset(data, strategy=strat, num_samples=500)

        q_model = QuantizedModelWrapper(base_model, bits=bits, percentile=100.0)
        q_model.record_activations(calib_x, calib_rr)
        q_model.finalize_calibration()

        # Evaluate on test set
        q_preds = []
        with torch.no_grad():
            for xb, rrb, _ in test_loader:
                out = q_model(xb, rrb)
                q_preds.extend(torch.argmax(out, dim=1).numpy())

        q_metrics = compute_metrics(y_test, np.array(q_preds))
        delta_acc = (q_metrics['accuracy'] - fp32_metrics['accuracy']) * 100.0
        delta_sens_v = (q_metrics['sensitivity']['V'] - fp32_metrics['sensitivity']['V']) * 100.0
        delta_fnr_v = (q_metrics['fnr_v'] - fp32_metrics['fnr_v']) * 100.0
        delta_sens_s = (q_metrics['sensitivity']['S'] - fp32_metrics['sensitivity']['S']) * 100.0

        print(f"\nCalibration: {strat.upper():13s} (INT{bits})")
        print(f"  Overall Accuracy: {q_metrics['accuracy']*100:.2f}% (delta: {delta_acc:+.2f}%)")
        print(f"  Class V Sens:     {q_metrics['sensitivity']['V']*100:.2f}% (delta: {delta_sens_v:+.2f}%)")
        print(f"  Class V FNR:      {q_metrics['fnr_v']*100:.2f}% (delta: {delta_fnr_v:+.2f}%) [CRITICAL]")
        print(f"  Class S Sens:     {q_metrics['sensitivity']['S']*100:.2f}% (delta: {delta_sens_s:+.2f}%)")
        print(f"  Macro F1:         {q_metrics['macro_f1']*100:.2f}%")

        q_metrics["delta_accuracy"] = delta_acc
        q_metrics["delta_sens_v"] = delta_sens_v
        q_metrics["delta_fnr_v"] = delta_fnr_v
        q_metrics["delta_sens_s"] = delta_sens_s
        results["quantized"][strat] = q_metrics

    # Save complete audit report
    out_file = os.path.join(RESULTS_DIR, f"{model_name}_int{bits}_audit.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full quantization audit report to: {out_file}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Post-Training Quantization Audit")
    parser.add_argument(
        "--precision-audit",
        action="store_true",
        help="Evaluate all architectures under W8A8, W4A8, and W4A4.",
    )
    parser.add_argument("--model", type=str, default="cnn", choices=["transformer", "cnn", "tcn", "all"])
    parser.add_argument("--bits", type=int, default=8, choices=[4, 8])
    parser.add_argument("--calibration-samples", type=int, default=500)
    parser.add_argument("--calibration-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    if args.precision_audit:
        evaluate_precision_audit(
            calibration_samples=args.calibration_samples,
            calibration_seed=args.calibration_seed,
            batch_size=args.batch_size,
        )
    else:
        models_to_eval = ["cnn", "tcn", "transformer"] if args.model == "all" else [args.model]
        for m in models_to_eval:
            evaluate_quantization(m, bits=args.bits)
