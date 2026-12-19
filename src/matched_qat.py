"""Paired five-seed QAT with the frozen, validation-selected PTQ contract.

Activation scales/placements never change. FP32 shadow Conv/Linear weights use
per-output-channel max fake quantization on each forward. Both training arms
start from the same inference-folded checkpoint and receive identical budgets.
All checkpoint selection finishes before test arrays are loaded.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from activation_range_pilot import load_split, write
from per_channel_ptq_pilot import sha
from ptq_confirmation import ARCHITECTURES, SEEDS, aggregate, build_model, load_base
from quantization_contract import QUANTIZED_WEIGHT_MODULES, fold_batchnorm1d
from relu_signedness_pilot import RELU_MAP, score

ARMS = ("fp32_finetune", "qat")


class ClippedSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, qmin, qmax):
        scaled = x / scale
        ctx.save_for_backward(scaled)
        ctx.qmin, ctx.qmax = qmin, qmax
        return torch.clamp(torch.round(scaled), qmin, qmax) * scale

    @staticmethod
    def backward(ctx, gradient):
        scaled, = ctx.saved_tensors
        return gradient * ((scaled >= ctx.qmin) & (scaled <= ctx.qmax)), None, None, None


class FakeWeight(nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def quantized_weight(self):
        w = self.operation.weight
        axes = tuple(range(1, w.ndim))
        # CUDA float32 scalar division may use reciprocal multiplication.
        # Double intermediates followed by float32 rounding reproduce the
        # CPU PTQ grid; convolutions, weights, and gradients remain float32.
        scale = (w.detach().abs().amax(dim=axes, keepdim=True).double() / 7).float().clamp_min(1e-8)
        return ReferenceWeightSTE.apply(w, scale)

    def forward(self, x):
        op = self.operation
        w = self.quantized_weight()
        if isinstance(op, nn.Conv1d):
            return op._conv_forward(x, w, op.bias)
        return F.linear(x, w, op.bias)


class ReferenceWeightSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        scaled = (x.double() / scale.double()).float()
        ctx.save_for_backward(scaled)
        return scaled.round().clamp(-7, 7) * scale

    @staticmethod
    def backward(ctx, gradient):
        scaled, = ctx.saved_tensors
        return gradient * ((scaled >= -7) & (scaled <= 7)), None


class FrozenActivation(nn.Module):
    def __init__(self, specification):
        super().__init__()
        self.reference_scale = float(specification["scale"])
        self.register_buffer("scale", torch.tensor(self.reference_scale, dtype=torch.float64))
        self.qmin, self.qmax = specification["qmin"], specification["qmax"]

    def forward(self, x):
        # PTQ uses a Python scalar. A CUDA tensor divisor selects a different
        # arithmetic path and can cross a rounding boundary (TCN seed 46).
        return ClippedSTE.apply(x, self.reference_scale, self.qmin, self.qmax)


def activation_specifications(ranges, policy):
    result = []
    for source, diagnostic in ranges.items():
        unsigned = policy == "unsigned_mse" and source in RELU_MAP
        result.append({"source": source, "hook": RELU_MAP[source] if unsigned else source,
                       "qmin": 0 if unsigned else -7, "qmax": 15 if unsigned else 7,
                       "scale": 7 * diagnostic["scale"] / 15 if unsigned else diagnostic["scale"]})
    return result


class ActivationModel(nn.Module):
    def __init__(self, model, specifications):
        super().__init__()
        self.model = model
        self.specifications = specifications
        self.activations = nn.ModuleList(FrozenActivation(s) for s in specifications)
        modules = dict(model.named_modules())
        for specification, quantizer in zip(specifications, self.activations):
            def hook(module, inputs, output, quantizer=quantizer):
                return quantizer(output)
            modules[specification["hook"]].register_forward_hook(hook)

    def forward(self, x, rr):
        return self.model(x, rr)


class MatchedModel(ActivationModel):
    def __init__(self, base, ranges, policy, quantized=True):
        folded, pairs = fold_batchnorm1d(base)
        if quantized:
            for name, module in list(folded.named_modules()):
                if isinstance(module, QUANTIZED_WEIGHT_MODULES):
                    parent_path, _, child = name.rpartition(".")
                    parent = folded.get_submodule(parent_path) if parent_path else folded
                    setattr(parent, child, FakeWeight(module))
        super().__init__(folded, activation_specifications(ranges, policy) if quantized else [])
        self.folded_pairs = pairs

    def materialize(self):
        """Return a plain folded network with rounded weights and fixed hooks.

        This independent forward path verifies that STE training evaluates as
        ordinary PTQ-style quantize/dequantize inference at the saved weights.
        """
        model = copy.deepcopy(self.model)
        for module in model.modules():
            module._forward_hooks.clear()
        for name, module in list(model.named_modules()):
            if isinstance(module, FakeWeight):
                weight = module.quantized_weight().detach()
                operation = module.operation
                with torch.no_grad():
                    operation.weight.copy_(weight)
                parent_path, _, child = name.rpartition(".")
                parent = model.get_submodule(parent_path) if parent_path else model
                setattr(parent, child, operation)
        return ActivationModel(model, copy.deepcopy(self.specifications)).eval()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def checkpoint_key(metrics):
    return metrics["class_v_pr_auc"], metrics["f1"]["V"], metrics["macro_f1"]


def class_weights(labels):
    counts = np.maximum(np.bincount(labels, minlength=5), 1).astype(np.float64)
    return np.clip(np.sqrt(len(labels) / (5 * counts)), .5, 5).astype(np.float32)


def train_arm(model, arm, seed, train, validation, config, output, device, progress):
    seed_all(seed)
    loader = DataLoader(TensorDataset(*(train[k] for k in ("X_train", "rr_train", "y_train"))),
                        batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    weights = torch.from_numpy(class_weights(train["y_train"].cpu().numpy())).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history, best_key, best_epoch = [], None, None
    best_path, score_path = output / "best.pth", output / "validation_scores.npz"
    initial_scales = [q.scale.detach().clone() for q in model.activations]
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(config["epochs"] + 1):
        started = time.monotonic()
        loss_sum, weight_sum = 0., 0.
        if epoch:
            model.train()
            for x, rr, y in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(x.to(device), rr.to(device))
                targets = y.to(device)
                loss = F.cross_entropy(logits, targets, weight=weights)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite training loss: {arm}/{seed}/epoch{epoch}")
                loss.backward()
                optimizer.step()
                denominator = float(weights[targets].sum())
                loss_sum += float(loss.detach()) * denominator
                weight_sum += denominator
        metrics, predictions, probabilities, logits = score(model, validation, "val", device)
        val_loss = float(F.cross_entropy(torch.from_numpy(logits),
                         torch.from_numpy(validation["y_val"]), weight=weights.cpu()))
        key = checkpoint_key(metrics)
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_epoch = key, epoch
            torch.save(model.state_dict(), best_path)
            np.savez_compressed(score_path, labels=validation["y_val"], predictions=predictions, scores=probabilities)
        for original, quantizer in zip(initial_scales, model.activations):
            assert torch.equal(original, quantizer.scale), "Frozen activation range changed"
        history.append({"epoch": epoch, "validation": metrics, "validation_weighted_ce": val_loss,
                        "training_weighted_ce": loss_sum / weight_sum if epoch else None,
                        "saved": improved, "elapsed_seconds": time.monotonic() - started})
        write(output / "history.json", history)
        write(output.parents[2] / "progress.json", {**progress, "arm": arm, "epoch": epoch})
        print("EPOCH", progress["architecture"], seed, arm, epoch,
              "val_V_AP", round(100 * metrics["class_v_pr_auc"], 3), "best", best_epoch, flush=True)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    return {"best_epoch": best_epoch, "history": history,
            "training_source_sha256": sha(__file__),
            "best_validation": history[best_epoch]["validation"],
            "checkpoint": str(best_path.relative_to(output.parents[2])), "checkpoint_sha256": sha(best_path),
            "validation_score_path": str(score_path.relative_to(output.parents[2])),
            "validation_scores_sha256": sha(score_path), "activation_scales_frozen": True,
            "class_weights": weights.cpu().tolist()}


def run(args):
    root = Path(__file__).resolve().parents[1]
    specification = json.loads(Path(args.protocol).read_text())
    for relative, expected in specification["source_hashes"].items():
        assert sha(root / relative) == expected, relative
    assert sha(args.data) == specification["training_data_sha256"]
    assert sha(args.pilot_data) == specification["pilot_data_sha256"]
    assert sha(args.development) == specification["ptq_development_sha256"]
    assert sha(args.selection) == specification["ptq_selection_sha256"]
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training study; no CPU fallback")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    archive = np.load(args.pilot_data, allow_pickle=False)
    validation = load_split(archive, "val")
    with np.load(args.data, allow_pickle=False) as source:
        train = {key: torch.from_numpy(source[key]).to(device) for key in ("X_train", "rr_train", "y_train")}
    development = json.loads(Path(args.development).read_text())
    policies = json.loads(Path(args.selection).read_text())["architectures"]
    progress_path = output / "development.json"
    completed = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    started = time.monotonic()
    preflight_path = output / "preflight.json"
    if preflight_path.exists():
        preflight = json.loads(preflight_path.read_text())
        assert preflight["protocol_sha256"] == sha(args.protocol)
    else:
        preflight = {"protocol_sha256": sha(args.protocol), "test_accessed": False, "architectures": {}}
        for architecture in ARCHITECTURES:
            preflight["architectures"][architecture] = {}
            for seed in SEEDS:
                base = load_base(root, specification, architecture, seed)
                prior = development[architecture][str(seed)]
                policy = policies[architecture]["selected_overall"]
                ranges = prior["candidates"]["mse" if policy == "unsigned_mse" else policy]["ranges"]
                qat = MatchedModel(base, ranges, policy).to(device).eval()
                ptq = build_model(base, policy, prior, device)
                ptq_modules = dict(ptq.model.named_modules())
                assert all(torch.equal(module.quantized_weight(), ptq_modules[name].weight)
                           for name, module in qat.model.named_modules() if isinstance(module, FakeWeight))
                metrics, _, _, ql = score(qat, validation, "val", device)
                _, _, _, pl = score(ptq, validation, "val", device)
                assert np.array_equal(ql, pl), (architecture, seed, float(np.max(np.abs(ql - pl))))
                preflight["architectures"][architecture][str(seed)] = {
                    "exact_validation_logits": True, "exact_weights": True,
                    "max_abs_logit_difference": 0., "validation": metrics}
                print("PREFLIGHT EXACT", architecture, seed, flush=True)
                del qat, ptq, base, ql, pl
        write(preflight_path, preflight)
    for architecture in ARCHITECTURES:
        completed.setdefault(architecture, {})
        for seed in SEEDS:
            base = load_base(root, specification, architecture, seed)
            prior = development[architecture][str(seed)]
            policy = policies[architecture]["selected_overall"]
            ranges = prior["candidates"]["mse" if policy == "unsigned_mse" else policy]["ranges"]
            seed_result = completed[architecture].setdefault(str(seed), {"policy": policy, "arms": {}})
            seed_result["checkpoint"] = specification["checkpoints"][architecture][str(seed)]
            seed_result["initial_equivalence"] = preflight["architectures"][architecture][str(seed)]
            for arm in ARMS:
                if arm in seed_result["arms"]:
                    previous = seed_result["arms"][arm]
                    assert sha(output / previous["checkpoint"]) == previous["checkpoint_sha256"]
                    assert sha(output / previous["validation_score_path"]) == previous["validation_scores_sha256"]
                    continue
                model = MatchedModel(base, ranges, policy, quantized=arm == "qat").to(device)
                directory = output / "fits" / f"{architecture}_{seed}" / arm
                seed_result["arms"][arm] = train_arm(model, arm, seed, train, validation, specification["training"],
                                                     directory, device, {"architecture": architecture, "seed": seed})
                write(progress_path, completed)
                del model
            del base
    selection = {"protocol_sha256": sha(args.protocol), "development_sha256": sha(progress_path),
                 "test_accessed": False, "checkpoints": {}}
    for architecture in ARCHITECTURES:
        selection["checkpoints"][architecture] = {}
        for seed in SEEDS:
            selection["checkpoints"][architecture][str(seed)] = {
                arm: {key: completed[architecture][str(seed)]["arms"][arm][key]
                      for key in ("best_epoch", "checkpoint", "checkpoint_sha256")}
                for arm in ARMS}
    write(output / "selection.json", selection)
    del validation, train
    test = load_split(archive, "test")  # First access to test arrays.
    arrays, evaluated = {"labels": test["y_test"]}, {}
    for architecture in ARCHITECTURES:
        evaluated[architecture] = {}
        policy = policies[architecture]["selected_overall"]
        for seed in SEEDS:
            base = load_base(root, specification, architecture, seed)
            prior = development[architecture][str(seed)]
            ranges = prior["candidates"]["mse" if policy == "unsigned_mse" else policy]["ranges"]
            result = {"policy": policy, "arms": {}, "export_equivalence": {}}
            for arm in ("FP32", "selected_PTQ", *ARMS):
                if arm == "FP32":
                    # Preserve the CPU reference: PTQ/initial QAT both fold
                    # and quantize on CPU before transfer to the GPU.
                    model = copy.deepcopy(base).to(device).eval()
                elif arm == "selected_PTQ":
                    model = build_model(base, policy, prior, device)
                else:
                    model = MatchedModel(base, ranges, policy, quantized=arm == "qat").to(device).eval()
                    fit = completed[architecture][str(seed)]["arms"][arm]
                    checkpoint = output / fit["checkpoint"]
                    assert sha(checkpoint) == fit["checkpoint_sha256"]
                    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                metrics, predictions, probabilities, logits = score(model, test, "test", device)
                result["arms"][arm] = metrics
                prefix = f"{architecture}_{seed}_{arm}"
                arrays[prefix + "_predictions"], arrays[prefix + "_scores"] = predictions, probabilities
                if arm in ARMS:
                    frozen = model.materialize().to(device).eval()
                    _, fp, fs, fl = score(frozen, test, "test", device)
                    assert np.array_equal(logits, fl), (architecture, seed, arm, "export differs")
                    result["export_equivalence"][arm] = {"exact_test_logits": True, "max_abs_difference": 0.}
                    exported_path = output / "fits" / f"{architecture}_{seed}" / arm / "inference.pth"
                    torch.save({"model": frozen.model.state_dict(), "activations": frozen.specifications}, exported_path)
                    result["export_equivalence"][arm].update(path=str(exported_path.relative_to(output)), sha256=sha(exported_path))
                    del frozen, fp, fs, fl
                print("TEST", architecture, seed, arm, "V_AP", round(100 * metrics["class_v_pr_auc"], 3), flush=True)
                del model
            evaluated[architecture][str(seed)] = result
    np.savez_compressed(output / "test_scores.npz", **arrays)
    result = {"complete": True, "protocol_sha256": sha(args.protocol), "selection_sha256": sha(output / "selection.json"),
              "score_file_sha256": sha(output / "test_scores.npz"), "architectures": evaluated,
              "summary": {arch: aggregate(runs) for arch, runs in evaluated.items()},
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "elapsed_seconds_this_invocation": time.monotonic() - started}
    write(output / "evaluation.json", result)
    write(output / "progress.json", {"stage": "complete", "fits": 30, "test_evaluations": 60})
    print("MATCHED QAT COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "pilot-data", "protocol", "development", "selection", "output"):
        parser.add_argument(f"--{key}", required=True)
    run(parser.parse_args())
