"""Validate completed revision artifacts and write a reviewable study report."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/fp32_revision"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell(metric):
    return f"{100 * metric['mean']:.2f} ± {100 * metric['sd']:.2f}"


def validation_plot(selection, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), sharex=True)
    for column, arch in enumerate(labels):
        recipe = selection["architectures"][arch]["recipe"]
        for seed in range(42, 47):
            run = read(OUT / "runs" / f"{arch}_{recipe}_seed{seed}.json")
            history = run["history"]
            epochs = [r["epoch"] for r in history]
            line, = axes[0, column].plot(epochs, [r["validation"]["macro_f1"] * 100 for r in history], label=f"Seed {seed}", linewidth=1.4)
            axes[0, column].scatter(run["selected"]["epoch"], run["selected"]["validation"]["macro_f1"] * 100,
                                    color=line.get_color(), s=24, zorder=3)
            axes[1, column].plot(epochs, [r["validation"]["loss"] for r in history], color=line.get_color(), linewidth=1.4)
        axes[0, column].set_title(labels[arch])
        axes[0, column].set_ylabel("Validation Macro-F1 (%)")
        axes[1, column].set_ylabel("Weighted validation loss")
        axes[1, column].set_xlabel("Epoch")
        for ax in axes[:, column]:
            ax.grid(alpha=0.2)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=5, frameon=False)
    fig.suptitle("Revised FP32 development curves — dots mark selected checkpoints", y=0.93)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "validation_curves.png", dpi=180)
    fig.savefig(OUT / "validation_curves.pdf")
    plt.close(fig)


def main():
    results = read(OUT / "evaluation.json")
    assert results["complete"]
    protocol = read(OUT / "protocol.json")
    selection = read(OUT / "selection.json")
    assert results["protocol_sha256"] == sha(OUT / "protocol.json")
    assert results["selection_sha256"] == sha(OUT / "selection.json")
    for relative, expected in protocol["source_hashes"].items():
        assert sha(ROOT / relative) == expected, relative
    assert sha(ROOT / "data/mitbih_processed.npz") == protocol["dataset_sha256"]
    old = read(ROOT / "results/training_seed_uncertainty.json")
    inv_path = ROOT / "results/fp32_baseline_investigation.json"
    if inv_path.exists():
        investigation = read(inv_path)
        for seeds in investigation["models"].values():
            for model in seeds.values():
                assert sha(ROOT / model["checkpoint"]) == model["sha256"], "Original checkpoint changed"
    for arch, architecture in results["architectures"].items():
        assert set(architecture["per_seed"]) == {"42", "43", "44", "45", "46"}
        for seed, run in architecture["per_seed"].items():
            assert sha(ROOT / run["checkpoint"]["path"]) == run["checkpoint"]["sha256"]
            training = read(OUT / "runs" / f"{arch}_{run['recipe']}_seed{seed}.json")
            assert training["complete"] and training["protocol_sha256"] == results["protocol_sha256"]
            assert training["macro_checkpoint"] == run["checkpoint"]
            assert run["recipe"] == selection["architectures"][arch]["recipe"]
            for metrics in run["regimes"].values():
                cm = np.array(metrics["confusion_matrix"])
                assert cm.sum() == 19190
                assert np.array_equal(cm.sum(axis=1), [15556, 1702, 1898, 32, 2])
                assert abs(cm.trace() / cm.sum() - metrics["accuracy"]) < 1e-12
    labels = {"cnn": "CNN", "tcn": "TCN", "transformer": "Transformer"}
    lines = [
        "# FP32 baseline revision study — Reviewer 6, comment 1",
        "",
        "This is a completed development-only recipe selection followed by five-seed training and evaluation on the existing test set. Metrics are percentages; ± is sample SD across training seeds, not patient confidence intervals.",
        "",
        "**Outcome: this attempt does not resolve Reviewer 6's weak-baseline concern.** CNN accuracy improves modestly, while TCN and Transformer mean accuracy decreases. All three mean accuracies remain below the 81.06% always-N baseline. Mean ventricular average precision improves, especially for TCN, but S classification remains weak. Do not promote these candidates as consistently strong five-class baselines or replace the paper's results on that basis.",
        "",
        "## FP32 comparison",
        "",
        "| Architecture | Protocol | Accuracy | Five-class Macro-F1 | V sensitivity | V precision | V average precision |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for arch in labels:
        previous = old["architectures"][arch]["aggregate"]["FP32"]
        revised = results["architectures"][arch]["aggregate"]["FP32"]
        lines.append(f"| {labels[arch]} | Original | " + " | ".join(cell(previous[k]) for k in
                     ("accuracy", "macro_f1", "class_v_sensitivity", "class_v_precision", "class_v_pr_auc")) + " |")
        lines.append(f"| {labels[arch]} | Revised | " + " | ".join(cell(k) for k in
                     (revised["accuracy"], revised["macro_f1"], revised["sensitivity"]["V"], revised["precision"]["V"], revised["class_v_pr_auc"])) + " |")
    lines += ["", "Always-N accuracy is 81.06%, and five-class Macro-F1 is 17.91% on these same test beats. The reviewer's majority-baseline claim is incorrect for Macro-F1; original FP32 mean accuracy is below this comparator.",
              "", "## Selection on development data", "",
              "The revised split exchanges records 109 and 200 between training and validation. Test records remain unchanged. Revised training has 71,004 beats from 31 records (30 subjects); validation has 10,451 beats from four records (four subjects). Training and validation both contain raw L annotations after this change. No test subject was moved into training.",
              "", "Two recipes were fixed before pilot training. Reference uses Adam, lr 0.002, 15 epochs. Regularized uses AdamW, lr 0.0005, matrix weight decay 0.01, 20 epochs, training-only RR masking at probability 0.25, and waveform Gaussian noise with SD 0.02. Architectures and parameter counts are unchanged. Both use recomputed clipped square-root inverse-frequency class weights and consistently aggregated weighted cross-entropy.",
              "", "Every checkpoint and recipe was selected by validation five-class Macro-F1, with Class-V average precision and weighted validation loss as successive tie-breakers. Q is absent from validation, so its F1 contribution to that selection metric is zero. Settings were selected separately per architecture on pilot seed 42 and then fixed for seeds 42–46; pilot seed 42 is reused in the final five-seed summary.",
              "", "| Architecture | Recipe | Pilot selected epoch | Validation Macro-F1 | Validation V AP | Selected recipe |",
              "|---|---|---:|---:|---:|---|"]
    for arch in labels:
        choice = selection["architectures"][arch]
        for recipe, candidate in choice["candidates"].items():
            v = candidate["validation"]
            lines.append(f"| {labels[arch]} | {recipe} | {candidate['epoch']} | {v['macro_f1']*100:.2f} | {v['class_v_pr_auc']*100:.2f} | {'Yes' if choice['recipe'] == recipe else 'No'} |")
    lines += ["", "Both checkpoint rules were retained from each pilot training trajectory. The table below compares their validation results without inspecting test performance:", "",
              "| Architecture | Recipe | Best-loss epoch | Best-loss checkpoint Macro-F1 | Best-Macro-F1 epoch | Best Macro-F1 |",
              "|---|---|---:|---:|---:|---:|"]
    for arch in labels:
        for recipe in protocol["recipes"]:
            run = read(OUT / "runs" / f"{arch}_{recipe}_seed42.json")
            loss, macro = run["minimum_loss"], run["selected"]
            lines.append(f"| {labels[arch]} | {recipe} | {loss['epoch']} | {loss['validation']['macro_f1']*100:.2f} | {macro['epoch']} | {macro['validation']['macro_f1']*100:.2f} |")
    validation_plot(selection, labels)
    lines += ["", "The selected-recipe learning curves below show all five seeds. Dots mark the validation-Macro-F1-selected checkpoints. Q is absent from validation and contributes zero to its fixed five-class Macro-F1.",
              "", "![Validation curves for all revised FP32 models](validation_curves.png)"]
    lines += ["", "## All-class results", "",
              "| Architecture | S sensitivity | S F1 | F sensitivity | F F1 | Q sensitivity | Q F1 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arch in labels:
        m = results["architectures"][arch]["aggregate"]["FP32"]
        lines.append(f"| {labels[arch]} | " + " | ".join(cell(x) for x in
                     (m["sensitivity"]["S"], m["f1"]["S"], m["sensitivity"]["F"], m["f1"]["F"], m["sensitivity"]["Q"], m["f1"]["Q"])) + " |")
    lines += ["", "The Transformer Macro-F1 increase needs particular care: seed 44 correctly classifies one of the two Q beats and has Q F1 of 66.67%, whereas the other four seeds have Q F1 of zero. That single seed's Q contribution adds 2.67 percentage points to the five-seed mean five-class Macro-F1, accounting for most of the increase from 29.06% to 31.91%. The score increase is not evidence of broadly improved S/F/Q generalization."]
    lines += ["", "## Quantization paired with the revised baselines", "",
              "The existing per-tensor symmetric max PTQ procedure was rerun from every selected FP32 checkpoint after all training completed. Calibration uses the same 500 uniformly sampled revised-training beats for every seed (sampling seed 42). This is not an improved-quantizer experiment and does not resolve Reviewer 6, comment 2. QAT and external evaluations have not been regenerated for these revised checkpoints.",
              "", "| Architecture | Precision | Accuracy | Macro-F1 | V sensitivity | V precision | V AP |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for arch in labels:
        for regime, m in results["architectures"][arch]["aggregate"].items():
            lines.append(f"| {labels[arch]} | {regime} | " + " | ".join(cell(x) for x in
                         (m["accuracy"], m["macro_f1"], m["sensitivity"]["V"], m["precision"]["V"], m["class_v_pr_auc"])) + " |")
    lines += ["", "## Interpretation and limits", "",
              "- Revised settings were chosen using development data. The existing test set was inspected in earlier work and the investigation that motivated this revision; this is not a newly untouched holdout. No settings were retuned after this evaluation.",
              "- Split coverage, selection rule, and potentially optimization/regularization differ from the original protocol. Their combined comparison does not isolate a single causal improvement. Regularization is a package of changes, not a factorial ablation.",
              "- Five seeds estimate training variability on one revised split. They do not estimate split-selection uncertainty or patient-level uncertainty. A larger split/seed study remains outside this experiment.",
              "- Only 32 F beats and two Q beats are in the test set. Report all-class weaknesses, even when aggregate accuracy improves. Do not claim that every architecture or metric improved unless the table supports it.",
              "- Original manuscript tables, original checkpoints, and original experimental results have been preserved. Integrating a revised protocol into the paper requires reconciling its methods, tables, figures, QAT, external results, and any dependent firmware artifacts. This report alone is not a completed camera-ready revision.",
              "", "## Next experiment", "",
              "Do not adopt this attempt as the baseline-quality fix. A follow-up should use multiple subject-grouped development folds for model selection and include trained waveform-only and RR-only controls to investigate feature dependence. These are proposed follow-up studies, not established remedies. Freeze the next protocol before evaluation and retain this negative result. The user's compute preference is to use Kaggle or Google Colab CLI for subsequent long training jobs; this completed experiment was explicitly authorized to finish locally.",
              "", "## Reproduce and verify", "",
              "Run `python -B src/fp32_revision.py all --jobs 3`, then `python -B scripts/summarize_fp32_revision.py`. Completed runs are verified and reused. Individual stages are `prepare`, `pilot`, `select`, `final`, and `evaluate`.",
              "", "The frozen `protocol.json`, `selection.json`, `runs/`, `logs/`, and `evaluation.json` retain source/data/checkpoint hashes, class counts, complete validation curves, both Macro-F1-selected and minimum-loss checkpoints, and per-seed FP32/PTQ confusion matrices. Tests check that development preparation cannot read test arrays and that weighted validation loss is invariant to batching.",
              ""]
    (OUT / "report.md").write_text("\n".join(lines))
    print("Verified 15 revised checkpoints and 60 FP32/PTQ confusion matrices; original checkpoints preserved.")
    print(OUT / "report.md")


if __name__ == "__main__":
    main()
