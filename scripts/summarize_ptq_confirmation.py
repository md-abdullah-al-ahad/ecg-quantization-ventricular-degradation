"""Audit all retained scores, shared validation selections, and paired effects."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from activation_range_pilot import POLICIES
from per_channel_ptq_pilot import sha
from ptq_confirmation import ARCHITECTURES, SEEDS, aggregate, policy_names, selection_summary
from quantize_eval import compute_metrics

OUT = ROOT / "results/ptq_confirmation"


def read(name):
    return json.loads((OUT / name).read_text())


def metric_cell(value):
    return f"{value['mean']*100:.2f} ± {value['sd']*100:.2f}"


def plot_results(evaluation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), sharey=True)
    for ax, architecture in zip(axes, ARCHITECTURES):
        result = evaluation["architectures"][architecture]
        chosen = result["selection"]["selected_overall"]
        arms = ("FP32", "legacy_tensor_max", chosen)
        for seed in map(str, SEEDS):
            values = [result["per_seed"][seed]["arms"][arm]["class_v_pr_auc"]*100 for arm in arms]
            ax.plot(range(3), values, "o-", linewidth=1.2, markersize=4, alpha=.75, label=f"Seed {seed}")
        means = [result["aggregate"][arm]["v_ap"]["mean"]*100 for arm in arms]
        sds = [result["aggregate"][arm]["v_ap"]["sd"]*100 for arm in arms]
        ax.errorbar(range(3), means, yerr=sds, fmt="ks", capsize=4, markersize=5, linewidth=1.3)
        ax.set_title(architecture.upper() if architecture != "transformer" else "Transformer")
        ax.set_xticks(range(3), ["FP32", "Legacy\nW4A4", "Selected\nW4A4"])
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Class-V average precision (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
    fig.suptitle("Original MIT-BIH test: paired training seeds; black markers show mean ± sample SD", y=.90, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .85))
    fig.savefig(OUT / "paired_class_v_ap.png", dpi=180)
    fig.savefig(OUT / "paired_class_v_ap.pdf")
    plt.close(fig)


def main():
    evaluation, development, selection, spec = (read(name) for name in
        ("evaluation.json", "development.json", "selection.json", "protocol.json"))
    assert evaluation["complete"] and evaluation["gpu"] == "Tesla T4"
    assert evaluation["protocol_sha256"] == selection["protocol_sha256"] == sha(OUT / "protocol.json")
    assert evaluation["selection_sha256"] == sha(OUT / "selection.json")
    assert evaluation["development_sha256"] == sha(OUT / "development.json")
    assert selection["test_accessed"] is False
    assert sha(OUT / "validation_scores.npz") == evaluation["validation_scores_sha256"]
    assert sha(OUT / "test_scores.npz") == evaluation["test_scores_sha256"]
    for path, expected in spec["source_hashes"].items():
        assert sha(ROOT / path) == expected, path
    assert sha(ROOT / "data/mitbih_processed.npz") == spec["original_dataset_sha256"]
    val_arrays = np.load(OUT / "validation_scores.npz", allow_pickle=False)
    test_arrays = np.load(OUT / "test_scores.npz", allow_pickle=False)
    with np.load(ROOT / "data/mitbih_processed.npz", allow_pickle=False) as source:
        assert np.array_equal(val_arrays["labels"], source["y_val"])
        assert np.array_equal(test_arrays["labels"], source["y_test"])
    old = json.loads((ROOT / "results/training_seed_uncertainty.json").read_text())
    validation_count = test_count = 0
    audit, paired = {}, {}
    for architecture in ARCHITECTURES:
        runs = development[architecture]
        assert set(runs) == set(map(str, SEEDS))
        signed, signed_summary = selection_summary(runs, tuple(POLICIES))
        overall, summary = selection_summary(runs, policy_names(architecture))
        choice = selection["architectures"][architecture]
        assert choice["selected_signed"] == signed and choice["selected_overall"] == overall
        assert choice["validation"] == summary
        assert evaluation["architectures"][architecture]["selection"] == choice
        for seed, run in runs.items():
            assert run["checkpoint"] == spec["checkpoints"][architecture][seed]
            assert sha(ROOT / run["checkpoint"]["path"]) == run["checkpoint"]["sha256"]
            assert set(run["candidates"]) == set(policy_names(architecture))
            if architecture == "cnn":
                assert run["signed_relocation_calibration_exact"]
            for name in (*policy_names(architecture), "FP32", "legacy_tensor_max"):
                key = f"{architecture}_{seed}_{name}"
                scores = val_arrays[f"{key}_scores"]
                assert np.isfinite(scores).all()
                actual = compute_metrics(val_arrays["labels"], val_arrays[f"{key}_predictions"], scores)
                expected = run["candidates"][name]["validation"] if name in run["candidates"] else run[name+"_validation"]
                assert actual["confusion_matrix"] == expected["confusion_matrix"]
                assert abs(actual["class_v_pr_auc"] - expected["class_v_pr_auc"]) < 1e-10
                validation_count += 1
        result = evaluation["architectures"][architecture]
        assert result["aggregate"] == aggregate(result["per_seed"])
        paired[architecture] = {}
        audit[architecture] = {}
        for seed, run in result["per_seed"].items():
            expected_arms = set(("FP32", "legacy_tensor_max", "max", "mse", signed, overall))
            if architecture == "cnn":
                expected_arms.add("unsigned_mse")
            assert set(run["arms"]) == expected_arms
            for name, expected in run["arms"].items():
                key = f"{architecture}_{seed}_{name}"
                actual = compute_metrics(test_arrays["labels"], test_arrays[f"{key}_predictions"], test_arrays[f"{key}_scores"])
                assert actual["confusion_matrix"] == expected["confusion_matrix"]
                assert abs(actual["class_v_pr_auc"] - expected["class_v_pr_auc"]) < 1e-10
                test_count += 1
            source_name = f"{architecture}_fp32_results.json" if seed == "42" else f"{architecture}_fp32_seed{seed}_results.json"
            fp32_source = json.loads((ROOT / "results" / source_name).read_text())
            assert run["arms"]["FP32"]["confusion_matrix"] == fp32_source["confusion_matrix"]
            reference = old["architectures"][architecture]["per_seed"][seed]["W4A4"]
            legacy = run["arms"]["legacy_tensor_max"]
            hard_delta = {k: legacy[k]-reference[k] for k in ("accuracy", "macro_f1")}
            hard_delta["v_sensitivity"] = legacy["sensitivity"]["V"]-reference["class_v_sensitivity"]
            hard_delta["v_precision"] = legacy["precision"]["V"]-reference["class_v_precision"]
            assert all(abs(v) < 1e-10 for v in hard_delta.values())
            audit[architecture][seed] = {"fp32_confusion_exact": True, "legacy_hard_metric_deltas": hard_delta,
                                          "legacy_gpu_minus_original_cpu_v_ap_pp": (legacy["class_v_pr_auc"]-reference["class_v_pr_auc"])*100}
        for metric, getter in (("v_ap", lambda m: m["class_v_pr_auc"]), ("v_f1", lambda m: m["f1"]["V"]),
                               ("v_sensitivity", lambda m: m["sensitivity"]["V"]), ("v_precision", lambda m: m["precision"]["V"])):
            deltas = [getter(run["arms"][overall])-getter(run["arms"]["FP32"]) for run in result["per_seed"].values()]
            paired[architecture][metric] = {"mean": float(np.mean(deltas)), "sd": float(np.std(deltas, ddof=1)), "values": deltas}
    (OUT / "verification.json").write_text(json.dumps({"validation_evaluations": validation_count, "test_evaluations": test_count,
                                                       "source_reproduction": audit, "paired_selected_minus_fp32": paired}, indent=2)+"\n")
    lines = ["# Stronger W4A4 PTQ: five-seed, three-architecture follow-up", "",
             f"Completed on Colab {evaluation['gpu']} using 15 original FP32 checkpoints, {validation_count} validation evaluations, and {test_count} prespecified test evaluations. Each architecture uses a shared policy selected by mean validation performance across seeds 42–46 before any test arrays were requested. This follows previously inspected pilots and is not a new untouched benchmark.", "",
             "## Primary test summary", "",
             "Values are percentages, mean ± sample SD across five training checkpoints. V AP is average precision, as in the paper. The selected column uses the best overall validation policy, including the CNN-only unsigned candidate.", "",
             "| Architecture | Validation-selected policy | FP32 V AP | Legacy W4A4 V AP | Selected W4A4 V AP |",
             "|---|---|---:|---:|---:|"]
    for architecture in ARCHITECTURES:
        result = evaluation["architectures"][architecture]
        chosen = result["selection"]["selected_overall"]
        m = result["aggregate"]
        lines.append(f"| {architecture} | {chosen} | {metric_cell(m['FP32']['v_ap'])} | {metric_cell(m['legacy_tensor_max']['v_ap'])} | {metric_cell(m[chosen]['v_ap'])} |")
    plot_results(evaluation)
    lines += ["", "![Paired Class-V AP for original checkpoints](paired_class_v_ap.png)", "",
              "Thin lines connect the same seed's FP32, legacy W4A4, and validation-selected W4A4 results. Black markers show mean ± sample SD, not confidence intervals.", "",
              "## Validation selection", "",
              "Max, 99/99.5/99.9/99.99 percentiles, and the existing 81-threshold MSE search are calibrated without labels on the same 500 training beats. Five-seed mean validation V AP selects the architecture-wide policy; ties use mean V F1, then Macro-F1, then frozen policy order. Unsigned MSE is offered only for the CNN and retains its signed-derived upper bounds. Transformer GELU and TCN shared-ReLU/residual branches are not naively made unsigned.", "",
              "| Architecture | Policy | Mean validation V AP | Sample SD | Selected signed | Selected overall |",
              "|---|---|---:|---:|---|---|"]
    for architecture, choice in selection["architectures"].items():
        for name, values in choice["validation"].items():
            lines.append(f"| {architecture} | {name} | {values['v_ap']['mean']*100:.2f} | {values['v_ap']['sd']*100:.2f} | {'Yes' if name == choice['selected_signed'] else ''} | {'Yes' if name == choice['selected_overall'] else ''} |")
    lines += ["", "## All prespecified test controls", "",
              "`legacy_tensor_max` is the original per-tensor-weight/max-activation W4A4 procedure. All other quantized arms use per-output-channel W4 weights. `max`, `mse`, and percentile labels describe signed activation range rules at the original Conv1d/Linear outputs. `unsigned_mse` moves five CNN hidden hooks after ReLU with 0..15 codes and frozen signed-MSE-derived positive bounds; final logits remain signed.", "",
              "| Architecture | Arm | Accuracy | Macro-F1 | V sensitivity | V precision | V F1 | V AP |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for architecture, result in evaluation["architectures"].items():
        for name, metrics in result["aggregate"].items():
            lines.append(f"| {architecture} | {name} | "+" | ".join(metric_cell(metrics[k]) for k in
                         ("accuracy", "macro_f1", "v_sensitivity", "v_precision", "v_f1", "v_ap"))+" |")
    lines += ["", "## Paired changes from FP32", "",
              "These are per-seed selected-PTQ minus FP32 differences, summarized across the same five checkpoints. They are not independent-group differences or patient-level confidence intervals.", "",
              "| Architecture | V AP change (pp) | V F1 change (pp) | V sensitivity change (pp) | V precision change (pp) |",
              "|---|---:|---:|---:|---:|"]
    for architecture, values in paired.items():
        lines.append(f"| {architecture} | "+" | ".join(metric_cell(values[k]) for k in ("v_ap", "v_f1", "v_sensitivity", "v_precision"))+" |")
    lines += ["", "## Per-seed ranking results", "",
              "| Architecture | Seed | FP32 V AP | Legacy V AP | Selected V AP | Selected minus FP32 (pp) |",
              "|---|---:|---:|---:|---:|---:|"]
    for architecture, result in evaluation["architectures"].items():
        chosen = result["selection"]["selected_overall"]
        for seed, run in result["per_seed"].items():
            f, l, q = (run["arms"][a]["class_v_pr_auc"] for a in ("FP32", "legacy_tensor_max", chosen))
            lines.append(f"| {architecture} | {seed} | {f*100:.2f} | {l*100:.2f} | {q*100:.2f} | {(q-f)*100:+.2f} |")
    lines += ["", "## Findings and limits", "",
              "- Modern PTQ configuration materially changes the observed failure. CNN and Transformer selected recipes largely recover their mean ventricular ranking/F1 compared with the legacy procedure. This supports quantizer-specific failure-and-mitigation claims, not inevitable failure of all four-bit quantization.",
              "- TCN mean selected V AP stays near FP32, but its variability is large. Seed 45 falls from FP32 AP 66.75% to selected-MSE AP 43.12%, even though its legacy AP is 69.85%. A similar mean does not establish reliable behavior for individual training seeds.",
              "- A single pilot did not predict every five-seed outcome. In particular, per-channel max scaling alone does not consistently recover the CNN across seeds; the range rule also matters.",
              "- The validation-selected Transformer policy is percentile 99. MSE has a higher test mean in this dataset, but is not substituted after inspecting test results. The selected CNN signed policy is percentile 99, while the selected overall CNN policy is unsigned MSE; both signed and overall comparisons are retained.",
              "- These are five original pretrained checkpoints on one subject split and one calibration draw, conditional on architecture-wide validation selection. SD describes variation across those checkpoints, not selection, patient, split, or calibration uncertainty. Existing FP32 weaknesses and historical training/checkpoint limitations remain; no new uniform FP32 training experiment was performed.",
              "- All FP32 test confusion matrices exactly reproduce the original result files. Legacy hard-label accuracy, Macro-F1, V sensitivity, and V precision also reproduce their CPU references. GPU AP differs slightly from original CPU AP because the retained score outputs are not numerically identical. The primary table compares all conditions on the same GPU; exact deltas are recorded in verification.json.",
              "- Class F/Q support is sparse. Score/label arrays and complete confusion matrices retain all classes; no classes were silently removed from Macro-F1. Candidate availability differs by architecture, so these results do not establish intrinsic architectural superiority.",
              "- No QAT, external-dataset update, W8A8/W4A8 regeneration, integer-kernel execution, latency/energy validation, or manuscript replacement occurred. PTQ/QAT precision boundaries and observer behavior must be aligned before attributing later gains to QAT alone.",
              "", "## Reproduction and verification", "",
              "Prepare with `python -B scripts/prepare_ptq_confirmation.py`. Run `src/ptq_confirmation.py --data ... --protocol ... --output ...` on a CUDA or CPU runtime. Regenerate and audit this report with `python -B scripts/summarize_ptq_confirmation.py`.", "",
              "The protocol/source/checkpoint/data hashes, 15-model development records, pre-test selection record, all retained validation/test scores and predictions, evaluation summaries, paired effects, and download checksum are stored here. All 24 repository unit tests passed; a separate synthetic CPU smoke test exercised the complete runner without producing research results. Source/checkpoint hashes and every reported metric were checked from the downloaded artifacts.", ""]
    (OUT / "report.md").write_text("\n".join(lines))
    print(f"Verified {validation_count} validation and {test_count} test score sets, all checkpoints, frozen selections, and original controls.")
    print(OUT / "report.md")


if __name__ == "__main__":
    main()
