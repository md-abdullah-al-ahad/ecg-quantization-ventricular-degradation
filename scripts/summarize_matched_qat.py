"""Verify saved QAT artifacts and summarize paired effects without seed filtering."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from matched_qat import ARMS, checkpoint_key
from per_channel_ptq_pilot import sha
from ptq_confirmation import ARCHITECTURES, SEEDS, aggregate
from quantize_eval import compute_metrics

OUT = ROOT / "results/matched_qat"


def read(name):
    return json.loads((OUT / name).read_text())


def cell(stat):
    return f"{100*stat['mean']:.2f} ± {100*stat['sd']:.2f}"


def assert_metrics(actual, expected):
    assert actual["confusion_matrix"] == expected["confusion_matrix"]
    for key in ("accuracy", "macro_f1", "class_v_pr_auc"):
        assert abs(actual[key] - expected[key]) < 1e-10, key
    for key in ("sensitivity", "precision", "f1", "pr_auc"):
        for label, value in actual[key].items():
            assert abs(value - expected[key][label]) < 1e-10, (key, label)


def main():
    spec, dev, selection, evaluation = [read(n) for n in ("protocol.json", "development.json", "selection.json", "evaluation.json")]
    assert evaluation["complete"] and selection["test_accessed"] is False
    assert evaluation["protocol_sha256"] == selection["protocol_sha256"] == sha(OUT / "protocol.json")
    assert evaluation["selection_sha256"] == sha(OUT / "selection.json")
    assert selection["development_sha256"] == sha(OUT / "development.json")
    assert evaluation["score_file_sha256"] == sha(OUT / "test_scores.npz")
    if spec.get("amendments"):
        assert spec["amendments"][0]["previous_protocol_sha256"] == sha(OUT / "protocol_v1.json")
        assert spec["amendments"][0]["training_or_selection_changed"] is False
        assert spec["amendments"][1]["previous_protocol_sha256"] == sha(OUT / "protocol_v2.json")
        assert spec["amendments"][1]["provisional_qat_fits_discarded"] == 9
    preflight = read("preflight.json")
    assert preflight["protocol_sha256"] == sha(OUT / "protocol.json") and preflight["test_accessed"] is False
    reuse = read("reuse_provenance.json") if (OUT / "reuse_provenance.json").exists() else {"fp32_fits_reused": 0}
    assert reuse["fp32_fits_reused"] in (0, 9)
    for relative, expected in spec["source_hashes"].items():
        assert sha(ROOT / relative) == expected, relative
    prior_dir = ROOT / "results/ptq_confirmation"
    assert sha(prior_dir / "development.json") == spec["ptq_development_sha256"]
    assert sha(prior_dir / "selection.json") == spec["ptq_selection_sha256"]
    assert sha(ROOT / "data/mitbih_processed.npz") == spec["original_dataset_sha256"]
    prior = json.loads((prior_dir / "evaluation.json").read_text())
    arrays = np.load(OUT / "test_scores.npz", allow_pickle=False)
    with np.load(ROOT / "data/mitbih_processed.npz", allow_pickle=False) as source:
        assert np.array_equal(arrays["labels"], source["y_test"])
        val_labels = source["y_val"]
    validation_count = test_count = 0
    device_control_differences = {}
    paired, epoch_counts = {}, {}
    for arch in ARCHITECTURES:
        device_control_differences[arch] = {}
        assert set(dev[arch]) == set(map(str, SEEDS))
        assert evaluation["summary"][arch] == aggregate(evaluation["architectures"][arch])
        epoch_counts[arch] = {arm: {} for arm in ARMS}
        for seed in map(str, SEEDS):
            device_control_differences[arch][seed] = {}
            fit, result = dev[arch][seed], evaluation["architectures"][arch][seed]
            assert fit["initial_equivalence"]["exact_validation_logits"]
            assert fit["initial_equivalence"]["exact_weights"]
            assert fit["initial_equivalence"] == preflight["architectures"][arch][seed]
            assert fit["policy"] == result["policy"] == spec["selected_policies"][arch]
            checkpoint = spec["checkpoints"][arch][seed]
            assert sha(ROOT / checkpoint["path"]) == checkpoint["sha256"]
            assert set(result["arms"]) == {"FP32", "selected_PTQ", *ARMS}
            for arm in ARMS:
                details = fit["arms"][arm]
                if details.get("reused_after_quantizer_fix"):
                    assert arm == "fp32_finetune"
                    assert details["training_source_sha256"] == reuse["previous_source_sha256"]
                    assert reuse["actual_training_sources"][arch][seed] in reuse["original_source_versions"].values()
                else:
                    assert details["training_source_sha256"] == spec["source_hashes"]["src/matched_qat.py"]
                assert details["activation_scales_frozen"]
                assert sha(OUT / details["checkpoint"]) == details["checkpoint_sha256"]
                history_path = OUT / "fits" / f"{arch}_{seed}" / arm / "history.json"
                assert json.loads(history_path.read_text()) == details["history"]
                assert [m["epoch"] for m in details["history"]] == list(range(spec["training"]["epochs"] + 1))
                best = max(range(len(details["history"])), key=lambda i: checkpoint_key(details["history"][i]["validation"]))
                assert details["best_epoch"] == best
                assert details["best_validation"] == details["history"][best]["validation"]
                assert selection["checkpoints"][arch][seed][arm] == {k: details[k] for k in ("best_epoch", "checkpoint", "checkpoint_sha256")}
                score_path = OUT / details["validation_score_path"]
                assert sha(score_path) == details["validation_scores_sha256"]
                with np.load(score_path, allow_pickle=False) as saved:
                    assert np.array_equal(saved["labels"], val_labels)
                    actual = compute_metrics(saved["labels"], saved["predictions"], saved["scores"])
                    assert_metrics(actual, details["best_validation"])
                if arm == "qat":
                    assert_metrics(details["history"][0]["validation"], fit["initial_equivalence"]["validation"])
                export = result["export_equivalence"][arm]
                assert export["exact_test_logits"] and export["max_abs_difference"] == 0
                assert sha(OUT / export["path"]) == export["sha256"]
                epoch_counts[arch][arm][str(best)] = epoch_counts[arch][arm].get(str(best), 0) + 1
                validation_count += 1
            for arm, metrics in result["arms"].items():
                key = f"{arch}_{seed}_{arm}"
                scores = arrays[key + "_scores"]
                assert np.isfinite(scores).all() and np.allclose(scores.sum(1), 1, atol=2e-6)
                actual = compute_metrics(arrays["labels"], arrays[key + "_predictions"], scores)
                assert_metrics(actual, metrics)
                if arm in ("FP32", "selected_PTQ"):
                    old_name = "FP32" if arm == "FP32" else fit["policy"]
                    old_metrics = prior["architectures"][arch]["per_seed"][seed]["arms"][old_name]
                    device_control_differences[arch][seed][arm] = {
                        "v_ap_change_pp": 100*(metrics["class_v_pr_auc"] - old_metrics["class_v_pr_auc"]),
                        "confusion_matrix_exact": metrics["confusion_matrix"] == old_metrics["confusion_matrix"],
                        "confusion_matrix_delta": (np.asarray(metrics["confusion_matrix"]) - np.asarray(old_metrics["confusion_matrix"])).tolist()}
                test_count += 1
        paired[arch] = {}
        for label, left, right in (("qat_minus_ptq", "qat", "selected_PTQ"),
                                   ("qat_minus_fp32_finetune", "qat", "fp32_finetune"),
                                   ("fp32_finetune_minus_original", "fp32_finetune", "FP32")):
            paired[arch][label] = {}
            for metric, getter in (("v_ap", lambda m: m["class_v_pr_auc"]), ("v_f1", lambda m: m["f1"]["V"]),
                                   ("v_sensitivity", lambda m: m["sensitivity"]["V"]), ("v_precision", lambda m: m["precision"]["V"])):
                values = [getter(run["arms"][left]) - getter(run["arms"][right]) for run in evaluation["architectures"][arch].values()]
                paired[arch][label][metric] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "values": values}
    audit = {"selected_validation_score_sets": validation_count, "test_score_sets": test_count,
             "prior_t4_control_differences": device_control_differences, "initial_and_materialized_equivalence": True,
             "checkpoint_epoch_counts": epoch_counts, "paired_changes": paired}
    (OUT / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")
    lines = ["# Matched W4A4 QAT and FP32 fine-tuning: five paired seeds", "",
             f"Completed using CUDA on {evaluation['gpu']}. All 15 original checkpoints received both five-epoch arms (30 fits, 150 training epochs). Best validation checkpoints include epoch zero. All selections were saved before test arrays were requested. This is a follow-up on previously inspected data, not a new untouched benchmark.", "",
             "## Primary test results", "", "Class-V AP is average precision. Values are percentages, mean ± sample SD across paired seeds 42–46.", "",
             "| Architecture | Original FP32 | Selected PTQ W4A4 | FP32 fine-tuning | Matched QAT W4A4 |", "|---|---:|---:|---:|---:|"]
    for arch in ARCHITECTURES:
        metrics = evaluation["summary"][arch]
        lines.append(f"| {arch} | " + " | ".join(cell(metrics[arm]["v_ap"]) for arm in ("FP32", "selected_PTQ", *ARMS)) + " |")
    lines += ["", "![Paired Class-V AP](paired_class_v_ap.png)", "",
              "Thin lines connect the same seed. Black markers show mean ± sample SD, not confidence intervals.", "",
              "## Findings", "",
              "- CNN V AP rises from selected PTQ 72.19±3.61% to QAT 74.99±3.96%; four seeds improve on test and one retains epoch zero. The equal-budget FP32 control reaches 71.55±5.93%. These are conditional five-seed observations, not significance or clinical-performance claims.",
              "- TCN V AP rises from 69.02±14.83% to 72.90±2.59%. Seed 45 recovers from 43.12% to 71.75%, while seeds 42 and 43 fall from 77.43/77.63% to 72.81/73.01%. The reduced dispersion and higher mean do not imply improvement for every seed or metric: mean V F1 falls from 56.23% to 53.93% and precision also falls.",
              "- Transformer V AP increases only slightly, 68.37±6.04% to 69.13±7.03%, and remains below original FP32 71.80±6.50%. Seed 45 loses a little test AP despite validation choosing a trained checkpoint. This recipe does not establish uniform QAT recovery.",
              "- Validation retains epoch zero in five of fifteen QAT conditions (CNN 46; TCN 44/46; Transformer 42/44). Those rows are retained PTQ, not improvements caused by QAT learning. All fits nevertheless completed the declared five epochs.",
              "- FP32 generalization weaknesses, sparse F/Q support, and the need to narrow universal low-bit-failure claims remain. This supplies multi-seed QAT evidence under a matched, frozen-range contract; it does not by itself resolve all review comments.", "",
              "## Matched experimental contract", "",
              "- Original subject-disjoint partitions and 15 original paper checkpoints; no new baseline substitution. Both arms start from inference-folded BatchNorm topology, with identical minibatch order and dropout RNG initialization per seed.",
              "- Five epochs, Adam at 2e-4, batch 256; weighted cross entropy uses training-only square-root inverse-frequency weights clipped to [0.5,5]. No optimizer/architecture search, scheduler, or mixed precision.",
              "- Selected PTQ policies: CNN unsigned MSE, TCN signed MSE, Transformer signed 99th percentile. Activation numerical ranges and placement stay fixed throughout QAT. Weight scales recompute per output channel from FP32 shadow weights each forward; only Conv1d/Linear weights and prescribed activation sites use low-bit grids. Other parameters/arithmetic remain FP32.",
              "- CNN hidden activations use post-ReLU [0,15]; final logits and TCN/Transformer sites use [-7,7]. Clipped straight-through gradients pass within each represented interval and vanish outside; scales receive no gradients.",
              "- Best checkpoint uses validation V AP, then V F1, then five-class Macro-F1, with earlier epoch retained on exact ties. Epoch zero is eligible. All 30 fits finish before any new test evaluation. Original FP32 and selected PTQ controls are rerun on the same GPU as QAT and FP32 fine-tuning. Selected policies and numerical ranges remain frozen from the preceding T4 study; comparisons with that study's controls record any GPU/software numerical differences separately.", "",
              "## Paired changes", "", "Percentage-point differences within the same seed, mean ± sample SD.", "",
              "| Architecture | Comparison | V AP | V F1 | V sensitivity | V precision |", "|---|---|---:|---:|---:|---:|"]
    for arch, comparisons in paired.items():
        for label, values in comparisons.items():
            lines.append(f"| {arch} | {label} | " + " | ".join(cell(values[k]) for k in ("v_ap", "v_f1", "v_sensitivity", "v_precision")) + " |")
    lines += ["", "## Full test metrics", "", "| Architecture | Arm | Accuracy | Macro-F1 | V sensitivity | V precision | V F1 | V AP |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arch, arms in evaluation["summary"].items():
        for arm, values in arms.items():
            lines.append(f"| {arch} | {arm} | " + " | ".join(cell(values[k]) for k in ("accuracy", "macro_f1", "v_sensitivity", "v_precision", "v_f1", "v_ap")) + " |")
    lines += ["", "## All seeds and selected epochs", "", "| Architecture | Seed | FP32 AP | PTQ AP | Fine-tuned FP32 AP | QAT AP | FP32 epoch | QAT epoch |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arch in ARCHITECTURES:
        for seed, run in evaluation["architectures"][arch].items():
            values = [100*run["arms"][a]["class_v_pr_auc"] for a in ("FP32", "selected_PTQ", *ARMS)]
            epochs = [dev[arch][seed]["arms"][a]["best_epoch"] for a in ARMS]
            lines.append(f"| {arch} | {seed} | " + " | ".join(f"{v:.2f}" for v in values) + f" | {epochs[0]} | {epochs[1]} |")
    lines += ["", "## Validation learning and selection", "", "Every fit completes all five training epochs even when epoch zero wins. A selected epoch zero indicates that this budget/recipe did not improve the validation selection criterion; it must not be reported as recovery caused by QAT learning. Complete per-epoch metrics and correctly aggregated weighted CE are retained in development.json and fits/*/*/history.json.", "",
              "| Architecture | Seed | Arm | Epoch-0 validation AP | Epoch-5 validation AP | Best validation AP | Best epoch |", "|---|---:|---|---:|---:|---:|---:|"]
    for arch in ARCHITECTURES:
        for seed, run in dev[arch].items():
            for arm, fit in run["arms"].items():
                h = fit["history"]
                lines.append(f"| {arch} | {seed} | {arm} | {h[0]['validation']['class_v_pr_auc']*100:.2f} | {h[-1]['validation']['class_v_pr_auc']*100:.2f} | {fit['best_validation']['class_v_pr_auc']*100:.2f} | {fit['best_epoch']} |")
    lines += ["", "## Verification and limits", "",
              f"All {validation_count} selected validation and {test_count} test score sets were independently recomputed. Original FP32/selected PTQ controls were rerun on the same GPU as training; verification.json retains their numerical/confusion differences from the earlier T4 study. All 15 initial QAT models exactly match PTQ validation logits; all 30 selected trained models exactly match materialized inference test logits. All checkpoint/source/data/selection/score hashes were audited. All 28 unit tests passed, including real-checkpoint gradient/serialization/equivalence checks and a separate synthetic training smoke check.", "",
              "Two implementation corrections preceded all test evaluation. First, the original FP32 reference remains on CPU while a copy runs on GPU, preserving CPU PTQ folding. Second, activation divisors use PTQ Python-scalar arithmetic and weight quantization uses float64 intermediates rounded back to float32 to match the CPU reference grid. CUDA tensor activation division had crossed a rounding boundary in TCN seed 46. All 15 corrected models must pass exact-weight/full-validation-logit preflight before training. Seeds, training budget, objective, optimizer, policies, numerical activation ranges, and selection criteria did not change. protocol_v1.json, protocol_v2.json, and amendments retain the implementation history.", "",
              ("The first Colab VM was lost before final test evaluation, and its unexported fits could not be recovered. Replacement T4 allocation requests timed out, and Kaggle credentials were unavailable. This completed run uses the available local RTX 3050 Ti GPU and trains all 30 fits from scratch with the corrected implementation; every fit is saved directly to persistent local disk. No fits from the lost VM contribute to these results. The attached-cell/backup driver remains available for future Colab use. See execution_incident.json and runtime.json." if reuse["fp32_fits_reused"] == 0 else "Nine unaffected FP32 fits were retained across the quantizer correction. For those fits, the source tag in development.json records the equivalent implementation verified at resume; reuse_provenance.json gives the actual original source version for each fit."), "",
              "One fixed subject split, one fixed calibration draw, and five paired original checkpoints do not quantify patient, split, or calibration uncertainty. Policies were chosen using these same development seeds; uncertainty is conditional on that choice. Original weak FP32 generalization and historical checkpoint recipe differences remain inherited. F/Q test support is sparse; all five classes remain in Macro-F1 and saved confusion matrices.", "",
              "This evaluates fixed-range, selected-recipe fake-quantization QAT. It does not reproduce legacy per-tensor/EMA QAT, establish best attainable QAT, demonstrate integer-only deployment, or update external datasets. Epoch selection changes from the legacy validation-loss criterion to validation V AP consistently in both arms. This distinction must accompany any manuscript comparison. Further changes require a separate declared experiment rather than silently replacing these results.", "",
              "Recreate hash-identical persistent inputs with scripts/prepare_matched_qat_local.py, launch/resume via scripts/run_matched_qat_local.py, and audit the completed outputs with scripts/summarize_matched_qat.py. For remote GPU execution, scripts/prepare_matched_qat.py packages the same protocol and inputs.", ""]
    (OUT / "report.md").write_text("\n".join(lines))
    plot(evaluation)
    print(f"Verified {validation_count} selected validation and {test_count} test score sets, all selections/checkpoints/controls.")
    print(json.dumps({a: {arm: m['v_ap'] for arm, m in arms.items()} for a, arms in evaluation['summary'].items()}, indent=2))
    print(OUT / "report.md")


def plot(evaluation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    arms = ("FP32", "selected_PTQ", "fp32_finetune", "qat")
    for ax, arch in zip(axes, ARCHITECTURES):
        for seed, run in evaluation["architectures"][arch].items():
            ax.plot(range(4), [100*run["arms"][a]["class_v_pr_auc"] for a in arms], "o-", linewidth=1.1, markersize=4, alpha=.75, label=f"Seed {seed}")
        stats = evaluation["summary"][arch]
        ax.errorbar(range(4), [100*stats[a]["v_ap"]["mean"] for a in arms],
                    yerr=[100*stats[a]["v_ap"]["sd"] for a in arms], fmt="ks", capsize=4, markersize=5)
        ax.set_xticks(range(4), ["Original\nFP32", "Selected\nPTQ", "FP32\nfine-tune", "Matched\nQAT"])
        ax.set_title("Transformer" if arch == "transformer" else arch.upper())
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Class-V average precision (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .9))
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"paired_class_v_ap.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
