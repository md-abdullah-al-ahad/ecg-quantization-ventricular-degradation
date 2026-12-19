"""Generate evidence summaries, tables, and the embedding figure from saved test artifacts."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT_RESULTS = RESULTS / "evidence"
OUTPUT_FIGURES = ROOT / "figures"
SEEDS = ("42", "43", "44", "45", "46")
MODELS = {"cnn": "CNN", "tcn": "TCN", "transformer": "Transformer"}


def read(path):
    return json.loads(path.read_text())


def f1_by_class(cm):
    denominator = cm.sum(0) + cm.sum(1)
    return np.divide(2 * cm.diagonal(), denominator, out=np.zeros(5), where=denominator > 0)


def summary(values):
    return {"mean": mean(values), "sd": stdev(values), "per_seed": values}


def format_stat(stat):
    return r"{:.2f}\(\pm\){:.2f}".format(100 * stat["mean"], 100 * stat["sd"])


def metric_columns(metrics):
    return {
        "AP": metrics["class_v_pr_auc"],
        "Se": metrics["sensitivity"]["V"],
        "PPV": metrics["precision"]["V"],
        "F1": metrics["f1"]["V"],
    }


def row(values):
    return " & ".join(values) + r" \\" + "\n"


def paired_error_counts(labels, baseline, quantized):
    v = labels == 2
    n = labels == 0
    baseline_v = baseline == 2
    quantized_v = quantized == 2
    gains = ~baseline_v & quantized_v
    losses = baseline_v & ~quantized_v
    counts = {
        "fp32_V_misses": int(np.count_nonzero(v & ~baseline_v)),
        "introduced_V_misses": int(np.count_nonzero(v & losses)),
        "corrected_V_misses": int(np.count_nonzero(v & gains)),
        "new_false_V": int(np.count_nonzero(~v & gains)),
        "removed_false_V": int(np.count_nonzero(~v & losses)),
        "new_N_false_V": int(np.count_nonzero(n & gains)),
        "removed_N_false_V": int(np.count_nonzero(n & losses)),
    }
    assert (
        counts["fp32_V_misses"] + counts["introduced_V_misses"] - counts["corrected_V_misses"]
        == np.count_nonzero(v & ~quantized_v)
    )
    assert (
        np.count_nonzero(~v & baseline_v) + counts["new_false_V"] - counts["removed_false_V"]
        == np.count_nonzero(~v & quantized_v)
    )
    return counts


def paired_ptq_evidence(archive, labels, evaluation, transition_audit):
    results = {}
    for model in MODELS:
        architecture = evaluation["architectures"][model]
        policies = {
            "original_ptq": ("legacy_tensor_max", "legacy"),
            "stronger_ptq": (architecture["selection"]["selected_overall"], "selected_ptq"),
        }
        results[model] = {}
        for description, (arm, audit_name) in policies.items():
            counts_by_seed = {}
            for seed in SEEDS:
                arms = architecture["per_seed"][seed]["arms"]
                baseline = archive[f"{model}_{seed}_FP32_predictions"]
                quantized = archive[f"{model}_{seed}_{arm}_predictions"]
                for predictions, condition in ((baseline, "FP32"), (quantized, arm)):
                    cm = confusion_matrix(labels, predictions, labels=range(5))
                    assert cm.tolist() == arms[condition]["confusion_matrix"]
                counts = paired_error_counts(labels, baseline, quantized)
                audit = transition_audit[f"{model}_{seed}_{audit_name}"]["test"]
                for name in ("introduced_V_misses", "corrected_V_misses", "new_N_false_V", "removed_N_false_V"):
                    assert counts[name] == audit[name], (model, seed, arm, name)
                counts_by_seed[seed] = counts
            results[model][description] = {
                "arm": arm,
                "counts_by_seed": counts_by_seed,
                "mean_counts": {
                    field: mean(counts[field] for counts in counts_by_seed.values())
                    for field in counts
                },
            }
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build summary tables, evidence JSON, and Transformer embedding figure."
    )
    parser.add_argument(
        "--latex",
        action="store_true",
        help="Also write LaTeX table row snippets into results/evidence/.",
    )
    args = parser.parse_args(argv)

    OUTPUT_RESULTS.mkdir(parents=True, exist_ok=True)
    OUTPUT_FIGURES.mkdir(parents=True, exist_ok=True)

    ptq = read(RESULTS / "ptq_confirmation/evaluation.json")
    qat = read(RESULTS / "matched_qat/evaluation.json")
    mechanism = RESULTS / "quantization_mechanisms"
    transitions = read(mechanism / "prediction_transitions.json")
    assert ptq["complete"] and qat["complete"] and read(mechanism / "completion.json")["complete"]
    evidence = {"matched": {}, "transformer_embedding": {}}

    legacy_npz = RESULTS / "ptq_confirmation/test_scores.npz"
    matched_npz = RESULTS / "matched_qat/test_scores.npz"
    if legacy_npz.exists() and matched_npz.exists():
        with np.load(legacy_npz, allow_pickle=False) as legacy_scores, \
             np.load(matched_npz, allow_pickle=False) as matched_scores:
            labels = matched_scores["labels"]
            assert np.array_equal(labels, legacy_scores["labels"])
            counts = np.bincount(labels, minlength=5)
            assert counts.tolist() == [15556, 1702, 1898, 32, 2]
            majority = confusion_matrix(labels, np.zeros_like(labels), labels=range(5))
            majority_f1 = f1_by_class(majority)
            evidence["always_normal"] = {
                "accuracy": float(np.trace(majority) / len(labels)),
                "macro_f1_five": float(majority_f1.mean()),
                "macro_f1_nsv": float(majority_f1[:3].mean()),
                "test_class_counts": counts.tolist(),
            }
            methods = {
                "legacy_tensor_max": "Original PTQ",
                "selected_PTQ": "Stronger PTQ",
                "fp32_finetune": "FP32 fine-tune",
                "qat": "Matched QAT",
            }
            baseline_rows, followup_rows = [], []
            for arch, display_name in MODELS.items():
                evidence["matched"][arch] = {}
                baseline = {key: [] for key in ("accuracy", "macro_f1_five", "macro_f1_nsv")}
                for seed in SEEDS:
                    cm = confusion_matrix(labels, matched_scores[f"{arch}_{seed}_FP32_predictions"], labels=range(5))
                    saved = qat["architectures"][arch][seed]["arms"]["FP32"]
                    assert cm.tolist() == saved["confusion_matrix"]
                    f1 = f1_by_class(cm)
                    assert np.isclose(f1.mean(), saved["macro_f1"])
                    baseline["accuracy"].append(float(np.trace(cm) / len(labels)))
                    baseline["macro_f1_five"].append(float(f1.mean()))
                    baseline["macro_f1_nsv"].append(float(f1[:3].mean()))
                baseline = {key: summary(values) for key, values in baseline.items()}
                evidence["matched"][arch]["original_FP32"] = baseline
                baseline_rows.append(row([display_name, *(format_stat(value) for value in baseline.values())]))
                for index, (arm, method) in enumerate(methods.items()):
                    values = {key: [] for key in ("AP", "Se", "PPV", "F1", "F1_NSV")}
                    for seed in SEEDS:
                        original = arm == "legacy_tensor_max"
                        metrics = (ptq["architectures"][arch]["per_seed"][seed]["arms"][arm] if original
                                   else qat["architectures"][arch][seed]["arms"][arm])
                        predictions = (legacy_scores if original else matched_scores)[f"{arch}_{seed}_{arm}_predictions"]
                        cm = confusion_matrix(labels, predictions, labels=range(5))
                        assert cm.tolist() == metrics["confusion_matrix"]
                        statistics = metric_columns(metrics)
                        statistics["F1_NSV"] = float(f1_by_class(cm)[:3].mean())
                        for key, value in statistics.items():
                            values[key].append(value)
                    stats = {key: summary(values) for key, values in values.items()}
                    evidence["matched"][arch][arm] = stats
                    followup_rows.append(row([display_name if index == 0 else "", method, *(format_stat(value) for value in stats.values())]))
                followup_rows.append("\\midrule\n")
            paired = paired_ptq_evidence(legacy_scores, labels, ptq, transitions)
            evidence["fp32_paired_ptq_errors"] = paired
            paired_rows = []
            for model, name in MODELS.items():
                counts = paired[model]["original_ptq"]["mean_counts"]
                keys = ("fp32_V_misses", "introduced_V_misses", "corrected_V_misses", "new_false_V", "removed_false_V")
                paired_rows.append(row([name, *(f"{counts[key]:,.1f}" for key in keys)]))
            if args.latex:
                (OUTPUT_RESULTS / "fp32_rows.tex").write_text("".join(baseline_rows) + "\\bottomrule\n")
                (OUTPUT_RESULTS / "w4a4_rows.tex").write_text("".join(followup_rows[:-1]) + "\\bottomrule\n")
                (OUTPUT_RESULTS / "paired_error_rows.tex").write_text("".join(paired_rows) + "\\bottomrule\n")
    else:
        print(
            "WARNING: Missing results/ptq_confirmation/test_scores.npz or "
            "results/matched_qat/test_scores.npz; skipping paired per-beat table rebuild "
            "(regenerate via src/ptq_confirmation.py and src/matched_qat.py). "
            "Building Transformer embedding summary & figure from saved JSONs.",
            file=sys.stderr,
        )

    for seed in SEEDS:
        name = f"transformer_{seed}_legacy"
        run = read(mechanism / "runs" / f"{name}.json")
        interventions = run["restorations"]
        if seed in ("43", "44", "46"):
            interventions = read(mechanism / "transformer_seed_extension" / f"{name}.json")["restorations"]
        restored = next(v for v in interventions.values()
                        if v["sources"] == ["conv_embed"] and v["kind"] == "activation")
        site = run["baseline"]["test"]["statistics"]["conv_embed"]
        step = next(obj["scale"] for obj in run["specifications"] if obj["source"] == "conv_embed")
        evidence["transformer_embedding"][seed] = {
            "FP32": metric_columns(run["shadow_fp32"]["test"]["metrics"]),
            "original_W4A4": metric_columns(run["baseline"]["test"]["metrics"]),
            "embedding_A_FP32": metric_columns(restored["test"]),
            "V_zeroed_nonzero": site["V"]["new_zero_given_nonzero_fraction"],
            "N_zeroed_nonzero": site["N"]["new_zero_given_nonzero_fraction"],
            "V_overflow": site["V"]["rounded_overflow_fraction"],
            "step_over_V_RMS": step / np.sqrt(site["V"]["energy"]),
            "test_transitions": transitions[name]["test"],
        }
    (OUTPUT_RESULTS / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    make_figure(evidence["transformer_embedding"])


def make_figure(embedding):
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.9))
    x = np.arange(len(SEEDS))
    conditions = (("FP32", "FP32", "#555555", ".."),
                  ("original_W4A4", "Original W4A4", "#46769f", ""),
                  ("embedding_A_FP32", "Restore embedding A", "#d79541", "//"))
    for ax, metric, heading in zip(axes, ("AP", "Se"), ("Ventricular AP", "Ventricular sensitivity")):
        for index, (key, label, color, hatch) in enumerate(conditions):
            values = [100 * embedding[seed][key][metric] for seed in SEEDS]
            ax.bar(x + (index - 1) * .25, values, .24, label=label, color=color,
                   hatch=hatch, edgecolor="#252525", linewidth=.45)
        ax.set(xticks=x, xticklabels=SEEDS, xlim=(-.5, 4.5), ylim=(0, 100), yticks=(0, 25, 50, 75, 100),
               xlabel="Training seed", title=heading)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4e4e4", linewidth=.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Percent")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               fontsize=7.25, handlelength=1.3, columnspacing=1.1)
    fig.tight_layout(rect=(0, 0, 1, .86), pad=.4, w_pad=.85)
    fig.savefig(OUTPUT_FIGURES / "fig_transformer_embedding.png", dpi=300, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
