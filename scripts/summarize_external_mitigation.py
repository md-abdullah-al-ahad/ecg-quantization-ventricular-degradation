"""Verify external predictions and regenerate the report and manuscript table."""
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import average_precision_score

from evaluate_external_mitigation import (
    ARCHITECTURES, ARMS, COHORTS, COMPARISONS, OUTPUT, ROOT, SEEDS, aggregate, artifact, paired_deltas, read,
)
from quantize_eval import compute_metrics

MODELS = {"cnn": "CNN", "tcn": "TCN", "transformer": "Tiny Transformer"}
METHODS = {"FP32": "FP32", "legacy_tensor_max": "Original W4A4 PTQ",
           "selected_PTQ": "Stronger W4A4 PTQ", "qat": "Matched W4A4 QAT"}
TABLE_METRICS = ("v_ap", "v_sensitivity", "v_precision")
DISPLAY_METRICS = (*TABLE_METRICS, "v_f1", "accuracy", "macro_f1")


def verify(evaluation):
    count = 0
    original_ap_deltas = []
    original_path = ROOT / "results/cross_dataset_evaluation.json"
    original = read(original_path) if original_path.exists() else None
    assert evaluation["seeds"] == list(SEEDS) and evaluation["arms"] == list(ARMS)
    assert set(evaluation["cohorts"]) == set(COHORTS)
    assert len(evaluation["MIT_BIH_reproduction"]) == len(ARCHITECTURES) * len(SEEDS) * len(ARMS)
    for cohort, result in evaluation["cohorts"].items():
        path = artifact(ROOT, result["score_file"], result["score_file_sha256"])
        source = artifact(ROOT, f"data/{cohort}_processed.npz", evaluation["input_sha256"][cohort])
        with np.load(path, allow_pickle=False) as scores, np.load(source, allow_pickle=False) as data:
            labels = scores["labels"]
            assert np.array_equal(labels, data["y_test"])
            counts = np.bincount(labels, minlength=5)
            assert counts.tolist() == result["counts_N_S_V_F_Q"] and len(labels) == COHORTS[cohort][0]
            if original is not None:
                assert counts.tolist() == [sum(row) for row in original["cnn"]["FP32"][cohort]["confusion_matrix"]]
            assert set(result["architectures"]) == set(ARCHITECTURES)
            for arch, values in result["architectures"].items():
                per_seed = values["per_seed"]
                assert tuple(per_seed) == tuple(map(str, SEEDS))
                if original is not None:
                    for arm, original_arm in (("FP32", "FP32"), ("legacy_tensor_max", "W4A4_PTQ_Stratified")):
                        previous = original[arch][original_arm][cohort]
                        current = per_seed["42"]["arms"][arm]
                        assert current["confusion_matrix"] == previous["confusion_matrix"]
                        original_ap_deltas.append(abs(current["class_v_pr_auc"] - previous["class_v_pr_auc"]))
                for seed, row in per_seed.items():
                    assert tuple(row["arms"]) == ARMS
                    for arm, metrics in row["arms"].items():
                        key = f"{arch}_{seed}_{arm}"
                        v_scores = scores[key + "_v_scores"]
                        hard = scores[key + "_predictions"]
                        assert len(v_scores) == len(hard) == len(labels)
                        assert np.isfinite(v_scores).all() and np.all((0 <= v_scores) & (v_scores <= 1))
                        assert np.all(hard < 5)
                        actual = compute_metrics(labels, hard)
                        assert all(value == metrics[field] for field, value in actual.items())
                        assert average_precision_score(labels == 2, v_scores) == metrics["class_v_pr_auc"]
                        count += 1
                    if row["qat_selected_epoch"] == 0:
                        ptq = f"{arch}_{seed}_selected_PTQ"
                        qat = f"{arch}_{seed}_qat"
                        for field in ("_predictions", "_v_scores"):
                            assert np.array_equal(scores[ptq + field], scores[qat + field]), (cohort, arch, seed)
                assert aggregate(per_seed) == values["aggregate"]
                assert paired_deltas(values["aggregate"]) == values["paired_deltas"]
                for arm, control in COMPARISONS:
                    stats = values["paired_deltas"][f"{arm}_minus_{control}"]["v_ap"]
                    diff = [row["arms"][arm]["class_v_pr_auc"] - row["arms"][control]["class_v_pr_auc"]
                            for row in per_seed.values()]
                    assert stats["values"] == diff
                    assert np.isclose(stats["mean"], mean(diff)) and np.isclose(stats["sd"], stdev(diff))
    assert count == evaluation["completed_conditions"] == 120
    return count, (max(original_ap_deltas) if original_ap_deltas else None)


def format_stat(value, separator=" ± "):
    return f"{100 * value['mean']:.2f}{separator}{100 * value['sd']:.2f}"


def table(evaluation):
    cohorts = evaluation["cohorts"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\rev{External ventricular metrics (percent, mean $\pm$ sample SD across seeds 42--46). "
        r"All calibration and model selection used MIT-BIH development data.}}",
        r"\label{tab:multicenter_results}",
        r"\begingroup\color{revisionink}\footnotesize",
        r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{INCART (175,757 beats)} & \multicolumn{3}{c}{SVDB (184,427 beats)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Model & Method & V AP & V Se & V PPV & V AP & V Se & V PPV \\",
    ]
    for arch in ARCHITECTURES:
        lines.append(r"\midrule")
        for index, arm in enumerate(ARMS):
            cells = [MODELS[arch] if index == 0 else "", METHODS[arm]]
            for cohort in COHORTS:
                values = cohorts[cohort]["architectures"][arch]["aggregate"][arm]
                cells.extend(format_stat(values[metric], r"\(\pm\)") for metric in TABLE_METRICS)
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def report(evaluation, verified, max_original_ap_delta):
    lines = [
        "# External evaluation of W4A4 mitigation", "",
        "The CNN (unsigned MSE), TCN (signed MSE), and Tiny Transformer (signed 99th percentile) "
        "use the existing MIT-BIH calibration ranges and validation-selected policies. Matched QAT "
        "uses the previously selected inference exports, including epoch zero where selected. All "
        "four arms use identical external beats. INCART and SVDB previously served as external "
        "evaluation sets for the original seed-42 audit. The external pass performed no fitting, "
        "calibration, policy selection, or checkpoint selection.", "",
        f"All {verified} score sets were verified from the retained Class-V scores and five-class "
        "predictions. All 60 conditions first reproduced the saved MIT-BIH hard predictions exactly. "
        "For the original W4A4 Transformer at seed 46, the MIT-BIH scores matched the previous "
        "local-GPU scores exactly, including the one score difference from the original T4 run. "
        + (
            f"The 12 external seed-42 FP32 and original W4A4 confusion matrices match the earlier CPU audit. "
            f"The largest AP difference from that audit is {100 * max_original_ap_delta:.3f} percentage points. "
            if max_original_ap_delta is not None else ""
        )
        + "Numerical agreement checks and input hashes are in `evaluation.json`.", "",
        f"External inference used {evaluation['device']} with batches of {evaluation['external_batch_size']}. "
        f"The MIT-BIH reference check used batches of {evaluation['mitbih_batch_size']}.", "",
        "Values are percentages, mean ± sample SD across paired seeds 42–46. The SD describes "
        "training-seed variability. Class-V AP is average precision from the ventricular softmax score.",
    ]
    for cohort in COHORTS:
        value = evaluation["cohorts"][cohort]
        counts = " / ".join(f"{n:,}" for n in value["counts_N_S_V_F_Q"])
        lines += [
            "", f"## {cohort.upper()}", "",
            f"Class support in N/S/V/F/Q order is {counts}.", "",
            "| Model | Arm | V AP | V sensitivity | V precision | V F1 | Accuracy | Macro-F1 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arch, result in value["architectures"].items():
            for arm in ARMS:
                metrics = result["aggregate"][arm]
                row = [MODELS[arch], METHODS[arm], *(format_stat(metrics[key]) for key in DISPLAY_METRICS)]
                lines.append("| " + " | ".join(row) + " |")
        lines += [
            "", "Paired changes in percentage points (mean ± sample SD).", "",
            "| Model | Comparison | V AP | V sensitivity | V precision | V F1 |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for arch, result in value["architectures"].items():
            for arm, control in COMPARISONS:
                delta = result["paired_deltas"][f"{arm}_minus_{control}"]
                row = [MODELS[arch], f"{METHODS[arm]} − {METHODS[control]}",
                       *(format_stat(delta[key]) for key in (*TABLE_METRICS, "v_f1"))]
                lines.append("| " + " | ".join(row) + " |")
    lines += [
        "", "## Reproduction", "",
        "Run `python -u scripts/evaluate_external_mitigation.py` with the preprocessed "
        "cohorts and the saved PTQ and matched-QAT artifacts. Then run "
        "`python scripts/summarize_external_mitigation.py` to verify predictions and regenerate "
        "this report. The score archives are stored locally under "
        "`data/revision_external_inference/`. This evaluation covers the four frozen arms. "
        "The equal-budget FP32 fine-tuning control and mechanism interventions remain specific to MIT-BIH.",
    ]
    return "\n".join(lines) + "\n"


def main():
    evaluation = read(OUTPUT / "evaluation.json")
    verified, max_original_ap_delta = verify(evaluation)
    (OUTPUT / "report.md").write_text(report(evaluation, verified, max_original_ap_delta))
    print(f"Verified {verified} external score sets and regenerated {OUTPUT / 'report.md'}.")


if __name__ == "__main__":
    main()
