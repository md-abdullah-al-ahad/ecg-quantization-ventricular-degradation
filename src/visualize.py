"""
visualize.py - Publication-Grade Result Generation, Plotting, and LaTeX Table Generator

Generates:
1. LaTeX formatted Tables for the IEEE conference paper.
2. High-resolution figures:
   - Disaggregated Sensitivity Collapse vs Overall Accuracy (The Aggregate Metric Fallacy).
   - Confusion matrices comparing FP32, INT8, and INT4.
   - Calibration strategy comparison (N-only stress vs Tail-Enriched).
"""

import os
import glob
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
FIGURES_DIRS = [FIGURES_DIR]

# IEEE publication styling
plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})


def load_all_results():
    results = {}
    json_files = glob.glob(os.path.join(RESULTS_DIR, "*.json"))
    for fpath in json_files:
        fname = os.path.basename(fpath).replace(".json", "")
        with open(fpath, "r") as f:
            results[fname] = json.load(f)
    return results


def generate_legacy_latex_table(results):
    """Generate LaTeX booktabs table for the IEEE paper."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Disaggregated Arrhythmia Detection Performance Under Integer Quantization and Calibration Strategies on MIT-BIH Arrhythmia Database (19,190 Test Beats Across 9 Held-Out Records)}",
        r"\label{tab:quant_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Architecture} & \textbf{Precision / Strategy} & \textbf{Params} & \textbf{Overall Acc (\%)} & \textbf{Macro F1 (\%)} & \textbf{Sens (N) [\%]} & \textbf{Sens (S) [\%]} & \textbf{Sens (V) [\%]} & \textbf{FNR (V) [\%] $\downarrow$} \\",
        r"\midrule"
    ]

    models = ["cnn", "tcn", "transformer"]
    model_labels = {
        "cnn": "1D CNN Baseline",
        "tcn": "Temporal ConvNet (TCN)",
        "transformer": "Tiny Transformer (Busia et al.)"
    }

    audit_data = results.get("quantization_precision_audit", {}).get("architectures", {})

    for m in models:
        fp32_key = f"{m}_fp32_results"
        qat_key = f"{m}_int4_qat_results"

        if fp32_key not in results:
            continue

        fp32_data = results[fp32_key]
        n_params = fp32_data.get("parameters", "-")
        label = model_labels.get(m, m.upper())

        fnr_v_val = fp32_data.get('fnr_v', 1.0 - fp32_data['sensitivity']['V'])
        lines.append(f"{label} & FP32 (Full Precision) & {n_params:,} & "
                     f"{fp32_data['accuracy']*100:.2f} & {fp32_data['macro_f1']*100:.2f} & "
                     f"{fp32_data['sensitivity']['N']*100:.2f} & {fp32_data['sensitivity']['S']*100:.2f} & "
                     f"{fp32_data['sensitivity']['V']*100:.2f} & {fnr_v_val*100:.2f} \\\\")

        if m in audit_data:
            ad = audit_data[m]
            # W8A8 rows
            d = ad["W8A8"]["n_only_stress"]
            lines.append(f" & W8A8 (N-only Stress) & {n_params:,} & "
                         f"{d['accuracy']*100:.2f} & {d['macro_f1']*100:.2f} & "
                         f"{d['sensitivity']['N']*100:.2f} & {d['sensitivity']['S']*100:.2f} & "
                         f"{d['sensitivity']['V']*100:.2f} & {d['fnr_v']*100:.2f} \\\\")

            d = ad["W8A8"]["stratified"]
            lines.append(f" & W8A8 (Random Calib) & {n_params:,} & "
                         f"{d['accuracy']*100:.2f} & {d['macro_f1']*100:.2f} & "
                         f"{d['sensitivity']['N']*100:.2f} & {d['sensitivity']['S']*100:.2f} & "
                         f"{d['sensitivity']['V']*100:.2f} & {d['fnr_v']*100:.2f} \\\\")

            # W4A8 row (CMSIS-NN target)
            d = ad["W4A8"]["stratified"]
            lines.append(f" & W4A8 (Random / CMSIS-NN) & {n_params:,} & "
                         f"{d['accuracy']*100:.2f} & {d['macro_f1']*100:.2f} & "
                         f"{d['sensitivity']['N']*100:.2f} & {d['sensitivity']['S']*100:.2f} & "
                         f"{d['sensitivity']['V']*100:.2f} & {d['fnr_v']*100:.2f} \\\\")

            # W4A4 rows
            d = ad["W4A4"]["n_only_stress"]
            lines.append(f" & W4A4 (N-only Stress) & {n_params:,} & "
                         f"{d['accuracy']*100:.2f} & {d['macro_f1']*100:.2f} & "
                         f"{d['sensitivity']['N']*100:.2f} & {d['sensitivity']['S']*100:.2f} & "
                         f"{d['sensitivity']['V']*100:.2f} & {d['fnr_v']*100:.2f} \\\\")

            d = ad["W4A4"]["stratified"]
            lines.append(f" & W4A4 (Random Calib) & {n_params:,} & "
                         f"{d['accuracy']*100:.2f} & {d['macro_f1']*100:.2f} & "
                         f"{d['sensitivity']['N']*100:.2f} & {d['sensitivity']['S']*100:.2f} & "
                         f"{d['sensitivity']['V']*100:.2f} & {d['fnr_v']*100:.2f} \\\\")

        # W4A4 QAT row
        qat_key = f"{m}_int4_qat_results"
        if qat_key in results:
            qd = results[qat_key]
            fnr_v = qd.get("fnr_v", 1.0 - qd["sensitivity"]["V"])
            lines.append(f" & \\textbf{{W4A4 (QAT Fine-Tuned)}} & {n_params:,} & "
                         f"{qd['accuracy']*100:.2f} & {qd['macro_f1']*100:.2f} & "
                         f"{qd['sensitivity']['N']*100:.2f} & {qd['sensitivity']['S']*100:.2f} & "
                         f"\\textbf{{{qd['sensitivity']['V']*100:.2f}}} & \\textbf{{{fnr_v*100:.2f}}} \\\\")

        lines.append(r"\midrule")

    # Remove last midrule and add bottomrule
    if lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"
    else:
        lines.append(r"\bottomrule")

    lines.extend([
        r"\end{tabular}%",
        r"}",
        r"\end{table*}"
    ])

    tex_content = "\n".join(lines)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tex_path = os.path.join(RESULTS_DIR, "table_quantization_results.tex")
    with open(tex_path, "w") as f:
        f.write(tex_content)
    print(f"[Visualize] Saved LaTeX table to: {tex_path}")
    return tex_content


def generate_latex_table(results):
    """Generate the precision table with five-seed primary results when available."""
    lines = [
        r"\providecommand{\QuantizationTableCaption}{Five-seed MIT-BIH ventricular audit under primary random calibration (mean$\pm$sample SD). PR-AUC denotes Class-V average precision.}",
        r"\providecommand{\QuantizationTableVHeaders}{\textbf{Sens(V) (\%)} & \textbf{Prec(V) (\%)} & \textbf{PR-AUC(V) (\%)}}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\QuantizationTableCaption}",
        r"\label{tab:quant_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Architecture} & \textbf{Precision} & \textbf{Accuracy (\%)} & \textbf{Macro-F1 (\%)} & \QuantizationTableVHeaders \\",
        r"\midrule",
    ]
    model_labels = {
        "cnn": "1D CNN",
        "tcn": "TCN",
        "transformer": "Tiny Transformer",
    }
    audit_data = results.get("quantization_precision_audit", {}).get("architectures", {})
    seed_data = results.get("training_seed_uncertainty", {}).get("architectures", {})

    def format_seed_metric(architecture, regime, metric):
        item = seed_data[architecture]["aggregate"][regime][metric]
        return f"{item['mean']*100:.2f}$\\pm${item['sd']*100:.2f}"

    for model_name in ("cnn", "tcn", "transformer"):
        if model_name not in audit_data:
            continue
        n_params = results.get(f"{model_name}_fp32_results", {}).get("parameters", "-")
        model_data = audit_data[model_name]
        baseline = model_data["fp32_baseline"]
        if model_name in seed_data:
            baseline_cells = [
                format_seed_metric(model_name, "FP32", metric)
                for metric in (
                    "accuracy", "macro_f1", "class_v_sensitivity", "class_v_precision",
                    "class_v_pr_auc"
                )
            ]
        else:
            baseline_cells = [
                f"{baseline['accuracy']*100:.2f}",
                f"{baseline['macro_f1']*100:.2f}",
                f"{baseline['class_v_sensitivity']*100:.2f}",
                f"{baseline['class_v_precision']*100:.2f}",
                f"{baseline['class_v_pr_auc']*100:.2f}",
            ]
        lines.append(
            f"{model_labels[model_name]} & FP32 & "
            + " & ".join(baseline_cells) + " " + r"\\")

        for precision in ("W8A8", "W4A8", "W4A4"):
            metrics = model_data[precision]["stratified"]
            if model_name in seed_data:
                metric_cells = [
                    format_seed_metric(model_name, precision, metric)
                    for metric in (
                        "accuracy", "macro_f1", "class_v_sensitivity", "class_v_precision",
                        "class_v_pr_auc"
                    )
                ]
            else:
                metric_cells = [
                    f"{metrics['accuracy']*100:.2f}",
                    f"{metrics['macro_f1']*100:.2f}",
                    f"{metrics['class_v_sensitivity']*100:.2f}",
                    f"{metrics['class_v_precision']*100:.2f}",
                    f"{metrics['class_v_pr_auc']*100:.2f}",
                ]
            lines.append(
                f" & {precision} & " + " & ".join(metric_cells) + " " + r"\\")
        lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}%", r"}", r"\end{table*}"])
    tex_content = "\n".join(lines)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tex_path = os.path.join(RESULTS_DIR, "table_quantization_results.tex")
    with open(tex_path, "w") as output_file:
        output_file.write(tex_content)
    print(f"[Visualize] Saved precision-audit LaTeX table to: {tex_path}")
    return tex_content


def plot_legacy_disaggregation_fallacy(results):
    """
    Multi-model comparison plot:
    Compares FP32 vs INT8 vs INT4 across CNN, TCN, and Transformer.
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)

    models = ["cnn", "tcn", "transformer"]
    model_names = ["1D CNN", "TCN", "Tiny Transformer"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)

    # Subplot 1: Overall Accuracy vs Class V Sensitivity under INT4
    x = np.arange(len(models))
    width = 0.35

    acc_int4 = []
    sens_v_int4 = []

    for m in models:
        int4_data = results.get(f"{m}_int4_audit", {}).get("quantized", {}).get("n_only_stress", {})
        acc_int4.append(int4_data.get("accuracy", 0.0) * 100)
        sens_v_int4.append(int4_data.get("sensitivity", {}).get("V", 0.0) * 100)

    rects1 = ax1.bar(x - width/2, acc_int4, width, label="Overall Accuracy (%) [Aggregate]", color="#2b5c8f")
    rects2 = ax1.bar(x + width/2, sens_v_int4, width, label="Class V Sensitivity (%)", color="#d95f02")

    ax1.set_ylabel("Percentage (%)", fontweight="bold", fontsize=10)
    ax1.set_title("(a) The Aggregate Metric Fallacy Under INT4 PTQ", fontweight="bold", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, fontweight="bold", fontsize=9.5)
    ax1.tick_params(axis="y", labelsize=9.5)
    ax1.set_ylim(0, 115)
    ax1.legend(loc="upper right", framealpha=0.95, fontsize=9.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    for rects in [rects1, rects2]:
        for rect in rects:
            h = rect.get_height()
            ax1.annotate(f"{h:.1f}%",
                         xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3),
                         textcoords="offset points",
                         ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Subplot 2: Calibration Strategy Impact on Class V Sensitivity under INT4
    sens_nom = []
    sens_tail = []

    for m in models:
        nom_data = results.get(f"{m}_int4_audit", {}).get("quantized", {}).get("n_only_stress", {})
        tail_data = results.get(f"{m}_int4_audit", {}).get("quantized", {}).get("tail_enriched", {})
        sens_nom.append(nom_data.get("sensitivity", {}).get("V", 0.0) * 100)
        sens_tail.append(tail_data.get("sensitivity", {}).get("V", 0.0) * 100)

    rects3 = ax2.bar(x - width/2, sens_nom, width, label="N-only Stress (100% Class N)", color="#7570b3")
    rects4 = ax2.bar(x + width/2, sens_tail, width, label="Tail-Enriched Calibration (Our Guideline)", color="#1b9e77")

    ax2.set_ylabel("Class V Sensitivity (%)", fontweight="bold", fontsize=10)
    ax2.set_title("(b) Impact of Calibration Composition on Tail Recall (INT4)", fontweight="bold", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, fontweight="bold", fontsize=9.5)
    ax2.tick_params(axis="y", labelsize=9.5)
    ax2.set_ylim(0, 96)
    ax2.legend(loc="upper left", framealpha=0.95, fontsize=9.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    for rects in [rects3, rects4]:
        for rect in rects:
            h = rect.get_height()
            ax2.annotate(f"{h:.1f}%",
                         xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3),
                         textcoords="offset points",
                         ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    for fdir in FIGURES_DIRS:
        os.makedirs(fdir, exist_ok=True)
        plot_path = os.path.join(fdir, "fig_disaggregation_fallacy.png")
        fig.savefig(plot_path, dpi=300)
        print(f"[Visualize] Saved multi-panel disaggregation plot to: {plot_path}")
    plt.close(fig)


def plot_disaggregation_fallacy(results):
    """Plot the decoupled PTQ precision audit and calibration sensitivity."""
    audit = results["quantization_precision_audit"]["architectures"]
    seed_audit = results.get("training_seed_uncertainty", {}).get("architectures", {})
    models = ("cnn", "tcn", "transformer")
    model_labels = {"cnn": "1D CNN", "tcn": "TCN", "transformer": "Tiny Transformer"}
    model_markers = {"cnn": "o", "tcn": "s", "transformer": "^"}
    precisions = ("W8A8", "W4A8", "W4A4")
    colors = {"W8A8": "#2b5c8f", "W4A8": "#1b9e77", "W4A4": "#d95f02"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3), dpi=300)

    for precision in precisions:
        if seed_audit:
            x_values = [
                seed_audit[model]["aggregate"][precision]["accuracy"]["mean"] * 100
                for model in models
            ]
            y_values = [
                seed_audit[model]["aggregate"][precision]["class_v_sensitivity"]["mean"] * 100
                for model in models
            ]
            x_errors = [
                seed_audit[model]["aggregate"][precision]["accuracy"]["sd"] * 100
                for model in models
            ]
            y_errors = [
                seed_audit[model]["aggregate"][precision]["class_v_sensitivity"]["sd"] * 100
                for model in models
            ]
        else:
            x_values = [audit[model][precision]["stratified"]["accuracy"] * 100 for model in models]
            y_values = [audit[model][precision]["stratified"]["class_v_sensitivity"] * 100 for model in models]
            x_errors = None
            y_errors = None
        for point_index, model in enumerate(models):
            ax1.errorbar(
                x_values[point_index],
                y_values[point_index],
                xerr=None if x_errors is None else x_errors[point_index],
                yerr=None if y_errors is None else y_errors[point_index],
                fmt="none",
                ecolor=colors[precision],
                elinewidth=1.1,
                capsize=3.0,
                capthick=1.0,
                alpha=0.75,
                zorder=2,
            )
            ax1.scatter(
                x_values[point_index],
                y_values[point_index],
                marker=model_markers[model],
                s=70,
                color=colors[precision],
                edgecolors="white",
                linewidths=1.2,
                zorder=4,
            )

    # Anchor annotations to the same values used for the plotted markers.
    def w4a4_point(model):
        if seed_audit:
            aggregate = seed_audit[model]["aggregate"]["W4A4"]
            return (100 * aggregate["accuracy"]["mean"],
                    100 * aggregate["class_v_sensitivity"]["mean"])
        metrics = audit[model]["W4A4"]["stratified"]
        return (100 * metrics["accuracy"], 100 * metrics["class_v_sensitivity"])

    ax1.annotate(
        "CNN W4A4:\nOverprediction",
        xy=w4a4_point("cnn"),
        xytext=(22, 78),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.2),
        fontsize=8.2,
        fontweight="bold",
        color="#a64000",
        ha="center",
    )
    ax1.annotate(
        "Transformer W4A4:\nSuppression",
        xy=w4a4_point("transformer"),
        xytext=(88, 20),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.2),
        fontsize=8.2,
        fontweight="bold",
        color="#a64000",
        ha="center",
    )

    ax1.set_xlabel("Overall Accuracy (%)", fontweight="bold", fontsize=10.5)
    ax1.set_ylabel("Class V Sensitivity (%)", fontweight="bold", fontsize=10.5)
    ax1.set_title("(a) Training-Seed Uncertainty (Seeds 42–46)", fontweight="bold", fontsize=11)
    ax1.set_xlim(0, 102)
    ax1.set_ylim(0, 105)
    ax1.grid(linestyle="--", alpha=0.35)
    precision_handles = [
        Line2D([0], [0], color=colors[precision], marker="o", linestyle="-", label=precision, markersize=6)
        for precision in precisions
    ]
    architecture_handles = [
        Line2D(
            [0], [0], color="0.3", marker=model_markers[model], linestyle="None",
            label=model_labels[model], markerfacecolor="0.3", markersize=6
        )
        for model in models
    ]
    ax1.legend(
        handles=precision_handles + architecture_handles,
        ncol=2,
        loc="lower left",
        fontsize=8.2,
        framealpha=0.92,
        columnspacing=1.0,
        handletextpad=0.5,
        title="Color: Precision | Marker: Architecture",
        title_fontsize=8.2,
    )

    # Subplot (b): Clean architecture-divided comparison with side-by-side markers
    categories = [
        (model, precision)
        for model in models
        for precision in precisions
    ]
    x_pos = np.array([0, 1, 2,  3.3, 4.3, 5.3,  6.6, 7.6, 8.6])
    n_only_stress = [
        audit[model][precision]["n_only_stress"]["class_v_sensitivity"] * 100
        for model, precision in categories
    ]
    stratified = [
        audit[model][precision]["stratified"]["class_v_sensitivity"] * 100
        for model, precision in categories
    ]
    offset = 0.16

    for idx, (model, precision) in enumerate(categories):
        xp = x_pos[idx]
        ax2.plot(
            [xp - offset, xp + offset],
            [n_only_stress[idx], stratified[idx]],
            color=colors[precision],
            alpha=0.6,
            linewidth=1.5,
            zorder=2,
        )

    ax2.scatter(
        x_pos - offset,
        n_only_stress,
        marker="o",
        s=44,
        facecolors="white",
        edgecolors=[colors[precision] for _, precision in categories],
        linewidths=1.5,
        label="N-only stress",
        zorder=3,
    )
    ax2.scatter(
        x_pos + offset,
        stratified,
        marker="s",
        s=44,
        color=[colors[precision] for _, precision in categories],
        edgecolors="none",
        label="Random (Primary)",
        zorder=3,
    )

    # Vertical separators between architectures
    ax2.axvline(2.65, color="gray", linestyle=":", alpha=0.45)
    ax2.axvline(5.95, color="gray", linestyle=":", alpha=0.45)

    # Architecture headings
    ax2.text(1.0, 103, "1D CNN", ha="center", va="bottom", fontweight="bold", fontsize=9.5, color="#222222")
    ax2.text(4.3, 103, "TCN", ha="center", va="bottom", fontweight="bold", fontsize=9.5, color="#222222")
    ax2.text(7.6, 103, "Tiny Transformer", ha="center", va="bottom", fontweight="bold", fontsize=9.5, color="#222222")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([precision for _, precision in categories], fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Class V Sensitivity (%)", fontweight="bold", fontsize=10.5)
    ax2.set_title("(b) Calibration Sensitivity (Seed 42)", fontweight="bold", fontsize=11)
    ax2.set_ylim(-3, 114)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    for figure_dir in FIGURES_DIRS:
        os.makedirs(figure_dir, exist_ok=True)
        plot_path = os.path.join(figure_dir, "fig_disaggregation_fallacy.png")
        fig.savefig(plot_path, dpi=300)
        print(f"[Visualize] Saved precision-audit plot to: {plot_path}")
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate benchmark figures from saved results JSONs.")
    parser.add_argument(
        "--latex",
        action="store_true",
        help="Also emit LaTeX table results/table_quantization_results.tex.",
    )
    args = parser.parse_args()

    res = load_all_results()
    print(f"Loaded results keys: {list(res.keys())}")
    if args.latex:
        generate_latex_table(res)
    plot_disaggregation_fallacy(res)
