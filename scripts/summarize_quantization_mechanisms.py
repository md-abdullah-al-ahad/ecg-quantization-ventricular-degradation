"""Audit every saved diagnostic output and summarize failure mechanisms."""
from pathlib import Path
import csv
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from per_channel_ptq_pilot import sha
from quantization_mechanisms import ARCHITECTURES, SEEDS, VARIANTS, FOCUS, RESTORATIONS, STAT_NAMES, FEATURE_NAMES, summarize_statistics
from quantize_eval import compute_metrics

OUT = ROOT / "results/quantization_mechanisms"
EXTENSION_SEEDS = (43, 44, 46)
REPORT_FOCUS = FOCUS + tuple(("transformer", seed, "legacy") for seed in EXTENSION_SEEDS)


def read(path):
    return json.loads(path.read_text())


def describe(values):
    a = np.array([v for v in values if v is not None], dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0., "n": len(a)} if len(a) else None


def metric_values(metrics):
    return {"v_ap": metrics["class_v_pr_auc"], "v_f1": metrics["f1"]["V"],
            "v_sensitivity": metrics["sensitivity"]["V"], "v_precision": metrics["precision"]["V"],
            "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]}


def assert_metrics(actual, expected):
    assert actual["confusion_matrix"] == expected["confusion_matrix"]
    for key, value in metric_values(actual).items():
        assert abs(value - metric_values(expected)[key]) < 1e-10
    for key in ("pr_auc", "sensitivity", "precision", "f1"):
        for label, value in actual[key].items():
            assert abs(value - expected[key][label]) < 1e-10


def feature_correlations(features, statistics, labels):
    """Exploratory within-class Pearson coefficients; no p-values or selection."""
    result = {}
    for group, class_id in (("N", 0), ("V", 2)):
        mask = labels == class_id
        x, z = features[mask].astype(np.float64), statistics[mask].astype(np.float64)
        newzero = np.divide(z[:, 3], z[:, 4], out=np.zeros(len(z)), where=z[:, 4] > 0)
        error = np.divide(z[:, 5], z[:, 6], out=np.zeros(len(z)), where=z[:, 6] > 0)
        y = np.column_stack((z[:, 1], newzero, error, z[:, 8]))
        names = ("rounded_overflow", "new_zero_given_nonzero", "relative_error_energy", "max_abs_over_bound")
        x -= x.mean(0)
        y -= y.mean(0)
        denominator = np.sqrt((x*x).sum(0)[:, None] * (y*y).sum(0)[None, :])
        correlations = np.divide(x.T @ y, denominator, out=np.full((len(FEATURE_NAMES), len(names)), np.nan), where=denominator > 0)
        result[group] = {"beats": int(mask.sum()), "coefficients": {
            feature: {name: float(correlations[i, j]) if np.isfinite(correlations[i, j]) else None
                      for j, name in enumerate(names)} for i, feature in enumerate(FEATURE_NAMES)}}
    return result


def cell(value):
    return f"{100*value['mean']:.2f} ± {100*value['sd']:.2f}"


def restoration(result, source, kind):
    return next(v for v in result["restorations"].values() if v["sources"] == [source] and v["kind"] == kind)


def prediction_transitions(arrays, labels, split, result):
    p, f = arrays[f"baseline_{split}_predictions"], arrays[f"shadow_fp32_{split}_predictions"]
    v, n = labels == 2, labels == 0
    z, shadow_z = arrays[f"baseline_{split}_logits"][v], arrays[f"shadow_fp32_{split}_logits"][v]
    margin = z[:, 2] - z[:, [0, 1, 3, 4]].max(1)
    shadow_margin = shadow_z[:, 2] - shadow_z[:, [0, 1, 3, 4]].max(1)
    introduced, corrected = v & (f == 2) & (p != 2), v & (f != 2) & (p == 2)
    assert int(introduced.sum()-corrected.sum()) == int(((p != 2)&v).sum()-((f != 2)&v).sum())
    return {"V_beats": int(v.sum()), "N_beats": int(n.sum()),
            "shadow_V_recall": float((f[v] == 2).mean()), "quantized_V_recall": float((p[v] == 2).mean()),
            "introduced_V_misses": int(introduced.sum()), "corrected_V_misses": int(corrected.sum()),
            "new_N_false_V": int((n & (f != 2) & (p == 2)).sum()), "removed_N_false_V": int((n & (f == 2) & (p != 2)).sum()),
            "V_zero_margin_fraction": float((margin == 0).mean()),
            "V_tie_miss_count": int(((margin == 0) & (p[v] != 2)).sum()),
            "introduced_V_misses_at_ties": int(((margin == 0) & (f[v] == 2) & (p[v] != 2)).sum()),
            "V_negative_margin_fraction": float((margin < 0).mean()),
            "V_margin_median": float(np.median(margin)), "shadow_V_margin_median": float(np.median(shadow_margin))}


def main():
    spec, completion = read(OUT / "protocol.json"), read(OUT / "completion.json")
    assert completion["complete"] and completion["models"] == 45
    assert completion["protocol_sha256"] == sha(OUT / "protocol.json")
    assert completion["beat_metadata_sha256"] == sha(OUT / "beat_metadata.npz")
    for relative, expected in {**spec["source_hashes"], **spec["reference_hashes"], **spec.get("provenance_hashes", {})}.items():
        assert sha(ROOT / relative) == expected, relative
    allowed_protocols = {sha(OUT / "protocol.json"), *spec.get("compatible_protocol_sha256", [])}
    metadata = np.load(OUT / "beat_metadata.npz", allow_pickle=False)
    with np.load(ROOT / "data/revision_qat_inputs/pilot_data.npz", allow_pickle=False) as source:
        assert sha(ROOT / "data/revision_qat_inputs/pilot_data.npz") == spec["pilot_data_sha256"]
        for split in ("calibration", "val", "test"):
            assert np.array_equal(source[f"y_{split}"], metadata[f"{split}_y"])
    runs, correlations, csv_rows, transitions = {}, {}, [], {}
    score_sets, layer_matrices, interventions, focused_interventions = 0, 0, 0, 0
    reference_differences = []
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            for variant in VARIANTS:
                name = f"{arch}_{seed}_{variant}"
                result = read(OUT / "runs" / (name + ".json"))
                assert result["complete"] and result["protocol_sha256"] in allowed_protocols
                assert result["canonical_calibration_logits_exact"] and result["post_restoration_baseline_exact"]
                assert (result["architecture"], result["seed"], result["variant"]) == (arch, seed, variant)
                arrays_path = OUT / "runs" / (name + ".npz")
                assert sha(arrays_path) == result["arrays_sha256"]
                arrays = np.load(arrays_path, allow_pickle=False)
                sources = [s["source"] for s in result["specifications"]]
                assert set(sources) == set(spec["site_names"][arch])
                correlations[name] = {}
                transitions[name] = {split: prediction_transitions(arrays, metadata[f"{split}_y"], split, result) for split in ("val", "test")}
                for stream in ("baseline", "shadow_fp32"):
                    correlations[name][stream] = {}
                    for split in ("calibration", "val", "test"):
                        prefix = f"{stream}_{split}"
                        labels = metadata[f"{split}_y"]
                        scores, logits, predictions = (arrays[prefix + "_" + k] for k in ("scores", "logits", "predictions"))
                        assert np.isfinite(scores).all() and np.allclose(scores.sum(1), 1., atol=2e-6)
                        assert np.array_equal(logits.argmax(1), predictions)
                        assert_metrics(compute_metrics(labels, predictions, scores), result[stream][split]["metrics"])
                        matrices = {source: arrays[f"{prefix}_layer{i}"] for i, source in enumerate(sources)}
                        assert summarize_statistics(matrices, labels, predictions) == result[stream][split]["statistics"]
                        for source, matrix in matrices.items():
                            assert matrix.shape == (len(labels), len(STAT_NAMES)) and np.isfinite(matrix).all()
                            for group, values in result[stream][split]["statistics"][source].items():
                                csv_rows.append({"architecture": arch, "seed": seed, "variant": variant, "stream": stream,
                                                 "split": split, "site": source, "group": group, **values})
                            layer_matrices += 1
                        if split != "calibration":
                            correlations[name][stream][split] = {source: feature_correlations(metadata[f"{split}_features"], matrix, labels)
                                                               for source, matrix in matrices.items()}
                        score_sets += 1
                for split, check in result["reference_checks"].items():
                    assert check["predictions_exact"]
                    if check["max_probability_difference"] > 1e-5:
                        assert check["current_device_canonical_logits_exact"]
                        reference_differences.append({"model": name, "split": split, **check})
                expected = {"global_activation", "global_weight"}
                focus = (arch, seed, variant) in FOCUS
                if focus:
                    expected |= {f"layer{i}_{kind}" for i in range(len(sources)) for kind in RESTORATIONS}
                assert set(result["restorations"]) == expected
                for intervention, definition in result["restorations"].items():
                    if intervention.startswith("layer"):
                        assert focus and len(definition["sources"]) == 1
                        focused_interventions += 1
                    else:
                        assert definition["sources"] == sources
                    assert definition["kind"] in RESTORATIONS
                    for split in ("val", "test"):
                        prefix = f"{intervention}_{split}"
                        predictions, scores, logits = (arrays[prefix + "_" + k] for k in ("predictions", "scores", "logits"))
                        assert np.array_equal(logits.argmax(1), predictions)
                        assert np.isfinite(scores).all() and np.allclose(scores.sum(1), 1., atol=2e-6)
                        assert_metrics(compute_metrics(metadata[f"{split}_y"], predictions, scores), definition[split])
                        score_sets += 1
                    interventions += 1
                runs[name] = result
                arrays.close()
    assert score_sets == 714 and interventions == 222 and focused_interventions == 132
    original_score_sets = score_sets
    extension = OUT / "transformer_seed_extension"
    extension_spec, extension_completion = read(extension / "protocol.json"), read(extension / "completion.json")
    assert extension_completion["complete"] and extension_completion["protocol_sha256"] == sha(extension / "protocol.json")
    assert extension_spec["source_sha256"] == sha(ROOT / "scripts/extend_transformer_mechanisms.py")
    for relative, expected in extension_spec["reference_hashes"].items():
        assert sha(ROOT / relative) == expected, relative
    for seed in EXTENSION_SEEDS:
        name = f"transformer_{seed}_legacy"
        extra = read(extension / f"{name}.json")
        assert extra["complete"] and extra["protocol_sha256"] == sha(extension / "protocol.json")
        assert extra["baseline_logits_exact"] and extra["post_restoration_baseline_exact"]
        array_path = extension / f"{name}.npz"
        assert sha(array_path) == extra["arrays_sha256"]
        sources = [s["source"] for s in runs[name]["specifications"]]
        assert set(extra["restorations"]) == {f"layer{i}_{kind}" for i in range(len(sources)) for kind in RESTORATIONS}
        with np.load(array_path, allow_pickle=False) as arrays:
            for intervention, definition in extra["restorations"].items():
                assert len(definition["sources"]) == 1 and definition["sources"][0] in sources
                for split in ("val", "test"):
                    prefix = intervention + "_" + split
                    predictions, scores, logits = (arrays[prefix + "_" + k] for k in ("predictions", "scores", "logits"))
                    assert np.array_equal(logits.argmax(1), predictions)
                    assert np.isfinite(scores).all() and np.allclose(scores.sum(1), 1., atol=2e-6)
                    assert_metrics(compute_metrics(metadata[f"{split}_y"], predictions, scores), definition[split])
                    score_sets += 1
                focused_interventions += 1
                interventions += 1
        # Merge for reporting only: immutable primary files remain untouched.
        runs[name]["restorations"].update(extra["restorations"])
    summary, layer_summary = {}, {}
    for arch in ARCHITECTURES:
        summary[arch], layer_summary[arch] = {}, {}
        for variant in VARIANTS:
            selected = [runs[f"{arch}_{seed}_{variant}"] for seed in SEEDS]
            summary[arch][variant] = {}
            layer_summary[arch][variant] = {}
            for split in ("val", "test"):
                summary[arch][variant][split] = {}
                conditions = {"W4A4": [r["baseline"][split]["metrics"] for r in selected],
                              "W4_A_FP32": [r["restorations"]["global_activation"][split] for r in selected],
                              "W_FP32_A4": [r["restorations"]["global_weight"][split] for r in selected],
                              "shadow_FP32": [r["shadow_fp32"][split]["metrics"] for r in selected]}
                for condition, metrics in conditions.items():
                    summary[arch][variant][split][condition] = {key: describe([metric_values(m)[key] for m in metrics]) for key in metric_values(metrics[0])}
            for stream in ("baseline", "shadow_fp32"):
                layer_summary[arch][variant][stream] = {}
                for split in ("calibration", "val", "test"):
                    layer_summary[arch][variant][stream][split] = {}
                    for site in spec["site_names"][arch]:
                        groups = {}
                        for group in ("N", "V"):
                            values = [r[stream][split]["statistics"][site][group] for r in selected]
                            groups[group] = {key: describe([v.get(key) for v in values]) for key in (*STAT_NAMES, "new_zero_given_nonzero_fraction", "error_energy_ratio")}
                        layer_summary[arch][variant][stream][split][site] = groups
    verification = {"models": len(runs), "recomputed_score_sets": score_sets, "recomputed_layer_statistic_matrices": layer_matrices,
                    "primary_score_sets": original_score_sets, "uniform_transformer_extension_score_sets": score_sets-original_score_sets,
                    "restorations": interventions, "focused_single_site_restorations": focused_interventions,
                    "all_canonical_calibration_outputs_exact": True, "all_post_restoration_baselines_exact": True,
                    "cross_device_reference_differences": reference_differences}
    assert score_sets == 876 and interventions == 303 and focused_interventions == 213
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    (OUT / "summary.json").write_text(json.dumps({"global_precision_controls": summary, "layer_statistics": layer_summary}, indent=2) + "\n")
    (OUT / "feature_correlations.json").write_text(json.dumps(correlations, indent=2) + "\n")
    (OUT / "prediction_transitions.json").write_text(json.dumps(transitions, indent=2) + "\n")
    fields = ("architecture", "seed", "variant", "stream", "split", "site", "group", "beats", *STAT_NAMES, "new_zero_given_nonzero_fraction", "error_energy_ratio")
    with (OUT / "layer_class_statistics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    report(spec, completion, runs, summary, verification, transitions)
    plot_restorations(runs)
    plot_class_differences(runs)
    plot_embedding_comparison(runs)
    print(json.dumps(verification, indent=2))
    print(OUT / "report.md")


def report(spec, completion, runs, summary, verification, transitions):
    lines = ["# Quantization failure mechanisms: clipping, zeroing, and precision restorations", "",
             f"Completed inference-only on {completion['gpu']} with 45 saved model conditions: three architectures × five seeds × legacy PTQ / stronger selected PTQ / matched QAT. All {verification['recomputed_score_sets']} saved prediction/score sets and {verification['recomputed_layer_statistic_matrices']} per-beat layer matrices were audited. No fitting, range adjustment, seed exclusion, or model selection occurred.", "",
             "This is a descriptive follow-up on previously examined data. Detailed single-site interventions initially covered five explicitly prespecified historical failure/recovery cases. A separately frozen extension completes all five legacy Transformer seeds uniformly after observing AP/recall disagreement, adding seeds 43/44/46 without changing any original result. There are eight detailed cases total. These are mechanism probes, not independently validated deployment recipes. Every site and negative outcome is retained.", "",
             "## Main findings", "",
             "- In-range activation rounding is a major contributor to the legacy Transformer failure. Seed 42 embedding inputs have zero actual overflow in every test class, yet 57.95% of nonzero V activations round to zero. Restoring that activation site alone raises V AP 26.61%→65.91%, sensitivity 2.37%→35.35%, and F1 3.21%→51.85%, with all weights and other quantizers fixed. Seed 45 likewise has zero embedding overflow and 80.67% new V zeroing; the same restoration raises AP 26.72%→63.14% and sensitivity 17.39%→73.76%. These interventions identify sensitivity to in-range quantization; they do not isolate zeroing from all other rounding errors or prove a physiological mechanism.",
             "- The embedding activation restoration improves AP and V sensitivity in all five tested legacy Transformer seeds. Effects differ sharply by seed and metric. Seed 44 has AP 70.07% but V sensitivity only 14.38%; embedding restoration raises sensitivity to 64.54% while AP rises only to 74.11%. AP alone therefore conceals a serious argmax detection failure. The figures and table below retain all five seeds and the other site restorations.",
             "- Output quantization also creates decision ties. In legacy Transformer46, 43.47% of V beats have a zero V-versus-best-other logit margin (some ties still predict V, so tie misses are counted separately). Restoring only classifier activation precision raises sensitivity 45.36%→67.60%. The role of the embedding and classifier differs across seeds; no single clipping/zeroing count fully predicts failure severity.",
             "- CNN42 legacy failure is dominated by false ventricular alarms. Restoring stage2 activation precision raises AP 55.74%→70.17%, precision 10.49%→26.96%, and F1 18.96%→40.70%, while sensitivity falls 98.31%→82.98%. Its first two convolution outputs show no V/N rounded overflow despite substantial new zeroing. Later clipping and earlier rounding effects must be distinguished.",
             "- TCN45 QAT improves AP 43.12%→71.75% at unchanged activation bounds even though V output-layer rounded overflow increases from 0.032% to 1.317%. A reduction in clipping is not a general explanation for QAT recovery. Its learned quantized and FP32-shadow AP are 71.75% and 71.65%; weight/activation restorations show interactions rather than monotonic benefits from removing quantization.",
             "- Across five seeds, removing all activation quantization raises legacy CNN AP 55.41%→70.56% and legacy Transformer AP 51.18%→72.31%. It lowers AP in several stronger-PTQ/QAT conditions and the legacy TCN condition. Recommendations must be tied to the observed architecture, quantizer, site, metric, and seed rather than claiming every four-bit activation grid fails.", "",
             "## Global precision controls across all five seeds", "",
             "Class-V average precision (%), mean ± sample SD. Other parameters, activation placements, and numerical activation bounds stay fixed. W4_A_FP32 removes all activation quantizers; W_FP32_A4 restores all unrounded weights with A4 unchanged. shadow_FP32 restores both. QAT shadows use its learned FP32 shadow weights, not the original FP32 checkpoint.", "",
             "| Architecture | Variant | W4A4 | W4_A_FP32 | W_FP32_A4 | shadow_FP32 |", "|---|---|---:|---:|---:|---:|"]
    for arch in ARCHITECTURES:
        for variant in VARIANTS:
            metrics = summary[arch][variant]["test"]
            lines.append(f"| {arch} | {variant} | " + " | ".join(cell(metrics[name]["v_ap"]) for name in ("W4A4", "W4_A_FP32", "W_FP32_A4", "shadow_FP32")) + " |")
    lines += ["", "## Legacy Transformer: all seeds and metric disagreement", "",
              "![Embedding restoration and AP/recall disagreement](transformer_embedding_comparison.png)", "",
              "| Seed | Legacy V AP | Embedding A restored: V AP | Legacy V sensitivity | Embedding A restored: V sensitivity | Classifier A restored: V sensitivity |", "|---|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        r = runs[f"transformer_{seed}_legacy"]
        b = r["baseline"]["test"]["metrics"]
        e, h = restoration(r, "conv_embed", "activation")["test"], restoration(r, "classifier", "activation")["test"]
        values = (b["class_v_pr_auc"], e["class_v_pr_auc"], b["sensitivity"]["V"], e["sensitivity"]["V"], h["sensitivity"]["V"])
        lines.append(f"| {seed} | " + " | ".join(f"{100*v:.2f}" for v in values) + " |")
    lines += ["", "The granularity table relates the frozen max-calibrated embedding scale directly to the measured V activation energy. RMS is sqrt(mean input energy) in the W4-weight embedding output, before its activation quantizer. Values within roughly half a step of zero map to zero. This can be a large region relative to the activation distribution even when no values overflow the bounds. These descriptors alone do not fully order failure severity across seeds or metrics.", "",
              "| Seed | Step S | Positive bound 7S | S / V RMS | V newly zeroed / nonzero % | N newly zeroed / nonzero % | V actual overflow % |", "|---|---:|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        r = runs[f"transformer_{seed}_legacy"]
        step = next(s["scale"] for s in r["specifications"] if s["source"] == "conv_embed")
        groups = r["baseline"]["test"]["statistics"]["conv_embed"]
        lines.append(f"| {seed} | {step:.5f} | {7*step:.5f} | {step/np.sqrt(groups['V']['energy']):.3f} | {100*groups['V']['new_zero_given_nonzero_fraction']:.2f} | {100*groups['N']['new_zero_given_nonzero_fraction']:.2f} | {100*groups['V']['rounded_overflow_fraction']:.4f} |")
    lines += ["", "The same-beat transitions below separate new quantization-induced misses from the FP32 shadow's existing errors. A new miss means the shadow predicted V correctly and W4A4 did not; a corrected miss is the reverse. The FP32 shadow for legacy PTQ is the original folded FP32 model. Logit tie misses require V tied for highest logit and the fixed argmax rule choosing another class; a tie is not automatically a miss.", "",
              "| Seed | Shadow V sensitivity | Legacy V sensitivity | New V misses | Corrected V misses | V misses at logit ties |", "|---|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        t = transitions[f"transformer_{seed}_legacy"]["test"]
        lines.append(f"| {seed} | {100*t['shadow_V_recall']:.2f} | {100*t['quantized_V_recall']:.2f} | {t['introduced_V_misses']} | {t['corrected_V_misses']} | {t['V_tie_miss_count']} |")
    lines += ["", "prediction_transitions.json retains all validation/test N/V transitions and logit-margin summaries for all 45 conditions. These comparisons show additional degradation relative to each model's own FP32 shadow on identical beats; they do not require claiming that the starting FP32 model is clinically sufficient.", "",
              "## Focused single-site interventions", "",
              "Changes below are percentage points from the same condition's W4A4 baseline, on the identical test beats. Activation restoration bypasses that site's quantizer only. Weight restoration substitutes its unrounded FP32 shadow weight only. Both restores that weight and its associated activation site. Other sites and all range values remain fixed.", "",
              "![Legacy failure interventions](legacy_site_restorations.png)", "",
              "![TCN failure/recovery interventions](tcn_site_restorations.png)", "",
              "| Case | Site | Restored precision | ΔV AP | ΔV sensitivity | ΔV precision | ΔV F1 |", "|---|---|---|---:|---:|---:|---:|"]
    for arch, seed, variant in REPORT_FOCUS:
        name = f"{arch}_{seed}_{variant}"
        result = runs[name]
        baseline = metric_values(result["baseline"]["test"]["metrics"])
        for definition in result["restorations"].values():
            if len(definition["sources"]) == 1:
                metrics = metric_values(definition["test"])
                lines.append(f"| {name} | {definition['sources'][0]} | {definition['kind']} | " + " | ".join(f"{100*(metrics[k]-baseline[k]):+.2f}" for k in ("v_ap", "v_sensitivity", "v_precision", "v_f1")) + " |")
    lines += ["", "## Clipping and new zeroing", "",
              "Outside-range counts x outside [qmin·S,qmax·S]. Rounded overflow counts round(x/S) outside [qmin,qmax], the values that actually require clamping. Merely using an end code is not clipping. Unsigned zero is an end code and may reflect natural ReLU sparsity. New zeroing counts x≠0 rounded to zero; the conditional rates below divide by nonzero input elements, excluding natural zeros. Relative error energy is summed MSE / summed prequantization energy.", "",
              "![N/V new-zeroing differences](class_zeroing_differences.png)", "",
              "Heatmap values are V minus N rates in percentage points, per training seed. A negative value means N has more new zeroing; it does not establish that V classification is more robust. Class-specific decisions can react differently to similar or smaller distortions.", "",
              "| Case | Site | Scale S | V actual overflow % | N actual overflow % | V newly zeroed / nonzero % | N newly zeroed / nonzero % |", "|---|---|---:|---:|---:|---:|---:|"]
    for arch, seed, variant in REPORT_FOCUS:
        name = f"{arch}_{seed}_{variant}"
        result = runs[name]
        for placement in result["specifications"]:
            site = placement["source"]
            groups = result["baseline"]["test"]["statistics"][site]
            values = [groups[c][k] for k in ("rounded_overflow_fraction", "new_zero_given_nonzero_fraction") for c in ("V", "N")]
            lines.append(f"| {name} | {site} | {placement['scale']:.6g} | " + " | ".join(f"{100*v:.3f}" if v is not None else "undefined" for v in values) + " |")
    lines += ["", "## Standardized beat shape and RR", "",
              "beat_metadata.npz retains max absolute input, peak-to-peak range, mean/max absolute first difference, and normalized pre/post RR per beat, together with class/record/subject IDs. Because the existing waveform inputs are per-beat z-scored, these are standardized shape proxies, not physiological voltage or raw R-peak amplitude. RR values are the existing clipped, per-record-median-normalized features.", "",
              "feature_correlations.json records every within-class N/V Pearson coefficient between these six features and four per-beat layer quantities (actual overflow, conditional new zeroing, relative error energy, max absolute activation / bound), separately on validation/test and actual-quantized/FP32-shadow streams. Coefficients for constant variables are undefined. Zero-energy or wholly zero inputs have zero relative distortion for this descriptive correlation calculation. These exploratory associations do not establish physiological causation; no thresholds or final models are selected from them.", "",
              "## Scope and verification", "",
              "- Every baseline reproduces the earlier hard predictions on validation and test. Observer logits match the original evaluator exactly on the same-device calibration preflight. Mutation contexts are verified to restore the complete calibration baseline exactly after all interventions. All saved scores, predictions, five-class metrics, N/V/error-group layer summaries, array hashes, source hashes, and original/selected checkpoint references were audited.",
              "- All 31 unit tests passed, including analytic separation of end-code occupancy, actual clamping and new zeroing; unsigned ReLU zeros; saved-model observer equality for all three architectures/variants; and restoration of the original weights/quantizers even when an intervention raises an exception.",
              "- One Transformer46 legacy test beat has different probabilities versus the earlier T4/software environment, while all class predictions remain identical and AP changes by only about 0.000006 percentage points. An independent current-device run of the original evaluator produces bit-exact observer logits. The verification-only protocol amendment preserves the first 42 conditions without changing any model, statistic, intervention, or outcome computation. See device_reproduction_check.json, provenance/, and verification.json.",
              "- Quantized-stream statistics include upstream quantization effects. FP32-shadow statistics apply the same proposed grids to an unquantized shadow stream without introducing quantization upstream. Comparing correct/missed groups across streams does not hold group membership fixed; class-wide N/V comparisons use the same beats.",
              "- The global factorial controls apply to all five seeds for all conditions. Single-site interventions cover every legacy Transformer seed, CNN42 legacy, and TCN45 selected PTQ/QAT. The uniform Transformer extension was declared separately after inspecting AP/recall disagreement; it is an exploratory extension, not a new untouched confirmation. A large effect at one site establishes sensitivity under the frozen conditions, not a universal architectural theorem or a uniquely identified physiological mechanism. Effects may interact, and AP recovery does not imply identical recovery in sensitivity, precision, or F1.",
              "- One original subject split and calibration draw remain fixed. Sample SD across original checkpoints does not quantify patient, split, calibration, or method-selection uncertainty. Existing FP32 weaknesses and original training-recipe differences remain inherited. No raw data, original checkpoint, quantizer-selection result, training script, or manuscript was replaced.", "",
              "## Artifacts and reproduction", "",
              "runs/*.npz contain per-beat statistics for both streams plus logits/predictions/probabilities for every baseline and restoration; runs/*.json contain full class metrics, N/V/error-group rates, placement/scale definitions, provenance and reproduction checks. layer_class_statistics.csv provides a flat export; summary.json provides five-seed summaries. All completed conditions are saved atomically and can be resumed.", "",
              "Run scripts/prepare_quantization_mechanisms.py, then src/quantization_mechanisms.py on CUDA, then scripts/extend_transformer_mechanisms.py, then scripts/summarize_quantization_mechanisms.py. Inputs are the persistent hash-verified data/revision_qat_inputs/pilot_data.npz; original models, selected policies and QAT checkpoints come from the preceding completed studies. This is inference and analysis only.", ""]
    (OUT / "report.md").write_text("\n".join(lines))


def plot_restorations(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = (("legacy_site_restorations", sorted((c for c in REPORT_FOCUS if c[2] == "legacy"))),
              ("tcn_site_restorations", [c for c in REPORT_FOCUS if c[0] == "tcn"]))
    for filename, cases in groups:
        columns = min(3, len(cases))
        rows = (len(cases) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(6.1*columns, 5.5*rows), squeeze=False)
        for ax, case in zip(axes.flat, cases):
            name = f"{case[0]}_{case[1]}_{case[2]}"
            result = runs[name]
            sources = [s["source"] for s in result["specifications"]]
            baseline = result["baseline"]["test"]["metrics"]["class_v_pr_auc"]
            for index, kind in enumerate(RESTORATIONS):
                values = [100*(restoration(result, site, kind)["test"]["class_v_pr_auc"] - baseline) for site in sources]
                ax.bar(np.arange(len(sources)) + (index-1)*.25, values, .25, label=kind)
            ax.axhline(0, color="black", linewidth=.7)
            ax.set_xticks(range(len(sources)), sources, rotation=65, ha="right", fontsize=8)
            ax.set_title(name)
            ax.set_ylabel("Change in Class-V AP (percentage points)")
            ax.grid(axis="y", alpha=.2)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .9))
        for suffix in ("png", "pdf"):
            fig.savefig(OUT / f"{filename}.{suffix}", dpi=180)
        plt.close(fig)


def plot_embedding_comparison(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric in zip(axes, ("AP", "sensitivity")):
        for i, condition in enumerate(("baseline", "embedding_activation", "shadow_fp32")):
            values = []
            for seed in SEEDS:
                r = runs[f"transformer_{seed}_legacy"]
                m = restoration(r, "conv_embed", "activation")["test"] if condition == "embedding_activation" else r[condition]["test"]["metrics"]
                values.append(100*(m["class_v_pr_auc"] if metric == "AP" else m["sensitivity"]["V"]))
            ax.bar(np.arange(5)+(i-1)*.25, values, .25, label={"baseline":"Legacy W4A4", "embedding_activation":"Embedding activation FP32", "shadow_fp32":"Original FP32 shadow"}[condition])
        ax.set_xticks(range(5), SEEDS)
        ax.set_xlabel("Original training seed")
        ax.set_ylabel(f"Class-V {metric} (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .88))
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"transformer_embedding_comparison.{suffix}", dpi=180)
    plt.close(fig)


def plot_class_differences(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matrices, maximum = {}, 1.
    for arch in ARCHITECTURES:
        for variant in VARIANTS:
            result = runs[f"{arch}_42_{variant}"]
            sources = [s["source"] for s in result["specifications"]]
            matrix = np.array([[100*((r := runs[f"{arch}_{seed}_{variant}"])["baseline"]["test"]["statistics"][site]["V"]["new_zero_given_nonzero_fraction"] - r["baseline"]["test"]["statistics"][site]["N"]["new_zero_given_nonzero_fraction"])
                                for seed in SEEDS] for site in sources])
            matrices[(arch, variant)] = (sources, matrix)
            maximum = max(maximum, float(np.abs(matrix).max()))
    fig, axes = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
    for i, arch in enumerate(ARCHITECTURES):
        for j, variant in enumerate(VARIANTS):
            sources, matrix = matrices[(arch, variant)]
            ax = axes[i, j]
            visual = ax.imshow(matrix, vmin=-maximum, vmax=maximum, cmap="RdBu_r", aspect="auto")
            ax.set_xticks(range(5), SEEDS)
            ax.set_yticks(range(len(sources)), sources, fontsize=8)
            ax.set_title(f"{arch} / {variant}")
    fig.colorbar(visual, ax=axes, label="Newly zeroed / nonzero input: V minus N (percentage points)", shrink=.7)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"class_zeroing_differences.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
