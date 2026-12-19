# Quantization failure mechanisms: clipping, zeroing, and precision restorations

Completed inference-only on NVIDIA GeForce RTX 3050 Ti Laptop GPU with 45 saved model conditions: three architectures × five seeds × legacy PTQ / stronger selected PTQ / matched QAT. All 876 saved prediction/score sets and 2250 per-beat layer matrices were audited. No fitting, range adjustment, seed exclusion, or model selection occurred.

This is a descriptive follow-up on previously examined data. Detailed single-site interventions initially covered five explicitly prespecified historical failure/recovery cases. A separately frozen extension completes all five legacy Transformer seeds uniformly after observing AP/recall disagreement, adding seeds 43/44/46 without changing any original result. There are eight detailed cases total. These are mechanism probes, not independently validated deployment recipes. Every site and negative outcome is retained.

## Main findings

- In-range activation rounding is a major contributor to the legacy Transformer failure. Seed 42 embedding inputs have zero actual overflow in every test class, yet 57.95% of nonzero V activations round to zero. Restoring that activation site alone raises V AP 26.61%→65.91%, sensitivity 2.37%→35.35%, and F1 3.21%→51.85%, with all weights and other quantizers fixed. Seed 45 likewise has zero embedding overflow and 80.67% new V zeroing; the same restoration raises AP 26.72%→63.14% and sensitivity 17.39%→73.76%. These interventions identify sensitivity to in-range quantization; they do not isolate zeroing from all other rounding errors or prove a physiological mechanism.
- The embedding activation restoration improves AP and V sensitivity in all five tested legacy Transformer seeds. Effects differ sharply by seed and metric. Seed 44 has AP 70.07% but V sensitivity only 14.38%; embedding restoration raises sensitivity to 64.54% while AP rises only to 74.11%. AP alone therefore conceals a serious argmax detection failure. The figures and table below retain all five seeds and the other site restorations.
- Output quantization also creates decision ties. In legacy Transformer46, 43.47% of V beats have a zero V-versus-best-other logit margin (some ties still predict V, so tie misses are counted separately). Restoring only classifier activation precision raises sensitivity 45.36%→67.60%. The role of the embedding and classifier differs across seeds; no single clipping/zeroing count fully predicts failure severity.
- CNN42 legacy failure is dominated by false ventricular alarms. Restoring stage2 activation precision raises AP 55.74%→70.17%, precision 10.49%→26.96%, and F1 18.96%→40.70%, while sensitivity falls 98.31%→82.98%. Its first two convolution outputs show no V/N rounded overflow despite substantial new zeroing. Later clipping and earlier rounding effects must be distinguished.
- TCN45 QAT improves AP 43.12%→71.75% at unchanged activation bounds even though V output-layer rounded overflow increases from 0.032% to 1.317%. A reduction in clipping is not a general explanation for QAT recovery. Its learned quantized and FP32-shadow AP are 71.75% and 71.65%; weight/activation restorations show interactions rather than monotonic benefits from removing quantization.
- Across five seeds, removing all activation quantization raises legacy CNN AP 55.41%→70.56% and legacy Transformer AP 51.18%→72.31%. It lowers AP in several stronger-PTQ/QAT conditions and the legacy TCN condition. Recommendations must be tied to the observed architecture, quantizer, site, metric, and seed rather than claiming every four-bit activation grid fails.

## Global precision controls across all five seeds

Class-V average precision (%), mean ± sample SD. Other parameters, activation placements, and numerical activation bounds stay fixed. W4_A_FP32 removes all activation quantizers; W_FP32_A4 restores all unrounded weights with A4 unchanged. shadow_FP32 restores both. QAT shadows use its learned FP32 shadow weights, not the original FP32 checkpoint.

| Architecture | Variant | W4A4 | W4_A_FP32 | W_FP32_A4 | shadow_FP32 |
|---|---|---:|---:|---:|---:|
| cnn | legacy | 55.41 ± 8.88 | 70.56 ± 4.71 | 54.44 ± 7.85 | 70.53 ± 6.53 |
| cnn | selected_ptq | 72.19 ± 3.61 | 69.17 ± 5.03 | 74.20 ± 5.00 | 70.53 ± 6.53 |
| cnn | qat | 74.99 ± 3.96 | 71.79 ± 6.18 | 75.94 ± 3.85 | 71.58 ± 6.81 |
| tcn | legacy | 69.93 ± 7.29 | 61.92 ± 10.12 | 71.62 ± 2.48 | 68.94 ± 1.69 |
| tcn | selected_ptq | 69.02 ± 14.83 | 67.16 ± 5.43 | 70.64 ± 11.11 | 68.94 ± 1.69 |
| tcn | qat | 72.90 ± 2.59 | 69.63 ± 3.65 | 71.86 ± 4.44 | 69.36 ± 2.26 |
| transformer | legacy | 51.18 ± 22.43 | 72.31 ± 6.14 | 54.07 ± 25.38 | 71.80 ± 6.50 |
| transformer | selected_ptq | 68.37 ± 6.04 | 70.38 ± 4.42 | 68.41 ± 7.91 | 71.80 ± 6.50 |
| transformer | qat | 69.13 ± 7.03 | 71.07 ± 5.97 | 70.27 ± 9.18 | 72.78 ± 7.29 |

## Legacy Transformer: all seeds and metric disagreement

![Embedding restoration and AP/recall disagreement](transformer_embedding_comparison.png)

| Seed | Legacy V AP | Embedding A restored: V AP | Legacy V sensitivity | Embedding A restored: V sensitivity | Classifier A restored: V sensitivity |
|---|---:|---:|---:|---:|---:|
| 42 | 26.61 | 65.91 | 2.37 | 35.35 | 2.90 |
| 43 | 66.12 | 70.79 | 73.66 | 84.67 | 80.77 |
| 44 | 70.07 | 74.11 | 14.38 | 64.54 | 22.02 |
| 45 | 26.72 | 63.14 | 17.39 | 73.76 | 28.82 |
| 46 | 66.38 | 77.85 | 45.36 | 70.92 | 67.60 |

The granularity table relates the frozen max-calibrated embedding scale directly to the measured V activation energy. RMS is sqrt(mean input energy) in the W4-weight embedding output, before its activation quantizer. Values within roughly half a step of zero map to zero. This can be a large region relative to the activation distribution even when no values overflow the bounds. These descriptors alone do not fully order failure severity across seeds or metrics.

| Seed | Step S | Positive bound 7S | S / V RMS | V newly zeroed / nonzero % | N newly zeroed / nonzero % | V actual overflow % |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.76381 | 5.34667 | 1.308 | 57.95 | 62.02 | 0.0000 |
| 43 | 0.58814 | 4.11699 | 1.231 | 39.77 | 36.98 | 0.0000 |
| 44 | 0.69660 | 4.87617 | 1.435 | 66.88 | 72.44 | 0.0000 |
| 45 | 0.88483 | 6.19383 | 1.971 | 80.67 | 83.87 | 0.0000 |
| 46 | 0.81176 | 5.68231 | 1.503 | 68.98 | 73.80 | 0.0000 |

The same-beat transitions below separate new quantization-induced misses from the FP32 shadow's existing errors. A new miss means the shadow predicted V correctly and W4A4 did not; a corrected miss is the reverse. The FP32 shadow for legacy PTQ is the original folded FP32 model. Logit tie misses require V tied for highest logit and the fixed argmax rule choosing another class; a tie is not automatically a miss.

| Seed | Shadow V sensitivity | Legacy V sensitivity | New V misses | Corrected V misses | V misses at logit ties |
|---|---:|---:|---:|---:|---:|
| 42 | 67.02 | 2.37 | 1227 | 0 | 30 |
| 43 | 73.23 | 73.66 | 107 | 115 | 224 |
| 44 | 82.82 | 14.38 | 1301 | 2 | 399 |
| 45 | 74.45 | 17.39 | 1224 | 141 | 485 |
| 46 | 71.97 | 45.36 | 744 | 239 | 707 |

prediction_transitions.json retains all validation/test N/V transitions and logit-margin summaries for all 45 conditions. These comparisons show additional degradation relative to each model's own FP32 shadow on identical beats; they do not require claiming that the starting FP32 model is clinically sufficient.

## Focused single-site interventions

Changes below are percentage points from the same condition's W4A4 baseline, on the identical test beats. Activation restoration bypasses that site's quantizer only. Weight restoration substitutes its unrounded FP32 shadow weight only. Both restores that weight and its associated activation site. Other sites and all range values remain fixed.

![Legacy failure interventions](legacy_site_restorations.png)

![TCN failure/recovery interventions](tcn_site_restorations.png)

| Case | Site | Restored precision | ΔV AP | ΔV sensitivity | ΔV precision | ΔV F1 |
|---|---|---|---:|---:|---:|---:|
| cnn_42_legacy | stage1.0 | activation | +11.74 | -12.43 | +13.16 | +18.13 |
| cnn_42_legacy | stage1.0 | weight | -7.06 | -0.32 | +0.79 | +1.28 |
| cnn_42_legacy | stage1.0 | both | +13.18 | -20.34 | +19.72 | +24.59 |
| cnn_42_legacy | stage2.0 | activation | +14.43 | -15.33 | +16.47 | +21.74 |
| cnn_42_legacy | stage2.0 | weight | -0.66 | -0.79 | +0.00 | -0.01 |
| cnn_42_legacy | stage2.0 | both | +15.83 | -16.65 | +20.30 | +25.77 |
| cnn_42_legacy | stage3.0 | activation | -0.61 | +0.05 | +0.06 | +0.10 |
| cnn_42_legacy | stage3.0 | weight | +1.43 | +0.63 | -0.15 | -0.24 |
| cnn_42_legacy | stage3.0 | both | +1.05 | +0.42 | -0.03 | -0.05 |
| cnn_42_legacy | rr_fc.0 | activation | -2.06 | +0.00 | -0.01 | -0.01 |
| cnn_42_legacy | rr_fc.0 | weight | -1.59 | +0.11 | +0.01 | +0.03 |
| cnn_42_legacy | rr_fc.0 | both | -2.37 | -0.11 | -0.03 | -0.04 |
| cnn_42_legacy | classifier.0 | activation | +0.50 | +0.11 | +0.05 | +0.09 |
| cnn_42_legacy | classifier.0 | weight | +1.33 | +0.05 | -0.10 | -0.17 |
| cnn_42_legacy | classifier.0 | both | +1.67 | +0.05 | -0.05 | -0.08 |
| cnn_42_legacy | classifier.3 | activation | +5.58 | +0.21 | +0.09 | +0.15 |
| cnn_42_legacy | classifier.3 | weight | -0.36 | +0.00 | +0.08 | +0.12 |
| cnn_42_legacy | classifier.3 | both | +5.92 | +0.26 | +0.14 | +0.23 |
| transformer_42_legacy | conv_embed | activation | +39.30 | +32.98 | +92.26 | +48.64 |
| transformer_42_legacy | conv_embed | weight | +0.77 | -0.47 | -0.85 | -0.61 |
| transformer_42_legacy | conv_embed | both | +38.45 | +37.83 | +90.99 | +53.45 |
| transformer_42_legacy | mha.q_proj | activation | +0.64 | -0.05 | -0.38 | -0.13 |
| transformer_42_legacy | mha.q_proj | weight | +0.29 | +0.21 | +0.08 | +0.21 |
| transformer_42_legacy | mha.q_proj | both | +0.63 | +0.26 | +0.02 | +0.24 |
| transformer_42_legacy | mha.k_proj | activation | +0.25 | -0.05 | -0.23 | -0.10 |
| transformer_42_legacy | mha.k_proj | weight | +0.06 | +0.47 | +0.69 | +0.58 |
| transformer_42_legacy | mha.k_proj | both | -0.40 | +0.74 | +0.63 | +0.79 |
| transformer_42_legacy | mha.v_proj | activation | +0.45 | -0.26 | -0.58 | -0.36 |
| transformer_42_legacy | mha.v_proj | weight | -1.28 | +1.79 | +1.39 | +1.82 |
| transformer_42_legacy | mha.v_proj | both | -1.37 | +1.79 | +0.97 | +1.69 |
| transformer_42_legacy | mha.out_proj | activation | -0.88 | -0.21 | +0.80 | -0.07 |
| transformer_42_legacy | mha.out_proj | weight | -0.38 | +0.16 | +0.39 | +0.23 |
| transformer_42_legacy | mha.out_proj | both | -0.83 | +0.00 | +0.90 | +0.17 |
| transformer_42_legacy | ffn.0 | activation | +0.41 | -0.05 | +0.21 | -0.01 |
| transformer_42_legacy | ffn.0 | weight | +0.32 | +0.42 | +0.49 | +0.49 |
| transformer_42_legacy | ffn.0 | both | +0.57 | +0.42 | +0.78 | +0.55 |
| transformer_42_legacy | ffn.2 | activation | -0.38 | +0.05 | +0.04 | +0.06 |
| transformer_42_legacy | ffn.2 | weight | -0.21 | -0.05 | -0.02 | -0.05 |
| transformer_42_legacy | ffn.2 | both | -0.33 | +0.05 | +0.12 | +0.07 |
| transformer_42_legacy | rr_proj | activation | +0.22 | -0.11 | -0.21 | -0.14 |
| transformer_42_legacy | rr_proj | weight | -0.08 | -0.11 | -0.22 | -0.14 |
| transformer_42_legacy | rr_proj | both | +0.18 | -0.05 | -0.11 | -0.07 |
| transformer_42_legacy | classifier | activation | -0.32 | +0.53 | +0.46 | +0.57 |
| transformer_42_legacy | classifier | weight | -0.21 | +0.16 | +0.03 | +0.15 |
| transformer_42_legacy | classifier | both | -0.42 | +0.79 | +0.52 | +0.80 |
| transformer_45_legacy | conv_embed | activation | +36.42 | +56.38 | +30.45 | +40.57 |
| transformer_45_legacy | conv_embed | weight | +4.32 | +5.32 | +5.83 | +5.58 |
| transformer_45_legacy | conv_embed | both | +36.98 | +57.06 | +26.81 | +37.97 |
| transformer_45_legacy | mha.q_proj | activation | +0.47 | +0.63 | +1.21 | +0.92 |
| transformer_45_legacy | mha.q_proj | weight | +0.73 | -0.84 | +2.64 | +0.77 |
| transformer_45_legacy | mha.q_proj | both | +1.26 | +1.00 | +3.82 | +2.33 |
| transformer_45_legacy | mha.k_proj | activation | +2.40 | +2.95 | +4.76 | +3.83 |
| transformer_45_legacy | mha.k_proj | weight | +0.91 | +1.74 | +4.67 | +3.12 |
| transformer_45_legacy | mha.k_proj | both | +0.91 | +3.11 | +1.27 | +2.13 |
| transformer_45_legacy | mha.v_proj | activation | +0.61 | +1.63 | +1.80 | +1.72 |
| transformer_45_legacy | mha.v_proj | weight | -2.45 | -4.11 | -0.41 | -2.44 |
| transformer_45_legacy | mha.v_proj | both | -1.68 | -2.48 | +0.25 | -1.20 |
| transformer_45_legacy | mha.out_proj | activation | +1.33 | +2.05 | +2.04 | +2.05 |
| transformer_45_legacy | mha.out_proj | weight | -0.43 | +0.42 | +0.39 | +0.40 |
| transformer_45_legacy | mha.out_proj | both | -0.06 | +0.21 | +1.15 | +0.68 |
| transformer_45_legacy | ffn.0 | activation | +0.13 | +0.11 | +0.33 | +0.22 |
| transformer_45_legacy | ffn.0 | weight | -1.19 | -1.84 | -1.20 | -1.52 |
| transformer_45_legacy | ffn.0 | both | -0.66 | -1.26 | -0.17 | -0.72 |
| transformer_45_legacy | ffn.2 | activation | +0.45 | +0.53 | +0.62 | +0.58 |
| transformer_45_legacy | ffn.2 | weight | +2.12 | +2.58 | +2.87 | +2.73 |
| transformer_45_legacy | ffn.2 | both | +2.08 | +2.90 | +3.16 | +3.03 |
| transformer_45_legacy | rr_proj | activation | +0.41 | -1.95 | -0.58 | -1.28 |
| transformer_45_legacy | rr_proj | weight | -0.07 | -0.42 | -0.35 | -0.39 |
| transformer_45_legacy | rr_proj | both | +0.62 | -2.05 | -0.69 | -1.39 |
| transformer_45_legacy | classifier | activation | +0.21 | +11.43 | +0.64 | +4.70 |
| transformer_45_legacy | classifier | weight | -1.80 | -4.69 | -3.76 | -4.23 |
| transformer_45_legacy | classifier | both | -1.26 | +8.17 | -0.63 | +2.77 |
| tcn_45_selected_ptq | stem.0 | activation | +1.02 | -4.00 | +6.90 | +7.17 |
| tcn_45_selected_ptq | stem.0 | weight | +5.97 | +1.69 | -0.57 | -0.51 |
| tcn_45_selected_ptq | stem.0 | both | +11.38 | -1.58 | +6.40 | +7.01 |
| tcn_45_selected_ptq | block1.conv1 | activation | +9.65 | -3.06 | +11.17 | +11.64 |
| tcn_45_selected_ptq | block1.conv1 | weight | -1.68 | +0.26 | -2.66 | -3.21 |
| tcn_45_selected_ptq | block1.conv1 | both | +7.99 | -2.95 | +7.68 | +8.15 |
| tcn_45_selected_ptq | block1.conv2 | activation | -1.30 | +0.79 | -4.36 | -5.32 |
| tcn_45_selected_ptq | block1.conv2 | weight | +0.96 | +1.32 | -7.37 | -9.25 |
| tcn_45_selected_ptq | block1.conv2 | both | +0.85 | -0.21 | +0.86 | +0.99 |
| tcn_45_selected_ptq | block2.conv1 | activation | -1.16 | +0.63 | -3.35 | -4.04 |
| tcn_45_selected_ptq | block2.conv1 | weight | +3.90 | +2.11 | -5.17 | -6.27 |
| tcn_45_selected_ptq | block2.conv1 | both | +0.65 | +2.90 | -9.58 | -12.21 |
| tcn_45_selected_ptq | block2.conv2 | activation | -0.36 | +0.11 | -0.91 | -1.08 |
| tcn_45_selected_ptq | block2.conv2 | weight | +0.88 | -1.00 | +2.28 | +2.54 |
| tcn_45_selected_ptq | block2.conv2 | both | -0.17 | -1.00 | +1.44 | +1.58 |
| tcn_45_selected_ptq | block3.conv1 | activation | +0.44 | +0.16 | -0.51 | -0.59 |
| tcn_45_selected_ptq | block3.conv1 | weight | -0.49 | -0.37 | +0.38 | +0.42 |
| tcn_45_selected_ptq | block3.conv1 | both | -0.58 | +0.00 | -0.21 | -0.25 |
| tcn_45_selected_ptq | block3.conv2 | activation | +0.29 | +0.05 | -0.19 | -0.23 |
| tcn_45_selected_ptq | block3.conv2 | weight | -1.87 | -0.58 | +0.68 | +0.74 |
| tcn_45_selected_ptq | block3.conv2 | both | -1.41 | -0.32 | +0.49 | +0.55 |
| tcn_45_selected_ptq | rr_fc.0 | activation | -0.61 | +0.00 | -0.52 | -0.62 |
| tcn_45_selected_ptq | rr_fc.0 | weight | -0.31 | -0.05 | -0.13 | -0.16 |
| tcn_45_selected_ptq | rr_fc.0 | both | -0.58 | +0.00 | -0.61 | -0.73 |
| tcn_45_selected_ptq | classifier.0 | activation | -4.63 | -0.05 | -0.14 | -0.17 |
| tcn_45_selected_ptq | classifier.0 | weight | +3.21 | -0.90 | +2.97 | +3.34 |
| tcn_45_selected_ptq | classifier.0 | both | -3.22 | -0.74 | +2.98 | +3.37 |
| tcn_45_selected_ptq | classifier.3 | activation | +2.61 | +0.42 | -1.25 | -1.46 |
| tcn_45_selected_ptq | classifier.3 | weight | -3.07 | -0.42 | -0.29 | -0.39 |
| tcn_45_selected_ptq | classifier.3 | both | -1.38 | +0.42 | -1.15 | -1.34 |
| tcn_45_qat | stem.0 | activation | +0.06 | -3.21 | -0.57 | -1.29 |
| tcn_45_qat | stem.0 | weight | +1.17 | +1.16 | +0.84 | +0.99 |
| tcn_45_qat | stem.0 | both | +2.03 | -1.84 | +0.33 | -0.20 |
| tcn_45_qat | block1.conv1 | activation | +6.07 | -4.00 | +7.75 | +4.82 |
| tcn_45_qat | block1.conv1 | weight | -1.26 | +1.26 | -1.97 | -1.37 |
| tcn_45_qat | block1.conv1 | both | +5.88 | -2.32 | +6.21 | +4.24 |
| tcn_45_qat | block1.conv2 | activation | -1.81 | -0.05 | +0.22 | +0.17 |
| tcn_45_qat | block1.conv2 | weight | -1.90 | +2.37 | -2.38 | -1.48 |
| tcn_45_qat | block1.conv2 | both | -1.71 | +2.37 | -1.20 | -0.45 |
| tcn_45_qat | block2.conv1 | activation | -1.34 | +1.63 | -1.19 | -0.62 |
| tcn_45_qat | block2.conv1 | weight | -5.00 | +2.37 | -1.54 | -0.75 |
| tcn_45_qat | block2.conv1 | both | -4.94 | +1.74 | -1.90 | -1.21 |
| tcn_45_qat | block2.conv2 | activation | -0.30 | +0.00 | -0.69 | -0.58 |
| tcn_45_qat | block2.conv2 | weight | -0.79 | +1.63 | -1.32 | -0.73 |
| tcn_45_qat | block2.conv2 | both | -0.74 | +1.74 | -2.08 | -1.36 |
| tcn_45_qat | block3.conv1 | activation | -0.25 | +0.32 | -0.05 | +0.04 |
| tcn_45_qat | block3.conv1 | weight | -0.34 | +1.05 | -0.72 | -0.35 |
| tcn_45_qat | block3.conv1 | both | -0.53 | +1.48 | -0.88 | -0.38 |
| tcn_45_qat | block3.conv2 | activation | -1.11 | +0.26 | -1.55 | -1.25 |
| tcn_45_qat | block3.conv2 | weight | -0.62 | -1.00 | +0.48 | +0.14 |
| tcn_45_qat | block3.conv2 | both | -1.39 | -0.63 | -1.00 | -0.99 |
| tcn_45_qat | rr_fc.0 | activation | -0.38 | +0.32 | -1.05 | -0.81 |
| tcn_45_qat | rr_fc.0 | weight | -0.13 | +0.21 | +0.22 | +0.23 |
| tcn_45_qat | rr_fc.0 | both | -0.35 | +0.05 | -1.05 | -0.87 |
| tcn_45_qat | classifier.0 | activation | -0.16 | +0.58 | +0.39 | +0.47 |
| tcn_45_qat | classifier.0 | weight | +0.43 | -0.42 | +0.66 | +0.44 |
| tcn_45_qat | classifier.0 | both | +0.60 | -0.95 | +1.05 | +0.62 |
| tcn_45_qat | classifier.3 | activation | +1.00 | +3.00 | -0.02 | +0.71 |
| tcn_45_qat | classifier.3 | weight | -0.61 | -0.11 | -0.03 | -0.05 |
| tcn_45_qat | classifier.3 | both | +0.45 | +3.53 | -0.31 | +0.59 |
| transformer_43_legacy | conv_embed | activation | +4.67 | +11.01 | -15.00 | -13.36 |
| transformer_43_legacy | conv_embed | weight | +5.39 | -4.48 | +29.04 | +17.37 |
| transformer_43_legacy | conv_embed | both | +4.05 | +2.79 | -11.77 | -10.68 |
| transformer_43_legacy | mha.q_proj | activation | -0.45 | +0.90 | -0.08 | +0.15 |
| transformer_43_legacy | mha.q_proj | weight | -1.10 | -0.32 | +0.54 | +0.37 |
| transformer_43_legacy | mha.q_proj | both | -0.76 | +0.26 | +0.41 | +0.41 |
| transformer_43_legacy | mha.k_proj | activation | -0.98 | +0.26 | -2.00 | -1.66 |
| transformer_43_legacy | mha.k_proj | weight | +1.23 | -1.58 | +3.36 | +2.32 |
| transformer_43_legacy | mha.k_proj | both | +0.20 | -1.84 | +1.62 | +0.87 |
| transformer_43_legacy | mha.v_proj | activation | +0.74 | -0.11 | +0.57 | +0.45 |
| transformer_43_legacy | mha.v_proj | weight | -3.32 | -1.42 | -5.69 | -5.35 |
| transformer_43_legacy | mha.v_proj | both | +0.22 | -0.68 | -0.26 | -0.39 |
| transformer_43_legacy | mha.out_proj | activation | +0.26 | +0.05 | +0.47 | +0.41 |
| transformer_43_legacy | mha.out_proj | weight | -0.06 | +3.27 | -5.33 | -4.09 |
| transformer_43_legacy | mha.out_proj | both | +0.39 | +3.74 | -5.37 | -4.03 |
| transformer_43_legacy | ffn.0 | activation | +0.09 | -0.05 | +0.47 | +0.38 |
| transformer_43_legacy | ffn.0 | weight | -0.04 | -1.26 | +2.58 | +1.79 |
| transformer_43_legacy | ffn.0 | both | -0.16 | -1.26 | +2.70 | +1.88 |
| transformer_43_legacy | ffn.2 | activation | -0.04 | -0.05 | -0.32 | -0.28 |
| transformer_43_legacy | ffn.2 | weight | -0.07 | -0.11 | +0.64 | +0.51 |
| transformer_43_legacy | ffn.2 | both | -0.14 | -0.11 | +0.08 | +0.04 |
| transformer_43_legacy | rr_proj | activation | -0.43 | +0.05 | -0.11 | -0.08 |
| transformer_43_legacy | rr_proj | weight | -0.68 | -0.16 | -0.07 | -0.10 |
| transformer_43_legacy | rr_proj | both | -0.84 | -0.11 | -0.16 | -0.16 |
| transformer_43_legacy | classifier | activation | +0.56 | +7.11 | -4.21 | -2.28 |
| transformer_43_legacy | classifier | weight | +0.73 | +1.37 | +3.56 | +3.29 |
| transformer_43_legacy | classifier | both | +0.70 | +7.38 | -3.47 | -1.53 |
| transformer_44_legacy | conv_embed | activation | +4.04 | +50.16 | -23.23 | +43.17 |
| transformer_44_legacy | conv_embed | weight | -2.98 | +0.84 | -6.26 | +1.01 |
| transformer_44_legacy | conv_embed | both | +5.80 | +57.11 | -26.71 | +45.09 |
| transformer_44_legacy | mha.q_proj | activation | -0.51 | -0.11 | -0.70 | -0.18 |
| transformer_44_legacy | mha.q_proj | weight | -0.30 | +4.64 | -6.97 | +6.31 |
| transformer_44_legacy | mha.q_proj | both | -0.88 | +4.16 | -4.26 | +5.82 |
| transformer_44_legacy | mha.k_proj | activation | -7.06 | -4.00 | -16.97 | -6.67 |
| transformer_44_legacy | mha.k_proj | weight | +1.40 | +9.43 | -7.69 | +12.46 |
| transformer_44_legacy | mha.k_proj | both | -3.31 | +10.12 | -20.70 | +11.90 |
| transformer_44_legacy | mha.v_proj | activation | +0.22 | +1.42 | -1.41 | +2.06 |
| transformer_44_legacy | mha.v_proj | weight | -2.02 | +2.00 | -7.85 | +2.61 |
| transformer_44_legacy | mha.v_proj | both | -3.27 | +1.53 | -10.38 | +1.81 |
| transformer_44_legacy | mha.out_proj | activation | +0.94 | -1.26 | -1.49 | -1.98 |
| transformer_44_legacy | mha.out_proj | weight | +1.70 | -0.90 | +1.52 | -1.32 |
| transformer_44_legacy | mha.out_proj | both | +2.52 | -1.00 | +1.49 | -1.48 |
| transformer_44_legacy | ffn.0 | activation | -0.41 | -1.16 | +0.35 | -1.76 |
| transformer_44_legacy | ffn.0 | weight | -1.49 | -0.11 | -3.59 | -0.28 |
| transformer_44_legacy | ffn.0 | both | -0.90 | -0.05 | -2.62 | -0.17 |
| transformer_44_legacy | ffn.2 | activation | -0.77 | -0.26 | -1.75 | -0.46 |
| transformer_44_legacy | ffn.2 | weight | +0.06 | +0.11 | -0.30 | +0.15 |
| transformer_44_legacy | ffn.2 | both | -0.13 | -0.37 | -2.12 | -0.63 |
| transformer_44_legacy | rr_proj | activation | +1.52 | -0.74 | +0.47 | -1.11 |
| transformer_44_legacy | rr_proj | weight | -0.48 | -0.90 | +0.07 | -1.36 |
| transformer_44_legacy | rr_proj | both | +2.02 | -0.90 | +0.43 | -1.35 |
| transformer_44_legacy | classifier | activation | -0.53 | +7.64 | -2.77 | +10.59 |
| transformer_44_legacy | classifier | weight | +1.43 | +5.74 | +1.25 | +8.32 |
| transformer_44_legacy | classifier | both | +2.29 | +11.01 | -0.01 | +15.12 |
| transformer_46_legacy | conv_embed | activation | +11.47 | +25.55 | +12.60 | +18.02 |
| transformer_46_legacy | conv_embed | weight | +8.02 | +23.18 | +7.70 | +13.93 |
| transformer_46_legacy | conv_embed | both | +10.60 | +25.82 | +8.48 | +15.36 |
| transformer_46_legacy | mha.q_proj | activation | +0.13 | +0.53 | +0.79 | +0.67 |
| transformer_46_legacy | mha.q_proj | weight | -0.54 | +0.84 | +0.11 | +0.44 |
| transformer_46_legacy | mha.q_proj | both | -0.28 | +1.53 | +0.35 | +0.88 |
| transformer_46_legacy | mha.k_proj | activation | +0.20 | +1.37 | -0.99 | +0.05 |
| transformer_46_legacy | mha.k_proj | weight | +2.43 | -0.74 | +5.33 | +2.36 |
| transformer_46_legacy | mha.k_proj | both | +1.14 | -1.79 | +0.76 | -0.44 |
| transformer_46_legacy | mha.v_proj | activation | +1.43 | -0.47 | +5.92 | +2.78 |
| transformer_46_legacy | mha.v_proj | weight | +1.10 | +0.84 | -0.66 | +0.01 |
| transformer_46_legacy | mha.v_proj | both | -0.76 | +2.85 | -4.11 | -1.24 |
| transformer_46_legacy | mha.out_proj | activation | -0.50 | -0.74 | -0.18 | -0.43 |
| transformer_46_legacy | mha.out_proj | weight | +1.42 | +5.58 | -0.56 | +2.05 |
| transformer_46_legacy | mha.out_proj | both | +1.28 | +5.85 | -0.98 | +1.89 |
| transformer_46_legacy | ffn.0 | activation | -1.41 | -0.58 | -1.75 | -1.23 |
| transformer_46_legacy | ffn.0 | weight | -0.28 | +0.53 | -0.90 | -0.27 |
| transformer_46_legacy | ffn.0 | both | -0.98 | +0.05 | -0.81 | -0.42 |
| transformer_46_legacy | ffn.2 | activation | +0.29 | -2.05 | +1.94 | +0.03 |
| transformer_46_legacy | ffn.2 | weight | +0.91 | -3.85 | +7.38 | +1.56 |
| transformer_46_legacy | ffn.2 | both | +1.78 | -5.16 | +10.07 | +1.85 |
| transformer_46_legacy | rr_proj | activation | +0.79 | +2.37 | +1.79 | +2.06 |
| transformer_46_legacy | rr_proj | weight | +1.55 | -0.05 | +1.69 | +0.88 |
| transformer_46_legacy | rr_proj | both | +0.62 | +1.63 | +1.59 | +1.62 |
| transformer_46_legacy | classifier | activation | +2.00 | +22.23 | +20.18 | +21.16 |
| transformer_46_legacy | classifier | weight | +1.11 | +12.33 | -2.22 | +3.38 |
| transformer_46_legacy | classifier | both | +1.93 | +30.98 | +18.69 | +23.96 |

## Clipping and new zeroing

Outside-range counts x outside [qmin·S,qmax·S]. Rounded overflow counts round(x/S) outside [qmin,qmax], the values that actually require clamping. Merely using an end code is not clipping. Unsigned zero is an end code and may reflect natural ReLU sparsity. New zeroing counts x≠0 rounded to zero; the conditional rates below divide by nonzero input elements, excluding natural zeros. Relative error energy is summed MSE / summed prequantization energy.

![N/V new-zeroing differences](class_zeroing_differences.png)

Heatmap values are V minus N rates in percentage points, per training seed. A negative value means N has more new zeroing; it does not establish that V classification is more robust. Class-specific decisions can react differently to similar or smaller distortions.

| Case | Site | Scale S | V actual overflow % | N actual overflow % | V newly zeroed / nonzero % | N newly zeroed / nonzero % |
|---|---|---:|---:|---:|---:|---:|
| cnn_42_legacy | stage1.0 | 1.34075 | 0.000 | 0.000 | 65.043 | 77.024 |
| cnn_42_legacy | stage2.0 | 1.54053 | 0.000 | 0.000 | 59.881 | 61.870 |
| cnn_42_legacy | stage3.0 | 1.47369 | 0.015 | 0.009 | 29.224 | 24.845 |
| cnn_42_legacy | rr_fc.0 | 0.369256 | 0.013 | 0.045 | 21.908 | 16.299 |
| cnn_42_legacy | classifier.0 | 0.652061 | 9.808 | 8.769 | 7.412 | 7.986 |
| cnn_42_legacy | classifier.3 | 0.837965 | 10.453 | 9.685 | 5.058 | 2.463 |
| transformer_42_legacy | conv_embed | 0.76381 | 0.000 | 0.000 | 57.947 | 62.016 |
| transformer_42_legacy | mha.q_proj | 0.386604 | 0.000 | 0.000 | 11.353 | 11.683 |
| transformer_42_legacy | mha.k_proj | 0.402633 | 0.000 | 0.000 | 13.553 | 13.023 |
| transformer_42_legacy | mha.v_proj | 0.318296 | 0.000 | 0.000 | 18.861 | 16.493 |
| transformer_42_legacy | mha.out_proj | 0.243205 | 0.000 | 0.000 | 33.190 | 29.236 |
| transformer_42_legacy | ffn.0 | 0.475897 | 0.000 | 0.000 | 22.980 | 21.565 |
| transformer_42_legacy | ffn.2 | 0.648198 | 0.000 | 0.000 | 23.994 | 19.839 |
| transformer_42_legacy | rr_proj | 0.327789 | 0.079 | 0.749 | 28.003 | 60.260 |
| transformer_42_legacy | classifier | 0.67234 | 0.000 | 0.000 | 6.375 | 1.215 |
| transformer_45_legacy | conv_embed | 0.884833 | 0.000 | 0.000 | 80.667 | 83.873 |
| transformer_45_legacy | mha.q_proj | 0.785493 | 0.000 | 0.000 | 22.706 | 24.751 |
| transformer_45_legacy | mha.k_proj | 0.560246 | 0.000 | 0.000 | 18.178 | 19.625 |
| transformer_45_legacy | mha.v_proj | 0.469558 | 0.001 | 0.000 | 18.471 | 18.009 |
| transformer_45_legacy | mha.out_proj | 0.292019 | 0.195 | 0.038 | 25.996 | 24.888 |
| transformer_45_legacy | ffn.0 | 0.532359 | 0.000 | 0.000 | 22.683 | 22.715 |
| transformer_45_legacy | ffn.2 | 0.651947 | 1.099 | 1.370 | 14.831 | 14.755 |
| transformer_45_legacy | rr_proj | 0.328433 | 0.000 | 0.714 | 8.483 | 59.578 |
| transformer_45_legacy | classifier | 1.44623 | 0.000 | 0.000 | 25.364 | 43.928 |
| tcn_45_selected_ptq | stem.0 | 0.658517 | 0.008 | 0.278 | 44.469 | 57.230 |
| tcn_45_selected_ptq | block1.conv1 | 0.634038 | 1.409 | 0.847 | 25.999 | 28.350 |
| tcn_45_selected_ptq | block1.conv2 | 0.619911 | 1.140 | 0.701 | 16.685 | 16.310 |
| tcn_45_selected_ptq | block2.conv1 | 0.53415 | 0.449 | 0.459 | 20.677 | 22.515 |
| tcn_45_selected_ptq | block2.conv2 | 0.488913 | 0.924 | 0.462 | 15.602 | 17.438 |
| tcn_45_selected_ptq | block3.conv1 | 0.473192 | 0.366 | 0.341 | 22.209 | 23.365 |
| tcn_45_selected_ptq | block3.conv2 | 0.483117 | 1.741 | 1.253 | 13.472 | 14.712 |
| tcn_45_selected_ptq | rr_fc.0 | 0.210732 | 1.291 | 2.125 | 15.562 | 13.461 |
| tcn_45_selected_ptq | classifier.0 | 0.481617 | 3.364 | 1.022 | 5.580 | 5.042 |
| tcn_45_selected_ptq | classifier.3 | 0.733337 | 0.032 | 0.017 | 5.469 | 13.534 |
| tcn_45_qat | stem.0 | 0.658517 | 0.009 | 0.294 | 44.889 | 57.324 |
| tcn_45_qat | block1.conv1 | 0.634038 | 1.660 | 1.088 | 26.290 | 29.825 |
| tcn_45_qat | block1.conv2 | 0.619911 | 1.337 | 0.886 | 14.813 | 12.968 |
| tcn_45_qat | block2.conv1 | 0.53415 | 0.816 | 0.628 | 20.288 | 22.400 |
| tcn_45_qat | block2.conv2 | 0.488913 | 2.037 | 1.438 | 15.984 | 19.848 |
| tcn_45_qat | block3.conv1 | 0.473192 | 0.769 | 0.950 | 19.036 | 20.336 |
| tcn_45_qat | block3.conv2 | 0.483117 | 3.364 | 4.142 | 13.646 | 13.460 |
| tcn_45_qat | rr_fc.0 | 0.210732 | 1.824 | 2.295 | 16.336 | 11.871 |
| tcn_45_qat | classifier.0 | 0.481617 | 4.203 | 1.844 | 6.131 | 7.080 |
| tcn_45_qat | classifier.3 | 0.733337 | 1.317 | 7.547 | 4.658 | 7.552 |
| transformer_43_legacy | conv_embed | 0.588141 | 0.000 | 0.000 | 39.769 | 36.981 |
| transformer_43_legacy | mha.q_proj | 0.471909 | 0.000 | 0.000 | 10.257 | 8.271 |
| transformer_43_legacy | mha.k_proj | 0.545778 | 0.000 | 0.000 | 22.249 | 24.957 |
| transformer_43_legacy | mha.v_proj | 0.388005 | 0.017 | 0.000 | 20.206 | 21.046 |
| transformer_43_legacy | mha.out_proj | 0.172941 | 0.000 | 0.000 | 23.020 | 23.067 |
| transformer_43_legacy | ffn.0 | 0.416082 | 0.000 | 0.000 | 23.232 | 23.115 |
| transformer_43_legacy | ffn.2 | 0.444356 | 0.000 | 0.000 | 17.482 | 16.858 |
| transformer_43_legacy | rr_proj | 0.268869 | 0.079 | 0.646 | 33.930 | 57.963 |
| transformer_43_legacy | classifier | 0.775358 | 0.000 | 0.000 | 22.192 | 15.846 |
| transformer_44_legacy | conv_embed | 0.696595 | 0.000 | 0.000 | 66.885 | 72.438 |
| transformer_44_legacy | mha.q_proj | 0.773785 | 0.000 | 0.000 | 16.969 | 16.510 |
| transformer_44_legacy | mha.k_proj | 0.969415 | 0.000 | 0.000 | 21.549 | 26.262 |
| transformer_44_legacy | mha.v_proj | 0.451725 | 0.000 | 0.000 | 15.615 | 15.767 |
| transformer_44_legacy | mha.out_proj | 0.334482 | 0.000 | 0.000 | 26.739 | 25.710 |
| transformer_44_legacy | ffn.0 | 0.793446 | 0.000 | 0.000 | 26.886 | 26.385 |
| transformer_44_legacy | ffn.2 | 2.03198 | 0.000 | 0.000 | 40.270 | 40.548 |
| transformer_44_legacy | rr_proj | 0.569988 | 0.000 | 0.572 | 8.351 | 58.915 |
| transformer_44_legacy | classifier | 1.90933 | 0.000 | 0.001 | 31.254 | 17.700 |
| transformer_46_legacy | conv_embed | 0.811758 | 0.000 | 0.000 | 68.977 | 73.798 |
| transformer_46_legacy | mha.q_proj | 0.727412 | 0.000 | 0.000 | 26.800 | 28.184 |
| transformer_46_legacy | mha.k_proj | 0.622584 | 0.000 | 0.000 | 21.861 | 23.213 |
| transformer_46_legacy | mha.v_proj | 0.489737 | 0.000 | 0.000 | 20.977 | 20.236 |
| transformer_46_legacy | mha.out_proj | 0.29738 | 0.000 | 0.000 | 31.129 | 25.827 |
| transformer_46_legacy | ffn.0 | 0.808168 | 0.000 | 0.000 | 25.666 | 23.124 |
| transformer_46_legacy | ffn.2 | 1.69615 | 0.001 | 0.003 | 34.912 | 32.924 |
| transformer_46_legacy | rr_proj | 0.55951 | 0.105 | 0.206 | 9.172 | 63.049 |
| transformer_46_legacy | classifier | 1.74746 | 0.000 | 0.000 | 18.493 | 22.114 |

## Standardized beat shape and RR

beat_metadata.npz retains max absolute input, peak-to-peak range, mean/max absolute first difference, and normalized pre/post RR per beat, together with class/record/subject IDs. Because the existing waveform inputs are per-beat z-scored, these are standardized shape proxies, not physiological voltage or raw R-peak amplitude. RR values are the existing clipped, per-record-median-normalized features.

feature_correlations.json records every within-class N/V Pearson coefficient between these six features and four per-beat layer quantities (actual overflow, conditional new zeroing, relative error energy, max absolute activation / bound), separately on validation/test and actual-quantized/FP32-shadow streams. Coefficients for constant variables are undefined. Zero-energy or wholly zero inputs have zero relative distortion for this descriptive correlation calculation. These exploratory associations do not establish physiological causation; no thresholds or final models are selected from them.

## Scope and verification

- Every baseline reproduces the earlier hard predictions on validation and test. Observer logits match the original evaluator exactly on the same-device calibration preflight. Mutation contexts are verified to restore the complete calibration baseline exactly after all interventions. All saved scores, predictions, five-class metrics, N/V/error-group layer summaries, array hashes, source hashes, and original/selected checkpoint references were audited.
- All 31 unit tests passed, including analytic separation of end-code occupancy, actual clamping and new zeroing; unsigned ReLU zeros; saved-model observer equality for all three architectures/variants; and restoration of the original weights/quantizers even when an intervention raises an exception.
- One Transformer46 legacy test beat has different probabilities versus the earlier T4/software environment, while all class predictions remain identical and AP changes by only about 0.000006 percentage points. An independent current-device run of the original evaluator produces bit-exact observer logits. The verification-only protocol amendment preserves the first 42 conditions without changing any model, statistic, intervention, or outcome computation. See device_reproduction_check.json, provenance/, and verification.json.
- Quantized-stream statistics include upstream quantization effects. FP32-shadow statistics apply the same proposed grids to an unquantized shadow stream without introducing quantization upstream. Comparing correct/missed groups across streams does not hold group membership fixed; class-wide N/V comparisons use the same beats.
- The global factorial controls apply to all five seeds for all conditions. Single-site interventions cover every legacy Transformer seed, CNN42 legacy, and TCN45 selected PTQ/QAT. The uniform Transformer extension was declared separately after inspecting AP/recall disagreement; it is an exploratory extension, not a new untouched confirmation. A large effect at one site establishes sensitivity under the frozen conditions, not a universal architectural theorem or a uniquely identified physiological mechanism. Effects may interact, and AP recovery does not imply identical recovery in sensitivity, precision, or F1.
- One original subject split and calibration draw remain fixed. Sample SD across original checkpoints does not quantify patient, split, calibration, or method-selection uncertainty. Existing FP32 weaknesses and original training-recipe differences remain inherited. No raw data, original checkpoint, quantizer-selection result, training script, or manuscript was replaced.

## Artifacts and reproduction

runs/*.npz contain per-beat statistics for both streams plus logits/predictions/probabilities for every baseline and restoration; runs/*.json contain full class metrics, N/V/error-group rates, placement/scale definitions, provenance and reproduction checks. layer_class_statistics.csv provides a flat export; summary.json provides five-seed summaries. All completed conditions are saved atomically and can be resumed.

Run reviews/prepare_quantization_mechanisms.py, then src/quantization_mechanisms.py on CUDA, then reviews/extend_transformer_mechanisms.py, then reviews/summarize_quantization_mechanisms.py. Inputs are the persistent hash-verified data/revision_qat_inputs/pilot_data.npz; original models, selected policies and QAT checkpoints come from the preceding completed studies. This is inference and analysis only.
