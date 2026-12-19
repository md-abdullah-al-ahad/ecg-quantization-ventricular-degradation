# Stronger W4A4 PTQ: five-seed, three-architecture follow-up

Completed on Colab Tesla T4 using 15 original FP32 checkpoints, 125 validation evaluations, and 75 prespecified test evaluations. Each architecture uses a shared policy selected by mean validation performance across seeds 42–46 before any test arrays were requested. This follows previously inspected pilots and is not a new untouched benchmark.

## Primary test summary

Values are percentages, mean ± sample SD across five training checkpoints. V AP is average precision, as in the paper. The selected column uses the best overall validation policy, including the CNN-only unsigned candidate.

| Architecture | Validation-selected policy | FP32 V AP | Legacy W4A4 V AP | Selected W4A4 V AP |
|---|---|---:|---:|---:|
| cnn | unsigned_mse | 70.53 ± 6.53 | 55.41 ± 8.88 | 72.19 ± 3.61 |
| tcn | mse | 68.94 ± 1.69 | 69.93 ± 7.29 | 69.02 ± 14.83 |
| transformer | percentile_99 | 71.80 ± 6.50 | 51.18 ± 22.43 | 68.37 ± 6.04 |

![Paired Class-V AP for original checkpoints](paired_class_v_ap.png)

Thin lines connect the same seed's FP32, legacy W4A4, and validation-selected W4A4 results. Black markers show mean ± sample SD, not confidence intervals.

## Validation selection

Max, 99/99.5/99.9/99.99 percentiles, and the existing 81-threshold MSE search are calibrated without labels on the same 500 training beats. Five-seed mean validation V AP selects the architecture-wide policy; ties use mean V F1, then Macro-F1, then frozen policy order. Unsigned MSE is offered only for the CNN and retains its signed-derived upper bounds. Transformer GELU and TCN shared-ReLU/residual branches are not naively made unsigned.

| Architecture | Policy | Mean validation V AP | Sample SD | Selected signed | Selected overall |
|---|---|---:|---:|---|---|
| cnn | max | 24.72 | 13.93 |  |  |
| cnn | percentile_99 | 58.82 | 13.69 | Yes |  |
| cnn | percentile_99_5 | 52.89 | 17.69 |  |  |
| cnn | percentile_99_9 | 49.62 | 10.99 |  |  |
| cnn | percentile_99_99 | 44.32 | 7.91 |  |  |
| cnn | mse | 58.72 | 13.39 |  |  |
| cnn | unsigned_mse | 73.39 | 11.55 |  | Yes |
| tcn | max | 43.29 | 29.40 |  |  |
| tcn | percentile_99 | 72.70 | 2.94 |  |  |
| tcn | percentile_99_5 | 65.35 | 7.54 |  |  |
| tcn | percentile_99_9 | 57.03 | 11.56 |  |  |
| tcn | percentile_99_99 | 47.41 | 18.33 |  |  |
| tcn | mse | 73.51 | 6.70 | Yes | Yes |
| transformer | max | 26.13 | 9.43 |  |  |
| transformer | percentile_99 | 45.86 | 12.61 | Yes | Yes |
| transformer | percentile_99_5 | 45.06 | 7.60 |  |  |
| transformer | percentile_99_9 | 34.14 | 18.15 |  |  |
| transformer | percentile_99_99 | 23.14 | 12.80 |  |  |
| transformer | mse | 41.97 | 15.70 |  |  |

## All prespecified test controls

`legacy_tensor_max` is the original per-tensor-weight/max-activation W4A4 procedure. All other quantized arms use per-output-channel W4 weights. `max`, `mse`, and percentile labels describe signed activation range rules at the original Conv1d/Linear outputs. `unsigned_mse` moves five CNN hidden hooks after ReLU with 0..15 codes and frozen signed-MSE-derived positive bounds; final logits remain signed.

| Architecture | Arm | Accuracy | Macro-F1 | V sensitivity | V precision | V F1 | V AP |
|---|---|---:|---:|---:|---:|---:|---:|
| cnn | FP32 | 69.29 ± 3.36 | 26.92 ± 0.81 | 80.98 ± 7.22 | 33.40 ± 2.96 | 47.06 ± 1.99 | 70.53 ± 6.53 |
| cnn | legacy_tensor_max | 33.06 ± 29.24 | 12.22 ± 10.31 | 93.89 ± 9.47 | 15.75 ± 8.57 | 26.15 ± 11.74 | 55.41 ± 8.88 |
| cnn | max | 40.65 ± 30.48 | 14.97 ± 10.07 | 90.82 ± 11.30 | 18.46 ± 9.73 | 29.31 ± 11.69 | 53.94 ± 17.69 |
| cnn | mse | 72.79 ± 17.22 | 27.71 ± 5.35 | 71.04 ± 16.08 | 48.01 ± 21.89 | 52.49 ± 12.72 | 69.29 ± 5.37 |
| cnn | percentile_99 | 74.55 ± 14.42 | 28.49 ± 4.57 | 70.64 ± 15.83 | 49.83 ± 21.08 | 53.96 ± 11.82 | 68.92 ± 6.70 |
| cnn | unsigned_mse | 74.65 ± 6.84 | 29.22 ± 1.47 | 77.14 ± 7.89 | 43.40 ± 8.32 | 54.68 ± 5.76 | 72.19 ± 3.61 |
| tcn | FP32 | 71.82 ± 5.23 | 26.66 ± 2.00 | 87.51 ± 8.11 | 32.29 ± 5.53 | 46.67 ± 4.60 | 68.94 ± 1.69 |
| tcn | legacy_tensor_max | 67.43 ± 22.56 | 26.22 ± 8.76 | 80.42 ± 22.22 | 41.34 ± 26.96 | 46.74 ± 19.96 | 69.93 ± 7.29 |
| tcn | max | 58.68 ± 28.91 | 21.63 ± 10.80 | 89.39 ± 15.52 | 33.02 ± 26.98 | 41.39 ± 18.69 | 68.95 ± 14.08 |
| tcn | mse | 78.42 ± 8.79 | 29.05 ± 3.50 | 79.65 ± 17.25 | 49.86 ± 22.73 | 56.23 ± 11.20 | 69.02 ± 14.83 |
| transformer | FP32 | 77.69 ± 5.10 | 29.06 ± 3.39 | 73.90 ± 5.73 | 44.73 ± 12.37 | 55.00 ± 10.94 | 71.80 ± 6.50 |
| transformer | legacy_tensor_max | 74.29 ± 7.53 | 24.82 ± 3.94 | 30.63 ± 28.75 | 39.71 ± 34.75 | 28.06 ± 19.55 | 51.18 ± 22.43 |
| transformer | max | 73.90 ± 13.61 | 26.62 ± 5.55 | 41.29 ± 34.42 | 38.34 ± 25.55 | 36.43 ± 27.06 | 52.48 ± 24.44 |
| transformer | mse | 76.69 ± 8.38 | 28.19 ± 3.82 | 71.15 ± 11.29 | 45.71 ± 17.73 | 52.75 ± 10.97 | 70.34 ± 6.90 |
| transformer | percentile_99 | 78.26 ± 8.27 | 28.52 ± 3.51 | 67.86 ± 10.82 | 49.08 ± 15.69 | 54.51 ± 11.05 | 68.37 ± 6.04 |

## Paired changes from FP32

These are per-seed selected-PTQ minus FP32 differences, summarized across the same five checkpoints. They are not independent-group differences or patient-level confidence intervals.

| Architecture | V AP change (pp) | V F1 change (pp) | V sensitivity change (pp) | V precision change (pp) |
|---|---:|---:|---:|---:|
| cnn | 1.66 ± 3.59 | 7.63 ± 3.79 | -3.84 ± 4.13 | 10.00 ± 5.50 |
| tcn | 0.08 ± 13.92 | 9.56 ± 11.33 | -7.86 ± 12.05 | 17.57 ± 20.20 |
| transformer | -3.43 ± 2.94 | -0.49 ± 5.61 | -6.04 ± 10.04 | 4.35 ± 13.34 |

## Per-seed ranking results

| Architecture | Seed | FP32 V AP | Legacy V AP | Selected V AP | Selected minus FP32 (pp) |
|---|---:|---:|---:|---:|---:|
| cnn | 42 | 72.14 | 55.74 | 71.34 | -0.81 |
| cnn | 43 | 79.94 | 46.03 | 78.07 | -1.88 |
| cnn | 44 | 68.91 | 61.98 | 72.73 | +3.82 |
| cnn | 45 | 69.85 | 47.14 | 70.21 | +0.36 |
| cnn | 46 | 61.80 | 66.17 | 68.62 | +6.82 |
| tcn | 42 | 68.27 | 64.75 | 77.43 | +9.16 |
| tcn | 43 | 68.55 | 61.22 | 77.63 | +9.08 |
| tcn | 44 | 71.17 | 74.43 | 69.95 | -1.22 |
| tcn | 45 | 66.75 | 69.85 | 43.12 | -23.63 |
| tcn | 46 | 69.99 | 79.40 | 77.00 | +7.01 |
| transformer | 42 | 61.88 | 26.61 | 60.83 | -1.05 |
| transformer | 43 | 71.89 | 66.12 | 64.45 | -7.44 |
| transformer | 44 | 78.84 | 70.07 | 73.29 | -5.55 |
| transformer | 45 | 70.26 | 26.72 | 67.90 | -2.36 |
| transformer | 46 | 76.14 | 66.38 | 75.39 | -0.75 |

## Findings and limits

- Modern PTQ configuration materially changes the observed failure. CNN and Transformer selected recipes largely recover their mean ventricular ranking/F1 compared with the legacy procedure. This supports quantizer-specific failure-and-mitigation claims, not inevitable failure of all four-bit quantization.
- TCN mean selected V AP stays near FP32, but its variability is large. Seed 45 falls from FP32 AP 66.75% to selected-MSE AP 43.12%, even though its legacy AP is 69.85%. A similar mean does not establish reliable behavior for individual training seeds.
- A single pilot did not predict every five-seed outcome. In particular, per-channel max scaling alone does not consistently recover the CNN across seeds; the range rule also matters.
- The validation-selected Transformer policy is percentile 99. MSE has a higher test mean in this dataset, but is not substituted after inspecting test results. The selected CNN signed policy is percentile 99, while the selected overall CNN policy is unsigned MSE; both signed and overall comparisons are retained.
- These are five original pretrained checkpoints on one subject split and one calibration draw, conditional on architecture-wide validation selection. SD describes variation across those checkpoints, not selection, patient, split, or calibration uncertainty. Existing FP32 weaknesses and historical training/checkpoint limitations remain; no new uniform FP32 training experiment was performed.
- All FP32 test confusion matrices exactly reproduce the original result files. Legacy hard-label accuracy, Macro-F1, V sensitivity, and V precision also reproduce their CPU references. GPU AP differs slightly from original CPU AP because the retained score outputs are not numerically identical. The primary table compares all conditions on the same GPU; exact deltas are recorded in verification.json.
- Class F/Q support is sparse. Score/label arrays and complete confusion matrices retain all classes; no classes were silently removed from Macro-F1. Candidate availability differs by architecture, so these results do not establish intrinsic architectural superiority.
- No QAT, external-dataset update, W8A8/W4A8 regeneration, integer-kernel execution, latency/energy validation, or manuscript replacement occurred. PTQ/QAT precision boundaries and observer behavior must be aligned before attributing later gains to QAT alone.

## Reproduction and verification

Prepare with `.venv/bin/python -B reviews/prepare_ptq_confirmation.py`. Upload/extract the bundle and run `src/ptq_confirmation.py --data ... --protocol ... --output ...` on a CUDA runtime. Regenerate and audit this report with `.venv/bin/python -B reviews/summarize_ptq_confirmation.py`.

The protocol/source/checkpoint/data hashes, 15-model development records, pre-test selection record, all retained validation/test scores and predictions, evaluation summaries, paired effects, and download checksum are stored here. All 24 repository unit tests passed; a separate synthetic CPU smoke test exercised the complete runner without producing research results. Source/checkpoint hashes and every reported metric were checked from the downloaded artifacts.
