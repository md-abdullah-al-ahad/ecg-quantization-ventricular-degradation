# Matched W4A4 QAT and FP32 fine-tuning: five paired seeds

Completed using CUDA on NVIDIA GeForce RTX 3050 Ti Laptop GPU. All 15 original checkpoints received both five-epoch arms (30 fits, 150 training epochs). Best validation checkpoints include epoch zero. All selections were saved before test arrays were requested. This is a follow-up on previously inspected data, not a new untouched benchmark.

## Primary test results

Class-V AP is average precision. Values are percentages, mean ± sample SD across paired seeds 42–46.

| Architecture | Original FP32 | Selected PTQ W4A4 | FP32 fine-tuning | Matched QAT W4A4 |
|---|---:|---:|---:|---:|
| cnn | 70.53 ± 6.53 | 72.19 ± 3.61 | 71.55 ± 5.93 | 74.99 ± 3.96 |
| tcn | 68.94 ± 1.69 | 69.02 ± 14.83 | 68.96 ± 1.69 | 72.90 ± 2.59 |
| transformer | 71.80 ± 6.50 | 68.37 ± 6.04 | 72.12 ± 6.80 | 69.13 ± 7.03 |

![Paired Class-V AP](paired_class_v_ap.png)

Thin lines connect the same seed. Black markers show mean ± sample SD, not confidence intervals.

## Findings

- CNN V AP rises from selected PTQ 72.19±3.61% to QAT 74.99±3.96%; four seeds improve on test and one retains epoch zero. The equal-budget FP32 control reaches 71.55±5.93%. These are conditional five-seed observations, not significance or clinical-performance claims.
- TCN V AP rises from 69.02±14.83% to 72.90±2.59%. Seed 45 recovers from 43.12% to 71.75%, while seeds 42 and 43 fall from 77.43/77.63% to 72.81/73.01%. The reduced dispersion and higher mean do not imply improvement for every seed or metric: mean V F1 falls from 56.23% to 53.93% and precision also falls.
- Transformer V AP increases only slightly, 68.37±6.04% to 69.13±7.03%, and remains below original FP32 71.80±6.50%. Seed 45 loses a little test AP despite validation choosing a trained checkpoint. This recipe does not establish uniform QAT recovery.
- Validation retains epoch zero in five of fifteen QAT conditions (CNN 46; TCN 44/46; Transformer 42/44). Those rows are retained PTQ, not improvements caused by QAT learning. All fits nevertheless completed the declared five epochs.
- FP32 generalization weaknesses, sparse F/Q support, and the need to narrow universal low-bit-failure claims remain. This supplies multi-seed QAT evidence under a matched, frozen-range contract; it does not by itself resolve all review comments.

## Matched experimental contract

- Original subject-disjoint partitions and 15 original paper checkpoints; no new baseline substitution. Both arms start from inference-folded BatchNorm topology, with identical minibatch order and dropout RNG initialization per seed.
- Five epochs, Adam at 2e-4, batch 256; weighted cross entropy uses training-only square-root inverse-frequency weights clipped to [0.5,5]. No optimizer/architecture search, scheduler, or mixed precision.
- Selected PTQ policies: CNN unsigned MSE, TCN signed MSE, Transformer signed 99th percentile. Activation numerical ranges and placement stay fixed throughout QAT. Weight scales recompute per output channel from FP32 shadow weights each forward; only Conv1d/Linear weights and prescribed activation sites use low-bit grids. Other parameters/arithmetic remain FP32.
- CNN hidden activations use post-ReLU [0,15]; final logits and TCN/Transformer sites use [-7,7]. Clipped straight-through gradients pass within each represented interval and vanish outside; scales receive no gradients.
- Best checkpoint uses validation V AP, then V F1, then five-class Macro-F1, with earlier epoch retained on exact ties. Epoch zero is eligible. All 30 fits finish before any new test evaluation. Original FP32 and selected PTQ controls are rerun on the same GPU as QAT and FP32 fine-tuning. Selected policies and numerical ranges remain frozen from the preceding T4 study; comparisons with that study's controls record any GPU/software numerical differences separately.

## Paired changes

Percentage-point differences within the same seed, mean ± sample SD.

| Architecture | Comparison | V AP | V F1 | V sensitivity | V precision |
|---|---|---:|---:|---:|---:|
| cnn | qat_minus_ptq | 2.79 ± 2.06 | 1.93 ± 5.23 | 3.47 ± 5.25 | 1.55 ± 8.62 |
| cnn | qat_minus_fp32_finetune | 3.44 ± 2.06 | 8.86 ± 5.03 | -1.64 ± 2.25 | 11.02 ± 7.11 |
| cnn | fp32_finetune_minus_original | 1.02 ± 2.84 | 0.70 ± 1.84 | 1.28 ± 5.00 | 0.53 ± 2.63 |
| tcn | qat_minus_ptq | 3.88 ± 14.03 | -2.30 ± 10.62 | 0.52 ± 12.57 | -7.66 ± 21.91 |
| tcn | qat_minus_fp32_finetune | 3.94 ± 3.07 | 7.42 ± 7.48 | -7.10 ± 10.98 | 10.03 ± 12.17 |
| tcn | fp32_finetune_minus_original | 0.02 ± 0.04 | -0.16 ± 0.35 | -0.24 ± 0.54 | -0.11 ± 0.25 |
| transformer | qat_minus_ptq | 0.75 ± 1.58 | 0.89 ± 1.86 | -0.04 ± 2.19 | 0.87 ± 3.59 |
| transformer | qat_minus_fp32_finetune | -2.99 ± 3.15 | 0.06 ± 5.15 | -5.79 ± 9.30 | 4.45 ± 12.66 |
| transformer | fp32_finetune_minus_original | 0.31 ± 0.70 | 0.34 ± 0.76 | -0.30 ± 0.66 | 0.77 ± 1.72 |

## Full test metrics

| Architecture | Arm | Accuracy | Macro-F1 | V sensitivity | V precision | V F1 | V AP |
|---|---|---:|---:|---:|---:|---:|---:|
| cnn | FP32 | 69.29 ± 3.36 | 26.92 ± 0.81 | 80.98 ± 7.22 | 33.40 ± 2.96 | 47.06 ± 1.99 | 70.53 ± 6.53 |
| cnn | selected_PTQ | 74.65 ± 6.84 | 29.22 ± 1.47 | 77.14 ± 7.89 | 43.40 ± 8.32 | 54.68 ± 5.76 | 72.19 ± 3.61 |
| cnn | fp32_finetune | 73.39 ± 4.01 | 28.07 ± 1.98 | 82.26 ± 6.31 | 33.93 ± 3.96 | 47.76 ± 2.89 | 71.55 ± 5.93 |
| cnn | qat | 78.55 ± 5.33 | 30.62 ± 2.62 | 80.61 ± 6.43 | 44.95 ± 10.86 | 56.62 ± 7.57 | 74.99 ± 3.96 |
| tcn | FP32 | 71.82 ± 5.23 | 26.66 ± 2.00 | 87.51 ± 8.11 | 32.29 ± 5.53 | 46.67 ± 4.60 | 68.94 ± 1.69 |
| tcn | selected_PTQ | 78.42 ± 8.79 | 29.05 ± 3.50 | 79.65 ± 17.25 | 49.86 ± 22.73 | 56.23 ± 11.20 | 69.02 ± 14.83 |
| tcn | fp32_finetune | 71.68 ± 5.20 | 26.79 ± 2.04 | 87.27 ± 8.10 | 32.18 ± 5.56 | 46.52 ± 4.63 | 68.96 ± 1.69 |
| tcn | qat | 78.57 ± 4.70 | 28.60 ± 1.84 | 80.17 ± 10.37 | 42.20 ± 10.49 | 53.93 ± 6.30 | 72.90 ± 2.59 |
| transformer | FP32 | 77.69 ± 5.10 | 29.06 ± 3.39 | 73.90 ± 5.73 | 44.73 ± 12.37 | 55.00 ± 10.94 | 71.80 ± 6.50 |
| transformer | selected_PTQ | 78.26 ± 8.27 | 28.52 ± 3.51 | 67.86 ± 10.82 | 49.08 ± 15.69 | 54.51 ± 11.05 | 68.37 ± 6.04 |
| transformer | fp32_finetune | 77.87 ± 5.07 | 29.15 ± 3.46 | 73.60 ± 5.89 | 45.50 ± 13.41 | 55.34 ± 11.30 | 72.12 ± 6.80 |
| transformer | qat | 79.38 ± 7.27 | 28.89 ± 3.27 | 67.82 ± 10.02 | 49.95 ± 14.90 | 55.40 ± 10.41 | 69.13 ± 7.03 |

## All seeds and selected epochs

| Architecture | Seed | FP32 AP | PTQ AP | Fine-tuned FP32 AP | QAT AP | FP32 epoch | QAT epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn | 42 | 72.14 | 71.34 | 72.37 | 75.15 | 1 | 1 |
| cnn | 43 | 79.94 | 78.07 | 77.67 | 79.52 | 1 | 1 |
| cnn | 44 | 68.91 | 72.73 | 74.31 | 76.20 | 1 | 5 |
| cnn | 45 | 69.85 | 70.21 | 71.58 | 75.43 | 1 | 4 |
| cnn | 46 | 61.80 | 68.62 | 61.80 | 68.62 | 0 | 0 |
| tcn | 42 | 68.27 | 77.43 | 68.35 | 72.81 | 1 | 1 |
| tcn | 43 | 68.55 | 77.63 | 68.55 | 73.01 | 0 | 1 |
| tcn | 44 | 71.17 | 69.95 | 71.17 | 69.95 | 0 | 0 |
| tcn | 45 | 66.75 | 43.12 | 66.75 | 71.75 | 0 | 4 |
| tcn | 46 | 69.99 | 77.00 | 69.99 | 77.00 | 0 | 0 |
| transformer | 42 | 61.88 | 60.83 | 61.88 | 60.83 | 0 | 0 |
| transformer | 43 | 71.89 | 64.45 | 71.89 | 65.35 | 0 | 1 |
| transformer | 44 | 78.84 | 73.29 | 78.84 | 73.29 | 0 | 0 |
| transformer | 45 | 70.26 | 67.90 | 70.26 | 67.35 | 0 | 2 |
| transformer | 46 | 76.14 | 75.39 | 77.71 | 78.81 | 4 | 4 |

## Validation learning and selection

Every fit completes all five training epochs even when epoch zero wins. A selected epoch zero indicates that this budget/recipe did not improve the validation selection criterion; it must not be reported as recovery caused by QAT learning. Complete per-epoch metrics and correctly aggregated weighted CE are retained in development.json and fits/*/*/history.json.

| Architecture | Seed | Arm | Epoch-0 validation AP | Epoch-5 validation AP | Best validation AP | Best epoch |
|---|---:|---|---:|---:|---:|---:|
| cnn | 42 | fp32_finetune | 61.24 | 80.50 | 82.49 | 1 |
| cnn | 42 | qat | 56.04 | 77.62 | 81.14 | 1 |
| cnn | 43 | fp32_finetune | 62.87 | 75.39 | 78.13 | 1 |
| cnn | 43 | qat | 75.46 | 70.12 | 83.56 | 1 |
| cnn | 44 | fp32_finetune | 80.99 | 87.02 | 87.99 | 1 |
| cnn | 44 | qat | 70.13 | 88.34 | 88.34 | 5 |
| cnn | 45 | fp32_finetune | 84.45 | 83.71 | 86.96 | 1 |
| cnn | 45 | qat | 77.92 | 83.82 | 86.47 | 4 |
| cnn | 46 | fp32_finetune | 90.84 | 86.61 | 90.84 | 0 |
| cnn | 46 | qat | 87.42 | 79.14 | 87.42 | 0 |
| tcn | 42 | fp32_finetune | 82.32 | 86.77 | 89.03 | 1 |
| tcn | 42 | qat | 72.45 | 79.67 | 86.71 | 1 |
| tcn | 43 | fp32_finetune | 90.03 | 83.29 | 90.03 | 0 |
| tcn | 43 | qat | 71.39 | 71.94 | 77.09 | 1 |
| tcn | 44 | fp32_finetune | 84.89 | 75.61 | 84.89 | 0 |
| tcn | 44 | qat | 78.86 | 75.16 | 78.86 | 0 |
| tcn | 45 | fp32_finetune | 87.22 | 76.22 | 87.22 | 0 |
| tcn | 45 | qat | 63.99 | 80.19 | 87.07 | 4 |
| tcn | 46 | fp32_finetune | 88.07 | 81.65 | 88.07 | 0 |
| tcn | 46 | qat | 80.89 | 70.19 | 80.89 | 0 |
| transformer | 42 | fp32_finetune | 62.32 | 49.05 | 62.32 | 0 |
| transformer | 42 | qat | 67.78 | 58.72 | 67.78 | 0 |
| transformer | 43 | fp32_finetune | 44.32 | 20.89 | 44.32 | 0 |
| transformer | 43 | qat | 36.91 | 23.92 | 37.13 | 1 |
| transformer | 44 | fp32_finetune | 48.98 | 37.93 | 48.98 | 0 |
| transformer | 44 | qat | 39.00 | 20.88 | 39.00 | 0 |
| transformer | 45 | fp32_finetune | 55.60 | 51.79 | 55.60 | 0 |
| transformer | 45 | qat | 44.91 | 29.61 | 45.33 | 2 |
| transformer | 46 | fp32_finetune | 66.17 | 65.59 | 71.21 | 4 |
| transformer | 46 | qat | 40.67 | 47.73 | 58.13 | 4 |

## Verification and limits

All 30 selected validation and 60 test score sets were independently recomputed. Original FP32/selected PTQ controls were rerun on the same GPU as training; verification.json retains their numerical/confusion differences from the earlier T4 study. All 15 initial QAT models exactly match PTQ validation logits; all 30 selected trained models exactly match materialized inference test logits. All checkpoint/source/data/selection/score hashes were audited. All 28 unit tests passed, including real-checkpoint gradient/serialization/equivalence checks and a separate synthetic training smoke check.

Two implementation corrections preceded all test evaluation. First, the original FP32 reference remains on CPU while a copy runs on GPU, preserving CPU PTQ folding. Second, activation divisors use PTQ Python-scalar arithmetic and weight quantization uses float64 intermediates rounded back to float32 to match the CPU reference grid. CUDA tensor activation division had crossed a rounding boundary in TCN seed 46. All 15 corrected models must pass exact-weight/full-validation-logit preflight before training. Seeds, training budget, objective, optimizer, policies, numerical activation ranges, and selection criteria did not change. protocol_v1.json, protocol_v2.json, and amendments retain the implementation history.

The first Colab VM was lost before final test evaluation, and its unexported fits could not be recovered. Replacement T4 allocation requests timed out, and Kaggle credentials were unavailable. This completed run uses the available local RTX 3050 Ti GPU and trains all 30 fits from scratch with the corrected implementation; every fit is saved directly to persistent local disk. No fits from the lost VM contribute to these results. The attached-cell/backup driver remains available for future Colab use. See execution_incident.json and runtime.json.

One fixed subject split, one fixed calibration draw, and five paired original checkpoints do not quantify patient, split, or calibration uncertainty. Policies were chosen using these same development seeds; uncertainty is conditional on that choice. Original weak FP32 generalization and historical checkpoint recipe differences remain inherited. F/Q test support is sparse; all five classes remain in Macro-F1 and saved confusion matrices.

This evaluates fixed-range, selected-recipe fake-quantization QAT. It does not reproduce legacy per-tensor/EMA QAT, establish best attainable QAT, demonstrate integer-only deployment, or update external datasets. Epoch selection changes from the legacy validation-loss criterion to validation V AP consistently in both arms. This distinction must accompany any manuscript comparison. Further changes require a separate declared experiment rather than silently replacing these results.

Recreate hash-identical persistent inputs with reviews/prepare_matched_qat_local.py, launch/resume via reviews/run_matched_qat_local.py, and audit the completed outputs with reviews/summarize_matched_qat.py. For Colab, reviews/prepare_matched_qat.py packages the same protocol and inputs; reviews/colab_matched_qat_driver.py keeps its kernel cell active and publishes resumable backups, which reviews/verify_matched_qat_backup.py verifies. Input-bundle manifests and the failed-allocation/VM-loss incident are retained. The local run resumed eleven hash-verified completed fits after an environment restart; the unfinished fit restarted from its original seed/checkpoint, without selecting among retries.
