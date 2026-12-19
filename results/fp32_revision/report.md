# FP32 baseline revision study — Reviewer 6, comment 1

This is a completed development-only recipe selection followed by five-seed training and evaluation on the existing test set. Metrics are percentages; ± is sample SD across training seeds, not patient confidence intervals.

**Outcome: this attempt does not resolve Reviewer 6's weak-baseline concern.** CNN accuracy improves modestly, while TCN and Transformer mean accuracy decreases. All three mean accuracies remain below the 81.06% always-N baseline. Mean ventricular average precision improves, especially for TCN, but S classification remains weak. Do not promote these candidates as consistently strong five-class baselines or replace the paper's results on that basis.

## FP32 comparison

| Architecture | Protocol | Accuracy | Five-class Macro-F1 | V sensitivity | V precision | V average precision |
|---|---|---:|---:|---:|---:|---:|
| CNN | Original | 69.29 ± 3.36 | 26.92 ± 0.81 | 80.98 ± 7.22 | 33.40 ± 2.96 | 70.53 ± 6.53 |
| CNN | Revised | 71.17 ± 5.87 | 28.78 ± 2.46 | 78.94 ± 3.53 | 43.62 ± 15.44 | 73.40 ± 7.20 |
| TCN | Original | 71.82 ± 5.23 | 26.66 ± 2.00 | 87.51 ± 8.11 | 32.29 ± 5.53 | 68.94 ± 1.69 |
| TCN | Revised | 67.79 ± 4.15 | 27.45 ± 1.81 | 83.91 ± 7.35 | 40.99 ± 15.49 | 77.24 ± 4.62 |
| Transformer | Original | 77.69 ± 5.10 | 29.06 ± 3.39 | 73.90 ± 5.73 | 44.73 ± 12.37 | 71.80 ± 6.50 |
| Transformer | Revised | 75.45 ± 8.25 | 31.91 ± 8.55 | 77.83 ± 6.92 | 45.23 ± 10.45 | 73.04 ± 5.56 |

Always-N accuracy is 81.06%, and five-class Macro-F1 is 17.91% on these same test beats. The reviewer's majority-baseline claim is incorrect for Macro-F1; original FP32 mean accuracy is below this comparator.

## Selection on development data

The revised split exchanges records 109 and 200 between training and validation. Test records remain unchanged. Revised training has 71,004 beats from 31 records (30 subjects); validation has 10,451 beats from four records (four subjects). Training and validation both contain raw L annotations after this change. No test subject was moved into training.

Two recipes were fixed before pilot training. Reference uses Adam, lr 0.002, 15 epochs. Regularized uses AdamW, lr 0.0005, matrix weight decay 0.01, 20 epochs, training-only RR masking at probability 0.25, and waveform Gaussian noise with SD 0.02. Architectures and parameter counts are unchanged. Both use recomputed clipped square-root inverse-frequency class weights and consistently aggregated weighted cross-entropy.

Every checkpoint and recipe was selected by validation five-class Macro-F1, with Class-V average precision and weighted validation loss as successive tie-breakers. Q is absent from validation, so its F1 contribution to that selection metric is zero. Settings were selected separately per architecture on pilot seed 42 and then fixed for seeds 42–46; pilot seed 42 is reused in the final five-seed summary.

| Architecture | Recipe | Pilot selected epoch | Validation Macro-F1 | Validation V AP | Selected recipe |
|---|---|---:|---:|---:|---|
| CNN | reference | 14 | 46.20 | 96.92 | Yes |
| CNN | regularized | 9 | 45.22 | 98.88 | No |
| TCN | reference | 4 | 46.66 | 97.78 | Yes |
| TCN | regularized | 12 | 44.11 | 98.05 | No |
| Transformer | reference | 11 | 46.23 | 96.44 | Yes |
| Transformer | regularized | 8 | 42.13 | 95.03 | No |

Both checkpoint rules were retained from each pilot training trajectory. The table below compares their validation results without inspecting test performance:

| Architecture | Recipe | Best-loss epoch | Best-loss checkpoint Macro-F1 | Best-Macro-F1 epoch | Best Macro-F1 |
|---|---|---:|---:|---:|---:|
| CNN | reference | 3 | 45.88 | 14 | 46.20 |
| CNN | regularized | 1 | 39.64 | 9 | 45.22 |
| TCN | reference | 1 | 45.76 | 4 | 46.66 |
| TCN | regularized | 1 | 38.77 | 12 | 44.11 |
| Transformer | reference | 1 | 36.78 | 11 | 46.23 |
| Transformer | regularized | 1 | 31.62 | 8 | 42.13 |

The selected-recipe learning curves below show all five seeds. Dots mark the validation-Macro-F1-selected checkpoints. Q is absent from validation and contributes zero to its fixed five-class Macro-F1.

![Validation curves for all revised FP32 models](validation_curves.png)

## All-class results

| Architecture | S sensitivity | S F1 | F sensitivity | F F1 | Q sensitivity | Q F1 |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 3.22 ± 1.91 | 5.31 ± 2.90 | 13.12 ± 7.13 | 1.28 ± 1.10 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| TCN | 0.68 ± 0.30 | 1.20 ± 0.53 | 32.50 ± 16.92 | 1.87 ± 1.98 | 10.00 ± 22.36 | 0.23 ± 0.51 |
| Transformer | 0.58 ± 0.31 | 0.97 ± 0.54 | 15.62 ± 11.27 | 3.34 ± 3.84 | 10.00 ± 22.36 | 13.33 ± 29.81 |

The Transformer Macro-F1 increase needs particular care: seed 44 correctly classifies one of the two Q beats and has Q F1 of 66.67%, whereas the other four seeds have Q F1 of zero. That single seed's Q contribution adds 2.67 percentage points to the five-seed mean five-class Macro-F1, accounting for most of the increase from 29.06% to 31.91%. The score increase is not evidence of broadly improved S/F/Q generalization.

## Quantization paired with the revised baselines

The existing per-tensor symmetric max PTQ procedure was rerun from every selected FP32 checkpoint after all training completed. Calibration uses the same 500 uniformly sampled revised-training beats for every seed (sampling seed 42). This is not an improved-quantizer experiment and does not resolve Reviewer 6, comment 2. QAT and external evaluations have not been regenerated for these revised checkpoints.

| Architecture | Precision | Accuracy | Macro-F1 | V sensitivity | V precision | V AP |
|---|---|---:|---:|---:|---:|---:|
| CNN | FP32 | 71.17 ± 5.87 | 28.78 ± 2.46 | 78.94 ± 3.53 | 43.62 ± 15.44 | 73.40 ± 7.20 |
| CNN | W8A8 | 71.07 ± 5.40 | 28.40 ± 2.74 | 78.06 ± 4.42 | 45.38 ± 17.85 | 73.43 ± 6.83 |
| CNN | W4A8 | 66.05 ± 19.62 | 28.54 ± 4.76 | 66.71 ± 10.15 | 54.57 ± 22.51 | 71.39 ± 3.58 |
| CNN | W4A4 | 6.78 ± 1.94 | 10.08 ± 3.76 | 64.71 ± 20.80 | 52.12 ± 28.62 | 54.25 ± 21.69 |
| TCN | FP32 | 67.79 ± 4.15 | 27.45 ± 1.81 | 83.91 ± 7.35 | 40.99 ± 15.49 | 77.24 ± 4.62 |
| TCN | W8A8 | 67.62 ± 4.24 | 27.34 ± 1.80 | 83.61 ± 7.63 | 41.47 ± 16.76 | 77.71 ± 4.60 |
| TCN | W4A8 | 61.84 ± 9.47 | 26.38 ± 3.42 | 79.85 ± 19.10 | 43.18 ± 15.52 | 76.91 ± 9.25 |
| TCN | W4A4 | 42.82 ± 32.84 | 18.73 ± 12.59 | 77.81 ± 26.69 | 32.50 ± 23.28 | 67.41 ± 7.96 |
| Transformer | FP32 | 75.45 ± 8.25 | 31.91 ± 8.55 | 77.83 ± 6.92 | 45.23 ± 10.45 | 73.04 ± 5.56 |
| Transformer | W8A8 | 75.40 ± 8.05 | 31.81 ± 8.56 | 77.85 ± 7.05 | 44.69 ± 10.17 | 72.98 ± 5.46 |
| Transformer | W4A8 | 77.90 ± 4.78 | 28.95 ± 1.92 | 69.11 ± 18.44 | 55.85 ± 27.87 | 74.03 ± 6.91 |
| Transformer | W4A4 | 78.15 ± 4.34 | 27.69 ± 2.17 | 50.47 ± 23.90 | 48.51 ± 14.96 | 56.83 ± 6.93 |

## Interpretation and limits

- Revised settings were chosen using development data. The existing test set was inspected in earlier work and the investigation that motivated this revision; this is not a newly untouched holdout. No settings were retuned after this evaluation.
- Split coverage, selection rule, and potentially optimization/regularization differ from the original protocol. Their combined comparison does not isolate a single causal improvement. Regularization is a package of changes, not a factorial ablation.
- Five seeds estimate training variability on one revised split. They do not estimate split-selection uncertainty or patient-level uncertainty. A larger split/seed study remains outside this experiment.
- Only 32 F beats and two Q beats are in the test set. Report all-class weaknesses, even when aggregate accuracy improves. Do not claim that every architecture or metric improved unless the table supports it.
- Original manuscript tables, original checkpoints, and original experimental results have been preserved. Integrating a revised protocol into the paper requires reconciling its methods, tables, figures, QAT, external results, and any dependent firmware artifacts. This report alone is not a completed camera-ready revision.

## Next experiment

Do not adopt this attempt as the baseline-quality fix. A follow-up should use multiple subject-grouped development folds for model selection and include trained waveform-only and RR-only controls to investigate feature dependence. These are proposed follow-up studies, not established remedies. Freeze the next protocol before evaluation and retain this negative result. The user's compute preference is to use Kaggle or Google Colab CLI for subsequent long training jobs; this completed experiment was explicitly authorized to finish locally.

## Reproduce and verify

Run `.venv/bin/python -B src/fp32_revision.py all --jobs 3`, then `.venv/bin/python -B reviews/summarize_fp32_revision.py`. Completed runs are verified and reused. Individual stages are `prepare`, `pilot`, `select`, `final`, and `evaluate`.

The frozen `protocol.json`, `selection.json`, `runs/`, `logs/`, and `evaluation.json` retain source/data/checkpoint hashes, class counts, complete validation curves, both Macro-F1-selected and minimum-loss checkpoints, and per-seed FP32/PTQ confusion matrices. Tests check that development preparation cannot read test arrays and that weighted validation loss is invariant to batching.
