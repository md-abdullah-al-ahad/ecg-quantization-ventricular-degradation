# External evaluation of W4A4 mitigation

The CNN (unsigned MSE), TCN (signed MSE), and Tiny Transformer (signed 99th percentile) use the existing MIT-BIH calibration ranges and validation-selected policies. Matched QAT uses the previously selected inference exports, including epoch zero where selected. All four arms use identical external beats. INCART and SVDB previously served as external evaluation sets for the original seed-42 audit. The external pass performed no fitting, calibration, policy selection, or checkpoint selection.

All 120 score sets were verified from the retained Class-V scores and five-class predictions. All 60 conditions first reproduced the saved MIT-BIH hard predictions exactly. For the original W4A4 Transformer at seed 46, the MIT-BIH scores matched the previous local-GPU scores exactly, including the one score difference from the original T4 run. The 12 external seed-42 FP32 and original W4A4 confusion matrices match the earlier CPU audit. The largest AP difference from that audit is 0.122 percentage points. Numerical agreement checks and input hashes are in `evaluation.json`. The original seed-42 external precision audit is retained in `../cross_dataset_evaluation.json`.

External inference used NVIDIA GeForce RTX 3050 Ti Laptop GPU with batches of 1024. The MIT-BIH reference check used batches of 256.

Values are percentages, mean ± sample SD across paired seeds 42–46. The SD describes training-seed variability. Class-V AP is average precision from the ventricular softmax score.

## INCART

Class support in N/S/V/F/Q order is 153,542 / 1,990 / 20,000 / 219 / 6.

| Model | Arm | V AP | V sensitivity | V precision | V F1 | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| CNN | FP32 | 90.95 ± 3.94 | 88.59 ± 5.29 | 73.58 ± 4.72 | 80.16 ± 1.16 | 86.50 ± 4.18 | 43.33 ± 2.01 |
| CNN | Original W4A4 PTQ | 81.78 ± 8.25 | 95.59 ± 4.30 | 27.33 ± 15.43 | 40.52 ± 17.80 | 51.44 ± 30.18 | 20.94 ± 9.79 |
| CNN | Stronger W4A4 PTQ | 92.09 ± 1.57 | 84.70 ± 6.44 | 79.40 ± 8.43 | 81.49 ± 3.00 | 89.05 ± 4.17 | 43.44 ± 1.31 |
| CNN | Matched W4A4 QAT | 92.38 ± 1.41 | 84.71 ± 1.82 | 79.87 ± 3.73 | 82.16 ± 1.78 | 92.09 ± 1.62 | 44.57 ± 2.23 |
| TCN | FP32 | 88.10 ± 4.69 | 89.80 ± 6.19 | 64.01 ± 10.09 | 74.11 ± 6.17 | 89.86 ± 2.61 | 43.54 ± 3.23 |
| TCN | Original W4A4 PTQ | 84.91 ± 7.92 | 74.39 ± 28.75 | 58.30 ± 32.27 | 54.53 ± 17.35 | 79.79 ± 16.80 | 32.66 ± 6.34 |
| TCN | Stronger W4A4 PTQ | 86.99 ± 9.41 | 80.89 ± 11.25 | 72.83 ± 18.70 | 74.30 ± 5.95 | 91.67 ± 3.12 | 41.45 ± 1.63 |
| TCN | Matched W4A4 QAT | 90.93 ± 0.69 | 83.83 ± 7.52 | 73.61 ± 11.96 | 77.39 ± 5.11 | 92.54 ± 2.11 | 43.16 ± 2.50 |
| Tiny Transformer | FP32 | 85.87 ± 7.15 | 82.40 ± 4.53 | 70.76 ± 8.75 | 75.76 ± 4.50 | 90.51 ± 1.94 | 39.30 ± 4.93 |
| Tiny Transformer | Original W4A4 PTQ | 63.67 ± 33.35 | 34.17 ± 41.12 | 53.99 ± 42.00 | 34.55 ± 37.85 | 85.39 ± 6.90 | 28.29 ± 9.51 |
| Tiny Transformer | Stronger W4A4 PTQ | 85.47 ± 8.61 | 71.90 ± 20.58 | 76.70 ± 7.99 | 72.17 ± 12.92 | 92.42 ± 1.34 | 39.29 ± 7.06 |
| Tiny Transformer | Matched W4A4 QAT | 85.09 ± 8.90 | 72.62 ± 21.01 | 75.73 ± 11.78 | 71.62 ± 13.29 | 91.98 ± 1.85 | 38.98 ± 7.65 |

Paired changes in percentage points (mean ± sample SD).

| Model | Comparison | V AP | V sensitivity | V precision | V F1 |
|---|---|---:|---:|---:|---:|
| CNN | Original W4A4 PTQ − FP32 | -9.17 ± 11.17 | 7.00 ± 8.21 | -46.25 ± 16.95 | -39.64 ± 17.63 |
| CNN | Stronger W4A4 PTQ − FP32 | 1.14 ± 3.04 | -3.90 ± 3.52 | 5.82 ± 5.91 | 1.33 ± 2.75 |
| CNN | Stronger W4A4 PTQ − Original W4A4 PTQ | 10.32 ± 8.45 | -10.90 ± 8.56 | 52.07 ± 17.92 | 40.97 ± 16.58 |
| CNN | Matched W4A4 QAT − FP32 | 1.43 ± 2.64 | -3.89 ± 4.81 | 6.29 ± 8.10 | 2.00 ± 2.43 |
| CNN | Matched W4A4 QAT − Original W4A4 PTQ | 10.61 ± 9.17 | -10.88 ± 4.63 | 52.54 ± 17.05 | 41.64 ± 18.17 |
| CNN | Matched W4A4 QAT − Stronger W4A4 PTQ | 0.29 ± 1.19 | 0.01 ± 4.98 | 0.47 ± 10.76 | 0.67 ± 4.26 |
| TCN | Original W4A4 PTQ − FP32 | -3.19 ± 6.64 | -15.41 ± 25.17 | -5.71 ± 25.14 | -19.59 ± 15.58 |
| TCN | Stronger W4A4 PTQ − FP32 | -1.11 ± 6.97 | -8.92 ± 8.49 | 8.82 ± 10.86 | 0.19 ± 5.08 |
| TCN | Stronger W4A4 PTQ − Original W4A4 PTQ | 2.08 ± 12.01 | 6.50 ± 18.30 | 14.53 ± 26.92 | 19.77 ± 20.19 |
| TCN | Matched W4A4 QAT − FP32 | 2.84 ± 4.39 | -5.98 ± 9.13 | 9.61 ± 5.26 | 3.27 ± 3.91 |
| TCN | Matched W4A4 QAT − Original W4A4 PTQ | 6.03 ± 8.17 | 9.43 ± 24.07 | 15.31 ± 24.54 | 22.86 ± 16.75 |
| TCN | Matched W4A4 QAT − Stronger W4A4 PTQ | 3.95 ± 9.06 | 2.94 ± 7.19 | 0.78 ± 14.29 | 3.09 ± 5.88 |
| Tiny Transformer | Original W4A4 PTQ − FP32 | -22.20 ± 28.91 | -48.23 ± 39.11 | -16.77 ± 36.86 | -41.21 ± 37.98 |
| Tiny Transformer | Stronger W4A4 PTQ − FP32 | -0.40 ± 2.72 | -10.49 ± 16.67 | 5.95 ± 8.90 | -3.59 ± 11.69 |
| Tiny Transformer | Stronger W4A4 PTQ − Original W4A4 PTQ | 21.80 ± 29.50 | 37.74 ± 33.76 | 22.71 ± 44.15 | 37.62 ± 36.42 |
| Tiny Transformer | Matched W4A4 QAT − FP32 | -0.78 ± 2.78 | -9.77 ± 16.89 | 4.97 ± 5.86 | -4.14 ± 10.79 |
| Tiny Transformer | Matched W4A4 QAT − Original W4A4 PTQ | 21.42 ± 29.99 | 38.46 ± 35.36 | 21.74 ± 40.84 | 37.07 ± 36.23 |
| Tiny Transformer | Matched W4A4 QAT − Stronger W4A4 PTQ | -0.38 ± 3.26 | 0.72 ± 2.54 | -0.98 ± 9.88 | -0.55 ± 5.25 |

## SVDB

Class support in N/S/V/F/Q order is 162,194 / 12,194 / 9,937 / 23 / 79.

| Model | Arm | V AP | V sensitivity | V precision | V F1 | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| CNN | FP32 | 70.98 ± 6.77 | 88.78 ± 4.35 | 28.75 ± 5.23 | 43.11 ± 5.38 | 69.74 ± 3.89 | 30.90 ± 1.61 |
| CNN | Original W4A4 PTQ | 57.78 ± 3.17 | 94.83 ± 6.26 | 9.27 ± 4.09 | 16.63 ± 6.61 | 32.15 ± 26.57 | 11.81 ± 7.78 |
| CNN | Stronger W4A4 PTQ | 73.24 ± 3.00 | 85.55 ± 5.85 | 35.94 ± 7.91 | 49.96 ± 7.40 | 77.90 ± 4.76 | 34.12 ± 2.56 |
| CNN | Matched W4A4 QAT | 73.24 ± 3.09 | 85.98 ± 3.59 | 34.75 ± 9.13 | 48.78 ± 8.24 | 81.32 ± 3.26 | 35.24 ± 1.25 |
| TCN | FP32 | 70.53 ± 5.88 | 89.00 ± 5.37 | 25.11 ± 5.61 | 38.76 ± 6.46 | 78.78 ± 4.60 | 31.75 ± 2.99 |
| TCN | Original W4A4 PTQ | 60.86 ± 7.60 | 77.17 ± 22.56 | 33.46 ± 27.22 | 37.69 ± 20.06 | 71.90 ± 21.80 | 28.70 ± 8.10 |
| TCN | Stronger W4A4 PTQ | 70.55 ± 9.77 | 80.46 ± 12.94 | 43.14 ± 25.81 | 50.58 ± 17.19 | 84.34 ± 7.23 | 34.39 ± 4.64 |
| TCN | Matched W4A4 QAT | 72.82 ± 2.00 | 82.31 ± 9.22 | 34.74 ± 13.15 | 47.02 ± 9.78 | 84.31 ± 4.02 | 33.77 ± 2.42 |
| Tiny Transformer | FP32 | 54.59 ± 15.82 | 84.68 ± 2.96 | 21.01 ± 2.59 | 33.58 ± 3.38 | 71.75 ± 6.29 | 26.94 ± 3.27 |
| Tiny Transformer | Original W4A4 PTQ | 38.83 ± 22.45 | 39.09 ± 29.88 | 29.50 ± 28.52 | 27.23 ± 15.81 | 78.33 ± 8.81 | 27.80 ± 6.29 |
| Tiny Transformer | Stronger W4A4 PTQ | 53.25 ± 13.72 | 76.30 ± 13.52 | 22.67 ± 3.85 | 34.29 ± 2.20 | 76.97 ± 4.67 | 27.21 ± 2.75 |
| Tiny Transformer | Matched W4A4 QAT | 53.35 ± 15.07 | 77.22 ± 13.87 | 23.01 ± 4.22 | 34.76 ± 3.30 | 77.27 ± 4.56 | 27.56 ± 3.08 |

Paired changes in percentage points (mean ± sample SD).

| Model | Comparison | V AP | V sensitivity | V precision | V F1 |
|---|---|---:|---:|---:|---:|
| CNN | Original W4A4 PTQ − FP32 | -13.19 ± 8.89 | 6.04 ± 9.24 | -19.47 ± 8.63 | -26.47 ± 11.21 |
| CNN | Stronger W4A4 PTQ − FP32 | 2.26 ± 4.27 | -3.23 ± 3.81 | 7.20 ± 5.95 | 6.85 ± 5.40 |
| CNN | Stronger W4A4 PTQ − Original W4A4 PTQ | 15.46 ± 5.19 | -9.28 ± 10.04 | 26.67 ± 10.82 | 33.33 ± 12.43 |
| CNN | Matched W4A4 QAT − FP32 | 2.26 ± 4.68 | -2.80 ± 4.62 | 6.00 ± 9.21 | 5.67 ± 7.86 |
| CNN | Matched W4A4 QAT − Original W4A4 PTQ | 15.46 ± 5.98 | -8.84 ± 9.04 | 25.47 ± 12.46 | 32.15 ± 13.99 |
| CNN | Matched W4A4 QAT − Stronger W4A4 PTQ | 0.00 ± 1.70 | 0.43 ± 4.44 | -1.20 ± 6.43 | -1.18 ± 5.56 |
| TCN | Original W4A4 PTQ − FP32 | -9.68 ± 2.93 | -11.83 ± 19.18 | 8.35 ± 22.85 | -1.07 ± 15.25 |
| TCN | Stronger W4A4 PTQ − FP32 | 0.02 ± 7.71 | -8.55 ± 9.46 | 18.03 ± 20.89 | 11.83 ± 12.15 |
| TCN | Stronger W4A4 PTQ − Original W4A4 PTQ | 9.69 ± 8.01 | 3.28 ± 10.86 | 9.68 ± 20.81 | 12.89 ± 17.64 |
| TCN | Matched W4A4 QAT − FP32 | 2.29 ± 5.56 | -6.69 ± 8.69 | 9.64 ± 10.27 | 8.26 ± 6.12 |
| TCN | Matched W4A4 QAT − Original W4A4 PTQ | 11.97 ± 6.69 | 5.14 ± 16.19 | 1.28 ± 16.61 | 9.33 ± 12.83 |
| TCN | Matched W4A4 QAT − Stronger W4A4 PTQ | 2.27 ± 9.46 | 1.86 ± 7.54 | -8.39 ± 23.04 | -3.56 ± 14.45 |
| Tiny Transformer | Original W4A4 PTQ − FP32 | -15.76 ± 18.33 | -45.59 ± 28.96 | 8.49 ± 27.45 | -6.35 ± 13.28 |
| Tiny Transformer | Stronger W4A4 PTQ − FP32 | -1.35 ± 2.56 | -8.38 ± 11.17 | 1.66 ± 4.51 | 0.70 ± 3.66 |
| Tiny Transformer | Stronger W4A4 PTQ − Original W4A4 PTQ | 14.42 ± 19.23 | 37.21 ± 22.40 | -6.83 ± 29.73 | 7.06 ± 16.49 |
| Tiny Transformer | Matched W4A4 QAT − FP32 | -1.24 ± 2.24 | -7.46 ± 11.28 | 2.00 ± 3.91 | 1.18 ± 2.67 |
| Tiny Transformer | Matched W4A4 QAT − Original W4A4 PTQ | 14.52 ± 18.77 | 38.13 ± 23.67 | -6.49 ± 29.40 | 7.53 ± 15.11 |
| Tiny Transformer | Matched W4A4 QAT − Stronger W4A4 PTQ | 0.10 ± 3.00 | 0.92 ± 2.31 | 0.34 ± 1.81 | 0.47 ± 2.12 |

## Reproduction

Run `.venv/bin/python -u reviews/evaluate_external_mitigation.py` with the preprocessed cohorts and the saved PTQ and matched-QAT artifacts. Then run `.venv/bin/python reviews/summarize_external_mitigation.py` to verify predictions and regenerate this report and Table V. The score archives are stored locally under `data/revision_external_inference/`. This evaluation covers the four frozen arms. The equal-budget FP32 fine-tuning control and mechanism interventions remain specific to MIT-BIH.
