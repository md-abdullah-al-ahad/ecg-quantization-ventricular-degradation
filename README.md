# Quantized ECG TinyML: Ventricular-Beat Degradation Under Low-Bit Quantization

This repository provides the reproducible code, pretrained checkpoints, C99 firmware parity harness, and compact numerical artifacts for studying minority-class (AAMI Class V, ventricular ectopic beat) degradation under decoupled weight-activation quantization (`W8A8`, `W4A8`, `W4A4`) in three microcontroller-scale ECG classifiers: a 1D CNN (11,957 parameters), a Temporal Convolutional Network (12,517 parameters), and a Tiny Transformer (6,643 parameters). All models are evaluated on a subject-disjoint MIT-BIH Arrhythmia Database split across five training seeds (seeds 42–46) and validated externally on the St. Petersburg INCART and MIT-BIH Supraventricular Arrhythmia (SVDB) cohorts (460,829 beats across 197 recordings in total), covering original per-tensor max PTQ, validation-selected stronger PTQ (per-channel weights + MSE / percentile / unsigned-ReLU activation calibration), matched five-epoch W4A4 QAT against an equal-budget FP32 control, and per-layer activation rounding / single-site precision restoration diagnostics.

---

## Repository Structure

```text
├── checkpoints/              # Pretrained 5-seed FP32 checkpoints (15 files) + FP32 ablation (36 files)
├── figures/                  # Main benchmark figure(s) (e.g., fig_disaggregation_fallacy.png)
├── firmware/cortex_m/        # Zero-malloc C99 FP32 CNN runtime, host parity harness, ARM Makefile & exported headers
├── results/                  # Compact JSON metrics, Markdown reports, summary PNGs, and matched-QAT checkpoints
├── scripts/                  # Experiment runners, evidence aggregators, and report summarizers
├── src/                      # Core Python modules (data loaders, models, PTQ/QAT, mechanisms, visualization)
├── tests/                    # Pytest unit and provenance test suite (9 test modules)
├── LICENSE                   # MIT License (code only; datasets are governed by PhysioNet licenses)
└── requirements.txt          # Minimal pinned direct Python dependencies
```

### Contents of `results/`

| Path | Description |
| :--- | :--- |
| `training_seed_uncertainty.json` | Five-seed MIT-BIH FP32, `W8A8`, `W4A8`, and original `W4A4` PTQ results (mean and sample SD). |
| `quantization_precision_audit.json` | Seed-42 BatchNorm-folded decoupled PTQ audit comparing primary random calibration (`stratified` key) against the Class-N-only calibration stress test. |
| `*_fp32*_results.json` | Per-seed FP32 training and evaluation records for CNN, TCN, and Tiny Transformer (seeds 42–46). |
| `dataset_accounting.json` | Recording, subject, and beat counts across MIT-BIH, INCART, and SVDB. |
| `fp32_false_v_audit.json` | Held-out MIT-BIH FP32 false-V breakdown by recording and raw beat annotation (`L`/`R` bundle branch block analysis). |
| `ptq_confirmation/` | Validation-selected stronger W4A4 PTQ protocol, policy selection (`selection.json`), test evaluation (`evaluation.json`), summary PNG, and report. |
| `matched_qat/` | Five-epoch matched W4A4 QAT vs. equal-budget FP32 fine-tuning control (`evaluation.json`, `report.md`, PNG, and `fits/*/*/{best,inference}.pth`). |
| `quantization_mechanisms/` | Per-layer activation clipping/zeroing statistics and single-site precision restoration summaries (`summary.json`, `prediction_transitions.json`, `runs/*.json`, `transformer_seed_extension/*.json`, PNGs, `report.md`). |
| `external_mitigation/` | Five-seed external evaluation of frozen FP32, original W4A4 PTQ, stronger W4A4 PTQ, and matched W4A4 QAT on INCART and SVDB (`evaluation.json`, `report.md`). |
| `fp32_revision/` | Development-only FP32 training-recipe ablation (`evaluation.json`, `selection.json`, per-run records, `validation_curves.png`, `report.md`). |
| `firmware_verification_results.json`, `firmware_arm_build.json`, `cortex_m_hardware_benchmark.json` | C99 FP32 CNN host parity record (1,000 beats), ARM Cortex-M4 static SRAM cross-compilation record (12.11 KB), and analytical hardware estimates. |

*Note on calibration key naming:* Internal JSON keys named `stratified` or `*_PTQ_Stratified` denote a fixed calibration sample of 500 training beats drawn uniformly without replacement using seed 42 (not class-stratified sampling). Large regenerable `.npz` score archives are excluded from git (`results/**/*.npz` in `.gitignore`) and recreated automatically when re-running the corresponding stages.

---

## Environment Setup

Tested with **Python 3.12**. Create a clean virtual environment and install pinned direct dependencies from `requirements.txt`.

**CPU-only setup** (sufficient for unit tests, plotting, firmware verification, and smaller audits):
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**CUDA GPU setup** (recommended for full matched QAT, layer mechanisms, and external cohort inference; replace `cu130` with your matching CUDA wheel tag if needed):
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Optional C/embedded toolchains:
- `gcc` and `make` for the C99 host parity test (`make -C firmware/cortex_m test_suite`)
- `arm-none-eabi-gcc` for ARM Cortex-M4 cross-compilation (`make -C firmware/cortex_m`)

---

## Datasets (PhysioNet)

**Datasets are not redistributed in this repository.** MIT-BIH (`mitdb`), St. Petersburg INCART (`incartdb`), and MIT-BIH Supraventricular Arrhythmia (`svdb`) are downloaded directly from PhysioNet and remain subject to their respective PhysioNet data licenses (e.g., Open Data Commons Attribution License v1.0 / PhysioNet terms of use).

Download and preprocess all three cohorts into `data/` (gitignored):
```bash
# 1. MIT-BIH Arrhythmia Database (44 non-paced records; 31 train / 4 val / 9 test subject-disjoint split)
python src/data_loader.py

# 2. St. Petersburg INCART (75 records, resampled 257 -> 360 Hz) & SVDB (78 records, resampled 128 -> 360 Hz)
python src/download_incart.py
python src/download_svdb.py
python src/preprocess_external.py
```

---

## Reproducing the Results

*Release verification note:* The shipped Stage B–D artifacts (`results/ptq_confirmation/`, `results/matched_qat/`, `results/quantization_mechanisms/`, and `results/external_mitigation/`) come directly from the original GPU experiment runs. Release verification in a fresh Python 3.12 CPU virtual environment re-ran only the unit test suite (`pytest`), C99 firmware host parity check, and Fig. 1 regeneration from saved JSONs; full Stage B–D GPU runs were not re-executed during release packaging.

### Quick Verification (No Dataset Download Required)
Run the unit test suite and regenerate Fig. 1 directly from the saved result JSONs:
```bash
pytest
python src/visualize.py
```

### Stage A: FP32 Baselines and Original Decoupled PTQ (`W8A8`, `W4A8`, `W4A4`)
Requires `data/mitbih_processed.npz`. Uses the saved 5-seed FP32 checkpoints in `checkpoints/` (or trains missing seeds with `--train-missing`):
```bash
python src/training_seed_audit.py --seeds 42,43,44,45,46
python src/quantize_eval.py --precision-audit
python src/visualize.py
```
- Optional baseline false-V breakdown:
  ```bash
  python scripts/investigate_fp32_baselines.py
  python scripts/audit_fp32_false_v.py
  ```

### Stage B: Stronger W4A4 PTQ Calibration and Matched W4A4 QAT
1. **Stronger W4A4 PTQ** (per-channel weights + max, percentiles 99/99.5/99.9/99.99, MSE, and CNN unsigned-after-ReLU):
   ```bash
   python scripts/prepare_ptq_confirmation.py
   python src/ptq_confirmation.py --data data/revision_qat_inputs/pilot_data.npz \
     --protocol results/ptq_confirmation/protocol.json \
     --output results/ptq_confirmation
   python scripts/summarize_ptq_confirmation.py
   ```
2. **Matched 5-Epoch W4A4 QAT vs. Equal-Budget FP32 Fine-Tuning Control**:
   ```bash
   python scripts/prepare_matched_qat_local.py
   python scripts/run_matched_qat_local.py
   python scripts/summarize_matched_qat.py
   ```

### Stage C: Layer Rounding Diagnostics and Single-Site Precision Restorations
```bash
python scripts/prepare_quantization_mechanisms.py
python src/quantization_mechanisms.py
python scripts/extend_transformer_mechanisms.py
python scripts/summarize_quantization_mechanisms.py
python scripts/build_evidence_tables.py
```
`scripts/build_evidence_tables.py` writes `results/evidence/evidence.json` and `figures/fig_transformer_embedding.png` (pass `--latex` to also generate `.tex` row snippets).

### Stage D: External Evaluation on INCART and SVDB
Requires `data/incart_processed.npz` and `data/svdb_processed.npz`:
```bash
python scripts/evaluate_external_mitigation.py
python scripts/summarize_external_mitigation.py
```
Because large MIT-BIH `.npz` score caches are excluded from git, `scripts/evaluate_external_mitigation.py` prints a clear warning and skips the optional MIT-BIH `.npz` SHA-256 cross-check when those caches are absent. Pass `--strict` after running Stages B and C to require and verify all `.npz` reference hashes.

### Stage E: Optional FP32 Training-Recipe Ablation
```bash
python src/fp32_revision.py all --jobs 3
python scripts/summarize_fp32_revision.py
```

### Stage F: C99 Firmware Host Parity & ARM Cortex-M4 Cross-Compilation
Requires `data/mitbih_processed.npz` to regenerate the 1,000-beat binary test fixture:
```bash
python src/export_firmware_test_data.py
make -C firmware/cortex_m test_suite

# Optional ARM Cortex-M4 cross-compilation (requires arm-none-eabi-gcc)
make -C firmware/cortex_m
```
To regenerate serialized INT8/INT4 weight headers and payload manifests (for payload-size accounting; not executed by the FP32 C runtime):
```bash
python src/export_c_model.py
python src/cortex_m_profiler.py
```

---

## Expected Outputs

### 1. Five-Seed MIT-BIH Decoupled PTQ Audit (`results/training_seed_uncertainty.json`)
Percent, mean ± sample SD across seeds 42–46 (19,190 held-out test beats across 9 subjects):

| Architecture | Precision | Accuracy (%) | Macro-F1 (%) | V Se (%) | V PPV (%) | V AP (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1D CNN** (11,957 params) | FP32 | 69.29 ± 3.36 | 26.92 ± 0.81 | 80.98 ± 7.22 | 33.40 ± 2.96 | 70.53 ± 6.53 |
| | W8A8 | 70.05 ± 3.28 | 27.15 ± 0.74 | 80.61 ± 7.17 | 34.15 ± 3.22 | 70.57 ± 6.66 |
| | W4A8 | 61.54 ± 22.31 | 24.50 ± 5.49 | 84.59 ± 10.44 | 34.74 ± 9.78 | 70.80 ± 4.88 |
| | Original W4A4 | 33.06 ± 29.24 | 12.22 ± 10.31 | 93.89 ± 9.47 | 15.75 ± 8.57 | 55.34 ± 8.91 |
| **TCN** (12,517 params) | FP32 | 71.82 ± 5.23 | 26.66 ± 2.00 | 87.51 ± 8.11 | 32.29 ± 5.53 | 68.94 ± 1.69 |
| | W8A8 | 71.95 ± 5.26 | 26.67 ± 2.00 | 87.42 ± 8.45 | 32.58 ± 5.77 | 69.08 ± 1.65 |
| | W4A8 | 74.86 ± 10.04 | 28.50 ± 4.19 | 75.89 ± 17.84 | 39.21 ± 14.54 | 62.03 ± 10.03 |
| | Original W4A4 | 67.43 ± 22.56 | 26.22 ± 8.76 | 80.42 ± 22.22 | 41.34 ± 26.96 | 69.97 ± 7.21 |
| **Tiny Transformer** (6,643 params) | FP32 | 77.69 ± 5.10 | 29.06 ± 3.39 | 73.90 ± 5.73 | 44.73 ± 12.37 | 71.80 ± 6.50 |
| | W8A8 | 78.01 ± 4.70 | 29.11 ± 3.23 | 73.39 ± 5.62 | 44.80 ± 11.69 | 71.77 ± 6.58 |
| | W4A8 | 79.03 ± 8.85 | 30.11 ± 4.57 | 66.33 ± 14.14 | 64.04 ± 29.65 | 72.30 ± 6.17 |
| | Original W4A4 | 74.29 ± 7.53 | 24.82 ± 3.94 | 30.63 ± 28.75 | 39.71 ± 34.75 | 51.22 ± 22.49 |

### 2. Stronger W4A4 PTQ and Matched W4A4 QAT (`results/matched_qat/evaluation.json`, `results/external_mitigation/evaluation.json`)
Five-seed mean ± sample SD Class-V AP (%):

| Model | Selected W4A4 PTQ Policy | MIT-BIH Original W4A4 | MIT-BIH Stronger PTQ | MIT-BIH Matched QAT | INCART Stronger PTQ / QAT | SVDB Stronger PTQ / QAT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1D CNN** | Unsigned MSE (post-ReLU) | 55.41 ± 8.88 | 72.19 ± 3.61 | 74.99 ± 3.96 | 92.09 ± 1.57 / 92.38 ± 1.41 | 73.24 ± 3.00 / 73.24 ± 3.09 |
| **TCN** | Signed MSE | 69.93 ± 7.29 | 69.02 ± 14.83 | 72.90 ± 2.59 | 86.99 ± 9.41 / 90.93 ± 0.69 | 70.55 ± 9.77 / 72.82 ± 2.00 |
| **Tiny Transformer** | Signed 99th percentile | 51.18 ± 22.43 | 68.37 ± 6.04 | 69.13 ± 7.03 | 85.47 ± 8.61 / 85.09 ± 8.90 | 53.25 ± 13.72 / 53.35 ± 15.07 |

### 3. Firmware Parity and Figures
- `make -C firmware/cortex_m test_suite`: verifies all 15 intermediate activations on Beat 0 (max abs error `2.86e-6`) and 1,000/1,000 prediction parity against PyTorch FP32 (max logit error `2.30e-6`).
- `make -C firmware/cortex_m`: static SRAM (`data + bss`) = `12,108` bytes (`12.11 KB`).
- `python src/visualize.py`: regenerates `figures/fig_disaggregation_fallacy.png`.

---

## Methodological Scope

- **Offline retrospective preprocessing:** Dual median filtering, zero-phase Butterworth filtering (`filtfilt`), post-RR intervals, and per-record median RR normalization use non-causal information. Online real-time deployment requires causal filtering and one-sided RR buffers.
- **Simulated low-bit quantization:** All low-bit PTQ/QAT evaluations use floating-point fake quantization. The bare-metal C99 runtime validates FP32 CNN parity and cross-compiled static SRAM; integer-only on-device execution remains outside the validated scope.

---

## Citation

If you use this code or experimental benchmark in your work, please cite:

```bibtex
@inproceedings{quantized_ecg_tinyml_placeholder,
  title     = {Characterizing Ventricular-Beat Degradation Under Decoupled Weight--Activation Quantization in Tiny ECG Models},
  author    = {Authors to be added upon publication},
  booktitle = {Proceedings to be added upon publication},
  year      = {2026},
  note      = {Citation details to be updated after paper decision}
}
```

---

## License

The source code in this repository is released under the [MIT License](LICENSE). The ECG benchmark datasets (MIT-BIH Arrhythmia Database, St. Petersburg INCART 12-lead Arrhythmia Database, and MIT-BIH Supraventricular Arrhythmia Database) are not distributed here and are governed by their respective PhysioNet licenses.
