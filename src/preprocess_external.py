"""
preprocess_external.py - Unified Preprocessing Pipeline for INCART and SVDB

Harmonizes external ECG databases to the exact 360 Hz, 198-sample, Lead II,
AAMI EC57 standard representation expected by the trained TinyML models.

Datasets:
1. St. Petersburg INCART (incartdb): 75 records, 257 Hz -> resampled to 360 Hz (360/257)
2. MIT-BIH Supraventricular Arrhythmia Database (svdb): 78 records, 128 Hz -> resampled to 360 Hz (45/16)

Preprocessing Protocol (Matching Busia et al. IEEE TBCAS 2024 & MIT-BIH):
- Lead II alignment (Lead 'II' for INCART; Lead 0 'ECG1' for SVDB)
- Anti-aliased polyphase resampling to 360 Hz
- Dual median filtering (200ms = 71 samples, 600ms = 215 samples) for baseline wander
- 4th-order zero-phase Butterworth low-pass filter (35 Hz cutoff)
- 198-sample beat window centered on R-peak (-99 to +99 samples)
- Per-beat Z-score normalization
- Pre-RR and Post-RR timing features normalized by running median RR to [-2, 2]
- AAMI EC57 class mapping: N (0), S (1), V (2), F (3), Q (4)
"""

import os
import glob
import argparse
import numpy as np
import scipy.ndimage as ndimage
import scipy.signal as signal
from concurrent.futures import ProcessPoolExecutor, as_completed
import wfdb
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INCART_RAW_DIR = os.path.join(DATA_DIR, "incart")
SVDB_RAW_DIR = os.path.join(DATA_DIR, "svdb")

INCART_PROCESSED = os.path.join(DATA_DIR, "incart_processed.npz")
SVDB_PROCESSED = os.path.join(DATA_DIR, "svdb_processed.npz")

TARGET_FS = 360
WINDOW_SIZE = 198
HALF_WIN = WINDOW_SIZE // 2  # 99 samples

AAMI_MAPPING = {
    # N: Non-ectopic (Normal & Bundle branch blocks)
    'N': 0, 'L': 0, 'R': 0, 'B': 0, 'e': 0, 'j': 0,
    # S: Supraventricular ectopic (SVEB)
    'A': 1, 'a': 1, 'J': 1, 'S': 1, 'n': 1,
    # V: Ventricular ectopic (VEB) - Primary safety-critical target
    'V': 2, 'E': 2, 'r': 2,
    # F: Fusion beat
    'F': 3,
    # Q: Unknown / Paced / Unclassifiable
    '/': 4, 'f': 4, 'u': 4, 'Q': 4
}

CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']


def preprocess_signal(raw_signal: np.ndarray, fs: int = TARGET_FS) -> np.ndarray:
    """
    Dual median filter for baseline wander + 35 Hz low-pass Butterworth filter.
    Window lengths at 360 Hz: 200ms -> 71 samples, 600ms -> 215 samples.
    """
    med1 = ndimage.median_filter(raw_signal, size=71)
    baseline = ndimage.median_filter(med1, size=215)
    detrended = raw_signal - baseline

    nyq = 0.5 * fs
    b, a = signal.butter(4, 35.0 / nyq, btype='low')
    clean = signal.filtfilt(b, a, detrended)
    return clean.astype(np.float32)


def process_single_record(record_path: str, dataset_type: str):
    """
    Process a single ECG record:
    1. Read signal & annotation
    2. Extract Lead II
    3. Resample to 360 Hz via polyphase filter
    4. Rescale annotation sample indices
    5. Clean signal (baseline removal + lowpass)
    6. Segment 198-sample beats + compute normalized RR intervals
    """
    try:
        rec = wfdb.rdrecord(record_path)
        ann = wfdb.rdann(record_path, 'atr')
    except Exception as e:
        return None, f"Error reading {record_path}: {e}"

    orig_fs = rec.fs
    rec_name = os.path.basename(record_path)

    # Lead selection
    if dataset_type == 'incart':
        if 'II' in rec.sig_name:
            lead_idx = rec.sig_name.index('II')
        else:
            lead_idx = 1
        raw_ecg = rec.p_signal[:, lead_idx]
        up, down = 360, 257
    elif dataset_type == 'svdb':
        lead_idx = 0  # ECG1 is modified Lead II
        raw_ecg = rec.p_signal[:, lead_idx]
        up, down = 45, 16
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")

    # Polyphase anti-aliased resampling to 360 Hz
    if orig_fs != TARGET_FS:
        sig_360 = signal.resample_poly(raw_ecg, up, down)
        scale_factor = float(TARGET_FS) / float(orig_fs)
    else:
        sig_360 = raw_ecg.copy()
        scale_factor = 1.0

    # Denoising and baseline removal
    clean_ecg = preprocess_signal(sig_360, fs=TARGET_FS)

    # Filter and rescale annotations
    valid_samples = []
    valid_symbols = []
    for s_idx, sym in zip(ann.sample, ann.symbol):
        if sym in AAMI_MAPPING:
            s_rescaled = int(round(s_idx * scale_factor))
            valid_samples.append(s_rescaled)
            valid_symbols.append(sym)

    valid_samples = np.array(valid_samples, dtype=int)
    if len(valid_samples) < 3:
        return None, f"Too few valid beats in {rec_name}"

    # Compute RR intervals in seconds at 360 Hz
    rr_intervals = np.diff(valid_samples) / float(TARGET_FS)
    median_rr = np.median(rr_intervals) if len(rr_intervals) > 0 else 0.8
    if median_rr <= 0:
        median_rr = 0.8

    windows = []
    rr_feats = []
    labels = []
    rec_ids = []

    # Segment beats (excluding boundaries)
    for i in range(1, len(valid_samples) - 1):
        r_peak = valid_samples[i]
        sym = valid_symbols[i]

        start_idx = r_peak - HALF_WIN
        end_idx = r_peak + HALF_WIN

        if start_idx < 0 or end_idx > len(clean_ecg):
            continue

        beat_window = clean_ecg[start_idx:end_idx].copy()
        if len(beat_window) != WINDOW_SIZE:
            continue

        # Per-beat Z-score standardization
        std_val = np.std(beat_window)
        if std_val > 1e-6:
            beat_window = (beat_window - np.mean(beat_window)) / std_val
        else:
            beat_window = beat_window - np.mean(beat_window)

        # Pre-RR and Post-RR normalized to [-2, 2]
        pre_rr = (valid_samples[i] - valid_samples[i - 1]) / float(TARGET_FS)
        post_rr = (valid_samples[i + 1] - valid_samples[i]) / float(TARGET_FS)

        pre_rr_norm = np.clip((pre_rr / median_rr - 1.0) * 2.0, -2.0, 2.0)
        post_rr_norm = np.clip((post_rr / median_rr - 1.0) * 2.0, -2.0, 2.0)

        label = AAMI_MAPPING[sym]

        windows.append(beat_window)
        rr_feats.append([pre_rr_norm, post_rr_norm])
        labels.append(label)
        rec_ids.append(rec_name)

    if not windows:
        return None, f"No valid extracted windows in {rec_name}"

    return {
        'windows': np.array(windows, dtype=np.float32),
        'rr': np.array(rr_feats, dtype=np.float32),
        'labels': np.array(labels, dtype=np.int64),
        'record_ids': np.array(rec_ids)
    }, None


def process_dataset(raw_dir: str, dataset_type: str, out_path: str, max_workers: int = 12):
    """
    Process all records in parallel and save compressed .npz archive.
    """
    hea_files = sorted(glob.glob(os.path.join(raw_dir, "*.hea")))
    record_paths = [f[:-4] for f in hea_files]

    print(f"\n[Data] Processing {dataset_type.upper()} ({len(record_paths)} records) -> {out_path}")

    all_windows = []
    all_rr = []
    all_labels = []
    all_rec_ids = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_record, p, dataset_type): p for p in record_paths}
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Processing {dataset_type.upper()}"):
            res, err = future.result()
            if err:
                print(f"  [Warning] {err}")
            elif res is not None:
                all_windows.append(res['windows'])
                all_rr.append(res['rr'])
                all_labels.append(res['labels'])
                all_rec_ids.append(res['record_ids'])

    X = np.concatenate(all_windows, axis=0)
    rr = np.concatenate(all_rr, axis=0)
    y = np.concatenate(all_labels, axis=0)
    rec_ids = np.concatenate(all_rec_ids, axis=0)

    print(f"\n[Data] {dataset_type.upper()} Total Extracted Heartbeats: {len(y)}")
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cnt = np.sum(y == cls_idx)
        pct = (cnt / len(y)) * 100.0 if len(y) > 0 else 0.0
        print(f"  Class {cls_name} ({cls_idx}): {cnt:7d} ({pct:5.2f}%)")

    # Save processed archive with both standalone and standard split keys for DataLoader compatibility
    np.savez_compressed(
        out_path,
        X=X,
        rr=rr,
        y=y,
        record_ids=rec_ids,
        X_test=X,
        rr_test=rr,
        y_test=y,
        X_train=X[:1000],  # Minimal reference slices for any loaders requiring train keys
        rr_train=rr[:1000],
        y_train=y[:1000],
        X_val=X[:500],
        rr_val=rr[:500],
        y_val=y[:500]
    )
    file_size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[Data] Successfully saved to {out_path} ({file_size_mb:.1f} MB)\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess external ECG datasets (INCART & SVDB)")
    parser.add_argument("--dataset", type=str, choices=['incart', 'svdb', 'both'], default='both',
                        help="Which dataset to preprocess")
    parser.add_argument("--workers", type=int, default=12, help="Number of parallel worker processes")
    args = parser.parse_args()

    if args.dataset in ['incart', 'both']:
        process_dataset(INCART_RAW_DIR, 'incart', INCART_PROCESSED, max_workers=args.workers)

    if args.dataset in ['svdb', 'both']:
        process_dataset(SVDB_RAW_DIR, 'svdb', SVDB_PROCESSED, max_workers=args.workers)
