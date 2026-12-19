"""
data_loader.py - MIT-BIH Arrhythmia Database Ingestion & Preprocessing

Replication of the preprocessing pipeline from Busia et al. (IEEE TBCAS 2024):
- 44 non-paced records (102, 104, 107, 217 excluded per AAMI standard)
- Lead MLII (or first channel if MLII not available)
- Baseline wander removal via dual median filters (200ms, 600ms)
- Powerline noise removal via 35 Hz low-pass filter (zero-phase, offline)
- 198-sample window centered on R-peak (~0.55s at 360 Hz)
- Auxiliary features: normalized pre-RR and post-RR intervals in [-2, 2]
  (post-RR uses next beat timing; per-record global median RR)
- 5 AAMI classes: N (0), S (1), V (2), F (3), Q (4)
- Record-level train/val/test split to prevent patient data leakage
"""

import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import scipy.ndimage as ndimage
import scipy.signal as signal
import wfdb
from tqdm import tqdm

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RAW_DIR = os.path.join(DATA_DIR, "mitbih")
PROCESSED_FILE = os.path.join(DATA_DIR, "mitbih_processed.npz")

S3_BASE_URL = "https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/"

# 44 non-paced records per AAMI EC57 standard
NON_PACED_RECORDS = [
    "100", "101", "103", "105", "106", "108", "109", "111", "112", "113",
    "114", "115", "116", "117", "118", "119", "121", "122", "123", "124",
    "200", "201", "202", "203", "205", "207", "208", "209", "210", "212",
    "213", "214", "215", "219", "220", "221", "222", "223", "228", "230",
    "231", "232", "233", "234"
]

# Standard AAMI heartbeat mappings (EC57 Table 2)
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

# Exact subject mapping for the 44 non-paced MIT-BIH recordings.
# Records 201 and 202 originate from the same analog tape (same male subject, age 68, tape 1960).
# All other 42 recordings originate from distinct individual subjects (43 unique subjects total).
RECORD_TO_SUBJECT = {
    "100": "s100", "101": "s101", "103": "s103", "105": "s105", "106": "s106",
    "108": "s108", "109": "s109", "111": "s111", "112": "s112", "113": "s113",
    "114": "s114", "115": "s115", "116": "s116", "117": "s117", "118": "s118",
    "119": "s119", "121": "s121", "122": "s122", "123": "s123", "124": "s124",
    "200": "s200", "201": "s201_202", "202": "s201_202", "203": "s203", "205": "s205",
    "207": "s207", "208": "s208", "209": "s209", "210": "s210", "212": "s212",
    "213": "s213", "214": "s214", "215": "s215", "219": "s219", "220": "s220",
    "221": "s221", "222": "s222", "223": "s223", "228": "s228", "230": "s230",
    "231": "s231", "232": "s232", "233": "s233", "234": "s234"
}

# Strict subject-level inter-patient split:
# 31 train records (30 subjects), 4 val records (4 subjects), 9 test records (9 subjects)
# Total: 44 records across exactly 43 unique subjects with zero subject overlap.
# Note: Records 201 and 202 are both allocated to TRAIN_RECORDS to guarantee that
# no heartbeats from this subject appear in validation or test partitions.
TRAIN_RECORDS = [
    "100", "101", "103", "105", "106", "108", "112", "113",
    "114", "115", "116", "117", "119", "121", "122", "123",
    "200", "201", "202", "203", "205", "208", "209", "210",
    "212", "215", "220", "221", "228", "230", "234"
]

VAL_RECORDS = [
    "109", "111", "213", "222"
]

TEST_RECORDS = [
    "118", "124", "207", "214", "219", "223", "231", "232", "233"
]


def download_file(filename: str, out_dir: str):
    """Download single file from PhysioNet AWS S3 bucket if not exists."""
    target = os.path.join(out_dir, filename)
    if os.path.exists(target) and os.path.getsize(target) > 0:
        return
    url = S3_BASE_URL + filename
    urllib.request.urlretrieve(url, target)


def download_mitdb(records=NON_PACED_RECORDS, out_dir=RAW_DIR, max_workers=8):
    """Download MIT-BIH header, dat, and atr files in parallel."""
    os.makedirs(out_dir, exist_ok=True)
    files_to_download = []
    for r in records:
        for ext in [".hea", ".dat", ".atr"]:
            fname = f"{r}{ext}"
            fpath = os.path.join(out_dir, fname)
            if not os.path.exists(fpath) or os.path.getsize(fpath) == 0:
                files_to_download.append(fname)

    if not files_to_download:
        print(f"[Data] All {len(records)} records already downloaded in {out_dir}.")
        return

    print(f"[Data] Downloading {len(files_to_download)} files from PhysioNet S3 mirror...")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(download_file, f, out_dir): f for f in files_to_download}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading"):
            future.result()
    print("[Data] Download complete.")


def preprocess_signal(raw_signal: np.ndarray, fs: int = 360) -> np.ndarray:
    """
    Offline denoising pipeline matching Busia et al. (Section III-A):
    1. Dual median filtering (200ms -> 71 samples, 600ms -> 215 samples) for baseline wander removal.
    2. Low-pass Butterworth filter at 35 Hz for powerline noise removal.

    Note: Uses scipy.signal.filtfilt (zero-phase, non-causal). This is an offline
    operation that requires the full signal and is not suitable for causal/streaming use.
    """
    # 200ms window length at 360 Hz: 71 samples (odd)
    # 600ms window length at 360 Hz: 215 samples (odd)
    med1 = ndimage.median_filter(raw_signal, size=71)
    baseline = ndimage.median_filter(med1, size=215)
    detrended = raw_signal - baseline

    # Low-pass filter at 35 Hz (Butterworth 4th order, zero-phase)
    nyq = 0.5 * fs
    b, a = signal.butter(4, 35.0 / nyq, btype='low')
    clean = signal.filtfilt(b, a, detrended)
    return clean.astype(np.float32)


def process_dataset(records=NON_PACED_RECORDS, raw_dir=RAW_DIR, window_size=198, fs=360):
    """
    Extract 198-sample windows centered on R-peaks + normalized pre/post RR intervals.

    RR normalization: per-record global median (computed over all beats in each record).
    This is an offline operation; the global median includes all beats in the recording.
    """
    half_win = window_size // 2  # 99 samples before, 99 samples after

    all_windows = []
    all_rr = []
    all_labels = []
    all_record_ids = []

    print("[Data] Extracting and preprocessing heartbeats across 44 records...")
    for rec_name in tqdm(records, desc="Processing records"):
        rec_path = os.path.join(raw_dir, rec_name)
        record = wfdb.rdrecord(rec_path)
        annotation = wfdb.rdann(rec_path, 'atr')

        # Select MLII lead if present, else channel 0
        sig_names = record.sig_name
        lead_idx = sig_names.index('MLII') if 'MLII' in sig_names else 0
        raw_ecg = record.p_signal[:, lead_idx]

        # Apply baseline wander and noise removal
        clean_ecg = preprocess_signal(raw_ecg, fs=fs)

        # Filter annotations to valid AAMI heartbeats
        valid_indices = []
        valid_symbols = []
        for sample_idx, sym in zip(annotation.sample, annotation.symbol):
            if sym in AAMI_MAPPING:
                valid_indices.append(sample_idx)
                valid_symbols.append(sym)

        valid_indices = np.array(valid_indices)
        if len(valid_indices) < 3:
            continue

        # Compute RR intervals in seconds (per-record global median)
        rr_intervals = np.diff(valid_indices) / float(fs)
        median_rr = np.median(rr_intervals) if len(rr_intervals) > 0 else 0.8
        if median_rr <= 0:
            median_rr = 0.8

        # Extract each beat (excluding boundary beats without full RR intervals or window)
        for i in range(1, len(valid_indices) - 1):
            r_peak = valid_indices[i]
            sym = valid_symbols[i]

            start_idx = r_peak - half_win
            end_idx = r_peak + half_win

            # Boundary check
            if start_idx < 0 or end_idx > len(clean_ecg):
                continue

            beat_window = clean_ecg[start_idx:end_idx].copy()
            if len(beat_window) != window_size:
                continue

            # Per-beat z-score normalization
            std_val = np.std(beat_window)
            if std_val > 1e-6:
                beat_window = (beat_window - np.mean(beat_window)) / std_val
            else:
                beat_window = beat_window - np.mean(beat_window)

            # Pre-RR and Post-RR intervals normalized to [-2, 2]
            # Note: post-RR uses timing of the next beat (non-causal feature)
            pre_rr = (valid_indices[i] - valid_indices[i - 1]) / float(fs)
            post_rr = (valid_indices[i + 1] - valid_indices[i]) / float(fs)

            # Normalizing relative to per-record global median: (RR / median_RR - 1.0) * 2.0
            pre_rr_norm = np.clip((pre_rr / median_rr - 1.0) * 2.0, -2.0, 2.0)
            post_rr_norm = np.clip((post_rr / median_rr - 1.0) * 2.0, -2.0, 2.0)

            label = AAMI_MAPPING[sym]

            all_windows.append(beat_window)
            all_rr.append([pre_rr_norm, post_rr_norm])
            all_labels.append(label)
            all_record_ids.append(rec_name)

    X = np.array(all_windows, dtype=np.float32)  # Shape: (N, 198)
    rr = np.array(all_rr, dtype=np.float32)      # Shape: (N, 2)
    y = np.array(all_labels, dtype=np.int64)     # Shape: (N,)

    print(f"\n[Data] Total extracted heartbeats: {len(y)}")
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cnt = np.sum(y == cls_idx)
        pct = (cnt / len(y)) * 100.0
        print(f"  Class {cls_name} ({cls_idx}): {cnt:6d} ({pct:5.2f}%)")

    return X, rr, y, np.array(all_record_ids)


def create_and_save_splits(X, rr, y, record_ids, out_path=PROCESSED_FILE):
    """
    Record-level split: assigns entire records to train/val/test partitions.
    No patient's beats appear across multiple partitions.
    Saves split metadata and record assignments alongside the processed data.
    """
    # Verify split records cover all data and are disjoint
    all_split_records = set(TRAIN_RECORDS) | set(VAL_RECORDS) | set(TEST_RECORDS)
    all_data_records = set(record_ids)
    assert all_data_records.issubset(all_split_records), \
        f"Records in data not covered by split: {all_data_records - all_split_records}"
    assert len(set(TRAIN_RECORDS) & set(VAL_RECORDS)) == 0, "Train/Val overlap!"
    assert len(set(TRAIN_RECORDS) & set(TEST_RECORDS)) == 0, "Train/Test overlap!"
    assert len(set(VAL_RECORDS) & set(TEST_RECORDS)) == 0, "Val/Test overlap!"

    train_records_set = set(TRAIN_RECORDS)
    val_records_set = set(VAL_RECORDS)
    test_records_set = set(TEST_RECORDS)

    train_mask = np.array([r in train_records_set for r in record_ids])
    val_mask = np.array([r in val_records_set for r in record_ids])
    test_mask = np.array([r in test_records_set for r in record_ids])

    # Verify every beat is assigned to exactly one partition
    assert np.all(train_mask.astype(int) + val_mask.astype(int) + test_mask.astype(int) == 1), \
        "Some beats are assigned to zero or multiple partitions!"

    print("\n[Data] Record-Level Dataset Partitioning:")
    print(f"  Train: {np.sum(train_mask)} beats from {len(TRAIN_RECORDS)} records")
    print(f"    Records: {sorted(TRAIN_RECORDS)}")
    print(f"  Val:   {np.sum(val_mask)} beats from {len(VAL_RECORDS)} records")
    print(f"    Records: {sorted(VAL_RECORDS)}")
    print(f"  Test:  {np.sum(test_mask)} beats from {len(TEST_RECORDS)} records")
    print(f"    Records: {sorted(TEST_RECORDS)}")

    print("\n[Data] Train Class Distribution:")
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        n = np.sum(y[train_mask] == cls_idx)
        total = np.sum(train_mask)
        print(f"  Class {cls_name}: {n:5d} ({n/total*100:5.2f}%)")

    print("\n[Data] Val Class Distribution:")
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        n = np.sum(y[val_mask] == cls_idx)
        total = np.sum(val_mask)
        print(f"  Class {cls_name}: {n:5d} ({n/total*100:5.2f}%)")

    print("\n[Data] Test Class Distribution:")
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        n = np.sum(y[test_mask] == cls_idx)
        total = np.sum(test_mask)
        print(f"  Class {cls_name}: {n:5d} ({n/total*100:5.2f}%)")

    # Verify no record leakage
    train_rec_set = set(record_ids[train_mask])
    val_rec_set = set(record_ids[val_mask])
    test_rec_set = set(record_ids[test_mask])
    assert len(train_rec_set & val_rec_set) == 0, f"Record leakage train<->val: {train_rec_set & val_rec_set}"
    assert len(train_rec_set & test_rec_set) == 0, f"Record leakage train<->test: {train_rec_set & test_rec_set}"
    assert len(val_rec_set & test_rec_set) == 0, f"Record leakage val<->test: {val_rec_set & test_rec_set}"

    # Verify no patient/subject leakage
    train_sub_set = {RECORD_TO_SUBJECT[r] for r in train_rec_set}
    val_sub_set = {RECORD_TO_SUBJECT[r] for r in val_rec_set}
    test_sub_set = {RECORD_TO_SUBJECT[r] for r in test_rec_set}
    assert len(train_sub_set & val_sub_set) == 0, f"Subject leakage train<->val: {train_sub_set & val_sub_set}"
    assert len(train_sub_set & test_sub_set) == 0, f"Subject leakage train<->test: {train_sub_set & test_sub_set}"
    assert len(val_sub_set & test_sub_set) == 0, f"Subject leakage val<->test: {val_sub_set & test_sub_set}"
    print(f"\n[Data] ✓ Subject-level disjointness verified: 30 train, 4 val, 9 test subjects (43 unique subjects). ZERO patient overlap.")

    subject_ids = np.array([RECORD_TO_SUBJECT[r] for r in record_ids])

    # Save manifest as JSON
    import json
    manifest = {
        "description": "MIT-BIH Arrhythmia Database 44-record subject-level inter-patient split manifest",
        "total_records": len(all_split_records),
        "unique_subjects": len(train_sub_set | val_sub_set | test_sub_set),
        "split_summary": {
            "train": {"records": len(TRAIN_RECORDS), "subjects": len(train_sub_set), "beats": int(np.sum(train_mask))},
            "val": {"records": len(VAL_RECORDS), "subjects": len(val_sub_set), "beats": int(np.sum(val_mask))},
            "test": {"records": len(TEST_RECORDS), "subjects": len(test_sub_set), "beats": int(np.sum(test_mask))},
        },
        "record_to_subject_mapping": RECORD_TO_SUBJECT,
        "partitions": {
            "train_records": sorted(TRAIN_RECORDS),
            "val_records": sorted(VAL_RECORDS),
            "test_records": sorted(TEST_RECORDS),
        },
        "class_distributions": {
            "train": {CLASS_NAMES[i]: int(np.sum(y[train_mask] == i)) for i in range(5)},
            "val": {CLASS_NAMES[i]: int(np.sum(y[val_mask] == i)) for i in range(5)},
            "test": {CLASS_NAMES[i]: int(np.sum(y[test_mask] == i)) for i in range(5)},
        }
    }
    manifest_path = os.path.join(os.path.dirname(out_path), "mitbih_subject_split_manifest.json")
    with open(manifest_path, "w") as mf:
        json.dump(manifest, mf, indent=2)
    print(f"[Data] Saved split manifest to: {manifest_path}")

    np.savez_compressed(
        out_path,
        X_train=X[train_mask],
        rr_train=rr[train_mask],
        y_train=y[train_mask],
        record_ids_train=record_ids[train_mask],
        subject_ids_train=subject_ids[train_mask],
        X_val=X[val_mask],
        rr_val=rr[val_mask],
        y_val=y[val_mask],
        record_ids_val=record_ids[val_mask],
        subject_ids_val=subject_ids[val_mask],
        X_test=X[test_mask],
        rr_test=rr[test_mask],
        y_test=y[test_mask],
        record_ids_test=record_ids[test_mask],
        subject_ids_test=subject_ids[test_mask],
        train_records=np.array(TRAIN_RECORDS),
        val_records=np.array(VAL_RECORDS),
        test_records=np.array(TEST_RECORDS),
        train_subjects=np.array(sorted(train_sub_set)),
        val_subjects=np.array(sorted(val_sub_set)),
        test_subjects=np.array(sorted(test_sub_set)),
    )
    print(f"[Data] Saved processed dataset to: {out_path} ({os.path.getsize(out_path) / (1024*1024):.1f} MB)")


def load_data(npz_path=PROCESSED_FILE):
    """Load pre-split numpy arrays ready for PyTorch DataLoader."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Processed data file not found: {npz_path}. Run data_loader.py first.")
    data = np.load(npz_path, allow_pickle=True)
    return {
        'X_train': data['X_train'], 'rr_train': data['rr_train'], 'y_train': data['y_train'],
        'X_val': data['X_val'],     'rr_val': data['rr_val'],     'y_val': data['y_val'],
        'X_test': data['X_test'],   'rr_test': data['rr_test'],   'y_test': data['y_test'],
    }


if __name__ == "__main__":
    download_mitdb()
    X, rr, y, record_ids = process_dataset()
    create_and_save_splits(X, rr, y, record_ids)
