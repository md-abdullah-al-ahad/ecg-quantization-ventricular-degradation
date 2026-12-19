"""Recount held-out FP32 false ventricular predictions from saved scores."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import confusion_matrix
import wfdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import AAMI_MAPPING, CLASS_NAMES, TEST_RECORDS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aligned_symbols(labels, records, rr, reference):
    symbols = np.empty(len(labels), dtype="<U1")
    for record in TEST_RECORDS:
        prefix = ROOT / "data/mitbih" / record
        for suffix in (".atr", ".hea"):
            path = prefix.with_suffix(suffix)
            assert digest(path) == reference["hashes"][str(path.relative_to(ROOT))]
        header = wfdb.rdheader(str(prefix))
        annotations = wfdb.rdann(str(prefix), "atr")
        beats = np.isin(annotations.symbol, list(AAMI_MAPPING))
        samples = annotations.sample[beats]
        marked = np.asarray(annotations.symbol)[beats]
        middle = np.arange(1, len(samples) - 1)
        middle = middle[(samples[middle] >= 99) & (samples[middle] + 99 <= header.sig_len)]
        in_record = records == record
        assert np.array_equal([AAMI_MAPPING[s] for s in marked[middle]], labels[in_record]), record
        intervals = np.diff(samples) / header.fs
        adjacent = np.column_stack((intervals[middle - 1], intervals[middle]))
        expected_rr = np.clip(2 * (adjacent / np.median(intervals) - 1), -2, 2).astype(np.float32)
        assert np.allclose(rr[in_record], expected_rr, rtol=0, atol=1e-6), record
        symbols[in_record] = marked[middle]
    return symbols


def pooled_summary(runs, record_support, symbol_support):
    false_v_by_record, n_to_v_by_record, false_v_by_symbol = Counter(), Counter(), Counter()
    for run in runs.values():
        false_v_by_record.update(run["false_v_by_record"])
        n_to_v_by_record.update(run["n_to_v_by_record"])
        false_v_by_symbol.update(run["false_v_by_symbol"])
    top_records = [record for record, _ in n_to_v_by_record.most_common(3)]
    false_v, n_to_v = false_v_by_record.total(), n_to_v_by_record.total()
    lr_false_v = false_v_by_symbol["L"] + false_v_by_symbol["R"]
    class_n = sum(item["class_n"] for item in record_support.values())
    shares = [sum(run["n_to_v_by_record"][record] for record in top_records) / run["n_to_v"]
              for run in runs.values()]
    return {
        "false_v": false_v, "n_to_v": n_to_v,
        "false_v_by_record": dict(false_v_by_record), "n_to_v_by_record": dict(n_to_v_by_record),
        "false_v_by_symbol": dict(false_v_by_symbol),
        "top_n_to_v_records": top_records,
        "top_records_class_n_support_fraction": sum(record_support[r]["class_n"] for r in top_records) / class_n,
        "top_records_n_to_v_fraction": sum(n_to_v_by_record[r] for r in top_records) / n_to_v,
        "top_records_n_to_v_fraction_per_run_range": [min(shares), max(shares)],
        "lr_fraction_of_false_v": lr_false_v / false_v,
        "lr_false_v_rate": lr_false_v / (len(runs) * (symbol_support["L"] + symbol_support["R"])),
        "raw_n_false_v_rate": false_v_by_symbol["N"] / (len(runs) * symbol_support["N"]),
    }


def main():
    prior_path = ROOT / "results/fp32_baseline_investigation.json"
    if not prior_path.exists():
        raise FileNotFoundError(
            f"Missing {prior_path.relative_to(ROOT)}; run `python scripts/investigate_fp32_baselines.py` first."
        )
    prior = json.loads(prior_path.read_text())
    scored = ROOT / "results/matched_qat/test_scores.npz"
    evaluation = json.loads((ROOT / "results/matched_qat/evaluation.json").read_text())
    score_hash = digest(scored)
    assert score_hash == evaluation["score_file_sha256"]
    with np.load(ROOT / "data/mitbih_processed.npz", allow_pickle=False) as data, \
         np.load(ROOT / "data/revision_qat_inputs/pilot_data.npz", allow_pickle=False) as paired, \
         np.load(scored, allow_pickle=False) as scores:
        labels, records, rr = (data[key] for key in ("y_test", "record_ids_test", "rr_test"))
        assert all(np.array_equal(data[key], paired[key]) for key in
                   ("y_test", "record_ids_test", "rr_test"))
        assert np.array_equal(labels, scores["labels"])
        assert len(labels) == 19190 and set(records) == set(TEST_RECORDS)
        symbols = aligned_symbols(labels, records, rr, prior)
        mask_n, mask_non_v = labels == 0, labels != 2
        by_record = {record: records == record for record in TEST_RECORDS}
        by_symbol = {symbol: symbols == symbol for symbol in sorted(set(symbols))}
        runs = {}
        for arch in ("cnn", "tcn", "transformer"):
            for seed in range(42, 47):
                key = f"{arch}_{seed}"
                pred = scores[f"{key}_FP32_predictions"]
                expected = prior["models"][arch][str(seed)]["splits"]["test"]
                assert confusion_matrix(labels, pred, labels=range(5)).tolist() == expected["confusion_matrix"]
                false_v = (pred == 2) & mask_non_v
                record_counts = {record: int((false_v & mask).sum()) for record, mask in by_record.items()}
                record_n = {record: int((false_v & mask_n & mask).sum()) for record, mask in by_record.items()}
                symbol_counts = {symbol: int((false_v & mask).sum()) for symbol, mask in by_symbol.items()}
                assert record_n == {record: counts["confusion_matrix"][0][2] for record, counts in
                                    expected["per_record"].items()}
                assert symbol_counts == {symbol: counts["false_v_predictions"] for symbol, counts in
                                         expected["per_symbol"].items()}
                assert sum(record_counts.values()) == sum(symbol_counts.values()) == int(false_v.sum())
                runs[key] = {
                    "false_v": int(false_v.sum()), "n_to_v": int((false_v & mask_n).sum()),
                    "false_v_by_record": record_counts, "n_to_v_by_record": record_n,
                    "false_v_by_symbol": symbol_counts,
                }

    output = {
        "scope": "Exploratory analysis of saved FP32 predictions on the fixed MIT-BIH test split. "
                 "Totals count prediction events across runs on the same beats.",
        "scores_sha256": score_hash, "test_beats": len(labels), "verified_runs": len(runs),
        "class_names": CLASS_NAMES,
        "record_support": {
            record: {"class_n": int((mask & mask_n).sum()), "non_v": int((mask & mask_non_v).sum()),
                     "symbols": {symbol: int((mask & beat_type).sum())
                                 for symbol, beat_type in by_symbol.items() if (mask & beat_type).any()}}
            for record, mask in by_record.items()
        },
        "symbol_support": {symbol: int(mask.sum()) for symbol, mask in by_symbol.items()},
    }
    output["pooled"] = pooled_summary(runs, output["record_support"], output["symbol_support"])
    output["runs"] = runs
    output_path = ROOT / "results/fp32_false_v_audit.json"
    output_path.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Verified {len(runs)} FP32 confusion matrices and raw beat alignments. Wrote {output_path.name}.")


if __name__ == "__main__":
    main()
