"""Complete legacy-Transformer layer probes uniformly across all five seeds.

Primary diagnostics already contain seeds 42/45. This separately frozen,
post-hoc extension enumerates every site/type for 43/44/46 without selecting
a test winner or changing any original result. Motivated by AP/recall mismatch.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from activation_range_pilot import write
from per_channel_ptq_pilot import sha
from quantization_mechanisms import build_diagnostic, predict, store_prediction, atomic_npz, RESTORATIONS

OUT = ROOT / "results/quantization_mechanisms/transformer_seed_extension"
OUT.mkdir(exist_ok=True)
PARENT = OUT.parent
SEEDS = (43, 44, 46)
read = lambda path: json.loads(path.read_text())
parent_spec = read(PARENT / "protocol.json")
reference_paths = [f"results/quantization_mechanisms/{name}" for name in ("protocol.json", "completion.json", "beat_metadata.npz")]
for seed in SEEDS:
    reference_paths += [f"results/quantization_mechanisms/runs/transformer_{seed}_legacy.{suffix}" for suffix in ("json", "npz")]
specification = {"study": "Complete all five legacy Transformer seeds with uniform single-site precision probes",
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "additional_seeds": list(SEEDS),
    "already_in_primary_study": [42, 45], "source_sha256": sha(Path(__file__)),
    "parent_source_hashes": parent_spec["source_hashes"], "reference_hashes": {name: sha(ROOT / name) for name in reference_paths},
    "design": "Every Conv1d/Linear source receives activation-only, weight-only and both FP32 restoration on both validation and test, at identical original scales and placements. No learning, refit, seed exclusion, checkpoint/policy selection, or original-result overwrite. All five legacy Transformer seeds are covered by the primary study plus this extension.",
    "rationale": "Primary saved results show AP/argmax-recall disagreement (seed44 high AP but severe V recall loss). Extend uniformly to all remaining legacy Transformer seeds, including the less affected seed43; do not select further cases based on a favorable restoration result.",
    "limits": "Post-hoc descriptive inference probes on already inspected data; not new untouched confirmation or a proposed mixed-precision deployment model."}
protocol = OUT / "protocol.json"
if protocol.exists():
    old = read(protocol)
    assert {k:v for k,v in old.items() if k != "created_utc"} == {k:v for k,v in specification.items() if k != "created_utc"}
    specification = old
write(protocol, specification)
for path, expected in {**parent_spec["source_hashes"], **specification["reference_hashes"]}.items():
    assert sha(ROOT / path) == expected, path
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.set_float32_matmul_precision("highest")
assert torch.cuda.is_available()
device = torch.device("cuda")
archive = np.load(ROOT / "data/revision_qat_inputs/pilot_data.npz", allow_pickle=False)
data = {split: {key: archive[f"{key}_{split}"] for key in ("X", "rr", "y")} for split in ("val", "test")}
prior, qat = ROOT / "results/ptq_confirmation", ROOT / "results/matched_qat"
for seed in SEEDS:
    name = f"transformer_{seed}_legacy"
    path, array_path = OUT / f"{name}.json", OUT / f"{name}.npz"
    if path.exists():
        old = read(path)
        assert old["protocol_sha256"] == sha(protocol) and old["complete"] and sha(array_path) == old["arrays_sha256"]
        continue
    model, canonical = build_diagnostic(ROOT, read(prior / "protocol.json"), read(prior / "development.json"),
        read(prior / "selection.json")["architectures"], read(qat / "development.json"), read(qat / "evaluation.json"), "transformer", seed, "legacy")
    del canonical
    model = model.to(device).eval()
    previous = np.load(PARENT / "runs" / f"{name}.npz", allow_pickle=False)
    for split in ("val", "test"):
        check = predict(model, data[split], device)
        assert np.array_equal(check["logits"], previous[f"baseline_{split}_logits"]), (seed, split)
    arrays = {}
    result = {"complete": False, "seed": seed, "variant": "legacy", "architecture": "transformer",
              "protocol_sha256": sha(protocol), "baseline_logits_exact": True, "restorations": {}}
    for index, placement in enumerate(model.specifications):
        source = placement["source"]
        for kind in RESTORATIONS:
            intervention = f"layer{index}_{kind}"
            result["restorations"][intervention] = {"sources": [source], "kind": kind}
            for split in ("val", "test"):
                with model.restore([source], kind):
                    restored = predict(model, data[split], device)
                result["restorations"][intervention][split] = restored["metrics"]
                store_prediction(arrays, f"{intervention}_{split}", restored, statistics=False)
    for split in ("val", "test"):
        check = predict(model, data[split], device)
        assert np.array_equal(check["logits"], previous[f"baseline_{split}_logits"]), (seed, split, "restoration leaked")
    atomic_npz(array_path, arrays)
    result.update(complete=True, arrays_sha256=sha(array_path), post_restoration_baseline_exact=True)
    write(path, result)
    print("TRANSFORMER EXTENSION COMPLETE", seed, flush=True)
write(OUT / "completion.json", {"complete": True, "additional_seeds": list(SEEDS), "protocol_sha256": sha(protocol)})
