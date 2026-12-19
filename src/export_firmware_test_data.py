"""Export and verify the current FP32 CNN as one checkpoint-bound artifact set.

Run without arguments to regenerate weights and the 1,000-beat fixture. Run
with --verify-only to check provenance and repeat the host C verification.
Artifacts and the production PASS report are published only after C agrees
with the current PyTorch references.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from models import ECG1DCNN

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data/mitbih_processed.npz"
CKPT_PATH = PROJECT_ROOT / "checkpoints/cnn_fp32_best.pth"
FIRMWARE_DIR = PROJECT_ROOT / "firmware/cortex_m"
REPORT_PATH = PROJECT_ROOT / "results/firmware_verification_results.json"
MANIFEST_NAME = "cnn_fp32_verification_manifest.json"
ARTIFACT_NAMES = ("cnn_fp32_weights.h", "test_suite_data.bin", "sample_ecg_beats.h")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def c_float(value) -> str:
    # Nine significant digits round-trip every binary32 value.
    text = f"{float(value):.9g}"
    if "." not in text and "e" not in text.lower():
        text += ".0"
    return text + "f"


def write_artifacts(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = sha256(CKPT_PATH)
    dataset_hash = sha256(DATA_PATH)
    state = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    model = ECG1DCNN(num_classes=5)
    model.load_state_dict(state)
    model.eval()

    with (output_dir / ARTIFACT_NAMES[0]).open("w") as stream:
        stream.write("/* Current seed-42 FP32 CNN; generated with its reference fixture. */\n")
        stream.write("#ifndef CNN_FP32_WEIGHTS_H\n#define CNN_FP32_WEIGHTS_H\n\n")
        stream.write(f'#define ECG_FP32_CHECKPOINT_SHA256 "{checkpoint_hash}"\n\n')
        for name, tensor in state.items():
            if not tensor.is_floating_point():
                continue  # BatchNorm counters are not used during inference.
            values = tensor.numpy().reshape(-1)
            stream.write(f"static const float {name.replace('.', '_')}[{len(values)}] = {{\n")
            for start in range(0, len(values), 8):
                stream.write("  " + ", ".join(c_float(v) for v in values[start:start + 8]) + ",\n")
            stream.write("};\n\n")
        stream.write("#endif\n")

    with np.load(DATA_PATH) as data:
        n = min(1000, len(data["y_test"]))
        all_x = data["X_test"].astype("<f4")
        all_rr = data["rr_test"].astype("<f4")
        all_labels = data["y_test"].astype("<i4")
    x, rr, labels = all_x[:n], all_rr[:n], all_labels[:n]
    intermediates = []
    handles = []
    for stage in (model.stage1, model.stage2, model.stage3):
        for module in stage:
            handles.append(module.register_forward_hook(
                lambda _module, _inputs, output: intermediates.append(output.detach().clone())
            ))
    # The fixture stores the post-ReLU RR/hidden outputs, then final logits.
    for module in (model.rr_fc, model.classifier[1], model.classifier[3]):
        handles.append(module.register_forward_hook(
            lambda _module, _inputs, output: intermediates.append(output.detach().clone())
        ))
    with torch.no_grad():
        model(torch.from_numpy(x[:1]).unsqueeze(1), torch.from_numpy(rr[:1]))
    for handle in handles:
        handle.remove()
    with torch.no_grad():
        logits = model(torch.from_numpy(x).unsqueeze(1), torch.from_numpy(rr)).numpy().astype("<f4")
    predictions = logits.argmax(axis=1).astype("<i4")
    with (output_dir / ARTIFACT_NAMES[1]).open("wb") as stream:
        stream.write(struct.pack("<IIIII", 0x45434754, n, 198, 2, 5))
        for tensor in intermediates:
            stream.write(tensor.numpy().astype("<f4").tobytes())
        for array in (x, rr, labels, predictions, logits):
            stream.write(array.tobytes())

    # Keep the ARM main.c smoke-test inputs tied to this checkpoint too.
    with torch.no_grad():
        all_predictions = np.concatenate([
            model(torch.from_numpy(all_x[start:start + 512]).unsqueeze(1),
                  torch.from_numpy(all_rr[start:start + 512])).argmax(1).numpy()
            for start in range(0, len(all_x), 512)
        ])
    with (output_dir / "sample_ecg_beats.h").open("w") as stream:
        stream.write("/* Samples correctly classified by the current FP32 CNN. */\n")
        stream.write("#ifndef SAMPLE_ECG_BEATS_H\n#define SAMPLE_ECG_BEATS_H\n\n")
        for label, name in ((0, "N"), (1, "S"), (2, "V")):
            indices = np.flatnonzero((all_labels == label) & (all_predictions == label))
            if not len(indices):
                raise ValueError(f"No correctly classified {name} sample for the smoke test")
            index = indices[0]
            stream.write(f"static const float sample_beat_{name}[198] = {{\n")
            for start in range(0, 198, 8):
                stream.write("  " + ", ".join(c_float(v) for v in all_x[index, start:start + 8]) + ",\n")
            stream.write("};\n")
            stream.write(f"static const float sample_rr_{name}[2] = {{" + ", ".join(c_float(v) for v in all_rr[index]) + "};\n")
            stream.write(f"static const int sample_label_{name} = {label};\n\n")
        stream.write("#endif\n")

    # Fail if either source changed while constructing the paired artifacts.
    if sha256(CKPT_PATH) != checkpoint_hash or sha256(DATA_PATH) != dataset_hash:
        raise ValueError("Checkpoint or dataset changed during export; retry")
    manifest = {
        "model": "cnn", "precision": "FP32", "training_seed": 42,
        "checkpoint": "checkpoints/cnn_fp32_best.pth",
        "checkpoint_sha256": checkpoint_hash,
        "dataset": "data/mitbih_processed.npz", "dataset_sha256": dataset_hash,
        "test_selection": "first 1000 held-out MIT-BIH beats, archive order",
        "total_beats": n, "float_serialization": "nine significant digits (binary32 round-trip)",
        "artifact_sha256": {name: sha256(output_dir / name) for name in ARTIFACT_NAMES},
    }
    (output_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check_provenance(firmware_dir: Path, checkpoint: Path = CKPT_PATH,
                     dataset: Path = DATA_PATH) -> dict:
    manifest = json.loads((firmware_dir / MANIFEST_NAME).read_text())
    for label, path in (("checkpoint", checkpoint), ("dataset", dataset)):
        if sha256(path) != manifest[label + "_sha256"]:
            raise ValueError(f"Stale {label}: regenerate the FP32 firmware artifacts")
    for name in ARTIFACT_NAMES:
        if sha256(firmware_dir / name) != manifest["artifact_sha256"][name]:
            raise ValueError(f"Artifact hash mismatch: {name}; regenerate paired artifacts")
    return manifest


def verify_artifacts(firmware_dir: Path) -> tuple[dict, bytes]:
    manifest = check_provenance(firmware_dir)
    with tempfile.TemporaryDirectory(prefix="ecg-fp32-verify-") as temporary:
        base = Path(temporary)
        work = base / "firmware/cortex_m"
        work.mkdir(parents=True)
        (base / "results").mkdir()
        source_names = ("test_suite.c", "ecg_infer.c", "ecg_infer.h", "main.c")
        for name in source_names:
            shutil.copy2(FIRMWARE_DIR / name, work / name)
        for name in ARTIFACT_NAMES:
            shutil.copy2(firmware_dir / name, work / name)
        command = ["gcc", "-O3", "-Wall", "test_suite.c", "ecg_infer.c", "-o", "test_suite", "-lm"]
        subprocess.run(command, cwd=work, check=True)
        subprocess.run(["./test_suite"], cwd=work, check=True)
        subprocess.run(["gcc", "-O3", "-Wall", "main.c", "ecg_infer.c", "-o", "test_host", "-lm"], cwd=work, check=True)
        subprocess.run(["./test_host"], cwd=work, check=True)
        report = json.loads((base / "results/firmware_verification_results.json").read_text())
        if report["status"] != "PASS" or report["total_beats_tested"] != manifest["total_beats"]:
            raise ValueError("C verification did not pass for the expected beat count")
        if report["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
            raise ValueError("Compiled C header does not identify the expected checkpoint")
        check_provenance(firmware_dir)
        report["provenance"] = manifest
        report["host_build"] = {
            "command": command,
            "compiler": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
            "source_sha256": {name: sha256(work / name) for name in source_names},
            "executable_sha256": sha256(work / "test_suite"),
            "sample_smoke_test": "PASS",
        }
        return report, (work / "test_suite").read_bytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="check existing artifacts without regenerating them")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.verify_only:
        report, executable = verify_artifacts(FIRMWARE_DIR)
    else:
        with tempfile.TemporaryDirectory(prefix="ecg-fp32-export-") as temporary:
            staged = Path(temporary)
            write_artifacts(staged)
            report, executable = verify_artifacts(staged)
            for name in (*ARTIFACT_NAMES, MANIFEST_NAME):
                shutil.copy2(staged / name, FIRMWARE_DIR / name)
    # Only publish the production report after successful provenance and C checks.
    (FIRMWARE_DIR / "test_suite").write_bytes(executable)
    (FIRMWARE_DIR / "test_suite").chmod(0o755)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified current checkpoint: {report['provenance']['checkpoint_sha256']}")
    print(f"Saved {REPORT_PATH}")


if __name__ == "__main__":
    main()
