"""Export the audited PTQ tensor contract to C headers.

This exporter serializes the same BatchNorm-folded, calibrated fake-quantized
model used by :mod:`quantize_eval`. It intentionally does *not* claim a
bit-exact CMSIS-NN runtime: fixed-point requantization and kernel execution are
outside this header-generation step.

Low-bit storage is restricted to Conv1d/Linear weight tensors. Biases,
LayerNorm parameters, positional embeddings, and all other parameters remain
FP32. W4A8 and W4A4 therefore share packed 4-bit weights but carry different
activation-width and activation-scale metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, Iterable, Tuple

import numpy as np
import torch

from data_loader import load_data
from models import get_model
from quantization_contract import PRECISION_CONFIGS, quantized_weight_names
from quantize_eval import QuantizedModelWrapper, build_calibration_dataset


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
FIRMWARE_DIR = os.path.join(PROJECT_ROOT, "firmware", "cortex_m")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def quantize_symmetric(values: np.ndarray, bits: int, scale: float | None = None):
    """Return signed integer values and the symmetric per-tensor scale."""
    if bits not in (4, 8):
        raise ValueError("Only signed 4-bit and 8-bit weight grids are supported")
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    qmax = 2 ** (bits - 1) - 1
    if scale is None:
        max_abs = float(np.max(np.abs(flat))) if flat.size else 0.0
        scale = max(max_abs / qmax, 1e-8)
    quantized = np.clip(np.rint(flat / scale), -qmax, qmax).astype(np.int8)
    return quantized, float(scale)


def pack_int4_weights(weight_tensor: np.ndarray, scale: float | None = None):
    """Pack signed INT4 values, two per byte, and retain the true element count."""
    quantized, scale = quantize_symmetric(weight_tensor, bits=4, scale=scale)
    original_count = int(quantized.size)
    if original_count % 2:
        quantized = np.pad(quantized, (0, 1), mode="constant")
    nibbles = quantized & 0x0F
    packed = nibbles[0::2] | (nibbles[1::2] << 4)
    return packed.astype(np.uint8), original_count, scale


def unpack_int4_weights(packed: np.ndarray, original_count: int) -> np.ndarray:
    """Unpack two's-complement nibbles for exporter round-trip tests."""
    packed = np.asarray(packed, dtype=np.uint8).reshape(-1)
    nibbles = np.empty(packed.size * 2, dtype=np.uint8)
    nibbles[0::2] = packed & 0x0F
    nibbles[1::2] = (packed >> 4) & 0x0F
    signed = nibbles.astype(np.int8)
    signed[signed >= 8] -= 16
    return signed[:original_count]


def _c_identifier(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]", "_", name)


def _format_c_float(value) -> str:
    """Format a valid C floating literal, including exact integral values."""
    text = f"{float(value):.9g}"
    if "." not in text and "e" not in text.lower():
        text += ".0"
    return text + "f"


def _write_array(output, c_type: str, name: str, values: Iterable, formatter, per_line: int):
    values = list(values)
    output.write(f"static const {c_type} {name}[{len(values)}] = {{\n  ")
    for index, value in enumerate(values):
        output.write(formatter(value))
        if index + 1 != len(values):
            output.write(", ")
        if (index + 1) % per_line == 0 and index + 1 != len(values):
            output.write("\n  ")
    output.write("\n};\n\n")


def prepare_ptq_export_model(
    model_name: str,
    precision: str,
    calibration_strategy: str = "stratified",
    calibration_samples: int = 500,
    calibration_seed: int = 42,
) -> QuantizedModelWrapper:
    """Build the exact calibrated wrapper used by the PTQ audit."""
    precision = precision.upper()
    if precision not in PRECISION_CONFIGS:
        raise ValueError(f"Unknown precision {precision}; choose from {tuple(PRECISION_CONFIGS)}")

    checkpoint = os.path.join(CHECKPOINT_DIR, f"{model_name}_fp32_best.pth")
    base_model = get_model(model_name, num_classes=5)
    base_model.load_state_dict(
        torch.load(checkpoint, weights_only=True, map_location="cpu")
    )
    base_model.eval()

    data = load_data()
    calibration_x, calibration_rr, _ = build_calibration_dataset(
        data,
        strategy=calibration_strategy,
        num_samples=calibration_samples,
        random_seed=calibration_seed,
    )
    weight_bits, activation_bits = PRECISION_CONFIGS[precision]
    wrapper = QuantizedModelWrapper(
        base_model,
        weight_bits=weight_bits,
        activation_bits=activation_bits,
        percentile=100.0,
    )
    wrapper.record_activations(calibration_x, calibration_rr)
    wrapper.finalize_calibration()
    wrapper.eval()
    return wrapper


def export_model_to_c(
    model_name: str,
    precision: str = "W4A8",
    calibration_strategy: str = "stratified",
    calibration_samples: int = 500,
    calibration_seed: int = 42,
) -> Tuple[int, int]:
    """Export one audited PTQ configuration and a machine-readable manifest."""
    precision = precision.upper()
    if precision not in PRECISION_CONFIGS:
        raise ValueError(f"Unknown precision {precision}; choose from {tuple(PRECISION_CONFIGS)}")
    if calibration_strategy not in ("stratified", "n_only_stress"):
        raise ValueError("C export supports stratified or N-only stress calibration")

    os.makedirs(FIRMWARE_DIR, exist_ok=True)
    stem = f"{model_name}_{precision.lower()}_{calibration_strategy}"
    header_path = os.path.join(FIRMWARE_DIR, f"{stem}_weights.h")
    manifest_path = os.path.join(FIRMWARE_DIR, f"{stem}_manifest.json")
    wrapper = prepare_ptq_export_model(
        model_name,
        precision,
        calibration_strategy,
        calibration_samples,
        calibration_seed,
    )
    model = wrapper.model
    weight_bits, activation_bits = PRECISION_CONFIGS[precision]
    allowed_low_bit_names = quantized_weight_names(model)

    manifest: Dict = {
        "model": model_name,
        "precision": precision,
        "weight_bits": weight_bits,
        "activation_bits": activation_bits,
        "calibration": {
            "strategy": calibration_strategy,
            "samples": calibration_samples,
            "seed": calibration_seed,
        },
        "batchnorm_folding": wrapper.folded_batch_norms,
        "runtime_scope": "serialization only; not bit-exact CMSIS-NN validation",
        "tensors": [],
        "activation_scales": {},
    }

    packed_weight_bytes = 0
    weight_scale_bytes = 0
    fp32_auxiliary_bytes = 0
    total_parameter_elements = 0
    header_guard = f"ECG_{stem.upper()}_WEIGHTS_H".replace("-", "_")

    with open(header_path, "w") as output:
        output.write(f"/* Auto-generated audited PTQ export: {model_name.upper()} {precision}.\n")
        output.write(" * Low-bit tensors: Conv1d/Linear weights only.\n")
        output.write(" * FP32 tensors: biases, LayerNorm, positional embeddings, and auxiliaries.\n")
        output.write(" * This header is not evidence of bit-exact CMSIS-NN execution. */\n")
        output.write(f"#ifndef {header_guard}\n#define {header_guard}\n\n#include <stdint.h>\n\n")
        output.write(f"#define ECG_WEIGHT_BITS {weight_bits}\n")
        output.write(f"#define ECG_ACTIVATION_BITS {activation_bits}\n\n")

        for name, parameter in model.named_parameters():
            data = parameter.detach().cpu().numpy()
            element_count = int(data.size)
            total_parameter_elements += element_count
            clean_name = _c_identifier(name)

            if name in allowed_low_bit_names:
                quantizer = wrapper.weight_quantizers.get(name)
                if quantizer is None or quantizer.scale is None:
                    raise RuntimeError(f"Missing calibrated weight scale for {name}")
                if weight_bits == 4:
                    packed, original_count, scale = pack_int4_weights(
                        data, scale=quantizer.scale
                    )
                    _write_array(
                        output, "uint8_t", f"{clean_name}_packed_w4", packed,
                        lambda value: f"0x{int(value):02x}", 16,
                    )
                    storage_bytes = int(packed.size)
                    storage = "packed_int4"
                    packed_weight_bytes += storage_bytes
                    assert original_count == element_count
                else:
                    quantized, scale = quantize_symmetric(
                        data, bits=8, scale=quantizer.scale
                    )
                    _write_array(
                        output, "int8_t", f"{clean_name}_w8", quantized,
                        lambda value: str(int(value)), 20,
                    )
                    storage_bytes = int(quantized.size)
                    storage = "int8"
                    packed_weight_bytes += storage_bytes
                output.write(f"static const float {clean_name}_weight_scale = {scale:.9g}f;\n\n")
                weight_scale_bytes += 4
                manifest["tensors"].append({
                    "name": name,
                    "role": "conv_or_linear_weight",
                    "storage": storage,
                    "elements": element_count,
                    "bytes": storage_bytes,
                    "scale": scale,
                })
            else:
                flat = data.astype(np.float32, copy=False).reshape(-1)
                _write_array(
                    output, "float", f"{clean_name}_fp32", flat,
                    _format_c_float, 8,
                )
                storage_bytes = element_count * 4
                fp32_auxiliary_bytes += storage_bytes
                role = "bias" if name.endswith(".bias") else "fp32_parameter"
                manifest["tensors"].append({
                    "name": name,
                    "role": role,
                    "storage": "fp32",
                    "elements": element_count,
                    "bytes": storage_bytes,
                })

        # BatchNorm buffers disappear after folding. Remaining buffers are
        # explicit FP32 auxiliary state rather than low-bit weights.
        for name, buffer in model.named_buffers():
            data = buffer.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
            clean_name = _c_identifier(name)
            _write_array(
                output, "float", f"{clean_name}_buffer_fp32", data,
                _format_c_float, 8,
            )
            storage_bytes = int(data.size) * 4
            fp32_auxiliary_bytes += storage_bytes
            manifest["tensors"].append({
                "name": name,
                "role": "buffer",
                "storage": "fp32",
                "elements": int(data.size),
                "bytes": storage_bytes,
            })

        activation_scale_items = sorted(wrapper.act_quantizers.items())
        activation_scales = [quantizer.scale for _, quantizer in activation_scale_items]
        _write_array(
            output, "float", "ecg_activation_scales", activation_scales,
            _format_c_float, 8,
        )
        for name, quantizer in activation_scale_items:
            manifest["activation_scales"][name] = float(quantizer.scale)

        serialized_bytes = (
            packed_weight_bytes + fp32_auxiliary_bytes
            + weight_scale_bytes + 4 * len(activation_scales)
        )
        output.write(f"#define ECG_TOTAL_PARAMETER_ELEMENTS {total_parameter_elements}\n")
        output.write(f"#define ECG_LOW_BIT_WEIGHT_BYTES {packed_weight_bytes}\n")
        output.write(f"#define ECG_FP32_AUXILIARY_BYTES {fp32_auxiliary_bytes}\n")
        output.write(f"#define ECG_WEIGHT_SCALE_BYTES {weight_scale_bytes}\n")
        output.write(f"#define ECG_SERIALIZED_MODEL_BYTES {serialized_bytes}\n\n")
        output.write(f"#endif /* {header_guard} */\n")

    manifest["summary"] = {
        "parameter_elements": total_parameter_elements,
        "low_bit_weight_bytes": packed_weight_bytes,
        "fp32_auxiliary_bytes": fp32_auxiliary_bytes,
        "weight_scale_bytes": weight_scale_bytes,
        "activation_scale_bytes": 4 * len(wrapper.act_quantizers),
        "serialized_model_bytes": serialized_bytes,
    }
    with open(manifest_path, "w") as output:
        json.dump(manifest, output, indent=2)

    print(f"Exported {model_name.upper()} {precision} ({calibration_strategy})")
    print(f"  Header:   {header_path}")
    print(f"  Manifest: {manifest_path}")
    print(f"  Low-bit weights: {packed_weight_bytes:,} bytes")
    print(f"  FP32 auxiliaries: {fp32_auxiliary_bytes:,} bytes")
    print(f"  Weight scales: {weight_scale_bytes:,} bytes")
    print(f"  Serialized total: {serialized_bytes:,} bytes\n")
    return total_parameter_elements, serialized_bytes


def export_sample_test_beats():
    """Extract sample beats (Normal, PVC, SVEB) to verify C execution."""
    data_path = os.path.join(DATA_DIR, "mitbih_processed.npz")
    data = np.load(data_path)
    X_test = data["X_test"]
    rr_test = data["rr_test"]
    y_test = data["y_test"]

    model = get_model("cnn")
    model.load_state_dict(torch.load(
        os.path.join(CHECKPOINT_DIR, "cnn_fp32_best.pth"),
        weights_only=True, map_location="cpu",
    ))
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(X_test).unsqueeze(1)
        rr = torch.from_numpy(rr_test)
        preds = torch.argmax(model(x, rr), dim=1).numpy()

    sample_indices = {}
    for class_index, class_name in ((0, "N"), (1, "S"), (2, "V")):
        matching = np.where((y_test == class_index) & (preds == class_index))[0]
        sample_indices[class_name] = (
            matching[0] if len(matching) else np.where(y_test == class_index)[0][0]
        )

    samples_header = os.path.join(FIRMWARE_DIR, "sample_ecg_beats.h")
    with open(samples_header, "w") as output:
        output.write("/* Sample ECG heartbeats for the Cortex-M testbench. */\n")
        output.write("#ifndef SAMPLE_ECG_BEATS_H\n#define SAMPLE_ECG_BEATS_H\n\n#include <stdint.h>\n\n")
        for class_name, index in sample_indices.items():
            beat = X_test[index].flatten()
            rr = rr_test[index]
            label = y_test[index]
            _write_array(
                output, "float", f"sample_beat_{class_name}", beat,
                lambda value: f"{float(value):.5f}f", 10,
            )
            output.write(
                f"static const float sample_rr_{class_name}[2] = "
                f"{{{rr[0]:.5f}f, {rr[1]:.5f}f}};\n"
            )
            output.write(f"static const int sample_label_{class_name} = {label};\n\n")
        output.write("#endif /* SAMPLE_ECG_BEATS_H */\n")
    print(f"Exported sample test beats to {samples_header}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the audited ECG PTQ contract")
    parser.add_argument("--model", choices=("cnn", "tcn", "transformer", "all"), default="all")
    parser.add_argument("--precision", choices=tuple(PRECISION_CONFIGS) + ("all",), default="all")
    parser.add_argument(
        "--calibration",
        choices=("stratified", "n_only_stress"),
        default="stratified",
    )
    parser.add_argument("--calibration-samples", type=int, default=500)
    parser.add_argument("--calibration-seed", type=int, default=42)
    parser.add_argument("--export-samples", action="store_true")
    args = parser.parse_args()

    if args.export_samples:
        export_sample_test_beats()
    models = ("cnn", "tcn", "transformer") if args.model == "all" else (args.model,)
    precisions = tuple(PRECISION_CONFIGS) if args.precision == "all" else (args.precision,)
    for selected_model in models:
        for selected_precision in precisions:
            export_model_to_c(
                selected_model,
                selected_precision,
                calibration_strategy=args.calibration,
                calibration_samples=args.calibration_samples,
                calibration_seed=args.calibration_seed,
            )
