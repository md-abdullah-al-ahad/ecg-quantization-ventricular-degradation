"""
cortex_m_profiler.py - ARM Cortex-M Hardware & Energy Consumption Profiler

Profiles microcontroller memory footprint, execution clock cycles, latency,
and coin-cell battery lifetime across architectures (1D CNN, TCN, Tiny Transformer)
and numerical precisions (FP32, INT8, INT4).

Target Hardware Profiles:
1. ARM Cortex-M4 (e.g., STM32F401, nRF52840):
   - Clock: 64 MHz
   - SIMD: Dual 16-bit MAC (SMLAD instruction)
   - Active Power: 3.0V @ 10 mA = 30 mW
   - Sleep Power: 3.0V @ 2.0 uA = 6.0 uW
2. ARM Cortex-M55 (with Helium MVE vector extensions):
   - Clock: 150 MHz
   - Vector MAC: 4x 8-bit MAC per cycle (VMLAV instruction)
   - Active Power: 3.0V @ 25 mA = 75 mW
   - Sleep Power: 3.0V @ 3.0 uA = 9.0 uW

Battery Specification:
- Standard CR2032 Lithium Coin Cell: 3.0V, 220 mAh = 660 mWh = 2,376,000 mJ
- Continuous 1 Hz Ambulatory Cardiac Telemetry (86,400 heartbeats/day)
- NOTE: ALL VALUES COMPUTED IN THIS PROFILER ARE ANALYTICAL ESTIMATES, NOT DIRECT HARDWARE MEASUREMENTS.
"""

import os
import json
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Architectural MAC & Peak Activation Specifications
# Derived from layer-wise tensor shapes:
ARCH_SPECS = {
    "cnn": {
        "name": "1D CNN Baseline",
        "params": 11957,
        # Layer MACs:
        # Conv1: 1 * 16 * 7 * 99 = 11,088
        # Conv2: 16 * 32 * 5 * 25 = 64,000
        # Conv3: 32 * 64 * 3 * 12 = 73,728
        # RR FC: 2 * 16 = 32
        # FC1: 80 * 32 = 2,560
        # FC2: 32 * 5 = 160
        "total_macs": 151568,
        # Peak intermediate buffer (Conv1 out: 16 * 99 = 1,584 elements)
        "peak_act_elements": 1584,
        # Code size overhead for inference runtime in Flash (KB)
        "code_kb": {
            "fp32": 4.8,
            "int8": 3.6,
            "int4": 3.9
        }
    },
    "tcn": {
        "name": "Temporal ConvNet (TCN)",
        "params": 12517,
        # 3 blocks of dilated convs (2 convs per block):
        # Stem: 1 * 24 * 5 * 99 = 11,880
        # Block 1-3: 6 * (24 * 24 * 3 * 99) = 1,026,432
        # Linear head: rr: 2*16=32, fc1: 40*32=1280, fc2: 32*5=160, total: 1472
        "total_macs": 1039784,
        "peak_act_elements": 24 * 99,  # 2,376 elements
        "code_kb": {
            "fp32": 5.2,
            "int8": 4.1,
            "int4": 4.4
        }
    },
    "transformer": {
        "name": "Tiny Transformer (Busia et al.)",
        "params": 6643,
        # Conv embed: 1 * 16 * 3 * 66 = 3,168
        # Q, K, V proj: 3 * (16 * 16 * 66) = 50,688
        # Attn scores (8 heads * 66 * 66 * 2): 69,696
        # Context matmul (8 heads * 66 * 2 * 66): 69,696
        # Out proj: 16 * 16 * 66 = 16,896
        # FFN: (16 * 128 * 66) + (128 * 16 * 66) = 270,336
        # RR projection: 2 * 2 = 4
        # Classifier: 18 * 5 = 90
        "total_macs": 480574,
        # Peak intermediate buffer under micro-tiled streaming attention schedule:
        # Micro-tiling evaluates attention one query token at a time with online softmax,
        # bounding the intermediate attention buffer to 1 * 66 elements.
        # Peak activation buffer is thus 66 * 16 = 1,056 elements (yielding 2.3 KB SRAM in INT8/INT4).
        # Note: A naive un-tiled implementation materializing the full multi-head attention
        # tensor (8 heads * 66 * 66 = 34,848 elements) would require 136.1 KiB in FP32 / 34.0 KiB in INT8.
        "peak_act_elements": 1056,
        "untiled_attention_elements": 8 * 66 * 66,  # 34,848 elements (136.1 KiB in FP32)
        "code_kb": {
            "fp32": 5.8,
            "int8": 4.5,
            "int4": 4.8
        }
    }
}


def profile_hardware(arch_key: str, precision: str, mcu: str = "cortex_m4"):
    spec = ARCH_SPECS[arch_key]
    params = spec["params"]
    macs = spec["total_macs"]
    peak_elems = spec["peak_act_elements"]

    # 1. Flash Memory Footprint (Weights + Code)
    if precision == "fp32":
        weight_bytes = params * 4
        act_bytes_per_elem = 4
    elif precision == "int8":
        weight_bytes = params * 1 + 256  # includes scales & offsets
        act_bytes_per_elem = 1
    elif precision == "int4":
        weight_bytes = int(np.ceil(params * 0.5)) + 256  # packed nibbles + scales
        act_bytes_per_elem = 1  # activations in INT8
    else:
        raise ValueError(f"Unknown precision: {precision}")

    code_bytes = int(spec["code_kb"][precision] * 1024)
    total_flash_bytes = weight_bytes + code_bytes
    total_flash_kb = total_flash_bytes / 1024.0

    # 2. SRAM Tensor Arena Memory Footprint
    # Ping-pong double buffering for activations + input buffer (198 + 2)
    sram_arena_bytes = (peak_elems * 2 + 200) * act_bytes_per_elem
    total_sram_kb = sram_arena_bytes / 1024.0

    # 3. Execution Cycles & Latency
    if mcu == "cortex_m4":
        freq_mhz = 64.0
        p_active_mw = 30.0   # 3.0V * 10mA
        p_sleep_uw = 6.0     # 3.0V * 2uA

        # Cycle efficiency (Cycles per MAC):
        # INT8 uses CMSIS-NN SMLAD (dual MAC) -> ~1.1 cycles/MAC
        # INT4 uses unpacked nibble SIMD -> ~1.3 cycles/MAC
        # FP32 uses single-precision FPU -> ~2.2 cycles/MAC
        if precision == "fp32":
            cycles_per_mac = 2.2
        elif precision == "int8":
            cycles_per_mac = 1.1
        elif precision == "int4":
            cycles_per_mac = 1.35
        total_cycles = int(macs * cycles_per_mac)

    elif mcu == "cortex_m55":
        freq_mhz = 150.0
        p_active_mw = 75.0   # 3.0V * 25mA
        p_sleep_uw = 9.0     # 3.0V * 3uA

        # Helium MVE executes 4x 8-bit MACs per beat:
        if precision == "fp32":
            cycles_per_mac = 1.1
        elif precision == "int8":
            cycles_per_mac = 0.35
        elif precision == "int4":
            cycles_per_mac = 0.40
        total_cycles = int(macs * cycles_per_mac)
    else:
        raise ValueError(f"Unknown MCU: {mcu}")

    latency_ms = (total_cycles / (freq_mhz * 1e6)) * 1000.0  # ms
    latency_sec = latency_ms / 1000.0

    # 4. Energy Consumption per Heartbeat (Continuous 1 Hz Ambulatory Monitoring)
    # 1 second window = latency_sec in active mode + (1.0 - latency_sec) in deep sleep
    e_active_uj = (p_active_mw * 1e-3) * latency_sec * 1e6   # microjoules
    e_sleep_uj = (p_sleep_uw * 1e-6) * max(0.0, 1.0 - latency_sec) * 1e6
    e_total_uj_per_beat = e_active_uj + e_sleep_uj

    # 5. Battery Longevity (CR2032: 2,376,000 mJ = 2.376e9 uJ)
    cr2032_uj = 2.376e9
    beats_per_day = 86400
    daily_energy_uj = e_total_uj_per_beat * beats_per_day
    battery_days = cr2032_uj / daily_energy_uj
    battery_months = battery_days / 30.4375

    return {
        "arch": arch_key,
        "name": spec["name"],
        "precision": precision,
        "mcu": mcu,
        "flash_kb": total_flash_kb,
        "weight_kb": weight_bytes / 1024.0,
        "sram_kb": total_sram_kb,
        "macs": macs,
        "cycles": total_cycles,
        "latency_ms": latency_ms,
        "duty_cycle_pct": (latency_sec / 1.0) * 100.0,
        "e_per_beat_uj": e_total_uj_per_beat,
        "battery_days": battery_days,
        "battery_months": battery_months
    }


def run_full_benchmark():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_results = []

    print("=" * 115)
    print("ARM CORTEX-M HARDWARE DEPLOYMENT & ENERGY BENCHMARK (CR2032 COIN-CELL LIFETIME)")
    print("=" * 115)
    print(f"{'Architecture':26s} | {'Prec':5s} | {'Flash':7s} | {'SRAM':6s} | {'Cycles':9s} | {'Latency':8s} | {'Energy/Beat':11s} | {'Battery Life':14s}")
    print("-" * 115)

    for arch in ["cnn", "tcn", "transformer"]:
        for prec in ["fp32", "int8", "int4"]:
            res = profile_hardware(arch, prec, mcu="cortex_m4")
            all_results.append(res)
            print(f"{res['name']:26s} | {prec.upper():5s} | {res['flash_kb']:5.1f} KB | {res['sram_kb']:4.1f} KB | {res['cycles']:9,d} | {res['latency_ms']:6.2f} ms | {res['e_per_beat_uj']:7.2f} uJ | {res['battery_days']:5.0f} d ({res['battery_months']:4.1f} mo)")
        print("-" * 115)

    out_file = os.path.join(RESULTS_DIR, "cortex_m_hardware_benchmark.json")
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved hardware benchmark to {out_file}")


if __name__ == "__main__":
    run_full_benchmark()
