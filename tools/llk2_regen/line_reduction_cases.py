#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""k:reduce_scatter_minimal_async_line_reduction_* op-level tests: the real 1.0 compute kernel
(ttnn/.../reduce_scatter_minimal_async/device/kernels/line_reduction.cpp) against its 2.0 twin
(tt_metal/tt-llk/llk2/kernels/line_reduction.cpp), both unchanged, through compare.py op on one chip: the harness
streams the two summands (c_0 = the input slice, c_1 = the intermediate) in blocks of tile_granularity tiles and
writes c_16; both kernels get the traced compile-time args with c_16 as the output buffer and runtime_rows = 0, and
runtime args [1 step, start, num_tiles, worker 0, 1 worker] ("compute_rt"). Tolerance class eltwise_fpu
(bit-exact, nonfinite 0). Cases: the three traced variants (formats, Dest mode, tile_granularity, slice_Wt) at their
per-device output sizes (full: board; reduced v1 rows: ttsim), a ragged last step (start 1 or 3: the n < G path;
the unwritten tail tile of each core is the same stale output-buffer page on both sides), untraced Dest/format pairs
the factory also accepts, and a negative control (2.0 skips one tile per core) that must fail.

Usage: line_reduction_cases.py specs                    # (re)write compare/specs/line_reduction/*.json
       line_reduction_cases.py run OUT_DIR [CASE ...]   # run every case (or the named ones); OUT_DIR/summary.txt
       line_reduction_cases.py list
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "line_reduction"
V1 = "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/kernels/line_reduction.cpp"
V2 = "tt_metal/tt-llk/llk2/kernels/line_reduction.cpp"
FMT = {"bfloat16": 5, "float32": 0}
SHORT = {"bf16": "bfloat16", "fp32": "float32"}
BIT = {"bit_exact": True, "nonfinite": 0}
SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "denorm"]}
CORES = 8  # the traced op's worker cores: 2 links x 2 directions x 2 workers per link


def case(name, fmt, fp32_dest, g, wt, rows, start=0, b_start=None, cores=CORES):
    """One comparison: per-device output [1, 1, rows, 32 * wt] summed from two inputs of that shape."""
    d = SHORT[fmt]
    shape = [1, 1, rows, 32 * wt]
    inputs = [
        {"shape": shape, "dtype": d, "dist": "activation", "special": SPECIALS, "block": g},
        {"shape": shape, "dtype": d, "dist": "activation", "special": SPECIALS},
    ]
    ct = [0, 1, 16, g, 1, 1, wt, 0]
    b_rt = [1, start if b_start is None else b_start, "num_tiles", 0, 1]
    return name, {
        "name": f"line_reduction_{name}",
        "pattern": "eltwise",
        "seed": 31,
        "cores": cores,
        "inputs": inputs,
        "output": {"dtype": d},
        "common": {
            "math_fidelity": "HiFi4",
            "fp32_dest_acc_en": fp32_dest,
            "compile_args": ct,
        },
        "a": {"kernel": V1, "compute_rt": [1, start, "num_tiles", 0, 1]},
        "b": {
            "kernel": V2,
            "compute_rt": b_rt,
            "named_compile_args": {"in_format": FMT[d], "out_format": FMT[d]},
            "defines": {"LLK2_DEST_FP32": "1" if fp32_dest else "0", "LLK2_MATH_FIDELITY": "4"},
        },
        "golden": "x0 + x1",
        "tolerance_class": "eltwise_fpu",
    }


# Traced variants (kernels.json): f264b95c bf16 16-bit Dest G=8 slice_Wt=80 (out 16384x2560 per device),
# 9436ab6d fp32 32-bit Dest G=4 slice_Wt=480 (out 1x15360, one padded tile row), dce9aabe bf16 G=8 slice_Wt=64
# (out 512x2048). All HiFi4 (add runs LoFi anyway), Default unpack, half-Dest sync.
CASES = dict(
    [
        case("v1_f264b95c_bf16_d16_g8_rows512", "bf16", False, 8, 80, 512),
        case("v1_f264b95c_bf16_d16_g8_full", "bf16", False, 8, 80, 16384),
        case("v2_9436ab6d_fp32_d32_g4_full", "fp32", True, 4, 480, 32),
        case("v3_dce9aabe_bf16_d16_g8_full", "bf16", False, 8, 64, 512),
        # Ragged last step: 1.0 adds and packs only the n < G tiles left.
        case("ragged_bf16_d16_g8_n7", "bf16", False, 8, 64, 512, start=1),
        case("ragged_fp32_d32_g4_n3", "fp32", True, 4, 480, 32, start=1),
        case("ragged_fp32_d32_g4_n1", "fp32", True, 4, 480, 32, start=3),
        # Untraced pairs the factory also accepts (bf16 with a 32-bit Dest: G=4; fp32 CBs with a 16-bit Dest: G=8).
        case("extra_bf16_d32_g4", "bf16", True, 4, 64, 512),
        case("extra_fp32_d16_g8", "fp32", False, 8, 64, 256),
        # Negative control: 2.0 starts one tile late (each core's first tile is never added): must fail.
        case("neg_skip_first_tile", "bf16", False, 8, 64, 512, b_start=1),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
    for old in SPECS.glob("*.json"):
        old.unlink()
    for name, spec in CASES.items():
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"wrote {len(CASES)} specs to {SPECS}")


def run(out_dir: Path, names: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    root = HERE.parents[1]
    cmp = [sys.executable, str(HERE / "compare" / "compare.py"), "op"]
    lines, bad = [], 0
    for name in names or list(CASES):
        want = 1 if name.startswith("neg_") else 0
        res = out_dir / f"{name}.json"
        log = out_dir / f"{name}.log"
        with open(log, "w") as f:
            rc = subprocess.call(
                cmp + ["--spec", str(SPECS / f"{name}.json"), "--tol", json.dumps(BIT), "--out", str(res)],
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=root,
                env=os.environ.copy(),
            )
        m = {}
        try:
            r = json.loads(res.read_text())
            m = (r.get("outputs") or [{}])[0].get("metrics", {})
        except Exception:
            pass
        ok = rc == want
        bad += 0 if ok else 1
        line = (
            f"{'OK ' if ok else 'BAD'} {name} rc={rc} want={want} pcc={m.get('pcc')} max_abs={m.get('max_abs')} "
            f"max_rel={m.get('max_rel')} ulp_max={m.get('ulp_max')} bit_exact={m.get('bit_exact')} "
            f"nonfinite_mismatch={m.get('nonfinite_mismatch')}"
        )
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "specs":
        write_specs()
    elif len(sys.argv) >= 2 and sys.argv[1] == "list":
        print("\n".join(CASES))
    elif len(sys.argv) >= 3 and sys.argv[1] == "run":
        sys.exit(run(Path(sys.argv[2]), sys.argv[3:]))
    else:
        print(__doc__)
        sys.exit(2)
