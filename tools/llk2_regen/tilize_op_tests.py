#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of the llk2::tilize op: the 2.0 kernel (compare/kernels/compute/tilize_op_llk2.cpp,
llk::tilize<mods> + pack) against its 1.0 twin (tilize_op.cpp: tilize_init/block/uninit, fast_tilize_*), same
inputs, through compare.py op, bit-exact tolerance (class data_movement); plus negative controls that must fail.
Formats, modes and widths are the traced ones (evidence/op:llk2::tilize/apis_rows.json).

The harness streams tiles: a block of `block` input pages is read as one row-major tile row (32 rows of
32 * block datums), so the golden reorders the input's tile bytes into rows (x0 viewed as the L1 stream).

Usage: tilize_op_tests.py specs                    # (re)write compare/specs/tilize/*.json
       tilize_op_tests.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in OUT_DIR/summary.txt
       tilize_op_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
                                                   # side A of run A_DIR against side B of run B_DIR (same inputs)
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import copy_op_tests as base  # noqa: E402  (run/cross drivers, formats, tolerance)

SPECS = HERE / "compare" / "specs" / "tilize"
V1 = "tools/llk2_regen/compare/kernels/compute/tilize_op.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/tilize_op_llk2.cpp"
COPY2 = "tools/llk2_regen/compare/kernels/compute/copy_op_llk2.cpp"
FMT = {**base.FMT}
SPECIALS = base.SPECIALS
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32"}}
FAST = {"FAST_TILIZE": "1"}
SKIP_REMAP = {"FAST_SKIP_REMAP": "1"}
EXACT = {"TILIZE_EXACT": "1"}


def golden(rows: int, width: int) -> str:
    # x0 [1, 1, 32 rows, 32 width]: each tile row's tiles in L1 (faces in order) read as 32 rows of 32 * width.
    return (
        f"x0.reshape({rows}, 2, 16, {width}, 2, 16).permute(0, 3, 1, 4, 2, 5).reshape(1, 1, {32 * rows}, {32 * width})"
    )


def case(name, dtype, fp32_dest, width, rows=4, out_dtype=None, a=None, a_defines=None, b_defines=None, b_kernel=V2):
    out_dtype = out_dtype or dtype
    shape = [1, 1, 32 * rows, 32 * width]
    inp = {"shape": shape, "dtype": dtype, "dist": "activation", "block": width, "special": SPECIALS}
    if dtype == "uint16":
        inp = {"shape": shape, "dtype": dtype, "dist": "randint", "params": {"lo": 0, "hi": 65536}, "block": width}
    return name, {
        "name": f"tilize_op_{name}",
        "pattern": "eltwise",
        "seed": 29,
        "cores": 2,
        "inputs": [inp],
        "output": {"dtype": out_dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest},
        "a": {"kernel": V1, **(a or {}), "defines": {**(a_defines or {})}},
        "b": {
            "kernel": b_kernel,
            "named_compile_args": {"in0_format": FMT[dtype], "out_format": FMT[out_dtype]},
            "defines": {"LLK2_DEST_FP32": "1" if fp32_dest else "0", **(b_defines or {})},
        },
        "golden": golden(rows, width),
        "tolerance_class": "data_movement",
    }


CASES = dict(
    [
        # Exact Float32, UnpackToDestFp32 straight to Dest (tilize / tilize_with_val_padding of the DiT's fp32
        # vectors: widths 1 .. 80 tiles, 2560 = 80 tiles).
        case("fp32_d32_w1", "float32", True, 1, a=UTD),
        case("fp32_d32_w12", "float32", True, 12, a=UTD),
        # (80 tiles of fp32 double-buffered in and out need 1.31 MB of CBs > the harness budget; 64 is the widest
        # row that fits, and ttnn splits a wider row into blocks the same way.)
        case("fp32_d32_w64", "float32", True, 64, rows=2, a=UTD),
        # Fast bf16 with a 16-bit Dest (tilize_metal2, embeddings): BH chunks [4,4,4], [4,4,2,3], [4,2], [3], [2],
        # 24, 128 tiles; width 1 falls back to the exact path.
        case("bf16_d16_fast_w12", "bfloat16", False, 12, a_defines=FAST),
        case("bf16_d16_fast_w13", "bfloat16", False, 13, a_defines=FAST),
        case("bf16_d16_fast_w6", "bfloat16", False, 6, a_defines=FAST),
        case("bf16_d16_fast_w3", "bfloat16", False, 3, a_defines=FAST),
        case("bf16_d16_fast_w2", "bfloat16", False, 2, a_defines=FAST),
        case("bf16_d16_fast_w24", "bfloat16", False, 24, rows=2, a_defines=FAST),
        case("bf16_d16_fast_w128", "bfloat16", False, 128, rows=2, a_defines=FAST),
        case("bf16_d16_w1", "bfloat16", False, 1, a_defines=FAST),
        # Fast bf16 with a 32-bit Dest (conv3d's im2col tilize; remap set by hand, then the skip-remap init).
        case("bf16_d32_fast_w6", "bfloat16", True, 6, a_defines=FAST),
        case("bf16_d32_fast_skip_remap_w12", "bfloat16", True, 12, a_defines=SKIP_REMAP),
        # Exact bf16 with a 32-bit Dest (VAE layernorm's tilize_block, block 4) and with a 16-bit Dest.
        case("bf16_d32_exact_w4", "bfloat16", True, 4, b_defines=EXACT),
        case("bf16_d16_exact_w4", "bfloat16", False, 4, b_defines=EXACT),
        # UInt16 (permute's tilize of one tile; and a wider row).
        case("uint16_d16_w1", "uint16", False, 1),
        case("uint16_d16_w4", "uint16", False, 4),
        # Block-float output of the fast plan (not traced: the brief's format set).
        case("bf16_to_bfp8_d16_fast_w12", "bfloat16", False, 12, out_dtype="bfloat8_b", a_defines=FAST),
        # Negative controls: each must fail at bit-exact tolerance (2.0 copies the tiles without tilizing).
        case("neg_no_tilize_bf16", "bfloat16", False, 4, a_defines=FAST, b_kernel=COPY2),
        case("neg_no_tilize_fp32", "float32", True, 4, a=UTD, b_kernel=COPY2),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
    for name, spec in CASES.items():
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"wrote {len(CASES)} specs to {SPECS}")


def cross(out_dir: Path, a_dir: Path, b_dir: Path, names: list[str]):
    sys.path.insert(0, str(HERE / "compare"))
    import torch
    from cmp_metrics import compute_metrics, verdict

    out_dir.mkdir(parents=True, exist_ok=True)
    lines, bad = [], 0
    for name in names or [n for n in CASES if not n.startswith("neg_")]:
        pa = torch.load(a_dir / "pt" / f"tilize_op_{name}.pt")
        pb = torch.load(b_dir / "pt" / f"tilize_op_{name}.pt")
        same_in = all(torch.equal(x, y) for x, y in zip(pa["inputs"], pb["inputs"]))
        m = compute_metrics(pa["a"], pb["b"])
        ok, _ = verdict(m, base.BIT)
        ok = ok and same_in
        bad += 0 if ok else 1
        line = (
            f"{'OK ' if ok else 'BAD'} {name} same_inputs={same_in} pcc={m.get('pcc')} max_abs={m.get('max_abs')} "
            f"max_rel={m.get('max_rel')} bit_exact={m.get('bit_exact')}"
        )
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text(f"A: {a_dir}\nB: {b_dir}\n" + "\n".join(lines) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    base.SPECS, base.CASES = SPECS, CASES
    if len(sys.argv) >= 2 and sys.argv[1] == "specs":
        write_specs()
    elif len(sys.argv) >= 5 and sys.argv[1] == "cross":
        sys.exit(cross(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "run":
        sys.exit(base.run(Path(sys.argv[2]), sys.argv[3:]))
    else:
        print(__doc__)
        sys.exit(2)
