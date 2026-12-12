#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of the llk2::copy op: the 2.0 kernel (compare/kernels/compute/copy_op_llk2.cpp, llk::copy<mods>)
against its 1.0 twin (copy_op.cpp: copy_tile, copy_block, transpose_tile, unary_bcast, SDPA's direct inits) on the
same inputs, through compare.py op, bit-exact tolerance (class data_movement); plus negative controls that must fail.
Formats and modes are the traced ones (evidence/op:llk2::copy/apis_rows.json).

Usage: copy_op_tests.py specs                    # (re)write compare/specs/copy/*.json
       copy_op_tests.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in OUT_DIR/summary.txt,
                                                 # tensors in OUT_DIR/pt/
       copy_op_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
                                                 # compare side A of run A_DIR with side B of run B_DIR (same inputs
                                                 # checked), e.g. 1.0 built with one compiler against 2.0 with another
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "copy"
V1 = "tools/llk2_regen/compare/kernels/compute/copy_op.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/copy_op_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0, "bfloat8_b": 6, "uint16": 9}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SPECIALS = {"fraction": 0.002, "values": ["zero", "-zero", "max", "-max"]}
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32"}}
SHAPE = [1, 2, 64, 256]
TILES = "x0.reshape(1, 2, 2, 32, 8, 32)"  # [.., tile row, datum row, tile col, datum col]
GOLDEN = {
    "plain": "x0",
    "seed": "x0.reshape(1, 2, 2, 2, 16, 8, 2, 16).transpose(4, 7).reshape(1, 2, 64, 256)",
    "transpose": f"{TILES}.transpose(3, 5).reshape(1, 2, 64, 256)",
    "row": f"{TILES}[:, :, :, 0:1].expand(1, 2, 2, 32, 8, 32).reshape(1, 2, 64, 256)",
    "col": f"{TILES}[..., 0:1].expand(1, 2, 2, 32, 8, 32).reshape(1, 2, 64, 256)",
    "scalar": f"{TILES}[:, :, :, 0:1, :, 0:1].expand(1, 2, 2, 32, 8, 32).reshape(1, 2, 64, 256)",
}
OP_DEFINES = {
    "plain": {},
    "seed": {"SEED_WITHIN_FACE": "1"},
    "transpose": {"COPY_TRANSPOSE": "1"},
    "row": {"BCAST_ROW": "1"},
    "col": {"BCAST_COL": "1"},
    "scalar": {"BCAST_SCALAR": "1"},
}


def case(
    name, dtype, fp32_dest, op="plain", out_dtype=None, a=None, b_defines=None, a_defines=None, b_op=None, special=True
):
    """op: the 1.0 side's operation (and the 2.0 side's unless b_op is given)."""
    out_dtype = out_dtype or dtype
    inp = {"shape": SHAPE, "dtype": dtype, "dist": "activation"}
    if dtype == "uint16":
        inp = {"shape": SHAPE, "dtype": dtype, "dist": "randint", "params": {"lo": 0, "hi": 65536}}
    elif special:
        inp["special"] = SPECIALS
    b_op = b_op or op
    return name, {
        "name": f"copy_op_{name}",
        "pattern": "eltwise",
        "seed": 23,
        "cores": 2,
        "inputs": [inp],
        "output": {"dtype": out_dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest},
        "a": {"kernel": V1, **(a or {}), "defines": {**OP_DEFINES[op], **(a_defines or {})}},
        "b": {
            "kernel": V2,
            "named_compile_args": {"in0_format": FMT[dtype], "out_format": FMT[out_dtype]},
            "defines": {**OP_DEFINES[b_op], "LLK2_DEST_FP32": "1" if fp32_dest else "0", **(b_defines or {})},
        },
        "golden": GOLDEN[op],
        "tolerance_class": "data_movement",
    }


SRCA = {"COPY_VIA_SRCA": "1"}
CASES = dict(
    [
        # copy_tile: bf16 (SDPA statistics, eltwise), bf16 with fp32 Dest (SDPA, typecast bf16 -> fp32), fp32 Default
        # through SrcA (SDPA's fp32 statistics, DiT layernorm), fp32 UnpackToDestFp32 straight to Dest (binary_ng,
        # unary, softmax), fp32 -> bf16 straight (typecast), bfp8 (base format set).
        case("copy_bf16_d16", "bfloat16", False),
        case("copy_bf16_d32", "bfloat16", True),
        case("copy_fp32_d32_srca", "float32", True, b_defines=SRCA),
        case("copy_fp32_d32_straight", "float32", True, a=UTD),
        case("copy_fp32_to_bf16_d32_straight", "float32", True, out_dtype="bfloat16", a=UTD),
        case("copy_bfp8_d16", "bfloat8_b", False),
        # copy_block: bmm's reload of partials (bf16, 16-bit Dest).
        case("copy_block_bf16_d16", "bfloat16", False, a_defines={"COPY_BLOCK": "1"}),
        # SDPA's direct inits: within-face transpose only (reduce_c's running-max seed), on copy's plan.
        case(
            "seed_within_face_bf16_d16",
            "bfloat16",
            False,
            op="seed",
            special=False,
        ),
        # transpose_tile: bf16 (nlp_create_heads), UInt16 (permute), fp32 Default with fp32 Dest (DiT norms).
        case("transpose_bf16_d16", "bfloat16", False, op="transpose"),
        case("transpose_uint16_d16", "uint16", False, op="transpose"),
        case("transpose_fp32_d32", "float32", True, op="transpose"),
        case("transpose_bf16_d32", "bfloat16", True, op="transpose"),
        # unary_bcast: Row bf16 (ternary addc, binary_ng row), Col bf16 (binary_ng col), Col fp32 Default with fp32
        # Dest (layernorm_large_tensor); the rest of the matrix for the new .bcast.
        case("bcast_row_bf16_d16", "bfloat16", False, op="row"),
        case("bcast_col_bf16_d16", "bfloat16", False, op="col"),
        case("bcast_col_bf16_d16_after_copy", "bfloat16", False, op="col", a_defines={"PRE_COPY_INIT": "1"}),
        case("bcast_col_fp32_d32", "float32", True, op="col"),
        case("bcast_row_fp32_d32", "float32", True, op="row"),
        case("bcast_scalar_bf16_d16", "bfloat16", False, op="scalar"),
        case("bcast_scalar_fp32_d32", "float32", True, op="scalar"),
        case("bcast_row_bf16_d32", "bfloat16", True, op="row"),
        # Negative controls: each must fail at bit-exact tolerance.
        case("neg_transpose_missing", "bfloat16", False, op="transpose", b_op="plain"),
        case("neg_row_vs_col", "bfloat16", False, op="row", b_op="col"),
        case("neg_fp32_straight_vs_srca", "float32", True, a=UTD, b_defines=SRCA),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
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
                cmp
                + ["--spec", str(SPECS / f"{name}.json"), "--tol", json.dumps(BIT), "--out", str(res)]
                + ["--save", str(out_dir / "pt")],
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
            f"max_rel={m.get('max_rel')} bit_exact={m.get('bit_exact')} nonfinite={m.get('nonfinite_b', m.get('nonfinite'))}"
        )
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    return 1 if bad else 0


def cross(out_dir: Path, a_dir: Path, b_dir: Path, names: list[str]):
    sys.path.insert(0, str(HERE / "compare"))
    import torch
    from cmp_metrics import compute_metrics, verdict

    out_dir.mkdir(parents=True, exist_ok=True)
    lines, bad = [], 0
    for name in names or [n for n in CASES if not n.startswith("neg_")]:
        pa = torch.load(a_dir / "pt" / f"copy_op_{name}.pt")
        pb = torch.load(b_dir / "pt" / f"copy_op_{name}.pt")
        same_in = all(torch.equal(x, y) for x, y in zip(pa["inputs"], pb["inputs"]))
        m = compute_metrics(pa["a"], pb["b"])
        ok, _ = verdict(m, BIT)
        ok = ok and same_in
        bad += 0 if ok else 1
        line = (
            f"{'OK ' if ok else 'BAD'} {name} same_inputs={same_in} pcc={m.get('pcc')} max_abs={m.get('max_abs')} "
            f"max_rel={m.get('max_rel')} bit_exact={m.get('bit_exact')} nonfinite={m.get('nonfinite_b', m.get('nonfinite'))}"
        )
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text(f"A: {a_dir}\nB: {b_dir}\n" + "\n".join(lines) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "specs":
        write_specs()
    elif len(sys.argv) >= 5 and sys.argv[1] == "cross":
        sys.exit(cross(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "run":
        sys.exit(run(Path(sys.argv[2]), sys.argv[3:]))
    else:
        print(__doc__)
        sys.exit(2)
