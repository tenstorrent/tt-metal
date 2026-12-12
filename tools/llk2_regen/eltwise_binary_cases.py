#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""op:llk2::eltwise_binary tests: the 2.0 add / sub / mul (compare/kernels/compute/eltwise_binary_llk2.cpp) against
its 1.0 twin (eltwise_binary_bcast.cpp: add_tiles / sub_tiles / mul_tiles, any_tiles_bcast<ROW|COL|SCALAR>) on the
same inputs, through compare.py op, at the eltwise_fpu class tolerance (bit-exact); negative controls must fail.
Cases follow the traced Wan2.2 uses: formats, Dest modes and fidelities (see the item's evidence README).

Usage: eltwise_binary_cases.py specs                    # (re)write compare/specs/eltwise_binary/*.json
       eltwise_binary_cases.py run OUT_DIR [CASE ...]   # run every case (or the named ones); OUT_DIR/summary.txt
       eltwise_binary_cases.py list
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "eltwise_binary"
V1 = "tools/llk2_regen/compare/kernels/compute/eltwise_binary_bcast.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/eltwise_binary_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0, "bfloat8_b": 6, "bfloat4_b": 7}
SHORT = {"bf16": "bfloat16", "fp32": "float32", "bfp8": "bfloat8_b", "bfp4": "bfloat4_b"}
FID = {"lofi": ("LoFi", 0), "hifi2": ("HiFi2", 2), "hifi3": ("HiFi3", 3), "hifi4": ("HiFi4", 4)}
BIT = {"bit_exact": True, "nonfinite": 0}
SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "denorm"]}
OPS = {"add": "OP_ADD", "sub": "OP_SUB", "mul": "OP_MUL"}
BCASTS = {"none": None, "row": "BCAST_ROW", "col": "BCAST_COL", "scalar": "BCAST_SCALAR"}
GOLDEN = {"add": "x0 + x1", "sub": "x0 - x1", "mul": "x0 * x1"}


def case(op, bcast, fmt0, fp32_dest, fid="hifi4", fmt1=None, out=None, rt=2, b_defines=None, a_fid=None, name=None):
    """One comparison. fmt0/fmt1: in0/in1 formats (short names); fid: the program's math fidelity (both sides)."""
    fmt1 = fmt1 or fmt0
    out = out or ("float32" if fmt0 == "fp32" and fp32_dest else "bfloat16")
    d0, d1 = SHORT[fmt0], SHORT[fmt1]
    fid_name, fid_val = FID[fid]
    defines = {OPS[op]: "1"}
    if BCASTS[bcast]:
        defines[BCASTS[bcast]] = "1"
    fmts = fmt0 if fmt1 == fmt0 else f"{fmt0}{fmt1}"
    name = name or f"{op}_{bcast}_{fmts}_{'d32' if fp32_dest else 'd16'}_{fid}"
    inputs = [
        {"shape": [1, 2, 64, 256], "dtype": d0, "dist": "activation", "special": SPECIALS},
        {"shape": [1, 2, 64, 256], "dtype": d1, "dist": "activation", "special": SPECIALS},
    ]
    a_side = {"kernel": V1}
    if a_fid:
        a_side["math_fidelity"] = FID[a_fid][0]
    return name, {
        "name": f"eltwise_binary_{name}",
        "pattern": "eltwise",
        "seed": 23,
        "cores": 2,
        "inputs": inputs,
        "output": {"dtype": out},
        "common": {
            "math_fidelity": fid_name,
            "fp32_dest_acc_en": fp32_dest,
            "defines": defines,
            "named_compile_args": {"rt": rt},
        },
        "a": a_side,
        "b": {
            "kernel": V2,
            "named_compile_args": {"in0_format": FMT[d0], "in1_format": FMT[d1], "out_format": FMT[out]},
            "defines": {
                "LLK2_DEST_FP32": "1" if fp32_dest else "0",
                "LLK2_MATH_FIDELITY": str(fid_val),
                **(b_defines or {}),
            },
        },
        "golden": GOLDEN[op],
        "tolerance_class": "eltwise_fpu",
    }


# Traced uses (stage 1/2 rows for op:llk2::eltwise_binary): HiFi2 conv3d / minimal_matmul (bias Row add, fp32 Dest,
# Float32 + Float16_b CBs), SDPA (Col sub / mul, bf16, both Dest modes, Bfp4_b mask add), layernorm and DiT norms
# (mul None / Row / Col at HiFi4, fp32 Dest, Float32 CBs), binary_ng FPU (add / sub, bf16, 16-bit Dest).
CASES = dict(
    [
        # None
        case("add", "none", "bf16", False, rt=1),
        case("add", "none", "bf16", True),
        case("add", "none", "fp32", True, fid="hifi2"),
        case("sub", "none", "bf16", False, fid="hifi2"),
        case("sub", "none", "fp32", True),
        case("mul", "none", "bf16", False),
        case("mul", "none", "bf16", True),
        case("mul", "none", "bf16", True, fid="hifi2"),
        case("mul", "none", "bf16", True, fid="lofi"),
        case("mul", "none", "fp32", True),
        case("mul", "none", "fp32", True, fid="hifi3", fmt1="bf16"),
        case("mul", "none", "fp32", False, fid="hifi2", out="bfloat16"),
        case("add", "none", "bf16", True, fid="hifi2", fmt1="bfp4"),  # SDPA's mask add
        case("add", "none", "bfp8", False, fid="hifi2"),
        case("mul", "none", "bf16", False, out="bfloat8_b", rt=4, name="mul_none_bf16_d16_hifi4_to_bfp8"),
        # Row (minimal_matmul / conv3d bias, norms' gamma)
        case("add", "row", "bf16", True, fid="hifi2"),
        case("add", "row", "fp32", True, fmt1="bf16"),
        case("add", "row", "bf16", False, rt=1),
        case("mul", "row", "bf16", True),
        case("mul", "row", "fp32", True),
        case("sub", "row", "bf16", False, fid="hifi2", rt=4),
        # Col (SDPA's S - max, O * 1/sum, alpha; norms)
        case("sub", "col", "bf16", False, fid="hifi2"),
        case("sub", "col", "bf16", True, fid="hifi2"),
        case("mul", "col", "bf16", False, fid="hifi2", rt=4),
        case("mul", "col", "bf16", True),
        case("mul", "col", "fp32", True),
        case("add", "col", "fp32", True, fmt1="bf16", rt=1),
        # Scalar (the spec's fourth broadcast; not traced)
        case("add", "scalar", "bf16", False),
        case("mul", "scalar", "bf16", True),
        case("sub", "scalar", "fp32", True, fid="hifi2"),
        # Negative controls: each must fail at bit-exact tolerance.
        case("sub", "none", "bf16", False, b_defines={"NEG_SWAP": "1"}, name="neg_sub_swapped"),
        case("mul", "none", "bf16", True, a_fid="hifi4", fid="lofi", name="neg_mul_lofi_vs_hifi4"),
        case("add", "row", "bf16", True, b_defines={"NEG_NO_BCAST": "1"}, name="neg_add_row_as_none"),
        case("mul", "col", "bf16", False, b_defines={"NEG_NO_BCAST": "1"}, name="neg_mul_col_as_none"),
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
