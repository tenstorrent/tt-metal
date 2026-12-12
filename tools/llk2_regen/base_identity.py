#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end identity tests of the LLK 2.0 base (unpack -> datacopy -> pack, plus pack relu and L1 accumulation):
the 2.0 kernel (compare/kernels/compute/identity_copy_llk2.cpp) against its 1.0 twin (identity_copy.cpp) on the
same inputs, through compare.py op, bit-exact tolerance; plus a negative control that must fail.

Usage: base_identity.py specs                    # (re)write compare/specs/base/*.json
       base_identity.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in OUT_DIR/summary.txt
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "base"
V1 = "tools/llk2_regen/compare/kernels/compute/identity_copy.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/identity_copy_llk2.cpp"
V1_BINARY = "tools/llk2_regen/compare/kernels/compute/eltwise_binary.cpp"
FMT = {"bfloat16": 5, "float32": 0, "bfloat8_b": 6}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SPECIALS = {"fraction": 0.002, "values": ["zero", "-zero", "max", "-max"]}


def case(
    name,
    dtype,
    fp32_dest,
    out_dtype=None,
    a=None,
    b_defines=None,
    both_defines=None,
    dist="activation",
    special=True,
    n_in=1,
):
    out_dtype = out_dtype or dtype
    defines = dict(both_defines or {})
    inp = {"shape": [1, 2, 64, 256], "dtype": dtype, "dist": dist}
    if special:
        inp["special"] = SPECIALS
    return name, {
        "name": f"base_identity_{name}",
        "pattern": "eltwise",
        "seed": 11,
        "cores": 2,
        "inputs": [inp] * n_in,
        "output": {"dtype": out_dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest, "defines": defines},
        "a": {"kernel": V1, **(a or {})},
        "b": {
            "kernel": V2,
            "named_compile_args": {"in0_format": FMT[dtype], "out_format": FMT[out_dtype]},
            "defines": {**defines, "LLK2_DEST_FP32": "1" if fp32_dest else "0", **(b_defines or {})},
        },
        "golden": "x0 + x1" if n_in == 2 else "x0",
        "tolerance_class": "data_movement",
    }


UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32"}}
CASES = dict(
    [
        case("bf16_d16", "bfloat16", False),
        case("bf16_d32", "bfloat16", True),
        case("fp32_d32_straight", "float32", True, a=UTD),
        case("fp32_d32_srca", "float32", True, b_defines={"DATACOPY_VIA_SRCA": "1"}),
        case("fp32_d16", "float32", False),
        case("bfp8_d16", "bfloat8_b", False),
        case("bfp8_d32", "bfloat8_b", True),
        case("bfp8_to_bf16_d16", "bfloat8_b", False, out_dtype="bfloat16"),
        case("bf16_to_bfp8_d16", "bfloat16", False, out_dtype="bfloat8_b"),
        case("fp32_to_bf16_d32", "float32", True, out_dtype="bfloat16", a=UTD),
        case("relu_bf16_d16", "bfloat16", False, both_defines={"PACK_RELU_ZERO": "1"}),
        case("relu_fp32_d32", "float32", True, a=UTD, both_defines={"PACK_RELU_ZERO": "1"}),
        case("l1acc_bf16_d16", "bfloat16", False, both_defines={"PACK_L1_ACC": "1"}, special=False),
        case("l1acc_fp32_d32", "float32", True, a=UTD, both_defines={"PACK_L1_ACC": "1"}, special=False),
        # AB: in0 -> SrcA, in1 -> SrcB through the 2.0 unpacker, added by the 32-bit-Dest datacopy MOP (ELWADD),
        # against 1.0's add_tiles (compare/kernels/compute/eltwise_binary.cpp, OP_ADD).
        case(
            "ab_bf16_d32",
            "bfloat16",
            True,
            n_in=2,
            a={"kernel": V1_BINARY},
            b_defines={"UNPACK_AB": "1"},
            special=False,
        ),
        case(
            "ab_fp32_d32",
            "float32",
            True,
            n_in=2,
            a={"kernel": V1_BINARY},
            b_defines={"UNPACK_AB": "1", "DATACOPY_VIA_SRCA": "1"},
            special=False,
        ),
        case(
            "ab_bfp8_d32",
            "bfloat8_b",
            True,
            n_in=2,
            a={"kernel": V1_BINARY},
            b_defines={"UNPACK_AB": "1"},
            special=False,
        ),
        # Negative controls: each must fail at bit-exact tolerance.
        case("neg_bf16_d16", "bfloat16", False, b_defines={"NEGATIVE_CONTROL": "1"}),
        case("neg_fp32_straight_vs_default", "float32", True),  # 1.0 Default (SrcA, Tf32) vs 2.0 straight to Dest
        case("neg_relu_missing", "bfloat16", False, a={"defines": {"PACK_RELU_ZERO": "1"}}),
        case("neg_l1acc_missing", "float32", True, a={**UTD, "defines": {"PACK_L1_ACC": "1"}}, special=False),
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
            f"max_rel={m.get('max_rel')} bit_exact={m.get('bit_exact')} nonfinite={m.get('nonfinite_b', m.get('nonfinite'))}"
        )
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "specs":
        write_specs()
    elif len(sys.argv) >= 3 and sys.argv[1] == "run":
        sys.exit(run(Path(sys.argv[2]), sys.argv[3:]))
    else:
        print(__doc__)
        sys.exit(2)
