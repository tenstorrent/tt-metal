#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of the llk2::vec_ternary op: the 2.0 kernel (compare/kernels/compute/vec_ternary_op_llk2.cpp:
three copies into views of one Dest ring tensor, vec_addcmul / vec_lerp, pack) against its 1.0 twin
(vec_ternary_op.cpp: copy_tile x3, addcmul_tile / lerp_tile after their init, pack_tile) on the same inputs, through
compare.py op. Judged bit-exact (2.0 runs 1.0's SFPU arithmetic); the run's sfpu class (pcc 0.9999, max_rel 0.01,
ulp 2, nonfinite 0) is the acceptance bound and is reported too. Formats and modes are the traced ones
(evidence/op:llk2::vec_ternary/apis_rows.json).
Negative controls: neg_* must fail bit-exact and the sfpu bound.

Usage: vec_ternary_op_tests.py specs                    # (re)write compare/specs/vec_ternary/*.json
       vec_ternary_op_tests.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in
                                                        # OUT_DIR/summary.txt, tensors in OUT_DIR/pt/
       vec_ternary_op_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
                                                        # side A of run A_DIR against side B of run B_DIR
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "vec_ternary"
V1 = "tools/llk2_regen/compare/kernels/compute/vec_ternary_op.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/vec_ternary_op_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0}
DF = {"bfloat16": "Float16_b", "float32": "Float32"}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SFPU = {"pcc": 0.9999, "max_rel": 0.01, "ulp": 2, "nonfinite": 0}
SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "inf", "-inf", "max", "-max", "denorm"]}
# Without +-max (see vec_binary_op_tests.py): a control whose error is modest needs realistic magnitudes, or the
# sfpu bound's max_rel and ulp floors hide it.
FINITE_SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "denorm"]}
SHAPE = [1, 2, 64, 256]  # 32 tiles: 16 per core on 2 cores
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32", "1": "UnpackToDestFp32", "2": "UnpackToDestFp32"}}
UNIT01 = {"dist": "uniform", "params": {"lo": 0.0, "hi": 1.0}}


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def case(
    name,
    op,
    dtype,
    fp32_dest,
    value=0.7,
    chunk=1,
    a=None,
    a_defines=None,
    b_defines=None,
    b_value=None,
    w=None,
    w_tile=None,
    special=SPECIALS,
):
    inp = {"shape": SHAPE, "dtype": dtype, "dist": "activation", "special": special}
    third = dict(inp)
    if w is not None:
        third = {"shape": SHAPE, "dtype": dtype, **w}
    if w_tile is not None:
        third = {
            "shape": [1, 1, 32, 32],
            "dtype": dtype,
            "dist": "constant",
            "params": {"value": w_tile},
            "role": "tile",
        }
    defs = {"VT_ADDCMUL" if op == "addcmul" else "VT_LERP": "1", "VT_DF": DF[dtype], **(a_defines or {})}
    if w_tile is not None:
        defs["VT_W_TILE"] = "1"
    vbits = bits(value) if op == "addcmul" else 0
    x2 = "x2[0, 0, 0, 0]" if w_tile is not None else "x2"
    golden = f"x0 + {value!r} * x1 * x2" if op == "addcmul" else f"x0 + {x2} * (x1 - x0)"
    return name, {
        "name": f"vec_ternary_{name}",
        "pattern": "eltwise",
        "seed": 37,
        "cores": 2,
        "inputs": [inp, inp, third],
        "output": {"dtype": dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest},
        "a": {"kernel": V1, **(a or {}), "named_compile_args": {"chunk": chunk, "value": vbits}, "defines": defs},
        "b": {
            "kernel": V2,
            "named_compile_args": {
                "chunk": chunk,
                "value": bits(b_value) if b_value is not None else vbits,
                "in0_format": FMT[dtype],
                "out_format": FMT[dtype],
            },
            "defines": {
                **{k: v for k, v in defs.items() if k != "VT_DF"},
                "LLK2_DEST_FP32": "1" if fp32_dest else "0",
                **(b_defines or {}),
            },
        },
        "golden": golden,
        "tolerance_class": "sfpu",
    }


CASES = dict(
    [
        # addcmul_tile: the DiT ternary_addc_ops_fpu_rowbcast (Float16_b CBs, 16-bit Dest, Default unpack, Dest
        # 0, 1, 2 -> 0, a run-time value); value 1.0 and a value with a full mantissa; three tiles per operand; a above
        # b and c; the SFPU on the pack thread; the 32-bit Dest form (Float32, UnpackToDestFp32).
        case("addcmul_bf16_d16", "addcmul", "bfloat16", False),
        case("addcmul_bf16_d16_one", "addcmul", "bfloat16", False, value=1.0),
        case("addcmul_bf16_d16_chunk2", "addcmul", "bfloat16", False, chunk=2),
        case("addcmul_bf16_d16_permuted", "addcmul", "bfloat16", False, chunk=2, a_defines={"VT_PERMUTED": "1"}),
        case("addcmul_bf16_d16_pack", "addcmul", "bfloat16", False, b_defines={"VT_PACK": "1"}),
        case("addcmul_fp32_d32", "addcmul", "float32", True, value=-1.375, a=UTD),
        case("addcmul_bf16_d32", "addcmul", "bfloat16", True),
        # lerp_tile: the DiT ternary_sfpu_col_scalar_bcast_ttt (Float32 CBs, fp32 Dest, UnpackToDestFp32, the weight a
        # broadcast scalar tile); weights in [0, 1] (lerp's range) and unrestricted ones (normal, with specials); the
        # 16-bit Dest form (bf16, rounded to nearest even); a above b and w; the pack thread; Default unpack (SrcA).
        case("lerp_fp32_d32_scalar_w", "lerp", "float32", True, a=UTD, w_tile=0.3),
        case("lerp_fp32_d32", "lerp", "float32", True, a=UTD, w=UNIT01),
        case("lerp_fp32_d32_any_w", "lerp", "float32", True, a=UTD),
        case("lerp_fp32_d32_srca", "lerp", "float32", True, w=UNIT01, b_defines={"COPY_VIA_SRCA": "1"}),
        case("lerp_bf16_d16", "lerp", "bfloat16", False, w=UNIT01),
        case("lerp_bf16_d16_any_w", "lerp", "bfloat16", False),
        case("lerp_bf16_d16_permuted", "lerp", "bfloat16", False, chunk=2, w=UNIT01, a_defines={"VT_PERMUTED": "1"}),
        case("lerp_fp32_d32_pack", "lerp", "float32", True, a=UTD, w=UNIT01, b_defines={"VT_PACK": "1"}),
        # Negative controls.
        case("neg_addcmul_value", "addcmul", "bfloat16", False, b_value=0.75, special=FINITE_SPECIALS),
        case("neg_addcmul_a_c_swapped", "addcmul", "bfloat16", False, b_defines={"VT_SWAP_AC": "1"}),
        case("neg_lerp_a_b_swapped", "lerp", "float32", True, a=UTD, w=UNIT01, b_defines={"VT_SWAP_AB": "1"}),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
    for old in SPECS.glob("*.json"):
        old.unlink()
    for name, spec in CASES.items():
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"wrote {len(CASES)} specs to {SPECS}")


def _line(ok, name, extra, m, ms):
    return (
        f"{'OK ' if ok else 'BAD'} {name} {extra}pcc={m.get('pcc')} max_abs={m.get('max_abs')} max_rel={m.get('max_rel')} "
        f"ulp={m.get('ulp_max')} bit_exact={m.get('bit_exact')} nonfinite={m.get('nonfinite_b', m.get('nonfinite'))} "
        f"sfpu_bound={'pass' if ms else 'FAIL'}"
    )


def run(out_dir: Path, names: list[str]):
    sys.path.insert(0, str(HERE / "compare"))
    from cmp_metrics import verdict

    out_dir.mkdir(parents=True, exist_ok=True)
    root = HERE.parents[1]
    cmp = [sys.executable, str(HERE / "compare" / "compare.py"), "op"]
    lines, bad = [], 0
    for name in names or list(CASES):
        want = 1 if name.startswith("neg") else 0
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
        m, ms = {}, False
        try:
            r = json.loads(res.read_text())
            m = (r.get("outputs") or [{}])[0].get("metrics", {})
            ms, _ = verdict(m, SFPU)
        except Exception:
            pass
        ok = rc == want and (ms != bool(want))
        bad += 0 if ok else 1
        line = _line(ok, name, f"rc={rc} want={want} ", m, ms)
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
    for name in names or [n for n in CASES if not n.startswith("neg")]:
        pa = torch.load(a_dir / "pt" / f"vec_ternary_{name}.pt")
        pb = torch.load(b_dir / "pt" / f"vec_ternary_{name}.pt")
        same_in = all(torch.equal(x, y) for x, y in zip(pa["inputs"], pb["inputs"]))
        m = compute_metrics(pa["a"], pb["b"])
        ok, _ = verdict(m, BIT)
        ms, _ = verdict(m, SFPU)
        ok = ok and same_in
        bad += 0 if ok else 1
        line = _line(ok, name, f"same_inputs={same_in} ", m, ms)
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
