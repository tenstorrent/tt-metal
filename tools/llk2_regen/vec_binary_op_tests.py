#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of the llk2::vec_binary op: the 2.0 kernel (compare/kernels/compute/vec_binary_op_llk2.cpp: two
copies into views of one Dest ring tensor, vec_add / vec_sub / vec_mul / vec_max, pack) against its 1.0 twin
(vec_binary_op.cpp: copy_tile x2, add/sub/mul_binary_tile, binary_max_tile, sfpu_*_bcast_col, pack_tile) on the same
inputs, through compare.py op. Judged bit-exact (2.0 runs 1.0's SFPU arithmetic); the run's sfpu class (pcc 0.9999,
max_rel 0.01, ulp 2, nonfinite 0) is the acceptance bound and is reported too. Formats, modes and layouts are the
traced ones (evidence/op:llk2::vec_binary/apis_rows.json).
Negative controls: neg_* must fail bit-exact and the sfpu bound; negbit_* must fail bit-exact (a rounding-only
difference stays inside the sfpu bound).

Usage: vec_binary_op_tests.py specs                    # (re)write compare/specs/vec_binary/*.json
       vec_binary_op_tests.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in
                                                       # OUT_DIR/summary.txt, tensors in OUT_DIR/pt/
       vec_binary_op_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
                                                       # side A of run A_DIR against side B of run B_DIR
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "vec_binary"
V1 = "tools/llk2_regen/compare/kernels/compute/vec_binary_op.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/vec_binary_op_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SFPU = {"pcc": 0.9999, "max_rel": 0.01, "ulp": 2, "nonfinite": 0}
SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "inf", "-inf", "max", "-max", "denorm"]}
# Without +-max: a +-max in A sets the max_rel floor and the ulp floor (cmp_metrics) so high that the sfpu bound sees
# only gross errors; a control whose error is a small addend (sub vs add of a column) needs realistic magnitudes.
FINITE_SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "inf", "-inf", "denorm"]}
SHAPE = [1, 2, 64, 256]  # 32 tiles: 16 per core on 2 cores
COL_SHAPE = [1, 2, 64, 384]  # 48 tiles: 24 per core, chunks of 3 data tiles (softmax's Dest 0..2, column at 3)
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32", "1": "UnpackToDestFp32"}}
SRCA = {"COPY_VIA_SRCA": "1"}

OPS = {
    "add": ("VB_ADD", "x0 + x1"),
    "sub": ("VB_SUB", "x0 - x1"),
    "mul": ("VB_MUL", "x0 * x1"),
    "max": ("VB_MAX", "torch.maximum(x0, x1)"),
}
COL_GOLDEN = {"add": "x0 + {c}", "sub": "x0 - {c}", "mul": "x0 * {c}"}


def case(name, op, dtype, fp32_dest, a=None, a_defines=None, b_defines=None, col=False, b_op=None, special=SPECIALS):
    define, golden = OPS[op]
    b_define = OPS[b_op or op][0]
    chunk = 3 if col else (2 if fp32_dest else 4)
    inp = {"shape": COL_SHAPE if col else SHAPE, "dtype": dtype, "dist": "activation", "special": special}
    inputs = [inp, {**inp, "shape": [1, 1, 32, 32], "role": "tile"} if col else inp]
    defs = {define: "1", **({"VB_BCAST_COL": "1"} if col else {}), **(a_defines or {})}
    if col:
        golden = COL_GOLDEN[op].format(c="x1[..., :, :1].repeat(1, 1, 2, 1)")
    return name, {
        "name": f"vec_binary_{name}",
        "pattern": "eltwise",
        "seed": 31,
        "cores": 2,
        "inputs": inputs,
        "output": {"dtype": dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest},
        "a": {"kernel": V1, **(a or {}), "named_compile_args": {"chunk": chunk}, "defines": defs},
        "b": {
            "kernel": V2,
            "named_compile_args": {"chunk": chunk, "in0_format": FMT[dtype], "out_format": FMT[dtype]},
            "defines": {
                **{k: v for k, v in defs.items() if k != define},
                b_define: "1",
                "LLK2_DEST_FP32": "1" if fp32_dest else "0",
                **(b_defines or {}),
            },
        },
        "golden": golden,
        "tolerance_class": "sfpu",
    }


NE = {"VB_ROUND_NE": "1"}
CASES = dict(
    [
        # add/sub_binary_tile: binary_ng no_bcast / scalar (Float32 CBs, UnpackToDestFp32, NearestEven: a no-op with a
        # 32-bit Dest), the DiT layernorm and softmax (Default rounding); a Default-unpack variant.
        case("add_fp32_d32", "add", "float32", True, a=UTD, a_defines=NE),
        case("add_fp32_d32_srca", "add", "float32", True, b_defines=SRCA),
        case("sub_fp32_d32", "sub", "float32", True, a=UTD, a_defines=NE),
        case("sub_fp32_d32_default", "sub", "float32", True, a=UTD),
        # mul_binary_tile: binary_ng Float32 with a 32-bit Dest, and bf16 with a 16-bit Dest (round to nearest even, 0
        # where an operand is 0).
        case("mul_fp32_d32", "mul", "float32", True, a=UTD),
        case("mul_bf16_d16", "mul", "bfloat16", False),
        # binary_max_tile: softmax (Float32, UnpackToDestFp32) and the exact-FP32 SDPA (bf16 into a 32-bit Dest).
        case("max_fp32_d32", "max", "float32", True, a=UTD),
        case("max_bf16_d32", "max", "bfloat16", True),
        # sfpu_sub/mul_bcast_col: softmax (Float32, UnpackToDestFp32, data Dest 0..2, column Dest 3); add for the set.
        case("sub_col_fp32_d32", "sub", "float32", True, a=UTD, col=True),
        case("mul_col_fp32_d32", "mul", "float32", True, a=UTD, col=True),
        case("add_col_fp32_d32", "add", "float32", True, a=UTD, col=True),
        # The 16-bit Dest forms: add/sub truncate (Default) or round (NearestEven); max.
        case("add_bf16_d16", "add", "bfloat16", False),
        case("add_bf16_d16_ne", "add", "bfloat16", False, a_defines=NE),
        case("sub_bf16_d16_ne", "sub", "bfloat16", False, a_defines=NE),
        case("max_bf16_d16", "max", "bfloat16", False),
        case("mul_bf16_d32", "mul", "bfloat16", True),
        # Layouts and threads: per-tile calls on interleaved tiles (binary_ng's 0, 1, 0), b below a in Dest, the SFPU
        # on the pack thread (plain and broadcast).
        case("add_fp32_d32_interleaved", "add", "float32", True, a=UTD, a_defines={"VB_INTERLEAVED": "1"}),
        case("mul_bf16_d16_interleaved", "mul", "bfloat16", False, a_defines={"VB_INTERLEAVED": "1"}),
        case("sub_fp32_d32_b_first", "sub", "float32", True, a=UTD, b_defines={"VB_B_FIRST": "1"}),
        case("max_bf16_d16_b_first", "max", "bfloat16", False, b_defines={"VB_B_FIRST": "1"}),
        case("mul_bf16_d16_pack", "mul", "bfloat16", False, b_defines={"VB_PACK": "1"}),
        case("sub_col_fp32_d32_pack", "sub", "float32", True, a=UTD, col=True, b_defines={"VB_PACK": "1"}),
        # Negative controls.
        case("neg_sub_swapped", "sub", "float32", True, a=UTD, b_defines={"VB_SWAP": "1"}),
        case("neg_sub_col_vs_add_col", "sub", "float32", True, a=UTD, col=True, b_op="add", special=FINITE_SPECIALS),
        case("neg_mul_col_as_full", "mul", "float32", True, a=UTD, col=True, b_defines={"VB_COL_AS_FULL": "1"}),
        case("negbit_add_bf16_d16_ne_missing", "add", "bfloat16", False, a_defines=NE, b_defines={"VB_ROUND_NE": None}),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
    for old in SPECS.glob("*.json"):
        old.unlink()
    for name, spec in CASES.items():
        b = spec["b"]["defines"]
        spec["b"]["defines"] = {k: v for k, v in b.items() if v is not None}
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
        if name.startswith("negbit_"):
            ok = rc == 1 and bool(m)
        else:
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
        pa = torch.load(a_dir / "pt" / f"vec_binary_{name}.pt")
        pb = torch.load(b_dir / "pt" / f"vec_binary_{name}.pt")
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
