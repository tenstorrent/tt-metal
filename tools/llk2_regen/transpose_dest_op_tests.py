#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of llk2::transpose_dest: the 2.0 kernel (compare/kernels/compute/transpose_dest_op_llk2.cpp: copy
into Dest, then llk::transpose_dest) against its 1.0 twin (transpose_dest_op.cpp: copy_tile, then transpose_dest_init /
transpose_dest<is_32bit>) on the same inputs, through compare.py op, bit-exact tolerance (class data_movement); plus
negative controls that must fail. The traced use is DiT rmsnorm's transpose_dest<true> with a 32-bit Dest
(evidence/op:llk2::transpose_dest/apis_rows.json); the 16-bit Dest sequence is tested too.

Usage: transpose_dest_op_tests.py specs                    # (re)write compare/specs/transpose_dest/*.json
       transpose_dest_op_tests.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in
                                                           # OUT_DIR/summary.txt, tensors in OUT_DIR/pt/
       transpose_dest_op_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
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
SPECS = HERE / "compare" / "specs" / "transpose_dest"
V1 = "tools/llk2_regen/compare/kernels/compute/transpose_dest_op.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/transpose_dest_op_llk2.cpp"
PREFIX = "transpose_dest_op_"
FMT = {"bfloat16": 5, "float32": 0}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SPECIALS = {"fraction": 0.002, "values": ["zero", "-zero", "max", "-max"]}
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32"}}
SHAPE = [1, 2, 64, 256]
TILES = "x0.reshape(1, 2, 2, 32, 8, 32)"  # [.., tile row, datum row, tile col, datum col]
GOLDEN = {
    "transpose": f"{TILES}.transpose(3, 5).reshape(1, 2, 64, 256)",
    "plain": "x0",
}


def case(name, dtype, fp32_dest, op="transpose", a=None, a_defines=None, b_defines=None, dist="activation"):
    inp = {"shape": SHAPE, "dtype": dtype, "dist": dist, "special": SPECIALS}
    return name, {
        "name": f"{PREFIX}{name}",
        "pattern": "eltwise",
        "seed": 29,
        "cores": 2,
        "inputs": [inp],
        "output": {"dtype": dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest},
        "a": {"kernel": V1, **(a or {}), "defines": {**(a_defines or {})}},
        "b": {
            "kernel": V2,
            "named_compile_args": {"in0_format": FMT[dtype], "out_format": FMT[dtype]},
            "defines": {"LLK2_DEST_FP32": "1" if fp32_dest else "0", **(b_defines or {})},
        },
        "golden": GOLDEN[op],
        "tolerance_class": "data_movement",
    }


SRCA = {"COPY_VIA_SRCA": "1"}
CASES = dict(
    [
        # The traced form: 32-bit Dest (DiT rmsnorm stats). Full 32-bit data (1.0 UnpackToDestFp32, 2.0 straight),
        # Tf32 data (1.0 Default through SrcA), and bf16 data in a 32-bit Dest.
        case("fp32_d32_straight", "float32", True, a=UTD),
        case("fp32_d32_srca", "float32", True, b_defines=SRCA),
        case("bf16_d32", "bfloat16", True),
        # 16-bit Dest: transpose_dest<false>.
        case("bf16_d16", "bfloat16", False),
        # Negative controls: each must fail at bit-exact tolerance.
        case("neg_missing_d32", "float32", True, a=UTD, b_defines={"NO_TRANSPOSE": "1"}),
        case("neg_missing_d16", "bfloat16", False, b_defines={"NO_TRANSPOSE": "1"}),
        # A transpose from L1 goes through SrcA as Tf32: it loses the low mantissa bits transpose_dest keeps.
        case("neg_l1_transpose_fp32_d32", "float32", True, a=UTD, b_defines={"L1_TRANSPOSE": "1"}),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
    for name, spec in CASES.items():
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"wrote {len(CASES)} specs to {SPECS}")


def fmt_line(ok, name, rc, want, m, extra=""):
    return (
        f"{'OK ' if ok else 'BAD'} {name} {extra}rc={rc} want={want} pcc={m.get('pcc')} max_abs={m.get('max_abs')} "
        f"max_rel={m.get('max_rel')} bit_exact={m.get('bit_exact')} nonfinite={m.get('nonfinite_b', m.get('nonfinite'))}"
    )


def run(out_dir: Path, names: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    root = HERE.parents[1]
    cmp = [sys.executable, str(HERE / "compare" / "compare.py"), "op"]
    lines, bad = [], 0
    for name in names or list(CASES):
        want = 1 if name.startswith("neg_") else 0
        res = out_dir / f"{name}.json"
        with open(out_dir / f"{name}.log", "w") as f:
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
            m = (json.loads(res.read_text()).get("outputs") or [{}])[0].get("metrics", {})
        except Exception:
            pass
        ok = rc == want
        bad += 0 if ok else 1
        line = fmt_line(ok, name, rc, want, m)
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
        pa = torch.load(a_dir / "pt" / f"{PREFIX}{name}.pt")
        pb = torch.load(b_dir / "pt" / f"{PREFIX}{name}.pt")
        same_in = all(torch.equal(x, y) for x, y in zip(pa["inputs"], pb["inputs"]))
        m = compute_metrics(pa["a"], pb["b"])
        ok, _ = verdict(m, BIT)
        ok = ok and same_in
        bad += 0 if ok else 1
        line = fmt_line(ok, name, "-", 0, m, f"same_inputs={same_in} ")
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
