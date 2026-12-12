#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of the llk2::untilize op: the 2.0 kernel (compare/kernels/compute/untilize_op_llk2.cpp,
llk::untilize<mods> and llk::pack<{.untilize}>) against its 1.0 twin (untilize_op.cpp: kernel_lib's untilize helper,
pack_untilize_* direct, pack_untilize_dest) on the same inputs, through compare.py op (pattern "untilize": the output
is read back as rows, so the golden is the input), bit-exact tolerance (class data_movement); plus negative controls
that must fail. Formats, modes and widths are the traced ones (evidence/op:llk2::untilize/apis_rows.json).

Usage: untilize_op_tests.py specs                    # (re)write compare/specs/untilize/*.json
       untilize_op_tests.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in OUT_DIR/summary.txt
       untilize_op_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
                                                     # side A of run A_DIR against side B of run B_DIR (same inputs)
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "untilize"
V1 = "tools/llk2_regen/compare/kernels/compute/untilize_op.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/untilize_op_llk2.cpp"
COPY2 = "tools/llk2_regen/compare/kernels/compute/copy_op_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0, "uint16": 9}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SPECIALS = {"fraction": 0.002, "values": ["zero", "-zero", "max", "-max"]}
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32"}}
PLAIN = {"UNTILIZE_PLAIN": "1"}
SRCA = {"UNTILIZE_VIA_SRCA": "1"}
DEST = {"UNTILIZE_DEST": "1"}


def case(name, dtype, fp32_dest, wt, rows=4, a=None, a_defines=None, b_defines=None, block_ct=None, b_kernel=V2):
    """wt: tiles per row (the harness's block); block_ct: tiles per untilize call (1.0 BLOCK_CT, 2.0 block_ct)."""
    inp = {"shape": [1, 1, 32 * rows, 32 * wt], "dtype": dtype, "dist": "activation", "special": SPECIALS}
    if dtype == "uint16":
        inp = {"shape": [1, 1, 32 * rows, 32 * wt], "dtype": dtype, "dist": "randint", "params": {"lo": 0, "hi": 65536}}
    named = {"in0_format": FMT[dtype], "out_format": FMT[dtype]}
    bdef = {"LLK2_DEST_FP32": "1" if fp32_dest else "0", **(b_defines or {})}
    adef = dict(a_defines or {})
    if block_ct is not None:
        adef["BLOCK_CT"] = str(block_ct)
        named["block_ct"] = block_ct
        bdef["BLOCK_CT_ARG"] = "1"
    return name, {
        "name": f"untilize_op_{name}",
        "pattern": "untilize",
        "seed": 23,
        "cores": 2,
        "inputs": [inp],
        "output": {"dtype": dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest},
        "a": {"kernel": V1, **(a or {}), "defines": adef},
        "b": {"kernel": b_kernel, "named_compile_args": named, "defines": bdef},
        "golden": "x0",
        "tolerance_class": "data_movement",
    }


CASES = dict(
    [
        # pack_untilize through kernel_lib (untilize_with_unpadding bf16 width 1; untilize_wh fp32 width 1 with
        # UnpackToDestFp32 and fp32 Dest), straight to Dest on the 2.0 side; fp32 Default through SrcA (Tf32).
        case("plain_w1_bf16_d16", "bfloat16", False, 1),
        case("plain_w1_fp32_d32_straight", "float32", True, 1, a=UTD),
        case("plain_w2_fp32_d32_srca", "float32", True, 2, b_defines=SRCA),
        # pack_untilize direct (VAE codegen kernel): 3 of 3, 6 of 12 (two blocks per row into a window of the row).
        case("plain_w3_bf16_d16", "bfloat16", False, 3, block_ct=3, b_defines=PLAIN),
        case("plain_w6of12_bf16_d16", "bfloat16", False, 12, rows=2, block_ct=6, b_defines=PLAIN),
        # pack_untilize with a 32-bit Dest and bf16 (VAE layernorm, conv3d's narrow outputs).
        case("plain_w4_bf16_d32", "bfloat16", True, 4, block_ct=4, b_defines=PLAIN),
        # fast_untilize (kernel_lib, bf16, width >= 2): untilize_with_unpadding 6, 12, 13; conv3d with fp32 Dest.
        case("fast_w6_bf16_d16", "bfloat16", False, 6),
        case("fast_w12_bf16_d16", "bfloat16", False, 12, rows=2),
        case("fast_w13_bf16_d16", "bfloat16", False, 13, rows=2),
        case("fast_w6_bf16_d32", "bfloat16", True, 6),
        case("fast_w2_bf16_d16", "bfloat16", False, 2),
        # pack_untilize_dest (permute XW: UInt16 width 1) after a copy to Dest; bf16 width 4.
        case("dest_w1_uint16_d16", "uint16", False, 1, a_defines=DEST, b_defines=DEST),
        case("dest_w4_bf16_d16", "bfloat16", False, 4, a_defines=DEST, b_defines=DEST),
        # Negative controls: each must fail at bit-exact tolerance.
        case("neg_tiles_vs_rows", "bfloat16", False, 4, b_kernel=COPY2),
        case("neg_fp32_straight_vs_srca", "float32", True, 1, a=UTD, b_defines=SRCA),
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
        m, g = {}, {}
        try:
            r = json.loads(res.read_text())
            o = (r.get("outputs") or [{}])[0]
            m = o.get("metrics", {})
            g = {k: (v or {}).get("max_abs") for k, v in (o.get("golden") or {}).items()}
        except Exception:
            pass
        ok = rc == want
        bad += 0 if ok else 1
        line = (
            f"{'OK ' if ok else 'BAD'} {name} rc={rc} want={want} pcc={m.get('pcc')} max_abs={m.get('max_abs')} "
            f"max_rel={m.get('max_rel')} bit_exact={m.get('bit_exact')} nonfinite={m.get('nonfinite_b', m.get('nonfinite'))} "
            f"golden_max_abs={g}"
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
        pa = torch.load(a_dir / "pt" / f"untilize_op_{name}.pt")
        pb = torch.load(b_dir / "pt" / f"untilize_op_{name}.pt")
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
