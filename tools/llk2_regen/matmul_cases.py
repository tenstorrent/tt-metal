#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""1.0 vs 2.0 tests of llk::matmul: compare/kernels/compute/matmul_block_llk2.cpp (2.0) against its 1.0 twin
matmul_block.cpp (minimal_matmul's subblock loop on matmul_block, packer L1 accumulation over K blocks), same
inputs, through compare.py op (pattern matmul_block), plus negative controls that must fail.
Cases are the model's traced (ct_dim = sub_w, rt_dim = sub_h, kt_dim = Kb, transpose, fidelity, format, Dest mode)
combinations (minimal_matmul, bmm, SDPA Q K^T and P V, rmsnorm's matmul), and a few extras (bfp8 in1, LoFi, HiFi3).

Usage: matmul_cases.py specs                                 # (re)write compare/specs/matmul/*.json
       matmul_cases.py run OUT_DIR [--tol bit|matmul] [CASE ...]   # summary in OUT_DIR/summary.txt
  --tol bit (default): bit-exact; matmul: the run's matmul class (pcc 0.99999, max_rel 0.01, nonfinite 0).
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "matmul"
V1 = "tools/llk2_regen/compare/kernels/compute/matmul_block.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/matmul_block_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0, "bfloat8_b": 6}
FIDELITY = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
TOL = {
    "bit": {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0},
    "matmul": {"pcc": 0.99999, "max_rel": 0.01, "nonfinite": 0},
}
TRANSPOSED_B = "x1.reshape(x1.shape[0] // 32, 32, x1.shape[1] // 32, 32).transpose(1, 3).reshape(x1.shape)"


def case(
    name,
    *,
    mt,
    kt,
    nt,
    mb,
    nb,
    kb,
    sh,
    sw,
    fid,
    d32,
    in0="bfloat16",
    in1="bfloat16",
    out=None,
    tr=False,
    a_defines=None,
    b_defines=None,
):
    out = out or ("float32" if d32 else "bfloat16")
    defines = {"TRANSPOSE_IN1": "1"} if tr else {}
    return name, {
        "name": f"matmul_{name}",
        "pattern": "matmul_block",
        "pattern_args": {"Mb": mb, "Nb": nb, "Kb": kb, "sub_h": sh, "sub_w": sw},
        "seed": 23,
        "cores": 4,
        "inputs": [
            {"shape": [32 * mt, 32 * kt], "dtype": in0, "dist": "activation"},
            {"shape": [32 * kt, 32 * nt], "dtype": in1, "dist": "activation"},
        ],
        "output": {"dtype": out},
        "common": {"math_fidelity": fid, "fp32_dest_acc_en": d32},
        "a": {"kernel": V1, "defines": {**defines, **(a_defines or {})}},
        "b": {
            "kernel": V2,
            "named_compile_args": {"in0_format": FMT[in0], "in1_format": FMT[in1], "out_format": FMT[out]},
            "defines": {
                **defines,
                "LLK2_DEST_FP32": "1" if d32 else "0",
                "LLK2_MATH_FIDELITY": str(FIDELITY[fid]),
                **(b_defines or {}),
            },
        },
        "golden": f"x0 @ {TRANSPOSED_B}" if tr else "x0 @ x1",
        "tolerance_class": "matmul",
    }


CASES = dict(
    [
        # minimal_matmul (wan2.2 linear layers): subblock 2x2, K_block 8, HiFi2, fp32 Dest, L1 acc into Float32
        case("mm_hifi2_d32_2x2_k8", mt=4, kt=16, nt=4, mb=4, nb=4, kb=8, sh=2, sw=2, fid="HiFi2", d32=True),
        case("mm_hifi2_d32_ct4_rt1_k5", mt=2, kt=10, nt=4, mb=2, nb=4, kb=5, sh=1, sw=4, fid="HiFi2", d32=True),
        case("mm_hifi2_d32_ct4_rt1_k8", mt=2, kt=16, nt=8, mb=2, nb=8, kb=8, sh=1, sw=4, fid="HiFi2", d32=True),
        case("mm_hifi4_d16_2x2_k8", mt=4, kt=16, nt=4, mb=4, nb=4, kb=8, sh=2, sw=2, fid="HiFi4", d32=False),
        case("mm_hifi4_d32_2x2_k8", mt=4, kt=16, nt=4, mb=4, nb=4, kb=8, sh=2, sw=2, fid="HiFi4", d32=True),
        case(
            "mm_fp32xbf16_hifi4_d32",
            mt=4,
            kt=16,
            nt=4,
            mb=4,
            nb=4,
            kb=8,
            sh=2,
            sw=2,
            fid="HiFi4",
            d32=True,
            in0="float32",
        ),
        case("mm_hifi4_d32_ct2_rt1_k3", mt=2, kt=6, nt=4, mb=2, nb=4, kb=3, sh=1, sw=2, fid="HiFi4", d32=True),
        # in1 held (ct_dim < rt_dim): minimal_matmul ct1 rt4 k1, rmsnorm's Float32 x bf16 matmul
        case("mm_held_in1_ct1_rt4_hifi2_d32", mt=4, kt=2, nt=2, mb=4, nb=2, kb=1, sh=4, sw=1, fid="HiFi2", d32=True),
        case(
            "rms_held_in1_ct1_rt4_fp32_hifi4_d32",
            mt=4,
            kt=2,
            nt=1,
            mb=4,
            nb=1,
            kb=1,
            sh=4,
            sw=1,
            fid="HiFi4",
            d32=True,
            in0="float32",
        ),
        # bmm: Float32 inputs HiFi4 fp32 Dest; bf16 HiFi2 16-bit Dest (in1 held)
        case(
            "bmm_fp32_hifi4_d32_w3_h1_k1",
            mt=2,
            kt=2,
            nt=3,
            mb=1,
            nb=3,
            kb=1,
            sh=1,
            sw=3,
            fid="HiFi4",
            d32=True,
            in0="float32",
            in1="float32",
        ),
        case(
            "bmm_fp32_hifi4_d32_w2_h1_k8",
            mt=2,
            kt=8,
            nt=2,
            mb=1,
            nb=2,
            kb=8,
            sh=1,
            sw=2,
            fid="HiFi4",
            d32=True,
            in0="float32",
            in1="float32",
        ),
        case(
            "bmm_fp32_hifi4_d32_w1_h1_k16",
            mt=1,
            kt=16,
            nt=2,
            mb=1,
            nb=1,
            kb=16,
            sh=1,
            sw=1,
            fid="HiFi4",
            d32=True,
            in0="float32",
            in1="float32",
        ),
        case("bmm_bf16_hifi2_d16_w2_h2_k1", mt=2, kt=2, nt=2, mb=2, nb=2, kb=1, sh=2, sw=2, fid="HiFi2", d32=False),
        case("bmm_bf16_hifi2_d16_w2_h4_k1", mt=4, kt=2, nt=2, mb=4, nb=2, kb=1, sh=4, sw=2, fid="HiFi2", d32=False),
        # SDPA: Q K^T (in1 tiles transposed) and P V, HiFi2, 16-bit and 32-bit Dest
        case("sdpa_qkt_hifi2_d16", mt=2, kt=4, nt=4, mb=2, nb=4, kb=4, sh=2, sw=4, fid="HiFi2", d32=False, tr=True),
        case("sdpa_qkt_hifi2_d32", mt=2, kt=4, nt=4, mb=2, nb=4, kb=4, sh=1, sw=4, fid="HiFi2", d32=True, tr=True),
        case("sdpa_pv_hifi2_d16", mt=2, kt=4, nt=4, mb=2, nb=4, kb=2, sh=2, sw=4, fid="HiFi2", d32=False),
        case("sdpa_pv_hifi2_d32", mt=2, kt=4, nt=4, mb=2, nb=4, kb=4, sh=1, sw=4, fid="HiFi2", d32=True),
        # conv3d: bf16 HiFi2 fp32 Dest
        case("conv3d_hifi2_d32_2x2_k4", mt=2, kt=8, nt=4, mb=2, nb=4, kb=4, sh=2, sw=2, fid="HiFi2", d32=True),
        # extras (not traced): bfp8_b in1 with LoFi, HiFi3, in1 held with transpose
        case("x_bfp8_lofi_d16", mt=2, kt=8, nt=4, mb=2, nb=4, kb=4, sh=2, sw=4, fid="LoFi", d32=False, in1="bfloat8_b"),
        case("x_hifi3_d32", mt=2, kt=8, nt=4, mb=2, nb=4, kb=4, sh=2, sw=2, fid="HiFi3", d32=True),
        case(
            "x_held_in1_transpose_d16", mt=4, kt=4, nt=2, mb=4, nb=2, kb=2, sh=4, sw=1, fid="HiFi4", d32=False, tr=True
        ),
        # run-time N (in1's columns a run-time count, in0 one row): the form a ragged last N block needs
        case(
            "x_runtime_n_hifi2_d32",
            mt=2,
            kt=8,
            nt=8,
            mb=2,
            nb=8,
            kb=4,
            sh=1,
            sw=4,
            fid="HiFi2",
            d32=True,
            b_defines={"RUNTIME_N": "1"},
        ),
        case(
            "x_runtime_n_transpose_d16",
            mt=2,
            kt=4,
            nt=4,
            mb=2,
            nb=4,
            kb=4,
            sh=1,
            sw=4,
            fid="HiFi2",
            d32=False,
            tr=True,
            b_defines={"RUNTIME_N": "1"},
        ),
        # negative controls: each must fail
        case(
            "neg_drop_last_kblock",
            mt=4,
            kt=16,
            nt=4,
            mb=4,
            nb=4,
            kb=8,
            sh=2,
            sw=2,
            fid="HiFi2",
            d32=True,
            b_defines={"NEGATIVE_CONTROL": "1"},
        ),
        case(
            "neg_transpose_only_b",
            mt=2,
            kt=4,
            nt=4,
            mb=2,
            nb=4,
            kb=4,
            sh=2,
            sw=4,
            fid="HiFi2",
            d32=False,
            b_defines={"TRANSPOSE_IN1": "1"},
        ),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
    for name, spec in CASES.items():
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"wrote {len(CASES)} specs to {SPECS}")


def run(out_dir: Path, tol: str, names: list[str]):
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
                cmp + ["--spec", str(SPECS / f"{name}.json"), "--tol", json.dumps(TOL[tol]), "--out", str(res)],
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=root,
                env=os.environ.copy(),
            )
        m, g = {}, {}
        try:
            r = json.loads(res.read_text())
            o = (r.get("outputs") or [{}])[0]
            m, g = o.get("metrics", {}), o.get("golden", {})
        except Exception:
            pass
        ok = rc == want
        bad += 0 if ok else 1
        line = (
            f"{'OK ' if ok else 'BAD'} {name} rc={rc} want={want} pcc={m.get('pcc')} max_abs={m.get('max_abs')} "
            f"max_rel={m.get('max_rel')} bit_exact={m.get('bit_exact')} "
            f"nonfinite={m.get('nonfinite_mismatch')} golden_pcc_a={g.get('a', {}).get('pcc')}"
        )
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["specs"]:
        write_specs()
    elif len(args) >= 2 and args[0] == "run":
        tol = "bit"
        rest = args[2:]
        if rest[:1] == ["--tol"]:
            tol, rest = rest[1], rest[2:]
        sys.exit(run(Path(args[1]), tol, rest))
    else:
        print(__doc__)
        sys.exit(2)
