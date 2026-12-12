#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of the llk2::vec op: the 2.0 kernel (compare/kernels/compute/vec_op_llk2.cpp: copy, a vec_ call,
pack) against its 1.0 twin (vec_op.cpp: copy_tile, square_tile / fill_tile / fill_tile_bitcast / clamp_tile /
add_unary_tile / mul_unary_tile, pack_tile) on the same inputs, through compare.py op. Judged bit-exact (the 2.0 SFPI
arithmetic is 1.0's instruction for instruction); the run's sfpu class (pcc 0.9999, max_rel 0.01, ulp 2) is the
acceptance bound and is reported too. Negative controls must fail. Formats, modes and scalars are the traced ones
(evidence/op:llk2::vec/apis_rows.json).

Usage: vec_op_tests.py specs                    # (re)write compare/specs/vec/*.json
       vec_op_tests.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in OUT_DIR/summary.txt,
                                                # tensors in OUT_DIR/pt/
       vec_op_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]
                                                # side A of run A_DIR against side B of run B_DIR (same inputs checked)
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
SPECS = HERE / "compare" / "specs" / "vec"
V1 = "tools/llk2_regen/compare/kernels/compute/vec_op.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/vec_op_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0}
BIT = {"bit_exact": True, "pcc": 0.9999, "max_rel": 0.0, "ulp": 0, "nonfinite": 0}
SFPU = {"pcc": 0.9999, "max_rel": 0.01, "ulp": 2, "nonfinite": 0}
SPECIALS = {"fraction": 0.004, "values": ["zero", "-zero", "inf", "-inf", "max", "-max", "denorm"]}
SHAPE = [1, 2, 64, 256]
UTD = {"unpack_to_dest_mode": {"0": "UnpackToDestFp32"}}
SRCA = {"COPY_VIA_SRCA": "1"}

# Traced scalars (FP32 bits): layernorm 1/96, the DiT rmsnorm 1/5120, the norms' epsilon 1e-6.
INV96, INV5120, EPS = 0x3C2AAAAB, 0x394CCCCD, 0x358637BD
LO, HI = 0xBF333333, 0x3F0CCCCD  # clamp: -0.7 and 0.55, neither a bf16 value
FILL = 0x3FC00001  # 1.5000001: not a bf16 value
# gelu_tanh inputs beyond "activation": the whole curve (tails to -14, tanh saturation) and tiny ones.
WIDE = {"dist": "uniform", "params": {"lo": -14.0, "hi": 14.0}}
SMALL = {"dist": "small"}


def f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


FN = {
    "square": ({"VEC_SQUARE": "1"}, lambda s0, s1: "x0 * x0"),
    "fill": ({"VEC_FILL": "1"}, lambda s0, s1: f"torch.full_like(x0, {f32(s0)!r})"),
    "fill_bitcast": ({"VEC_FILL_BITCAST": "1"}, lambda s0, s1: f"torch.full_like(x0, {f32(s0)!r})"),
    "clamp": ({"VEC_CLAMP": "1"}, lambda s0, s1: f"x0.clamp({f32(s0)!r}, {f32(s1)!r})"),
    "add": ({"VEC_ADD": "1"}, lambda s0, s1: f"x0 + {f32(s0)!r}"),
    "mul": ({"VEC_MUL": "1"}, lambda s0, s1: f"x0 * {f32(s0)!r}"),
    "gelu_tanh": ({"VEC_GELU_TANH": "1"}, lambda s0, s1: "torch.nn.functional.gelu(x0, approximate='tanh')"),
}
LEFT = {"VEC_LEFT_FACES": "1"}


def case(
    name, fn, dtype, fp32_dest, s0=0, s1=0, a=None, b_defines=None, a_defines=None, b_fn=None, b_s0=None, dist=None
):
    defs, golden = FN[fn]
    b_defs, _ = FN[b_fn or fn]
    inp = {"shape": SHAPE, "dtype": dtype, "dist": "activation", "special": SPECIALS, **(dist or {})}
    g = golden(s0, s1)
    if (a_defines or {}).get("VEC_LEFT_FACES"):
        g = f"torch.where((torch.arange(256) % 32 < 16).reshape(1, 1, 1, 256), {g}, x0)"
    return name, {
        "name": f"vec_op_{name}",
        "pattern": "eltwise",
        "seed": 29,
        "cores": 2,
        "inputs": [inp],
        "output": {"dtype": dtype},
        "common": {"math_fidelity": "HiFi4", "fp32_dest_acc_en": fp32_dest},
        "a": {
            "kernel": V1,
            **(a or {}),
            "named_compile_args": {"s0": s0, "s1": s1},
            "defines": {**defs, **(a_defines or {})},
        },
        "b": {
            "kernel": V2,
            "named_compile_args": {
                "in0_format": FMT[dtype],
                "out_format": FMT[dtype],
                "s0": s0 if b_s0 is None else b_s0,
                "s1": s1,
            },
            "defines": {
                **b_defs,
                "LLK2_DEST_FP32": "1" if fp32_dest else "0",
                **(a_defines or {}),
                **(b_defines or {}),
            },
        },
        "golden": g,
        "tolerance_class": "sfpu",
    }


PACK = {"VEC_PACK": "1"}
CASES = dict(
    [
        # square_tile: the DiT layernorm and layernorm_large_tensor (fp32 Dest, Float32 CBs, Default unpack: through
        # SrcA as Tf32, so .straight = false); bf16 into fp32 Dest; and the 16-bit Dest form (round to nearest even).
        case("square_fp32_d32", "square", "float32", True, b_defines=SRCA),
        case("square_bf16_d32", "square", "bfloat16", True),
        case("square_bf16_d16", "square", "bfloat16", False),
        case("square_fp32_d32_straight", "square", "float32", True, a=UTD),
        # mul_unary_tile: layernorm 1/96 with 16-bit Dest (layer_norm f576afb0) and fp32 Dest; the DiT rmsnorm 1/5120.
        case("mul_bf16_d16", "mul", "bfloat16", False, s0=INV96),
        case("mul_bf16_d32", "mul", "bfloat16", True, s0=INV96),
        case("mul_fp32_d32", "mul", "float32", True, s0=INV5120, b_defines=SRCA),
        # add_unary_tile: the norms' epsilon (fp32 Dest, Float32 CBs).
        case("add_fp32_d32", "add", "float32", True, s0=EPS, b_defines=SRCA),
        case("add_bf16_d16", "add", "bfloat16", False, s0=EPS),
        # fill_tile (DiT layernorm, fp32 Dest) and fill_tile_bitcast (VAE, bf16, 16-bit Dest).
        case("fill_fp32_d32", "fill", "float32", True, s0=FILL, b_defines=SRCA),
        case("fill_bitcast_bf16_d16", "fill_bitcast", "bfloat16", False, s0=FILL),
        # clamp_tile: the VAE (bf16, 16-bit Dest); fp32 Dest for the matrix.
        case("clamp_bf16_d16", "clamp", "bfloat16", False, s0=LO, s1=HI),
        case("clamp_fp32_d32", "clamp", "float32", True, s0=LO, s1=HI, b_defines=SRCA),
        # Regions, threads and call forms of the driver.
        case("mul_bf16_d16_left_faces", "mul", "bfloat16", False, s0=INV96, a_defines=LEFT),
        case("add_fp32_d32_left_faces", "add", "float32", True, s0=EPS, a_defines=LEFT, b_defines=SRCA),
        case("square_fp32_d32_pack", "square", "float32", True, b_defines={**SRCA, **PACK}),
        case("clamp_bf16_d16_pack", "clamp", "bfloat16", False, s0=LO, s1=HI, b_defines=PACK),
        case("mul_bf16_d16_per_tile", "mul", "bfloat16", False, s0=INV96, b_defines={"VEC_PER_TILE": "1"}),
        case("mul_bf16_d16_per_tile_pack", "mul", "bfloat16", False, s0=INV96, b_defines={"VEC_PER_TILE": "1", **PACK}),
        case("add_bf16_d32_runtime", "add", "bfloat16", True, s0=EPS, b_defines={"VEC_RUNTIME": "1"}),
        # gelu_tanh_tile (fast = false): minimal_matmul's fused activation, fp32 Dest (its matmul result is full FP32 in
        # Dest: UnpackToDestFp32 is the closest copy), plus bf16 and Tf32 into fp32 Dest, inputs over the whole curve
        # (tails, saturation) and tiny ones (tanh(u) = u); 1.0's BF16 kernel with a 16-bit Dest; LeftFaces; pack thread.
        case("gelu_tanh_fp32_d32_straight", "gelu_tanh", "float32", True, a=UTD),
        case("gelu_tanh_fp32_d32_straight_wide", "gelu_tanh", "float32", True, a=UTD, dist=WIDE),
        case("gelu_tanh_fp32_d32_straight_small", "gelu_tanh", "float32", True, a=UTD, dist=SMALL),
        case("gelu_tanh_fp32_d32", "gelu_tanh", "float32", True, b_defines=SRCA),
        case("gelu_tanh_bf16_d32", "gelu_tanh", "bfloat16", True),
        case("gelu_tanh_bf16_d32_wide", "gelu_tanh", "bfloat16", True, dist=WIDE),
        case("gelu_tanh_bf16_d16", "gelu_tanh", "bfloat16", False),
        case("gelu_tanh_bf16_d16_wide", "gelu_tanh", "bfloat16", False, dist=WIDE),
        case("gelu_tanh_bf16_d32_left_faces", "gelu_tanh", "bfloat16", True, a_defines=LEFT),
        case("gelu_tanh_fp32_d32_straight_pack", "gelu_tanh", "float32", True, a=UTD, b_defines=PACK),
        case("gelu_tanh_bf16_d16_pack", "gelu_tanh", "bfloat16", False, b_defines=PACK),
        # Negative controls: each must fail (bit-exact and the sfpu bound).
        case("neg_mul_scalar", "mul", "bfloat16", False, s0=INV96, b_s0=INV5120),
        case("neg_square_vs_mul", "square", "float32", True, s0=0x3F800000, b_fn="mul", b_defines=SRCA),
        case("neg_gelu_tanh_vs_hardtanh", "gelu_tanh", "float32", True, a=UTD, s0=LO, s1=HI, b_fn="clamp"),
        case(
            "neg_gelu_tanh_left_faces_missing",
            "gelu_tanh",
            "float32",
            True,
            a=UTD,
            a_defines=LEFT,
            b_defines={"VEC_LEFT_FACES": None},
        ),
        case(
            "neg_left_faces_missing",
            "mul",
            "bfloat16",
            False,
            s0=INV96,
            a_defines=LEFT,
            b_defines={"VEC_LEFT_FACES": None},
        ),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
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
    for name in names or [n for n in CASES if not n.startswith("neg_")]:
        pa = torch.load(a_dir / "pt" / f"vec_op_{name}.pt")
        pb = torch.load(b_dir / "pt" / f"vec_op_{name}.pt")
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
