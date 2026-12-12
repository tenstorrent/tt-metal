# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level cases for the binary_ng compute kernels (k:binary_ng_*: 10 traced variants over five 1.0 sources):
the real ttnn.add / subtract / multiply (BinaryNgDeviceOperation, DRAM interleaved, TILE), A = switch off (1.0),
B = TT_LLK2=1 (the 2.0 twins under tt_metal/tt-llk/llk2/kernels/binary_ng/).

Usage: compare.py kernel --case tools/llk2_regen/compare/cases/binary_ng.py:<case> --out r.json
       timing.py kernel --case tools/llk2_regen/compare/cases/binary_ng.py:<case> --out t.json
       python binary_ng.py list        (case name, expected kernel id, shapes; `list ttsim` drops the board-only shapes)

Each case names the variant it must hit (meta.kernel); binary_ng_run.sh checks it in the trace hook's output. The
program hash leaves the volume out, so a reduced shape is the same variant id as the traced one. ttsim runs the
reduced and small traced shapes, the board every traced per-device shape (kernels.json) plus the rest.
Scalars: the DiT's are run-time values (the trace keeps none); cases use 1.0 and values that are not bf16-exact.
Negative controls: neg_* launch B with a different scalar (env BNG_NEG=1) and must fail.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ttnn  # noqa: E402

from cmp_inputs import generate  # noqa: E402

SPECIALS = {"fraction": 0.005, "values": ["nan", "inf", "-inf", "zero", "-zero", "denorm", "max", "-max"]}
DT = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32}
OPS = {"add": ttnn.add, "sub": ttnn.subtract, "mul": ttnn.multiply}

ID = {
    "sfpu_scalar_add_f32": "binary_ng_eltwise_binary_sfpu_scalar_18694b58",
    "no_bcast_add_bf16": "binary_ng_eltwise_binary_no_bcast_05b19b66",
    "sfpu_no_bcast_add_f32": "binary_ng_eltwise_binary_sfpu_no_bcast_aaf97687",
    "sfpu_scalar_mul_f32": "binary_ng_eltwise_binary_sfpu_scalar_91402424",
    "sfpu_no_bcast_sub_f32": "binary_ng_eltwise_binary_sfpu_no_bcast_ce2a2ddd",
    "sfpu_bcast_mul_f32": "binary_ng_eltwise_binary_sfpu_3c569955",
    "sfpu_scalar_mul_bf16": "binary_ng_eltwise_binary_sfpu_scalar_202955e5",
    "scalar_add_bf16": "binary_ng_eltwise_binary_scalar_ec49aaa7",
    "scalar_sub_bf16": "binary_ng_eltwise_binary_scalar_7a1c5bf9",
    "sfpu_no_bcast_mul_bf16": "binary_ng_eltwise_binary_sfpu_no_bcast_c791b684",
    "row_bcast_add_bf16": "binary_ng_eltwise_binary_row_bcast_018407d5",
    "sfpu_col_bcast_mul_bf16": "binary_ng_eltwise_binary_sfpu_col_bcast_127b59d4",
}


def _dev(t, dtype, device):
    return ttnn.from_torch(
        t, dtype=DT[dtype], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _case(device, seed, op, dtype, sa, sb=None, scalar=None, special=None, fast=None, kernel=None, neg=False):
    """op(a, b) or op(a, scalar); sa / sb shapes; fast: fast_and_approximate_mode (None = the API default)."""
    ia = {"shape": sa, "dist": "activation"}
    if special:
        ia["special"] = special
    a = _dev(generate(ia, seed, 0), dtype, device)
    b = None
    if sb is not None:
        ib = {"shape": sb, "dist": "activation"}
        if special:
            ib["special"] = special
        b = _dev(generate(ib, seed, 1), dtype, device)
    fn = OPS[op]
    kw = {} if fast is None else {"fast_and_approximate_mode": fast}

    def launch():
        if b is not None:
            if neg and os.environ.get("BNG_NEG") == "1":
                return fn(a, ttnn.multiply(b, 1.0078125), **kw)
            return fn(a, b, **kw)
        s = scalar
        if neg and os.environ.get("BNG_NEG") == "1":
            s = scalar * 1.0078125
        return fn(a, s, **kw)

    def run():
        out = launch()
        t = ttnn.to_torch(out)
        ttnn.deallocate(out)
        return t

    return {
        "run": run,
        "launch": launch,
        "meta": {
            "op": "BinaryNgDeviceOperation",
            "kernel": f"k:{kernel}" if kernel else None,
            "binary": op,
            "dtype": dtype,
            "shapes": [sa] + ([sb] if sb is not None else []),
            "scalar": scalar,
            "special": special,
            "fast_and_approximate_mode": fast,
            "neg_env": "BNG_NEG" if neg else None,
        },
    }


# (name, kernel key, op, dtype, a shape, b shape or None, scalar, extra kwargs, where)
#   where: "both" (ttsim and board), "board" (large traced shapes), "neg" (negative control, both)
CASES = [
    # binary_ng_eltwise_binary_sfpu_scalar_18694b58: fp32 x + scalar (add, NearestEven), 32-bit Dest
    ("sfpu_scalar_add_f32_t1", "sfpu_scalar_add_f32", "add", "fp32", [1, 1, 1, 2560], None, 1.0, {}, "both"),
    ("sfpu_scalar_add_f32_odd", "sfpu_scalar_add_f32", "add", "fp32", [1, 1, 64, 2560], None, -1.3, {}, "both"),
    (
        "sfpu_scalar_add_f32_specials",
        "sfpu_scalar_add_f32",
        "add",
        "fp32",
        [1, 1, 64, 2560],
        None,
        0.1,
        {"special": SPECIALS},
        "both",
    ),
    # binary_ng_eltwise_binary_no_bcast_05b19b66: bf16 a + b on the FPU (fast_and_approximate_mode default true)
    (
        "no_bcast_add_bf16_r512",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 1, 512, 2560],
        [1, 1, 512, 2560],
        None,
        {},
        "both",
    ),
    (
        "no_bcast_add_bf16_specials",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 1, 256, 2560],
        [1, 1, 256, 2560],
        None,
        {"special": SPECIALS},
        "both",
    ),
    (
        "no_bcast_add_bf16_t30x52",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 1, 30, 52, 384],
        [1, 1, 30, 52, 384],
        None,
        {},
        "both",
    ),
    (
        "no_bcast_add_bf16_t512x4096",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 512, 4096],
        [1, 512, 4096],
        None,
        {},
        "both",
    ),
    (
        "no_bcast_add_bf16_t16384",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 1, 16384, 2560],
        [1, 1, 16384, 2560],
        None,
        {},
        "board",
    ),
    (
        "no_bcast_add_bf16_t2x60x104",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 2, 60, 104, 384],
        [1, 2, 60, 104, 384],
        None,
        {},
        "board",
    ),
    (
        "no_bcast_add_bf16_t4x120x208",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 4, 120, 208, 192],
        [1, 4, 120, 208, 192],
        None,
        {},
        "board",
    ),
    (
        "no_bcast_add_bf16_t4x240x416",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 4, 240, 416, 96],
        [1, 4, 240, 416, 96],
        None,
        {},
        "board",
    ),
    (
        "no_bcast_add_bf16_t32x512",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 32, 512, 512],
        [1, 32, 512, 512],
        None,
        {},
        "board",
    ),
    (
        "no_bcast_add_bf16_t1x60x104",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 1, 60, 104, 384],
        [1, 1, 60, 104, 384],
        None,
        {},
        "board",
    ),
    (
        "no_bcast_add_bf16_t1x120x208",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 1, 120, 208, 192],
        [1, 1, 120, 208, 192],
        None,
        {},
        "board",
    ),
    (
        "no_bcast_add_bf16_t1x240x416",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 1, 240, 416, 96],
        [1, 1, 240, 416, 96],
        None,
        {},
        "board",
    ),
    # binary_ng_eltwise_binary_sfpu_no_bcast_aaf97687: fp32 a + b on the SFPU
    (
        "sfpu_no_bcast_add_f32_t6",
        "sfpu_no_bcast_add_f32",
        "add",
        "fp32",
        [1, 1, 6, 2560],
        [1, 1, 6, 2560],
        None,
        {},
        "both",
    ),
    (
        "sfpu_no_bcast_add_f32_t16384x64",
        "sfpu_no_bcast_add_f32",
        "add",
        "fp32",
        [1, 1, 16384, 64],
        [1, 1, 16384, 64],
        None,
        {},
        "both",
    ),
    (
        "sfpu_no_bcast_add_f32_rowb",
        "sfpu_no_bcast_add_f32",
        "add",
        "fp32",
        [1, 2, 2560],
        [1, 1, 1, 2560],
        None,
        {},
        "both",
    ),
    (
        "sfpu_no_bcast_add_f32_specials",
        "sfpu_no_bcast_add_f32",
        "add",
        "fp32",
        [1, 1, 64, 2560],
        [1, 1, 64, 2560],
        None,
        {"special": SPECIALS},
        "both",
    ),
    # binary_ng_eltwise_binary_sfpu_scalar_91402424: fp32 x * scalar
    ("sfpu_scalar_mul_f32_t16384x64", "sfpu_scalar_mul_f32", "mul", "fp32", [1, 1, 16384, 64], None, 0.125, {}, "both"),
    ("sfpu_scalar_mul_f32_t1", "sfpu_scalar_mul_f32", "mul", "fp32", [1, 1, 1, 1], None, -1.3, {}, "both"),
    (
        "sfpu_scalar_mul_f32_specials",
        "sfpu_scalar_mul_f32",
        "mul",
        "fp32",
        [1, 1, 64, 2560],
        None,
        3.7,
        {"special": SPECIALS},
        "both",
    ),
    # binary_ng_eltwise_binary_sfpu_no_bcast_ce2a2ddd: fp32 a - b on the SFPU
    (
        "sfpu_no_bcast_sub_f32_t16384x64",
        "sfpu_no_bcast_sub_f32",
        "sub",
        "fp32",
        [1, 1, 16384, 64],
        [1, 1, 16384, 64],
        None,
        {},
        "both",
    ),
    (
        "sfpu_no_bcast_sub_f32_specials",
        "sfpu_no_bcast_sub_f32",
        "sub",
        "fp32",
        [1, 1, 64, 2560],
        [1, 1, 64, 2560],
        None,
        {"special": SPECIALS},
        "both",
    ),
    # binary_ng_eltwise_binary_sfpu_3c569955: fp32 a [1, 1, 1, 1] * b [1, 1, 1, 128] (a reused, BCAST_INPUT 0)
    ("sfpu_bcast_mul_f32_t1x128", "sfpu_bcast_mul_f32", "mul", "fp32", [1, 1, 1, 1], [1, 1, 1, 128], None, {}, "both"),
    ("sfpu_bcast_mul_f32_wide", "sfpu_bcast_mul_f32", "mul", "fp32", [1, 1, 1, 1], [1, 1, 1, 4096], None, {}, "both"),
    # eltwise_binary_sfpu.cpp's multi-group path (review): a held operand per batch, tile_freq = tiles per batch, so a
    # core's range crosses group boundaries (wait / pop the held tile per group, remainder, tile_start != 0). Float32
    # only: a bf16 scalar / column broadcast takes the kernels_ng LLK path on Blackhole (sfpu_scalar_bcast, not
    # ported: LLK2_SWITCH_MISS), so the factory selects this twin for Float32 only.
    ("sfpu_bcast_mul_f32_g4", "sfpu_bcast_mul_f32", "mul", "fp32", [4, 1, 1, 1], [4, 1, 32, 4096], None, {}, "both"),
    # tile_freq 2, ~9 tiles per core: several complete groups per core plus partial first / last groups
    (
        "sfpu_bcast_mul_f32_g512",
        "sfpu_bcast_mul_f32",
        "mul",
        "fp32",
        [512, 1, 1, 1],
        [512, 1, 32, 64],
        None,
        {},
        "both",
    ),
    (
        "sfpu_bcast_mul_f32_g512_specials",
        "sfpu_bcast_mul_f32",
        "mul",
        "fp32",
        [512, 1, 1, 1],
        [512, 1, 32, 64],
        None,
        {"special": SPECIALS},
        "both",
    ),
    # b held (BCAST_INPUT 1), multi-group
    ("sfpu_bcast_add_f32_b_g512", None, "add", "fp32", [512, 1, 32, 64], [512, 1, 1, 1], None, {}, "both"),
    # binary_ng_eltwise_binary_sfpu_scalar_202955e5: bf16 x * scalar on the SFPU, 16-bit Dest
    ("sfpu_scalar_mul_bf16_t512", "sfpu_scalar_mul_bf16", "mul", "bf16", [1, 512], None, -1.3, {}, "both"),
    (
        "sfpu_scalar_mul_bf16_r64",
        "sfpu_scalar_mul_bf16",
        "mul",
        "bf16",
        [1, 3, 64, 416],
        None,
        0.7,
        {"special": SPECIALS},
        "both",
    ),
    ("sfpu_scalar_mul_bf16_t3x81", "sfpu_scalar_mul_bf16", "mul", "bf16", [1, 3, 81, 240, 416], None, 0.7, {}, "board"),
    # binary_ng_eltwise_binary_scalar_ec49aaa7: bf16 x + scalar on the FPU
    ("scalar_add_bf16_r64", "scalar_add_bf16", "add", "bf16", [1, 3, 64, 416], None, 1.0, {}, "both"),
    (
        "scalar_add_bf16_odd",
        "scalar_add_bf16",
        "add",
        "bf16",
        [1, 3, 64, 416],
        None,
        -1.3,
        {"special": SPECIALS},
        "both",
    ),
    ("scalar_add_bf16_t3x81", "scalar_add_bf16", "add", "bf16", [1, 3, 81, 240, 416], None, 1.0, {}, "board"),
    # binary_ng_eltwise_binary_scalar_7a1c5bf9: bf16 x - scalar on the FPU
    ("scalar_sub_bf16_t512", "scalar_sub_bf16", "sub", "bf16", [1, 512], None, 0.5, {}, "both"),
    ("scalar_sub_bf16_odd", "scalar_sub_bf16", "sub", "bf16", [1, 64, 512], None, 0.3, {"special": SPECIALS}, "both"),
    # binary_ng_eltwise_binary_sfpu_no_bcast_c791b684: bf16 a * b on the SFPU, 16-bit Dest
    (
        "sfpu_no_bcast_mul_bf16_t512x5120",
        "sfpu_no_bcast_mul_bf16",
        "mul",
        "bf16",
        [1, 512, 5120],
        [1, 512, 5120],
        None,
        {},
        "both",
    ),
    (
        "sfpu_no_bcast_mul_bf16_specials",
        "sfpu_no_bcast_mul_bf16",
        "mul",
        "bf16",
        [1, 64, 5120],
        [1, 64, 5120],
        None,
        {"special": SPECIALS},
        "both",
    ),
    # binary_ng_eltwise_binary_row_bcast_018407d5 (kernels_ng): bf16 a [.., 512, 512] + b [1, 1, 1, 512] (LLK row bcast)
    ("row_bcast_add_bf16_r2", "row_bcast_add_bf16", "add", "bf16", [1, 2, 512, 512], [1, 1, 1, 512], None, {}, "both"),
    (
        "row_bcast_add_bf16_specials",
        "row_bcast_add_bf16",
        "add",
        "bf16",
        [1, 1, 256, 512],
        [1, 1, 1, 512],
        None,
        {"special": SPECIALS},
        "both",
    ),
    (
        "row_bcast_add_bf16_t32x512",
        "row_bcast_add_bf16",
        "add",
        "bf16",
        [1, 32, 512, 512],
        [1, 1, 1, 512],
        None,
        {},
        "board",
    ),
    # binary_ng_eltwise_binary_sfpu_col_bcast_127b59d4 (kernels_ng): bf16 a [1, 512, 4096] * b [1, 512, 1] (LLK col bcast)
    (
        "sfpu_col_bcast_mul_bf16_t512x4096",
        "sfpu_col_bcast_mul_bf16",
        "mul",
        "bf16",
        [1, 512, 4096],
        [1, 512, 1],
        None,
        {},
        "both",
    ),
    (
        "sfpu_col_bcast_mul_bf16_specials",
        "sfpu_col_bcast_mul_bf16",
        "mul",
        "bf16",
        [1, 256, 1024],
        [1, 256, 1],
        None,
        {"special": SPECIALS},
        "both",
    ),
    # Forms the factory also selects, not traced (other op / mode of a traced source): no kernels.json id
    ("x_fpu_mul_bf16", None, "mul", "bf16", [1, 1, 256, 2560], [1, 1, 256, 2560], None, {"fast": True}, "both"),
    ("x_fpu_sub_bf16", None, "sub", "bf16", [1, 1, 256, 2560], [1, 1, 256, 2560], None, {}, "both"),
    (
        "x_sfpu_add_bf16",
        None,
        "add",
        "bf16",
        [1, 1, 256, 2560],
        [1, 1, 256, 2560],
        None,
        {"fast": False, "special": SPECIALS},
        "both",
    ),
    ("x_sfpu_sub_bf16_scalar", None, "sub", "bf16", [1, 1, 256, 2560], None, 0.3, {"fast": False}, "both"),
    ("x_sfpu_sub_f32_scalar", None, "sub", "fp32", [1, 1, 64, 2560], None, 2.5, {}, "both"),
    ("x_sfpu_bcast_add_f32_b", None, "add", "fp32", [1, 1, 1, 4096], [1, 1, 1, 1], None, {}, "both"),
    ("x_row_bcast_sub_bf16_a", None, "sub", "bf16", [1, 1, 1, 512], [1, 2, 256, 512], None, {}, "both"),
    (
        "x_sfpu_col_bcast_add_bf16_a",
        None,
        "add",
        "bf16",
        [1, 256, 1],
        [1, 256, 1024],
        None,
        {"fast": False, "special": SPECIALS},
        "both",
    ),
    # Negative controls: B launches another scalar / b * 1.0078125, must fail
    (
        "neg_sfpu_scalar_add_f32",
        "sfpu_scalar_add_f32",
        "add",
        "fp32",
        [1, 1, 64, 2560],
        None,
        1.0,
        {"neg": True},
        "neg",
    ),
    (
        "neg_no_bcast_add_bf16",
        "no_bcast_add_bf16",
        "add",
        "bf16",
        [1, 1, 256, 2560],
        [1, 1, 256, 2560],
        None,
        {"neg": True},
        "neg",
    ),
]

_BY_NAME = {c[0]: c for c in CASES}


def _make(name):
    _, key, op, dtype, sa, sb, scalar, extra, _where = _BY_NAME[name]

    def fn(device, seed):
        return _case(
            device,
            seed,
            op,
            dtype,
            sa,
            sb,
            scalar,
            special=extra.get("special"),
            fast=extra.get("fast"),
            kernel=ID.get(key) if key else None,
            neg=extra.get("neg", False),
        )

    fn.__name__ = name
    return fn


for _c in CASES:
    globals()[_c[0]] = _make(_c[0])


if __name__ == "__main__":
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    for c in CASES:
        name, key, _op, _dt, sa, sb, *_r, where = c
        if which == "ttsim" and where == "board":
            continue
        if which == "board_only" and where != "board":
            continue
        print(name, ID.get(key, "-") if key else "-", where, sa, sb)
