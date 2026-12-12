# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-TYPECAST (CONTRACT.md §OP-SFPU-TYPECAST): llk::vec_typecast<vec_modifiers{.to = OUT}>(acc) converts a Dest
tensor in place to OUT's representation; pack then writes OUT to L1.

LLK 1.0 usage reproduced: tt-metal copy/typecast eltwise_typecast.cpp (ckl::Typecast<IN, OUT>): copy_tile, then
typecast_tile_init<IN, OUT>() + typecast_tile<IN, OUT>(idst) (APPROX = false, VectorMode::RC), pack_tile, with the
Dest mode ttnn.typecast picks (32-bit for any 32-bit endpoint, else 16-bit). Qwen pairs first: Float16_b -> Float32
(decoder.py, no SFPU work in LLK1: the packer converts) and Float32 -> Float16_b; then the integer pairs the topk /
sampling paths and ttnn.typecast use.

Golden (torch, from the conversion's definition): float -> Int32 / UInt32 truncates toward zero, float -> UInt16
rounds to nearest, all saturate to the target range (Int32 to [-2**31, 2**31 - 1], two's complement as
tt-metal stores Int32); integer -> Float32 is the value rounded to nearest even; integer -> Float16_b rounds to nearest with ties AWAY
from zero (LLK1 calculate_typecast_{uint16,int32,uint32}_to_fp16b, measured on ttsim: 257 -> 258, 6608 -> 6624); float -> Float16_b rounds to nearest
even; integer -> integer saturates. Integer outputs are exact; float outputs exact vs that golden (bound 0 ULP), with
the per-pair ULP bounds below where LLK1 is measured to round differently (recorded, not hidden).
"""

from __future__ import annotations

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from llk2_common import (
    CPP_CONSTS,
    INT_FORMATS,
    LLK2_TEST_IMPL,
    TILE_DATUMS,
    TILE_DIM,
    Operand,
    assert_matches,
    assert_negative_control,
    equivalence,
    golden_out,
    impl_params,
    make_operand,
    quantize,
    result_tensor,
    untilize,
)
from llk2_paths import cpp_source, include_dirs
from llk2_vec_common import unpack_to_dest

OP = "OP-SFPU-TYPECAST"
HEADERS = (
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
    "compute_api/vec.h",
)
IMPLS = impl_params("vec", *HEADERS)

F = DataFormat
D = DestAccumulation

# (in, out, Dest mode as ttnn.typecast picks it). Qwen's pairs first.
PAIRS = [
    (F.Float16_b, F.Float32, D.Yes),
    (F.Float32, F.Float16_b, D.Yes),
    (F.Float16_b, F.Int32, D.Yes),
    (F.Int32, F.Float16_b, D.Yes),
    (F.Float32, F.Int32, D.Yes),
    (F.Int32, F.Float32, D.Yes),
    (F.Float16_b, F.UInt16, D.No),
    (F.UInt16, F.Float16_b, D.No),
    (F.Float16_b, F.UInt32, D.Yes),
    (F.UInt32, F.Float16_b, D.Yes),
    (F.UInt32, F.UInt16, D.Yes),
    (F.UInt16, F.Int32, D.Yes),
]
PAIR_IDS = [f"{i.name}_to_{o.name}-dest32_{d.name}" for i, o, d in PAIRS]
# Max ULP vs the golden for float outputs (0 = exact); integer outputs are always exact.
MAX_ULP = {}

INT_RANGE = {
    F.Int32: (-(2**31), 2**31 - 1),  # tt-metal Int32 is two's complement (Dest and L1)
    F.UInt32: (0, 2**32 - 1),
    F.UInt16: (0, 2**16 - 1),
}
FILLER = (
    3.0  # between edge samples: two saturated UInt16 lanes never share a 32-bit word
)


def edges_for(in_fmt: DataFormat, out_fmt: DataFormat) -> list[float]:
    if in_fmt in (F.Float16_b, F.Float32):
        e = [
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            1e-30,
            -1e-30,
            123.75,
            -123.75,
            255.5,
            65535.0,
            65536.0,
        ]
        e += [
            70000.0,
            -70000.0,
            2.0**31,
            -(2.0**31),
            2.0**24 + 2,
            1e10,
            -1e10,
            3e38,
            -3e38,
        ]
        if in_fmt == F.Float32:
            e += [
                16777217.0,
                2.0**31 - 128,
                1.0 + 2.0**-23,
                3.4028234663852886e38,
                1.1754943508222875e-38,
            ]
        return e
    lo, hi = INT_RANGE[in_fmt]
    e = [
        lo,
        hi,
        0,
        1,
        2,
        255,
        256,
        257,
        259,
        769,
        65535,
        65536,
        2**24 + 1,
        2**24 + 3,
        123456789,
    ]
    if in_fmt == F.Int32:
        e += [-1, -2, -65536, -(2**24) - 1, -123456789]
    return [float(v) for v in e if lo <= v <= hi]


def dist_for(in_fmt, out_fmt):
    if out_fmt == F.UInt16:
        return (-100.0, 70000.0)
    if out_fmt == F.UInt32:
        return (-100.0, 1.0e6)
    if out_fmt == F.Int32:
        return (-1.0e6, 1.0e6)
    return (-1000.0, 1000.0)


def make_input(in_fmt, out_fmt, tiles, blocks, nonfinite=False, seed=0) -> Operand:
    rows, cols = TILE_DIM * blocks, tiles * TILE_DIM
    op = make_operand(rows, cols, in_fmt, dist=dist_for(in_fmt, out_fmt), seed=seed)
    tiled = op.tiled.clone()
    e = edges_for(in_fmt, out_fmt)
    if nonfinite:
        e = [float("inf"), float("-inf"), float("nan"), 1.0]
    seq = []
    for v in e:
        seq += [v, FILLER]
    seq = torch.tensor(seq, dtype=torch.float64)
    for t in range(op.tiles):
        tiled[t * TILE_DATUMS : t * TILE_DATUMS + len(seq)] = seq
    tiled = quantize(tiled, in_fmt)
    return Operand(
        rm=untilize(tiled, rows, cols), tiled=tiled, fmt=in_fmt, rows=rows, cols=cols
    )


def golden_typecast(src: Operand, out_fmt: DataFormat) -> torch.Tensor:
    x = src.rm
    if src.fmt not in INT_FORMATS:
        x = x.to(
            torch.float32
        ).double()  # what the SFPU sees (Float16_b widened exactly)
        tiny = torch.finfo(torch.float32).tiny
        x = torch.where(
            x.abs() < tiny, torch.zeros_like(x), x
        )  # Dest flushes fp32 subnormals
    if out_fmt in INT_FORMATS:
        lo, hi = INT_RANGE[out_fmt]
        if src.fmt in INT_FORMATS:
            v = x
        elif out_fmt == F.UInt16:
            v = torch.floor(
                x + 0.5
            )  # round half away from zero for the non-negative range kept
        else:
            v = torch.trunc(x)
        v = torch.nan_to_num(v, nan=0.0, posinf=float(hi), neginf=float(lo))
        return golden_out(v.clamp(lo, hi), out_fmt)
    if src.fmt in INT_FORMATS and out_fmt == F.Float16_b:
        return golden_out(
            bf16_round_half_away(x), out_fmt
        )  # exact in bf16: quantize keeps it
    return golden_out(
        x.to(torch.float32).double() if out_fmt == F.Float32 else x, out_fmt
    )


def bf16_round_half_away(x: torch.Tensor) -> torch.Tensor:
    """Integers (float64, exact) to the nearest bf16, ties away from zero (LLK1 uint16/int32/uint32 -> fp16b)."""
    a = x.abs()
    e = torch.floor(torch.log2(a.clamp_min(1.0)))
    step = torch.pow(2.0, e - 7).clamp_min(1.0)
    r = torch.floor(a / step + 0.5) * step
    return torch.where(a == 0, x, torch.sign(x) * r)


def run_typecast(impl, pair, tiles=1, blocks=1, nonfinite=False, seed=0):
    """llk2_vec_common.run_vec_kernel with distinct in / out formats: Int32 is two's complement in L1 when it is
    either endpoint (the harness flag covers both the stimulus and the result decode).
    """
    in_fmt, out_fmt, dest_acc = pair
    src = make_input(in_fmt, out_fmt, tiles, blocks, nonfinite=nonfinite, seed=seed)
    cfg = TestConfig(
        cpp_source("llk2_sfpu_typecast_test.cpp"),
        InputOutputFormat(in_fmt, out_fmt),
        templates=[
            LLK2_TEST_IMPL(impl),
            CPP_CONSTS({"TILES": tiles, "BLOCKS": blocks}),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            src.device(),
            in_fmt,
            src.device(),
            in_fmt,
            out_fmt,
            tile_count_A=src.tiles,
            tile_count_B=src.tiles,
            tile_count_res=src.tiles,
            twos_complement=F.Int32 in (in_fmt, out_fmt),
        ),
        dest_acc=dest_acc,
        unpack_to_dest=unpack_to_dest(in_fmt, dest_acc),
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    if dest_acc == D.No:
        # As tt-llk's test_eltwise_unary_typecast: the harness models pack_src from the input, but the SFPU leaves
        # the output's register form in a 16-bit Dest (UInt16 <-> Float16_b), which is what the packer reads.
        for fmt_config in cfg.formats_config:
            fmt_config.pack_src = out_fmt
    return src, result_tensor(cfg.run().result, out_fmt)


def check(impl, pair, src, res, key):
    in_fmt, out_fmt, dest_acc = pair
    golden = golden_typecast(src, out_fmt)
    bound = MAX_ULP.get((in_fmt, out_fmt), 0)
    m = assert_matches(golden, res, out_fmt, exact=bound == 0, max_ulp=bound or None)
    equivalence(key, impl, res, out_fmt, bitwise_expected=False)
    return golden, m


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("pair", PAIRS, ids=PAIR_IDS)
def test_llk2_sfpu_typecast(impl, pair):
    src, res = run_typecast(impl, pair, tiles=2, blocks=2)
    check(impl, pair, src, res, f"{OP}-{PAIR_IDS[PAIRS.index(pair)]}")


SHAPES = [(1, 1), (4, 2)]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("pair", PAIRS[:3], ids=PAIR_IDS[:3])
@pytest.mark.parametrize(
    "shape", SHAPES, ids=[f"tiles{t}xblocks{b}" for t, b in SHAPES]
)
def test_llk2_sfpu_typecast_blocks(impl, pair, shape):
    src, res = run_typecast(impl, pair, *shape, seed=3)
    check(
        impl,
        pair,
        src,
        res,
        f"{OP}-{PAIR_IDS[PAIRS.index(pair)]}-{shape[0]}x{shape[1]}",
    )


FLOAT_IN = [p for p in PAIRS if p[0] in (F.Float16_b, F.Float32)]
# G-13: LLK 1.0's result for a NaN input, measured on ttsim (positive NaN as torch writes it: bf16 0x7FC0, fp32
# 0x7FC00000). LLK 2.0 must give the same; the IEEE golden (NaN, or 0 for an integer target) is a strict xfail.
NAN_AS_LLK1 = {
    (F.Float16_b, F.Float32, D.Yes): float(
        "-inf"
    ),  # NaN does not survive Float16_b -> SrcA -> 32-bit Dest
    (F.Float32, F.Float16_b, D.Yes): float(
        "inf"
    ),  # calculate_typecast_fp32_to_fp16b rounds NaN up to +inf
    (F.Float16_b, F.Int32, D.Yes): float(-(2**31)),  # the -inf it became saturates low
    (F.Float32, F.Int32, D.Yes): float(2**31 - 1),  # NaN (exponent 255) saturates high
}


def golden_nonfinite(src, pair, as_llk1: bool):
    g = golden_typecast(src, pair[1])
    if as_llk1 and pair in NAN_AS_LLK1:
        g = torch.where(
            torch.isnan(src.tiled), torch.full_like(g, NAN_AS_LLK1[pair]), g
        )
    return g


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize(
    "pair", FLOAT_IN, ids=[PAIR_IDS[PAIRS.index(p)] for p in FLOAT_IN]
)
def test_llk2_sfpu_typecast_nonfinite(impl, pair):
    """+-inf saturate (integer targets) or stay (float targets); NaN as LLK 1.0 maps it (NAN_AS_LLK1, G-13)."""
    src, res = run_typecast(impl, pair, nonfinite=True)
    golden = golden_nonfinite(src, pair, as_llk1=True)
    assert_matches(golden, res, pair[1], exact=True)
    equivalence(
        f"{OP}-nonfinite-{PAIR_IDS[PAIRS.index(pair)]}",
        impl,
        res,
        pair[1],
        bitwise_expected=False,
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize(
    "pair",
    [
        pytest.param(
            p,
            id=PAIR_IDS[PAIRS.index(p)],
            marks=pytest.mark.xfail(
                strict=True,
                reason=f"LLK1 finding: typecast of NaN gives {NAN_AS_LLK1[p]}",
            ),
        )
        for p in NAN_AS_LLK1
    ],
)
def test_llk2_sfpu_typecast_nan_ieee(impl, pair):
    """The IEEE / torch golden for NaN (NaN, or 0 for an integer target): LLK1 differs (recorded, strict xfail)."""
    src, res = run_typecast(impl, pair, nonfinite=True)
    assert_matches(golden_nonfinite(src, pair, as_llk1=False), res, pair[1], exact=True)


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_typecast_negctl_round_vs_trunc(impl):
    """Float -> Int32 compared against a round-to-nearest golden (not truncation) must fail on the .5 samples."""
    pair = (F.Float16_b, F.Int32, D.Yes)
    src, res = run_typecast(impl, pair)
    check(impl, pair, src, res, f"{OP}-negctl-trunc")
    wrong = golden_out(
        torch.round(src.rm.to(torch.float32).double()).clamp(*INT_RANGE[F.Int32]),
        F.Int32,
    )
    assert_negative_control(wrong, res, F.Int32, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_typecast_negctl_no_saturation(impl):
    """Float -> UInt16 compared against a wrap-around (modulo 2**16) golden must fail on the saturating samples."""
    pair = (F.Float16_b, F.UInt16, D.No)
    src, res = run_typecast(impl, pair)
    v = torch.floor(src.rm.to(torch.float32).double() + 0.5)
    wrong = golden_out(torch.remainder(v, 2.0**16), F.UInt16)
    assert_negative_control(wrong, res, F.UInt16, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_typecast_negctl_not_applied(impl):
    """Float32 -> Float16_b compared against truncation (instead of RNE) must fail."""
    pair = (F.Float32, F.Float16_b, D.Yes)
    src, res = run_typecast(impl, pair)
    bits = src.rm.to(torch.float32).contiguous().view(torch.int32) & ~0xFFFF
    wrong = golden_out(bits.view(torch.float32).double(), F.Float16_b)
    assert_negative_control(wrong, res, F.Float16_b, exact=True)
