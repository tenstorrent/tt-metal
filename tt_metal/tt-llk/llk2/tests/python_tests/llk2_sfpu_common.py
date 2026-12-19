# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What the OP-SFPU-* function tests (CONTRACT.md §6, ops ranked 24-52) share on top of llk2_common / llk2_vec_common:
the function ids of the generic sources (sources/llk2_sfpu_unary_test.cpp, llk2_sfpu_binary_test.cpp), the runners,
FP32 bit helpers, boundary-sample injection and a table-driven test factory (one UnarySpec / BinarySpec per op file).

Goldens are torch fp32 computations of the function's mathematical definition on the input as the input format
holds it (subnormals flushed, as the SFPU does), rounded to the output format. Never derived from LLK2 output.

Metrics (run.yaml thresholds.sfpu): ULP vs that golden <= the op's declared bound (CONTRACT.md §6 table "ULP");
bound 0 means the exact rule (bitwise, identical non-finite handling). PCC per format is always checked for float
results with variance. Non-finite inputs (G-13): every op has a boundary test with +-inf / NaN against the IEEE
golden; where LLK 1.0 itself differs from IEEE the case is a strict xfail recording the LLK1 finding (an LLK2 that
differs from LLK1 there shows up through the equivalence store and the strict xfail turning into a failure only
if it accidentally matches IEEE: XPASS(strict) fails).
"""

from __future__ import annotations

import enum
import struct
from dataclasses import dataclass, field
from typing import Callable

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import TemplateParameter
from llk2_common import (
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
    result_tensor,
    tilize,
)
from llk2_paths import cpp_source, include_dirs
from llk2_vec_common import DEST_TILES, Region, Thread, region_mask, unpack_to_dest

F = DataFormat
D = DestAccumulation

HEADERS = (
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
    "compute_api/vec.h",
)
IMPLS = impl_params("vec", *HEADERS)


class Fn(enum.Enum):
    """FN_* of llk1_ref_sfpu_ops.h (unary source)."""

    RSQRT = 0
    EXP = 1
    SIGMOID = 2
    RECIP = 3
    SILU = 4
    FILL = 5
    SOFTPLUS = 6
    ROUND = 7
    SQUARE = 8
    NEGATIVE = 9
    ABS = 10
    MUL_SCALAR = 11
    ADD_SCALAR = 12
    SUB_SCALAR = 13
    MAX_SCALAR = 14
    MIN_SCALAR = 15
    EXP_APPROX = 16  # LLK1 only: exp_tile<true> (Qwen sampling.cpp), the approx envelope reference


class BFn(enum.Enum):
    """BFN_* of llk1_ref_sfpu_ops.h (binary source)."""

    ADD = 0
    SUB = 1
    MUL = 2
    MAX = 3
    MIN = 4
    COMPARE = 5


class Cmp(enum.Enum):
    """llk::CompareOp (CONTRACT.md OP-SFPU-COMPARE)."""

    Eq = 0
    Ne = 1
    Lt = 2
    Gt = 3
    Le = 4
    Ge = 5


class RoundMode(enum.Enum):
    """llk::RoundMode (CONTRACT.md OP-SFPU-ROUND)."""

    Floor = 0
    Ceil = 1
    Trunc = 2
    Nearest = 3


@dataclass
class CPP_DEFINES(TemplateParameter):
    """#define NAME value for each entry (the generic sources select the function with #if)."""

    values: dict

    def convert_to_cpp(self) -> str:
        out = []
        for name, v in self.values.items():
            v = v.value if isinstance(v, enum.Enum) else v
            out.append(
                f"#define LT_{name} {int(v)}u"
                if not isinstance(v, bool)
                else f"#define LT_{name} {int(v)}"
            )
        return "\n".join(out)


# ---- bits ---------------------------------------------------------------------------------------------------------


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def ftz32(x: torch.Tensor) -> torch.Tensor:
    tiny = torch.finfo(torch.float32).tiny
    return torch.where(x.abs() < tiny, torch.copysign(torch.zeros_like(x), x), x)


# ---- stimuli ------------------------------------------------------------------------------------------------------


def with_values(op: Operand, values, tiles_too: bool = True) -> Operand:
    """op with `values` written at the start of every tile (tile order), quantized to op's format."""
    from llk2_common import quantize, untilize

    tiled = op.tiled.clone()
    v = torch.tensor(values, dtype=torch.float64)
    ntiles = op.tiles if tiles_too else 1
    for t in range(ntiles):
        tiled[t * TILE_DATUMS + 16 * 4 : t * TILE_DATUMS + 16 * 4 + len(v)] = (
            v  # face 0, rows 4.. (after edges)
        )
    tiled = quantize(tiled, op.fmt, tiled=True)
    rm = untilize(tiled, op.rows, op.cols)
    return Operand(rm=rm, tiled=tiled, fmt=op.fmt, rows=op.rows, cols=op.cols)


def drop_nonfinite(op: Operand, value: float) -> Operand:
    from llk2_common import untilize

    tiled = torch.where(
        torch.isfinite(op.tiled), op.tiled, torch.full_like(op.tiled, value)
    )
    return Operand(
        rm=untilize(tiled, op.rows, op.cols),
        tiled=tiled,
        fmt=op.fmt,
        rows=op.rows,
        cols=op.cols,
    )


def _no_negzero(op: Operand) -> Operand:
    from llk2_common import untilize

    t = op.tiled
    tiled = torch.where((t == 0) & torch.signbit(t), torch.zeros_like(t), t)
    return Operand(
        rm=untilize(tiled, op.rows, op.cols),
        tiled=tiled,
        fmt=op.fmt,
        rows=op.rows,
        cols=op.cols,
    )


def clamp_operand(
    op: Operand, lo: float | None, hi: float | None, fill: float
) -> Operand:
    """Datums outside [lo, hi] (the function's tested domain) replaced by fill."""
    from llk2_common import untilize

    t = op.tiled
    bad = torch.zeros_like(t, dtype=torch.bool)
    if lo is not None:
        bad |= t < lo
        if lo == 0.0:
            bad |= (t == 0) & torch.signbit(
                t
            )  # -0.0 belongs to the non-finite / sign test
    if hi is not None:
        bad |= t > hi
    tiled = torch.where(bad, torch.full_like(t, fill), t)
    return Operand(
        rm=untilize(tiled, op.rows, op.cols),
        tiled=tiled,
        fmt=op.fmt,
        rows=op.rows,
        cols=op.cols,
    )


# ---- runners ------------------------------------------------------------------------------------------------------


def _run(source, impl, operands, out_fmt, dest_acc, defines) -> torch.Tensor:
    a = operands[0]
    b = operands[1] if len(operands) > 1 else operands[0]
    fmt = a.fmt
    extra = {"twos_complement": True} if fmt == F.Int32 else {}
    cfg = TestConfig(
        cpp_source(source),
        InputOutputFormat(fmt, out_fmt),
        templates=[LLK2_TEST_IMPL(impl), CPP_DEFINES(defines)],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            a.device(),
            fmt,
            b.device(),
            fmt,
            out_fmt,
            tile_count_A=a.tiles,
            tile_count_B=b.tiles,
            tile_count_res=a.tiles,
            **extra,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=unpack_to_dest(fmt, dest_acc),
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    return result_tensor(cfg.run().result, out_fmt)


def run_unary(
    impl,
    fn: Fn,
    src: Operand,
    dest_acc,
    *,
    tiles,
    blocks,
    mode=0,
    p=(0, 0, 0),
    region=Region.All,
    thread=Thread.Math,
    ct=False,
) -> torch.Tensor:
    defines = {
        "TILES": tiles,
        "BLOCKS": blocks,
        "FN": fn.value,
        "MODE": mode,
        "P0": p[0],
        "P1": p[1],
        "P2": p[2],
        "CT_SCALAR": int(ct),
        "REGION": region.value,
        "THREAD": thread.value,
    }
    return _run("llk2_sfpu_unary_test.cpp", impl, [src], src.fmt, dest_acc, defines)


def run_binary(
    impl, fn: BFn, a: Operand, b: Operand, dest_acc, *, tiles, blocks, cmp=Cmp.Eq
) -> torch.Tensor:
    defines = {"TILES": tiles, "BLOCKS": blocks, "FN": fn.value, "CMP": cmp.value}
    return _run("llk2_sfpu_binary_test.cpp", impl, [a, b], a.fmt, dest_acc, defines)


# ---- goldens ------------------------------------------------------------------------------------------------------


def golden_tiled(rm_result: torch.Tensor, fmt: DataFormat) -> torch.Tensor:
    """A row-major float64 result as the packer stores fmt (tile order)."""
    if fmt in INT_FORMATS:
        return tilize(rm_result, *rm_result.shape)
    return golden_out(rm_result, fmt)


def wrap_int(x: torch.Tensor, fmt: DataFormat) -> torch.Tensor:
    v = x.to(torch.int64)
    if fmt == F.Int32:
        v = ((v + 2**31) % 2**32) - 2**31
    elif fmt == F.UInt32:
        v = v % 2**32
    elif fmt == F.UInt16:
        v = v % 2**16
    return v.double()


# ---- table-driven test factory -------------------------------------------------------------------------------------

FMT = {
    "bf16_d16": (F.Float16_b, D.No),
    "bf16_d32": (F.Float16_b, D.Yes),
    "fp32_d32": (F.Float32, D.Yes),
    "int32_d32": (F.Int32, D.Yes),
    "uint32_d32": (F.UInt32, D.Yes),
    "uint16_d16": (F.UInt16, D.No),
}


def fmt_id(key: str) -> str:
    f, d = FMT[key]
    return f"{f.name}-dest32_{d.name}"


@dataclass
class UnarySpec:
    """One OP-SFPU-* function on one Dest operand (llk2_sfpu_unary_test.cpp)."""

    op: str  # CONTRACT.md op id
    fn: Fn
    golden: Callable  # (x: fp32 tensor, fmt) -> fp32/float64 tensor (row-major)
    formats: list  # FMT keys; first = Qwen-representative
    max_ulp: dict  # FMT key -> declared ULP bound (0 = exact rule)
    dist: tuple = (-4.0, 4.0)
    p: tuple = (0, 0, 0)
    mode: int = 0
    domain: tuple = (
        None,
        None,
    )  # positive tests keep inputs in [lo, hi] (others replaced by fill)
    domain_fill: float = 1.0
    boundary: list = field(
        default_factory=list
    )  # finite boundary samples, positive tests
    nonfinite: list = field(
        default_factory=lambda: [float("inf"), float("-inf"), float("nan")]
    )
    nonfinite_xfail: dict = field(
        default_factory=dict
    )  # FMT key -> LLK1 finding (strict xfail)
    keep_negzero: bool = (
        False  # positive tests keep -0.0 (else +0.0; -0.0 goes to the non-finite / sign test)
    )
    regions: bool = False  # also test TopFaces / LeftFaces (VectorMode R / C)
    pack_thread: bool = False  # also test .thread = Pack (LLK1 *_tile_pack)
    shapes: list = field(default_factory=lambda: [(1, 1), (4, 2), (8, 2)])
    ct_scalar: bool = False  # also test P0 as llk::ct<P0>


def _operand(spec: UnarySpec, key: str, tiles, blocks, seed=0, nonfinite=False):
    fmt, _ = FMT[key]
    src = make_operand(
        TILE_DIM * blocks,
        tiles * TILE_DIM,
        fmt,
        dist=spec.dist,
        seed=seed,
        edges=True,
        nonfinite=False,
    )
    if fmt in INT_FORMATS:
        return src  # integer edges come from llk2_common.edge_samples
    lo, hi = spec.domain
    src = clamp_operand(src, lo, hi, spec.domain_fill)
    if not spec.keep_negzero:
        src = _no_negzero(src)
    vals = list(spec.boundary) + (list(spec.nonfinite) if nonfinite else [])
    if vals:
        src = with_values(src, vals)
    return src


def unary_golden(spec: UnarySpec, src: Operand, region=Region.All) -> torch.Tensor:
    fmt = src.fmt
    if fmt in INT_FORMATS:
        r = spec.golden(src.rm, fmt)
        g = torch.where(region_mask(src.rows, src.cols, region), r.double(), src.rm)
        return golden_tiled(g, fmt)
    x = ftz32(src.rm.to(torch.float32))
    r = ftz32(spec.golden(x, fmt).to(torch.float32)).double()
    g = torch.where(region_mask(src.rows, src.cols, region), r, src.rm)
    return golden_tiled(g, fmt)


def diagnose(golden, res, inputs, limit=24):
    """LLK2_DIAG=1: print the datums where result and golden differ (debugging aid, no effect on verdicts)."""
    import os

    if not os.environ.get("LLK2_DIAG"):
        return
    g, r = golden.double().flatten(), res.double().flatten()
    bad = ~((g == r) | (torch.isnan(g) & torch.isnan(r)))
    idx = torch.nonzero(bad).flatten()[:limit]
    print(f"\nDIAG {int(bad.sum())} mismatches")
    from llk2_common import _ulp_distance

    fin = torch.isfinite(g) & torch.isfinite(r)
    if inputs and inputs[0].fmt not in INT_FORMATS and fin.any():
        u = torch.zeros_like(g)
        u[fin] = _ulp_distance(g[fin], r[fin], inputs[0].fmt).double()
        for i in torch.topk(u, 5).indices.tolist():
            print(
                "  worst-ulp i",
                i,
                "in",
                [float(x.tiled[i]) for x in inputs],
                "golden",
                float(g[i]),
                "res",
                float(r[i]),
                "ulp",
                int(u[i]),
            )
    for i in idx.tolist():
        print(
            "  i",
            i,
            "in",
            [float(x.tiled[i]) for x in inputs],
            "golden",
            float(g[i]),
            "res",
            float(r[i]),
        )


def unary_check(spec, impl, key, src, res, region=Region.All, tag=""):
    fmt, dest = FMT[key]
    golden = unary_golden(spec, src, region)
    diagnose(golden, res, [src])
    bound = spec.max_ulp[key]
    m = assert_matches(golden, res, fmt, exact=bound == 0, max_ulp=bound or None)
    equivalence(f"{spec.op}-{key}{tag}", impl, res, fmt, bitwise_expected=False)
    return golden, m


def make_unary_tests(spec: UnarySpec) -> dict:
    """The standard test set of one unary op: positive (formats x shapes), regions, pack thread, ct scalar,
    non-finite boundary, and three negative controls (not applied, wrong parameter / mode, ULP bound).
    """
    tests = {}
    fmt_params = [pytest.param(k, id=fmt_id(k)) for k in spec.formats]

    @pytest.mark.parametrize("impl", IMPLS)
    @pytest.mark.parametrize("key", fmt_params)
    @pytest.mark.parametrize(
        "shape", spec.shapes, ids=[f"tiles{t}xblocks{b}" for t, b in spec.shapes]
    )
    def test_positive(impl, key, shape):
        fmt, dest = FMT[key]
        tiles, blocks = shape
        if tiles > DEST_TILES[dest]:
            pytest.skip("block larger than one Dest section in this Dest mode")
        src = _operand(spec, key, tiles, blocks)
        res = run_unary(
            impl,
            spec.fn,
            src,
            dest,
            tiles=tiles,
            blocks=blocks,
            mode=spec.mode,
            p=spec.p,
        )
        unary_check(spec, impl, key, src, res, tag=f"-{tiles}x{blocks}")

    tests["positive"] = test_positive

    if spec.regions:

        @pytest.mark.parametrize("impl", IMPLS)
        @pytest.mark.parametrize("key", fmt_params)
        @pytest.mark.parametrize(
            "region",
            [Region.TopFaces, Region.LeftFaces],
            ids=lambda r: f"region_{r.name}",
        )
        def test_region(impl, key, region):
            fmt, dest = FMT[key]
            src = _operand(spec, key, 2, 1)
            res = run_unary(
                impl,
                spec.fn,
                src,
                dest,
                tiles=2,
                blocks=1,
                mode=spec.mode,
                p=spec.p,
                region=region,
            )
            unary_check(spec, impl, key, src, res, region, tag=f"-{region.name}")

        tests["region"] = test_region

    if spec.pack_thread:

        @pytest.mark.parametrize("impl", IMPLS)
        @pytest.mark.parametrize("key", fmt_params)
        def test_pack_thread(impl, key):
            fmt, dest = FMT[key]
            src = _operand(spec, key, 2, 2)
            res = run_unary(
                impl,
                spec.fn,
                src,
                dest,
                tiles=2,
                blocks=2,
                mode=spec.mode,
                p=spec.p,
                thread=Thread.Pack,
            )
            unary_check(spec, impl, key, src, res, tag="-pack")

        tests["pack_thread"] = test_pack_thread

    if spec.ct_scalar:

        @pytest.mark.parametrize("impl", IMPLS)
        def test_ct_scalar(impl):
            key = spec.formats[0]
            fmt, dest = FMT[key]
            src = _operand(spec, key, 1, 1)
            res = run_unary(
                impl,
                spec.fn,
                src,
                dest,
                tiles=1,
                blocks=1,
                mode=spec.mode,
                p=spec.p,
                ct=True,
            )
            unary_check(spec, impl, key, src, res, tag="-ct")

        tests["ct_scalar"] = test_ct_scalar

    nonfinite_params = []
    for k in spec.formats:
        if FMT[k][0] in INT_FORMATS:
            continue
        marks = (
            [
                pytest.mark.xfail(
                    strict=True, reason=f"LLK1 finding: {spec.nonfinite_xfail[k]}"
                )
            ]
            if k in spec.nonfinite_xfail
            else []
        )
        nonfinite_params.append(pytest.param(k, id=fmt_id(k), marks=marks))
    if nonfinite_params and spec.nonfinite:

        @pytest.mark.parametrize("impl", IMPLS)
        @pytest.mark.parametrize("key", nonfinite_params)
        def test_nonfinite(impl, key):
            fmt, dest = FMT[key]
            src = _operand(spec, key, 1, 1, nonfinite=True)
            res = run_unary(
                impl, spec.fn, src, dest, tiles=1, blocks=1, mode=spec.mode, p=spec.p
            )
            unary_check(spec, impl, key, src, res, tag="-nonfinite")

        tests["nonfinite"] = test_nonfinite

    # ---- negative controls ----

    @pytest.mark.negative_control
    @pytest.mark.parametrize("impl", IMPLS)
    def test_negctl_not_applied(impl):
        """The input itself as the golden must fail (detects a missing / no-op function)."""
        key = spec.formats[0]
        fmt, dest = FMT[key]
        src = _operand(spec, key, 1, 1)
        res = run_unary(
            impl, spec.fn, src, dest, tiles=1, blocks=1, mode=spec.mode, p=spec.p
        )
        unary_check(spec, impl, key, src, res, tag="-negctl")
        bound = spec.max_ulp[key]
        assert_negative_control(
            golden_tiled(src.rm, fmt), res, fmt, exact=bound == 0, max_ulp=bound or None
        )

    tests["negctl_not_applied"] = test_negctl_not_applied

    @pytest.mark.negative_control
    @pytest.mark.parametrize("impl", IMPLS)
    def test_negctl_one_datum(impl):
        """One datum moved (bound + 1) ULPs (or +1 for integers) from the result must fail: the bound and the exact
        rule are enforced, not just PCC."""
        key = spec.formats[0]
        fmt, dest = FMT[key]
        src = _operand(spec, key, 1, 1)
        res = run_unary(
            impl, spec.fn, src, dest, tiles=1, blocks=1, mode=spec.mode, p=spec.p
        )
        bound = spec.max_ulp[key]
        wrong = res.clone()
        i = 700
        if fmt in INT_FORMATS:
            wrong[i] = wrong[i] + 1
        else:
            dt, it = (
                (torch.float32, torch.int32)
                if fmt == F.Float32
                else (torch.bfloat16, torch.int16)
            )
            bits = (
                torch.tensor([float(res[i])], dtype=dt).view(it).to(torch.int64)
                + bound
                + 1
            )
            wrong[i] = float(bits.to(it).view(dt)[0])
        assert_negative_control(
            wrong, res, fmt, exact=bound == 0, max_ulp=bound or None
        )

    tests["negctl_one_datum"] = test_negctl_one_datum
    return tests


@dataclass
class BinarySpec:
    """One OP-SFPU-* function on two Dest operands (llk2_sfpu_binary_test.cpp)."""

    op: str
    fn: BFn
    golden: (
        Callable  # (x, y, fmt) -> tensor (fp32 for floats; float64 integers for ints)
    )
    formats: list
    max_ulp: dict
    dist: tuple = (-4.0, 4.0)
    cmps: list = field(default_factory=lambda: [Cmp.Eq])
    shapes: list = field(default_factory=lambda: [(1, 1), (2, 3), (4, 2)])
    nonfinite_xfail: dict = field(default_factory=dict)
    ties: bool = False  # make ~1/4 of other equal to acc (compare / max / min)


def binary_operands(spec: BinarySpec, key, tiles, blocks, nonfinite=False):
    fmt, _ = FMT[key]
    shape = (TILE_DIM * blocks, tiles * TILE_DIM)
    a = make_operand(*shape, fmt, dist=spec.dist, seed=0, edges=True)
    b = make_operand(*shape, fmt, dist=spec.dist, seed=1, edges=True)
    if spec.ties:
        from llk2_common import untilize

        gen = torch.Generator().manual_seed(3)
        tie = torch.rand(b.tiled.shape, generator=gen, dtype=torch.float64) < 0.25
        bt = torch.where(tie, a.tiled, b.tiled)
        b = Operand(
            rm=untilize(bt, *shape), tiled=bt, fmt=fmt, rows=shape[0], cols=shape[1]
        )
    if nonfinite:
        nf = [
            float("inf"),
            float("-inf"),
            float("nan"),
            1.0,
            float("inf"),
            float("-inf"),
        ]
        a = with_values(a, nf)
        b = with_values(b, [1.0, 1.0, 1.0, float("nan"), float("inf"), float("-inf")])
    return a, b


def binary_golden(spec, a, b, cmp=Cmp.Eq):
    fmt = a.fmt
    if fmt in INT_FORMATS:
        r = spec.golden(a.rm, b.rm, fmt, cmp)
        return golden_tiled(wrap_int(r, fmt), fmt)
    x, y = ftz32(a.rm.to(torch.float32)), ftz32(b.rm.to(torch.float32))
    r = ftz32(spec.golden(x, y, fmt, cmp).to(torch.float32)).double()
    return golden_tiled(r, fmt)


def make_binary_tests(spec: BinarySpec) -> dict:
    tests = {}
    fmt_params = [pytest.param(k, id=fmt_id(k)) for k in spec.formats]
    cmp_ids = [f"cmp_{c.name}" for c in spec.cmps]

    def check(impl, key, a, b, res, cmp, tag):
        fmt, _ = FMT[key]
        golden = binary_golden(spec, a, b, cmp)
        diagnose(golden, res, [a, b])
        bound = spec.max_ulp[key]
        assert_matches(golden, res, fmt, exact=bound == 0, max_ulp=bound or None)
        equivalence(
            f"{spec.op}-{key}-{cmp.name}{tag}", impl, res, fmt, bitwise_expected=False
        )

    @pytest.mark.parametrize("impl", IMPLS)
    @pytest.mark.parametrize("key", fmt_params)
    @pytest.mark.parametrize("cmp", spec.cmps, ids=cmp_ids)
    @pytest.mark.parametrize(
        "shape", spec.shapes, ids=[f"tiles{t}xblocks{b}" for t, b in spec.shapes]
    )
    def test_positive(impl, key, cmp, shape):
        fmt, dest = FMT[key]
        tiles, blocks = shape
        if 2 * tiles > DEST_TILES[dest]:
            pytest.skip("acc + other larger than one Dest section in this Dest mode")
        a, b = binary_operands(spec, key, tiles, blocks)
        res = run_binary(impl, spec.fn, a, b, dest, tiles=tiles, blocks=blocks, cmp=cmp)
        check(impl, key, a, b, res, cmp, f"-{tiles}x{blocks}")

    tests["positive"] = test_positive

    nf_params = []
    for k in spec.formats:
        if FMT[k][0] in INT_FORMATS:
            continue
        marks = (
            [
                pytest.mark.xfail(
                    strict=True, reason=f"LLK1 finding: {spec.nonfinite_xfail[k]}"
                )
            ]
            if k in spec.nonfinite_xfail
            else []
        )
        nf_params.append(pytest.param(k, id=fmt_id(k), marks=marks))
    if nf_params:

        @pytest.mark.parametrize("impl", IMPLS)
        @pytest.mark.parametrize("key", nf_params)
        def test_nonfinite(impl, key):
            fmt, dest = FMT[key]
            a, b = binary_operands(spec, key, 1, 1, nonfinite=True)
            res = run_binary(
                impl, spec.fn, a, b, dest, tiles=1, blocks=1, cmp=spec.cmps[0]
            )
            check(impl, key, a, b, res, spec.cmps[0], "-nonfinite")

        tests["nonfinite"] = test_nonfinite

    @pytest.mark.negative_control
    @pytest.mark.parametrize("impl", IMPLS)
    def test_negctl_swapped(impl):
        """The golden with the operands swapped (or acc returned unchanged for symmetric ops) must fail: detects
        acc / other read from the wrong Dest tile."""
        key = spec.formats[0]
        fmt, dest = FMT[key]
        a, b = binary_operands(spec, key, 1, 1)
        cmp = spec.cmps[0]
        res = run_binary(impl, spec.fn, a, b, dest, tiles=1, blocks=1, cmp=cmp)
        check(impl, key, a, b, res, cmp, "-negctl")
        bound = spec.max_ulp[key]
        wrong = binary_golden(spec, b, a, cmp)
        if torch.equal(wrong, binary_golden(spec, a, b, cmp)):
            wrong = golden_tiled(a.rm, fmt)
        assert_negative_control(
            wrong, res, fmt, exact=bound == 0, max_ulp=bound or None
        )

    tests["negctl_swapped"] = test_negctl_swapped
    return tests


__all__ = [
    "F",
    "D",
    "IMPLS",
    "HEADERS",
    "Fn",
    "BFn",
    "Cmp",
    "RoundMode",
    "FMT",
    "fmt_id",
    "f32_bits",
    "bits_f32",
    "ftz32",
    "with_values",
    "drop_nonfinite",
    "clamp_operand",
    "run_unary",
    "run_binary",
    "golden_tiled",
    "wrap_int",
    "UnarySpec",
    "BinarySpec",
    "make_unary_tests",
    "make_binary_tests",
    "unary_golden",
    "binary_golden",
    "unary_check",
    "binary_operands",
    "Region",
    "Thread",
]
