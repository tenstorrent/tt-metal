# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What the LLK 2.0 tests share: implementation variants (LLK1 / hybrid / LLK2), stimuli with edge samples,
tile layout, the run.yaml thresholds, the comparison metrics (PCC, exact match, abs, rel, ULP), negative
controls and the LLK1-equivalence store.

Goldens are torch computations of what the LLK 1.0 op computes (tt-metal compute API semantics), never derived
from an LLK 2.0 implementation.
"""

from __future__ import annotations

import enum
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from helpers.bfp_format_utils import bfp4b_to_float16b, bfp8b_to_float16b
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation, format_dict
from helpers.test_variant_parameters import TemplateParameter
from llk2_paths import llk2_header_present

TILE_DIM = 32
TILE_DATUMS = TILE_DIM * TILE_DIM
# Output tiles in one Dest section with LLK2_DEST_SECTIONS = 2 (half sync): 8 with a 16-bit Dest, 4 with a 32-bit one.
DEST_HALF_TILES = {DestAccumulation.No: 8, DestAccumulation.Yes: 4}

SEED = 0  # run.yaml seeds.torch

# --------------------------------------------------------------------------------------------------------------
# Implementation variants
# --------------------------------------------------------------------------------------------------------------


class Impl(enum.Enum):
    LLK1 = 0  # LLK 1.0 only: the reference behaviour, runnable without any LLK 2.0 code
    HYBRID = 1  # only the op under test is LLK 2.0; everything around it is LLK 1.0
    LLK2 = 2  # the whole kernel body on the LLK 2.0 Compute API


# Which part of the kernel each variant runs on which stack, per op kind. Recorded verbatim in the test id.
COMBOS = {
    # FPU ops: unpack+math of the op under test (one Compute API call), Dest sync and pack around it.
    "fpu": {
        Impl.LLK1: "unpack=llk1,math=llk1,dest_sync=llk1,pack=llk1",
        Impl.HYBRID: "unpack=llk2,math=llk2,dest_sync=llk1,pack=llk1",
        Impl.LLK2: "unpack=llk2,math=llk2,dest_sync=llk2,pack=llk2",
    },
    # Pack ops: the producer is an LLK1 datacopy, the pack under test LLK2.
    "pack": {
        Impl.LLK1: "unpack=llk1,math=llk1,dest_sync=llk1,pack=llk1",
        Impl.HYBRID: "unpack=llk1,math=llk1,dest_sync=llk1,pack=llk2",
        Impl.LLK2: "unpack=llk2,math=llk2,dest_sync=llk2,pack=llk2",
    },
    # Ops on a Dest operand (dest reuse, dest transpose): producer copy LLK1, op under test LLK2.
    "dest_op": {
        Impl.LLK1: "producer=llk1,op=llk1,dest_sync=llk1,pack=llk1",
        Impl.HYBRID: "producer=llk1,op=llk2,dest_sync=llk1,pack=llk1",
        Impl.LLK2: "producer=llk2,op=llk2,dest_sync=llk2,pack=llk2",
    },
    # SFPU (vec) ops: producer copy LLK1, the vec call LLK2, pack LLK1.
    "vec": {
        Impl.LLK1: "producer=llk1,sfpu=llk1,dest_sync=llk1,pack=llk1",
        Impl.HYBRID: "producer=llk1,sfpu=llk2,dest_sync=llk1,pack=llk1",
        Impl.LLK2: "producer=llk2,sfpu=llk2,dest_sync=llk2,pack=llk2",
    },
    # Infrastructure (dataflow buffers, read_value): the infra piece LLK2, the ops it feeds LLK1.
    "infra": {
        Impl.LLK1: "infra=llk1,ops=llk1",
        Impl.HYBRID: "infra=llk2,ops=llk1",
        Impl.LLK2: "infra=llk2,ops=llk2",
    },
    # Sync / Dest ring: they replace LLK1's tile_regs_* protocol, so there is no meaningful mixed variant beyond
    # LLK2 sync around LLK2 ops; the hybrid keeps LLK1 unpack (copy) and puts ring + hand-off + math + pack on LLK2.
    "sync": {
        Impl.LLK1: "ops=llk1,dest_sync=llk1",
        Impl.HYBRID: "producer_unpack=llk1,ring+handoff=llk2,math=llk2,pack=llk2",
        Impl.LLK2: "ops=llk2,dest_sync=llk2",
    },
}


def impl_id(kind: str, impl: Impl) -> str:
    return f"{impl.name.lower()}[{COMBOS[kind][impl]}]"


def impl_params(
    kind: str, *llk2_headers: str, impls=(Impl.LLK1, Impl.HYBRID, Impl.LLK2)
):
    """pytest.param per variant, id = the exact LLK1/LLK2 combination. Variants that need LLK 2.0 are skipped
    while any of llk2_headers (relative to llk2/inc/common) is missing."""
    present = llk2_header_present(*llk2_headers) if llk2_headers else False
    out = []
    for impl in impls:
        marks = [pytest.mark.llk1_only] if impl is Impl.LLK1 else []
        if impl is not Impl.LLK1 and not present:
            marks.append(
                pytest.mark.skip(
                    reason=f"LLK 2.0 implementation not present yet (needs {', '.join(llk2_headers) or 'llk2/inc'})"
                )
            )
        out.append(pytest.param(impl, id=impl_id(kind, impl), marks=marks))
    return out


@dataclass
class LLK2_TEST_IMPL(TemplateParameter):
    """Selects the variant in a test source: #if LLK2_TEST_IMPL == 0 (LLK1), 1 (hybrid), 2 (LLK2)."""

    impl: Impl

    def convert_to_cpp(self) -> str:
        return f"#define LLK2_TEST_IMPL {self.impl.value}"


@dataclass
class CPP_CONSTS(TemplateParameter):
    """Named compile-time constants for a test source (constexpr std::uint32_t NAME = value; bool for bools)."""

    values: dict

    def convert_to_cpp(self) -> str:
        lines = []
        for name, v in self.values.items():
            if isinstance(v, bool):
                lines.append(f"constexpr bool {name} = {'true' if v else 'false'};")
            elif isinstance(v, enum.Enum):
                lines.append(f"#define {name} {v.value}")
            else:
                lines.append(f"constexpr std::uint32_t {name} = {int(v)};")
        return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# Thresholds (run.yaml thresholds.op_level)
# --------------------------------------------------------------------------------------------------------------

PCC_MIN = {
    DataFormat.Float16_b: 0.9999,
    DataFormat.Float16: 0.9999,
    DataFormat.Float32: 0.99999,
    DataFormat.Bfp8_b: 0.999,
    DataFormat.Bfp4_b: 0.99,
}
INT_FORMATS = (
    DataFormat.Int32,
    DataFormat.UInt32,
    DataFormat.UInt16,
    DataFormat.Int8,
    DataFormat.UInt8,
)
LLK1_ENVELOPE_FACTOR = (
    1.05  # LLK2 max_abs/rel within LLK1-vs-golden envelope x1.05 where not bitwise
)


LOSSLESS = {  # out formats that hold every value of the in format
    DataFormat.Float16_b: {DataFormat.Float16_b, DataFormat.Float32},
    DataFormat.Bfp8_b: {DataFormat.Bfp8_b, DataFormat.Float16_b, DataFormat.Float32},
    DataFormat.Float32: {DataFormat.Float32},
    DataFormat.Float16: {DataFormat.Float16, DataFormat.Float32},
    DataFormat.Int32: {DataFormat.Int32},
    DataFormat.UInt32: {DataFormat.UInt32},
    DataFormat.UInt16: {DataFormat.UInt16},
}


def lossless(in_fmt: DataFormat, out_fmt: DataFormat) -> bool:
    """Whether a data movement in_fmt -> out_fmt is exact (then the exact rule applies, else PCC/ULP)."""
    return out_fmt in LOSSLESS.get(in_fmt, set())


def thresholds_for(fmt: DataFormat, exact: bool) -> dict:
    return {
        "pcc_min": None if (exact or fmt in INT_FORMATS) else PCC_MIN.get(fmt, 0.9999),
        "exact": exact or fmt in INT_FORMATS,
        "llk1_envelope_factor": LLK1_ENVELOPE_FACTOR,
    }


# --------------------------------------------------------------------------------------------------------------
# Stimuli
# --------------------------------------------------------------------------------------------------------------


def edge_samples(fmt: DataFormat) -> torch.Tensor:
    """Numerical edge samples per format, as float64 (ints as exact integers)."""
    if fmt == DataFormat.Float16_b:
        return torch.tensor(
            [
                0.0,
                -0.0,
                1.0,
                -1.0,
                3.3895313892515355e38,
                -3.3895313892515355e38,
                1.1754943508222875e-38,
                2.0**-126 * 3,
                1.0 + 2.0**-7,
                65504.0,
                1e-30,
                -1e-30,
                0.5,
                2.0**100,
                -(2.0**-100),
                7.0,
            ],
            dtype=torch.float64,
        )
    if fmt == DataFormat.Float32:
        return torch.tensor(
            [
                0.0,
                -0.0,
                1.0,
                -1.0,
                3.4028234663852886e38,
                -3.4028234663852886e38,
                1.1754943508222875e-38,
                1.0 + 2.0**-23,
                1.0 + 2.0**-10,
                65504.0,
                1e-30,
                -1e-30,
                0.1,
                2.0**100,
                -(2.0**-100),
                123456.789,
            ],
            dtype=torch.float64,
        )
    if fmt == DataFormat.Float16:
        return torch.tensor(
            [
                0.0,
                -0.0,
                1.0,
                -1.0,
                65504.0,
                -65504.0,
                6.103515625e-05,
                1.0 + 2.0**-10,
                0.5,
                1000.0,
                -1000.0,
                0.099975586,
                2.0,
                3.0,
                4.0,
                5.0,
            ],
            dtype=torch.float64,
        )
    if fmt == DataFormat.Int32:
        # -2**31 is left out: Dest holds Int32 as sign-magnitude, which has no -2**31 (LLK1 returns -2**31+1 or
        # similar; recorded in CONTRACT.md OP-COPY "edge samples").
        return torch.tensor(
            [
                0,
                1,
                -1,
                2**31 - 1,
                -(2**31) + 1,
                65535,
                65536,
                -65536,
                123456789,
                -123456789,
                7,
                -7,
                2**24 + 1,
                -(2**24) - 1,
                255,
                256,
            ],
            dtype=torch.float64,
        )
    if fmt == DataFormat.UInt32:
        return torch.tensor(
            [
                0,
                1,
                2**32 - 1,
                2**31,
                2**31 - 1,
                65535,
                65536,
                123456789,
                7,
                2**24 + 1,
                255,
                256,
                3,
                4,
                5,
                6,
            ],
            dtype=torch.float64,
        )
    if fmt == DataFormat.UInt16:
        return torch.tensor(
            [0, 1, 65535, 32768, 32767, 255, 256, 12345, 7, 2, 3, 4, 5, 6, 8, 9],
            dtype=torch.float64,
        )
    return torch.tensor(
        [], dtype=torch.float64
    )  # block floats: no per-datum edges (shared exponents)


def _random(rows, cols, fmt, dist, gen):
    if fmt == DataFormat.Int32:
        return torch.randint(
            -(2**31) + 1, 2**31 - 1, (rows, cols), generator=gen, dtype=torch.int64
        ).double()
    if fmt == DataFormat.UInt32:
        return torch.randint(
            0, 2**32 - 1, (rows, cols), generator=gen, dtype=torch.int64
        ).double()
    if fmt == DataFormat.UInt16:
        return torch.randint(
            0, 2**16 - 1, (rows, cols), generator=gen, dtype=torch.int64
        ).double()
    lo, hi = dist
    return torch.rand((rows, cols), generator=gen, dtype=torch.float64) * (hi - lo) + lo


def quantize(values: torch.Tensor, fmt: DataFormat, tiled: bool = True) -> torch.Tensor:
    """values as fmt holds them, returned as float64 (exact for every supported format). Block floats share an
    exponent per 16 datums of a face row, so they are quantized in tile order (tiled=True: values are tiled).
    """
    if fmt == DataFormat.Float16_b:
        return values.to(torch.bfloat16).double()
    if fmt == DataFormat.Float16:
        return values.to(torch.float16).double()
    if fmt == DataFormat.Float32:
        return values.to(torch.float32).double()
    if fmt == DataFormat.Bfp8_b:
        assert tiled
        return bfp8b_to_float16b(values.to(torch.bfloat16).flatten()).double()
    if fmt == DataFormat.Bfp4_b:
        assert tiled
        return bfp4b_to_float16b(values.to(torch.bfloat16).flatten()).double()
    if fmt in INT_FORMATS:
        return values.round()
    raise NotImplementedError(fmt)


def tilize(rm: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Row-major [rows, cols] -> flat tile order (tiles row-major, faces 0..3, rows within a face)."""
    t = rm.reshape(
        rows // TILE_DIM, 2, 16, cols // TILE_DIM, 2, 16
    )  # TY, FY, DY, TX, FX, DX
    return t.permute(0, 3, 1, 4, 2, 5).contiguous().flatten()


def untilize(tiled: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    t = tiled.reshape(
        rows // TILE_DIM, cols // TILE_DIM, 2, 2, 16, 16
    )  # TY, TX, FY, FX, DY, DX
    return t.permute(0, 2, 4, 1, 3, 5).contiguous().reshape(rows, cols)


@dataclass
class Operand:
    rm: torch.Tensor  # row-major values as the format holds them (float64)
    tiled: torch.Tensor  # flat tile order (what the unpacker reads), float64
    fmt: DataFormat
    rows: int
    cols: int

    @property
    def tiles(self) -> int:
        return (self.rows // TILE_DIM) * (self.cols // TILE_DIM)

    def device(self, row_major: bool = False) -> torch.Tensor:
        """The buffer the harness writes to L1, in the torch dtype the harness expects for fmt."""
        data = self.rm.flatten() if row_major else self.tiled
        return (
            data.to(format_dict[self.fmt])
            if self.fmt not in INT_FORMATS
            else data.to(torch.int64).to(format_dict[self.fmt])
        )


def make_operand(
    rows, cols, fmt, *, dist=(-1.0, 1.0), seed=SEED, edges=False, nonfinite=False
) -> Operand:
    """A seeded stimulus of [rows, cols] in fmt. edges: the format's edge samples at the start of every tile's
    first face row; nonfinite: also +-inf and NaN (float formats with exact paths only).
    """
    gen = torch.Generator().manual_seed(seed)
    rm = _random(rows, cols, fmt, dist, gen)
    tiled = tilize(rm, rows, cols)
    if edges:
        e = edge_samples(fmt)
        if nonfinite and fmt in (
            DataFormat.Float16_b,
            DataFormat.Float32,
            DataFormat.Float16,
        ):
            e = torch.cat(
                [
                    e[:13],
                    torch.tensor(
                        [float("inf"), float("-inf"), float("nan")], dtype=torch.float64
                    ),
                ]
            )
        for t in range((rows // TILE_DIM) * (cols // TILE_DIM)):
            tiled[t * TILE_DATUMS : t * TILE_DATUMS + len(e)] = e
    tiled = quantize(tiled, fmt, tiled=True)
    rm = untilize(tiled, rows, cols)
    return Operand(rm=rm, tiled=tiled, fmt=fmt, rows=rows, cols=cols)


def golden_out(
    golden_rm: torch.Tensor, fmt: DataFormat, row_major_out: bool = False
) -> torch.Tensor:
    """A row-major golden as the packer stores fmt in L1 (tile order unless row_major_out), float64."""
    rows, cols = golden_rm.shape
    flat = golden_rm.flatten() if row_major_out else tilize(golden_rm, rows, cols)
    if fmt in INT_FORMATS:
        return flat.round()
    return quantize(flat, fmt, tiled=not row_major_out)


def result_tensor(res, fmt: DataFormat) -> torch.Tensor:
    if fmt in INT_FORMATS:
        return torch.tensor([int(v) for v in res], dtype=torch.float64)
    return torch.tensor(res, dtype=format_dict[fmt]).double()


# --------------------------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------------------------


def _ulp_distance(
    a: torch.Tensor, b: torch.Tensor, fmt: DataFormat
) -> torch.Tensor | None:
    """Representable steps between a and b in fmt's float type (monotonic integer view)."""
    dt = {
        DataFormat.Float16_b: (torch.bfloat16, torch.int16),
        DataFormat.Float32: (torch.float32, torch.int32),
        DataFormat.Float16: (torch.float16, torch.int16),
        DataFormat.Bfp8_b: (torch.bfloat16, torch.int16),
        DataFormat.Bfp4_b: (torch.bfloat16, torch.int16),
    }.get(fmt)
    if dt is None:
        return None
    fdt, idt = dt

    def ordered(x):
        i = x.to(fdt).view(idt).to(torch.int64)
        sign_bit = 1 << (torch.iinfo(idt).bits - 1)
        return torch.where(
            i < 0, -(i + sign_bit), i
        )  # negative floats map below zero, -0 == +0

    return (ordered(a) - ordered(b)).abs()


def metrics(golden: torch.Tensor, result: torch.Tensor, fmt: DataFormat) -> dict:
    g = golden.double().flatten()
    r = result.double().flatten()
    m = {"n": int(g.numel())}
    if g.numel() != r.numel():
        return {**m, "length_mismatch": [int(g.numel()), int(r.numel())]}
    both_nan = torch.isnan(g) & torch.isnan(r)
    same = (g == r) | both_nan
    m["exact_frac"] = float(same.double().mean())
    m["nonfinite_golden"] = int((~torch.isfinite(g)).sum())
    m["nonfinite_match"] = bool(
        torch.equal(torch.isnan(g), torch.isnan(r))
        and torch.equal(torch.isinf(g) & (g > 0), torch.isinf(r) & (r > 0))
        and torch.equal(torch.isinf(g) & (g < 0), torch.isinf(r) & (r < 0))
    )
    fin = torch.isfinite(g) & torch.isfinite(r)
    d = (g[fin] - r[fin]).abs()
    m["max_abs"] = float(d.max()) if d.numel() else 0.0
    denom = g[fin].abs().clamp_min(1e-30)
    m["max_rel"] = float((d / denom).max()) if d.numel() else 0.0
    ulp = _ulp_distance(g[fin], r[fin], fmt)
    m["max_ulp"] = int(ulp.max()) if ulp is not None and ulp.numel() else None
    gf, rf = g[fin], r[fin]
    if gf.numel() > 1 and float(gf.std()) > 0 and float(rf.std()) > 0:
        m["pcc"] = float(torch.corrcoef(torch.stack([gf, rf]))[0, 1])
    else:
        m["pcc"] = (
            None  # zero variance: PCC undefined (run.yaml: use exact / allclose instead)
        )
    return m


def verdict(
    golden,
    result,
    fmt,
    *,
    exact=False,
    atol=None,
    rtol=None,
    pcc_min=None,
    max_ulp=None,
) -> tuple[bool, dict]:
    """Pass/fail of result against golden under run.yaml's op-level rules, with every metric.
    exact: bitwise in fmt (and identical non-finite handling). Otherwise PCC >= pcc_min (format default) and,
    if given, max_abs <= atol + rtol*|g| and max_ulp <= max_ulp. Zero variance falls back to allclose(atol).
    """
    m = metrics(golden, result, fmt)
    th = thresholds_for(fmt, exact)
    if "length_mismatch" in m:
        return False, m
    if th["exact"]:
        ok = m["exact_frac"] == 1.0
        return ok, {**m, "rule": "exact"}
    reasons = []
    ok = m["nonfinite_match"]
    if not ok:
        reasons.append("non-finite mismatch")
    pmin = pcc_min if pcc_min is not None else th["pcc_min"]
    if m["pcc"] is None:
        a = atol if atol is not None else 0.0
        g, r = golden.double().flatten(), result.double().flatten()
        fin = torch.isfinite(g)
        close = (
            m["exact_frac"] == 1.0
            if a == 0
            else bool(torch.allclose(r[fin], g[fin], atol=a, rtol=rtol or 0.0))
        )
        ok = ok and close
        reasons.append("zero-variance: allclose")
    else:
        if m["pcc"] < pmin:
            ok = False
            reasons.append(f"pcc {m['pcc']:.6f} < {pmin}")
        if atol is not None or rtol is not None:
            g, r = golden.double().flatten(), result.double().flatten()
            fin = torch.isfinite(g) & torch.isfinite(r)
            lim = (atol or 0.0) + (rtol or 0.0) * g[fin].abs()
            if bool(((g[fin] - r[fin]).abs() > lim).any()):
                ok = False
                reasons.append("abs/rel tolerance")
    if max_ulp is not None and m["max_ulp"] is not None and m["max_ulp"] > max_ulp:
        ok = False
        reasons.append(f"ulp {m['max_ulp']} > {max_ulp}")
    return ok, {
        **m,
        "rule": "pcc",
        "pcc_min": pmin,
        "atol": atol,
        "rtol": rtol,
        "max_ulp_bound": max_ulp,
        "reasons": reasons,
    }


def _log(record: dict):
    path = os.environ.get("LLK2_METRICS_LOG")
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")


def _test_id() -> str:
    return os.environ.get("PYTEST_CURRENT_TEST", "?").split(" ")[0]


def assert_matches(golden, result, fmt, **kw):
    """The positive check: the result must match the golden."""
    ok, m = verdict(golden, result, fmt, **kw)
    _log({"test": _test_id(), "kind": "positive", "ok": ok, **m})
    assert ok, f"result does not match the golden: {m}"
    return m


def assert_negative_control(wrong_golden, result, fmt, **kw):
    """A negative control: the result must NOT match a deliberately wrong golden. Passing proves the comparison
    used by the positive test detects this class of error with the same thresholds."""
    ok, m = verdict(wrong_golden, result, fmt, **kw)
    _log({"test": _test_id(), "kind": "negative_control", "detected": not ok, **m})
    assert (
        not ok
    ), f"negative control NOT detected: a wrong golden passed the comparison: {m}"
    return m


# --------------------------------------------------------------------------------------------------------------
# LLK1 equivalence store: the LLK1 variant saves its raw output; hybrid / LLK2 variants of the same case compare
# against it (run.yaml equivalence_vs_llk1).
# --------------------------------------------------------------------------------------------------------------


def _equiv_dir() -> Path:
    default = (
        Path(os.environ.get("RUN", "/tmp"))
        / "evidence"
        / "phase1"
        / "tests"
        / "llk1_outputs"
    )
    return Path(os.environ.get("LLK2_EQUIV_DIR", default))


def equivalence(
    case_key: str,
    impl: Impl,
    result: torch.Tensor,
    fmt: DataFormat,
    *,
    bitwise_expected: bool,
):
    """LLK1: store result. Hybrid/LLK2: compare with the stored LLK1 result (if any); assert bitwise equality where
    run.yaml expects it (FPU copy/eltwise/pack/unpack paths with identical format config).
    """
    d = _equiv_dir()
    path = d / (case_key.replace("/", "_") + ".pt")
    if impl is Impl.LLK1:
        d.mkdir(parents=True, exist_ok=True)
        torch.save(result.clone(), path)
        return None
    if not path.exists():
        return None
    ref = torch.load(path)
    m = metrics(ref, result, fmt)
    _log({"test": _test_id(), "kind": "equivalence_vs_llk1", **m})
    if bitwise_expected:
        assert (
            m.get("exact_frac") == 1.0
        ), f"LLK2 differs bitwise from LLK1 on {case_key}: {m}"
    return m
