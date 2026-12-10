# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MX formats as operands.

  - a ragged K's padding in an MX tile is zeroed by the reader whatever it holds (the padding of a tile adds nothing
    to a sum): the operands are made with a nonzero `pad_value`, and the last K tile's padding then shares blocks
    (and scales) with real elements; a K tail of 17 starts the 4- and 2-bit formats' zeroed run inside a byte;
  - a vector b in an MX format: the reader moves the vector's row (and its blocks' scales) into row h of a zero tile;
  - the K split with MXFP4 operands, whose matmul source format (2x-packed) is undone before the partial sums are
    added (mm_uninit);
  - an MX result (a's dtype, `dtype=None`) on a product that engages every NEO of a cluster;
  - operands of two dtypes, one of them MX;
  - the plans the op picks for MX operands, whose DRAM pages are lighter than bfloat16 ones.
The reference is the product of the operands as the device stores them (`to_torch` of the device tensors: with a
padding value an MX block's scale is the device tensor's), rounded into the result's dtype when that is MX.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    HIFI4,
    allocate,
    as_stored,
    check,
    compute_config,
    pcc_limit,
    put,
)
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.axes import MX
from ttnn.operations.generated.matmul.matmul_program_artifacts import blocking

MX_NAMES = {d: d.name.lower() for d in MX}


def _check(
    device,
    sa,
    sb,
    da,
    db,
    *,
    out_dtype=None,
    fp32=False,
    pad_value=None,
    transpose_a=False,
    transpose_b=False,
    seed=0,
):
    """The public op on standard-normal operands of dtypes `da` and `db`, against the product (in float64) of the
    operands as the device stores them, at the PCC limit of the call's dtypes."""
    torch.manual_seed(seed)
    a = put(torch.randn(sa), device, da, pad_value=pad_value)
    b = put(torch.randn(sb), device, db, pad_value=pad_value)
    ra, rb = ttnn.to_torch(a).double(), ttnn.to_torch(b).double()
    expected = torch.matmul(ra.mT if transpose_a else ra, rb.mT if transpose_b else rb)
    out = matmul(
        a,
        b,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        dtype=out_dtype,
        compute_kernel_config=compute_config(fp32),
    )
    result_dtype = out_dtype or da
    assert out.dtype == result_dtype
    if result_dtype in MX:
        expected = as_stored(expected.float(), result_dtype).double()
    got = ttnn.to_torch(out).double()
    if expected.numel() != 1:
        check(got, expected, pcc_limit(da, db, out_dtype))
        return
    # A dot product: one element has no correlation, so it is compared by value.
    assert list(got.shape) == list(expected.shape)
    assert torch.isfinite(got).all(), "NaN or Inf in the result"
    assert torch.isclose(got.flatten(), expected.flatten(), rtol=0.05, atol=0.05).all(), (got, expected)


RAGGED = {
    "32x50x64": ((1, 1, 32, 50), (1, 1, 50, 64)),  # K tail 18: even, on a byte for 4-bit
    "64x17x32": ((1, 1, 64, 17), (1, 1, 17, 32)),  # K tail 17: mid-byte for 4- and 2-bit elements
    "101x157x233": ((1, 1, 101, 157), (1, 1, 157, 233)),  # tail 29, several K tiles and units
}


@pytest.mark.parametrize("dtype", MX, ids=lambda d: MX_NAMES[d])
@pytest.mark.parametrize("shape", RAGGED.values(), ids=RAGGED.keys())
def test_mx_ragged_k(device, dtype, shape):
    """A ragged K's padding holds 3.0 (in blocks shared with real elements): it adds nothing."""
    _check(device, *shape, dtype, dtype, out_dtype=ttnn.bfloat16, pad_value=3.0)


@pytest.mark.parametrize("dtype", [ttnn.mxint8, ttnn.mxfp6_e3m2, ttnn.mxint4, ttnn.mxint2], ids=lambda d: MX_NAMES[d])
@pytest.mark.parametrize("transposes", [(True, False), (False, True)], ids=["tA", "tB"])
def test_mx_ragged_k_transposed(device, dtype, transposes):
    """The transposed operand's K padding runs along the other axis of its tile (rows of a, columns of b)."""
    transpose_a, transpose_b = transposes
    sa = (1, 1, 50, 47) if transpose_a else (1, 1, 47, 50)
    sb = (1, 1, 64, 50) if transpose_b else (1, 1, 50, 64)
    _check(
        device,
        sa,
        sb,
        dtype,
        dtype,
        out_dtype=ttnn.bfloat16,
        pad_value=3.0,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
    )


VECTORS = {
    "32x64.v64": ((1, 1, 32, 64), (64,)),
    "17x50.v50": ((17, 50), (50,)),  # ragged K, H = 17 rows built
    "2x4x32x64.v64": ((2, 4, 32, 64), (64,)),
    "v64.64x32": ((64,), (64, 32)),  # a vector a
    "v50.v50": ((50,), (50,)),  # the dot product, ragged
}


@pytest.mark.parametrize(
    "dtype",
    [ttnn.mxint8, ttnn.mxfp6_e2m3, ttnn.mxint4, ttnn.mxint2, ttnn.mxfp8_e5m2],
    ids=lambda d: MX_NAMES[d],
)
@pytest.mark.parametrize("shape", VECTORS.values(), ids=VECTORS.keys())
def test_mx_vector(device, dtype, shape):
    """An MX vector: its row (and the scales of its blocks) moved into row h of a zero tile by the reader."""
    _check(device, *shape, dtype, dtype, out_dtype=ttnn.bfloat16)


@pytest.mark.parametrize("dtype", [ttnn.mxfp4, ttnn.mxint8, ttnn.mxint2], ids=lambda d: MX_NAMES[d])
@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
def test_mx_split_k(device, dtype, fp32):
    """32 x 4096 x 32: a K split across clusters, the owner adding the other slices' partial sums after the matmul
    (MXFP4's 2x-packed source format undone first)."""
    a = put(torch.randn(1, 1, 32, 4096), device, dtype)
    b = put(torch.randn(1, 1, 4096, 32), device, dtype)
    assert blocking(a, b, a, fp32)["k_split"] > 1, "the shape no longer takes the K split"
    _check(device, (1, 1, 32, 4096), (1, 1, 4096, 32), dtype, dtype, out_dtype=ttnn.bfloat16, fp32=fp32)


@pytest.mark.parametrize("dtype", MX, ids=lambda d: MX_NAMES[d])
def test_mx_result(device, dtype):
    """`dtype=None`: the result has a's MX format, on a product whose clusters engage all four NEOs."""
    _check(device, (1, 1, 128, 512), (1, 1, 512, 256), dtype, dtype)


MIXED = [
    (ttnn.bfloat16, ttnn.mxint8),
    (ttnn.mxint8, ttnn.bfloat16),
    (ttnn.mxfp8_e4m3, ttnn.float32),
    (ttnn.mxint2, ttnn.mxfp6_e3m2),
    (ttnn.float32, ttnn.mxint4),
]


@pytest.mark.parametrize("dtypes", MIXED, ids=lambda p: f"{p[0].name.lower()}+{p[1].name.lower()}")
@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
def test_mx_mixed(device, dtypes, fp32):
    """Operands of two dtypes, each ring in its own format, on a multi-cluster product."""
    _check(device, (1, 1, 64, 128), (1, 1, 128, 96), *dtypes, out_dtype=ttnn.bfloat16, fp32=fp32)


FP4_PAIRS = [
    (ttnn.mxfp4, ttnn.bfloat16),
    (ttnn.bfloat16, ttnn.mxfp4),
    (ttnn.mxfp4, ttnn.mxint8),
    (ttnn.mxfp6_e3m2, ttnn.mxfp4),
    (ttnn.float32, ttnn.mxfp4),
]
FP4_SHAPES = {
    "64x128x96": ((1, 1, 64, 128), (1, 1, 128, 96)),
    "32x1024x64": ((1, 1, 32, 1024), (1, 1, 1024, 64)),  # several K-chunks: the staged path spills partial sums
    "17x50x47": ((1, 1, 17, 50), (1, 1, 50, 47)),  # ragged K, zeroed before the conversion
}


@pytest.mark.parametrize("dtypes", FP4_PAIRS, ids=lambda p: f"{p[0].name.lower()}+{p[1].name.lower()}")
@pytest.mark.parametrize("shape", FP4_SHAPES.values(), ids=FP4_SHAPES.keys())
@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
def test_mxfp4_beside_another_format(device, dtypes, shape, fp32):
    """An MXFP4 operand beside another format: Quasar's matmul takes MXFP4 only as a 2x-packed source both sources
    share, so the compute kernel converts the MXFP4 operand into a bfloat16 ring first (STAGE_CONVERT)."""
    da, db = dtypes
    a = put(torch.randn(shape[0]), device, da)
    b = put(torch.randn(shape[1]), device, db)
    k = blocking(a, b, a if da != ttnn.mxfp4 else b, fp32)
    assert (k["stage_in0"], k["stage_in1"]) == ((2, 0) if da == ttnn.mxfp4 else (0, 2))
    _check(device, *shape, da, db, out_dtype=ttnn.bfloat16, fp32=fp32, pad_value=3.0)


@pytest.mark.parametrize(
    "shape",
    [
        ((1, 1, 128, 64), (1, 1, 128, 32)),
        ((2, 4, 64, 32), (2, 4, 64, 32)),
        ((1, 1, 50, 17), (1, 1, 50, 47)),
        ((1, 1, 1024, 32), (1, 1, 1024, 64)),
    ],
    ids=["128x64", "2x4x64x32", "50x17", "1024x32"],
)
@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
def test_mxfp4_transposed_a(device, shape, fp32):
    """MXFP4 a transposed: its staged (bfloat16) ring meets an MXFP4 b, which is converted too."""
    a = put(torch.randn(shape[0]), device, ttnn.mxfp4)
    b = put(torch.randn(shape[1]), device, ttnn.mxfp4)
    k = blocking(a, b, a, fp32, transpose_a=True)
    assert (k["stage_in0"], k["stage_in1"]) == (1, 2)
    _check(device, *shape, ttnn.mxfp4, ttnn.mxfp4, fp32=fp32, pad_value=3.0, transpose_a=True)


def test_mx_in_one_session(device):
    """One device session: the reader's explicit-sync MX path (a ragged K), then the MXFP4 conversion, then an MX
    result, then tt-metal's own to_layout of the first result (a program that issues untagged transfers)."""
    _check(device, (1, 1, 17, 50), (1, 1, 50, 47), ttnn.mxint4, ttnn.mxint4, out_dtype=ttnn.bfloat16, pad_value=3.0)
    _check(device, (1, 1, 64, 128), (1, 1, 128, 96), ttnn.mxfp4, ttnn.bfloat16, out_dtype=ttnn.bfloat16)
    _check(device, (1, 1, 128, 512), (1, 1, 512, 256), ttnn.mxfp8_e4m3, ttnn.mxfp8_e4m3)
    torch.manual_seed(0)
    a = put(torch.randn(1, 1, 17, 50), device, ttnn.mxint4, pad_value=3.0)
    b = put(torch.randn(1, 1, 50, 47), device, ttnn.mxint4, pad_value=3.0)
    out = matmul(a, b, dtype=ttnn.bfloat16, compute_kernel_config=HIFI4)
    tiled = ttnn.to_torch(out)
    rows = ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))
    assert torch.equal(rows, tiled)


# The planner weighs a DRAM tile by its page (an MX page is a half or a quarter of a bfloat16 one) outside the
# multicast regime, and bounds the multicast regime's concurrent injectors by its ring's depth. The picks this moves,
# each computed and checked.
BYTE_WEIGHTED_SHAPES = {
    # several output tiles over a K of sixteen tiles
    "128x512x256": ((1, 1, 128, 512), (1, 1, 512, 256)),
    "long_k": ((1, 1, 64, 4096), (1, 1, 4096, 64)),  # the per-NEO or the shared regime with a K split
    "96x384x160": ((1, 1, 96, 384), (1, 1, 384, 160)),  # the shared regime on one NEO, four readers
    "attn16x64x128": ((1, 16, 64, 128), (1, 16, 128, 64)),  # finer units of the per-NEO regime
    # the multicast regime at a coarser K-chunk (the injector bound)
    "256x512x1024": ((1, 1, 256, 512), (1, 1, 512, 1024)),
}


@pytest.mark.parametrize("dtype", MX, ids=lambda d: MX_NAMES[d])
@pytest.mark.parametrize("shape", BYTE_WEIGHTED_SHAPES.values(), ids=BYTE_WEIGHTED_SHAPES.keys())
def test_mx_byte_weighted_picks(device, shape, dtype):
    """The byte-weighted picks of every MX format compute the product (bfloat16 result, 16-bit DEST)."""
    _check(device, *shape, dtype, dtype, out_dtype=ttnn.bfloat16)


def test_multicast_pick_whatever_the_format(device):
    """128x512.512x256 and 256x256.256x256 with a bfloat16 result: the op's own pick is the multicast regime whatever
    the operands' format."""

    def pick(sa, sb, dtype):
        a = put(torch.randn(sa), device, dtype)
        b = put(torch.randn(sb), device, dtype)
        out = allocate(device, list(sa[:-1]) + [sb[-1]])
        return blocking(a, b, out, False)

    for dtype in (ttnn.mxfp8_e4m3, ttnn.mxfp4, ttnn.bfloat16):
        k = pick((1, 1, 128, 512), (1, 1, 512, 256), dtype)
        assert k["split"] == "mcast" and k["mcast"] is not None, k
        assert pick((1, 1, 256, 256), (1, 1, 256, 256), dtype)["mcast"] is not None


@pytest.mark.parametrize(
    "dtypes", [(ttnn.bfloat16, ttnn.mxfp4), (ttnn.mxfp8_e4m3, ttnn.bfloat16)], ids=["bf16xmxfp4", "mxfp8xbf16"]
)
def test_mx_mixed_byte_weighted(device, dtypes):
    """Mixed pairs on 128x512.512x256, where the two operands' pages weigh differently in the pick (bf16 x mxfp4
    converts b on ALL rings)."""
    _check(device, (1, 1, 128, 512), (1, 1, 512, 256), *dtypes, out_dtype=ttnn.bfloat16)


def test_bf16_injector_bound_picks(device):
    """The two bf16 picks the multicast regime's injector bound moves (128x512.512x512 to the shared regime,
    256x512.512x1024 to K-chunks of 8)."""
    for sa, sb in (((1, 1, 128, 512), (1, 1, 512, 512)), ((1, 1, 256, 512), (1, 1, 512, 1024))):
        _check(device, sa, sb, ttnn.bfloat16, ttnn.bfloat16, out_dtype=ttnn.bfloat16)
