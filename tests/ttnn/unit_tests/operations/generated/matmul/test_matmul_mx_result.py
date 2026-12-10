# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""An MX result named by `dtype`.

An MX out ring packed on every regime's plan, with C > 1 compute threads dealing one STRIDED out ring (the packer
applies the ring's stride: ttsim stops on a strided pack whose target is an MX format when the pack writes nothing,
which this op never issues), from operands that are not MX (bfloat16, float32 under either DEST), ragged shapes,
transposes, the K split, multicast strips, a sharded result, an activation, and a tensor that receives the result.
The reference is the product of the operands as stored, rounded into the result's MX format on the host.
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


def _check(
    device,
    sa,
    sb,
    da,
    db,
    out_dtype,
    *,
    fp32=False,
    transpose_a=False,
    transpose_b=False,
    memory_config=None,
    activation=None,
    into=False,
    seed=0,
):
    """The public op on standard-normal operands of dtypes `da` and `db`, against the product (in float64) of the
    operands as the device stores them, rounded into `out_dtype`, at the PCC limit of the call's dtypes."""
    torch.manual_seed(seed)
    a = put(torch.randn(sa), device, da)
    b = put(torch.randn(sb), device, db)
    ra, rb = ttnn.to_torch(a).double(), ttnn.to_torch(b).double()
    expected = torch.matmul(ra.mT if transpose_a else ra, rb.mT if transpose_b else rb)
    if activation == "relu":
        expected = torch.relu(expected)
    expected = as_stored(expected.float(), out_dtype).double()
    target = None
    if into:
        target = allocate(device, list(expected.shape), out_dtype)
    out = matmul(
        a,
        b,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        dtype=out_dtype,
        memory_config=memory_config,
        activation=activation,
        compute_kernel_config=compute_config(fp32),
        optional_output_tensor=target,
    )
    assert out.dtype == out_dtype
    if into:
        assert out.buffer_address() == target.buffer_address()
    if memory_config is not None:
        assert out.memory_config().memory_layout == memory_config.memory_layout
    check(ttnn.to_torch(out).double(), expected, pcc_limit(da, db, out_dtype))


# Products whose plans differ: four NEOs on one cluster's units (the per-NEO and the shared regimes), multicast
# strips, the K split, ragged M/N/K, a batch, and the matrix-vector path.
SHAPES = {
    "128x512x256": ((1, 1, 128, 512), (1, 1, 512, 256)),
    "512x1024x512": ((1, 1, 512, 1024), (1, 1, 1024, 512)),
    "32x4096x32": ((1, 1, 32, 4096), (1, 1, 4096, 32)),
    "101x157x233": ((1, 1, 101, 157), (1, 1, 157, 233)),
    "batch2x4": ((2, 4, 64, 96), (2, 4, 96, 64)),
    "vector_a": ((256,), (1, 1, 256, 96)),
}
FORMATS = [ttnn.mxfp8_e4m3, ttnn.mxfp6_e3m2, ttnn.mxfp4, ttnn.mxint2]


@pytest.mark.parametrize("out_dtype", FORMATS, ids=lambda d: d.name.lower())
@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
def test_mx_result_from_bfloat16(device, shape, out_dtype):
    _check(device, *shape, ttnn.bfloat16, ttnn.bfloat16, out_dtype)


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("out_dtype", [ttnn.mxint8, ttnn.mxint4], ids=lambda d: d.name.lower())
def test_mx_result_from_float32(device, out_dtype, fp32):
    _check(device, (1, 1, 128, 512), (1, 1, 512, 256), ttnn.float32, ttnn.float32, out_dtype, fp32=fp32)


@pytest.mark.parametrize("transposes", [(True, False), (False, True)], ids=["tA", "tB"])
def test_mx_result_transposed(device, transposes):
    sa, sb = (1, 1, 160, 96), (1, 1, 160, 128)
    if transposes[1]:
        sa, sb = (1, 1, 96, 160), (1, 1, 128, 160)
    _check(
        device,
        sa,
        sb,
        ttnn.bfloat16,
        ttnn.bfloat16,
        ttnn.mxfp8_e5m2,
        transpose_a=transposes[0],
        transpose_b=transposes[1],
    )


def test_mx_result_of_another_mx_format(device):
    _check(device, (1, 1, 128, 256), (1, 1, 256, 192), ttnn.mxint8, ttnn.mxint8, ttnn.mxfp6_e2m3)


def test_mx_result_sharded_with_activation(device):
    _check(
        device,
        (1, 1, 256, 128),
        (1, 1, 128, 64),
        ttnn.bfloat16,
        ttnn.bfloat16,
        ttnn.mxint8,
        memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
        activation="relu",
    )


def test_mx_result_into_a_tensor(device):
    _check(device, (1, 1, 96, 128), (1, 1, 128, 64), ttnn.bfloat16, ttnn.bfloat16, ttnn.mxfp4, into=True)


def test_mx_result_in_one_session(device):
    """An MX result after another program of the op's and right before one of tt-metal's own (`ttnn.to_layout`,
    which issues untagged transfers): the writer handed its transaction tag back."""
    _check(device, (1, 1, 64, 50), (1, 1, 50, 47), ttnn.bfloat16, ttnn.bfloat16, ttnn.bfloat16)
    _check(device, (1, 1, 128, 512), (1, 1, 512, 256), ttnn.bfloat16, ttnn.bfloat16, ttnn.mxint8)
    torch.manual_seed(1)
    host = torch.randn(1, 1, 64, 96).to(torch.bfloat16)
    x = put(host, device)
    a = put(torch.randn(1, 1, 64, 128), device)
    b = put(torch.randn(1, 1, 128, 64), device)
    out = matmul(a, b, dtype=ttnn.mxint8, compute_kernel_config=HIFI4)
    rows = ttnn.to_torch(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT))
    assert torch.equal(rows, host)
    assert torch.isfinite(ttnn.to_torch(out)).all()


def test_mx_result_refused_untilized(device, expect_error):
    """untilize_out needs a bfloat16 or float32 result: an MX one is refused."""
    a = put(torch.randn(1, 1, 64, 64), device)
    config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(1, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=2,
        per_core_N=2,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
        untilize_out=True,
    )
    with expect_error(ValueError, "untilize_out needs a bfloat16 or float32 result"):
        matmul(a, a, dtype=ttnn.mxint8, program_config=config, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)
