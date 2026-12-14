# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Perf for the Quasar MOP-less matmul (matmul_custom_no_mop_quasar_test.cpp).

The no-MOP matmul is the matmul the Quasar SDPA streaming compute path calls
(matmul_block_no_mop), so perf measures the functional sweep narrowed to the
configurations that kernel runs:

  * Formats: Float16_b in and out. Q, K and V are bfloat16, and the Q@K^T and
    softmax(Q@K^T)@V intermediates are Float16_b once Dest is 16-bit.
  * Dest: 16-bit (dest_acc=No). The Quasar SDPA program factory forces
    fp32_dest_acc_en off, so its Dest holds 8 tiles in Half sync.
  * Math fidelity: whatever get_valid_math_fidelities allows for Float16_b on
    Quasar (LoFi). The no-MOP init lowers any requested fidelity to that.
  * Shapes: the (rt, ct, kt) blocks one matmul_block_no_mop chain covers:
    SDPA_QK_BLOCKS for Q@K^T (B transposed by the unpacker) and
    SDPA_QKV_BLOCKS for softmax(Q@K^T)@V (no transpose).

The functional-only tests in test_matmul_custom_no_mop_quasar.py (MXFP4_2x,
Float32 inputs, outputs deeper than one Dest section) have no perf twin: SDPA
runs none of those.
"""

import pytest
from helpers.format_config import DataFormat
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
    DestAccumulation,
)
from helpers.param_config import input_output_formats, parametrize, runtime
from quasar.test_matmul_custom_no_mop_quasar import (
    MATMUL_NO_MOP_SWEEP,
    MATMUL_NO_MOP_TRANSPOSE_SWEEP,
    matmul_no_mop_dimensions,
)
from quasar.test_matmul_custom_no_mop_quasar import (
    test_matmul_custom_no_mop_quasar as run_matmul_custom_no_mop_quasar,
)
from quasar.test_matmul_custom_no_mop_quasar import (
    test_matmul_custom_no_mop_transpose_quasar as run_matmul_custom_no_mop_transpose_quasar,
)

# (rt_dim, ct_dim, kt_dim) of the blocks the SDPA streaming path hands to
# matmul_block_no_mop with a 16-bit Dest (8 tiles in Half sync). Subblocks come
# from determine_largest_subblock_size and streaming_qktv_h; kt is the inner dim
# of one matmul chain. 32-token chunks give Sq_chunk_t = Sk_chunk_t = 1, and
# 256-token chunks give 8. Head dim 64 is DHt = 2; head dim 128 is DHt = 4.
#
# Q@K^T runs with transpose=true (B transposed by the unpacker):
#   32-token chunks, head dim 64:    1x1, kt = DHt = 2
#   256-token chunks, head dim 64:   2x4, kt = 2
#   256-token chunks, head dim 128:  2x4, kt = 4
SDPA_QK_BLOCKS = {(1, 1, 2), (2, 4, 2), (2, 4, 4)}
# softmax(Q@K^T)@V runs without transpose, subblock height capped at 2, kt = the
# Q@K^T subblock width:
#   32-token chunks, head dim 64:    1x2, kt = 1
#   256-token chunks, head dim 64:   2x2, kt = 4
#   256-token chunks, head dim 128:  2x4, kt = 4
SDPA_QKV_BLOCKS = {(1, 2, 1), (2, 2, 4), (2, 4, 4)}


def _block(dimensions):
    (m, k), (_, n) = dimensions
    return (m // 32, n // 32, k // 32)


def _sdpa_dimensions(blocks):
    """The functional dimensions that are SDPA blocks, so perf stays a subset."""

    def dimensions(formats, dest_acc):
        return [
            dims
            for dims in matmul_no_mop_dimensions(formats, dest_acc)
            if _block(dims) in blocks
        ]

    return runtime(dimensions)


# The SDPA configuration; every other axis is the functional sweep. Quasar perf
# runs DestSync.Half only, and the functional sweep is Half-only already.
_SDPA_AXES = {
    "formats": input_output_formats([DataFormat.Float16_b], same=True),
    "dest_acc": [DestAccumulation.No],
}
PERF_MATMUL_NO_MOP_SWEEP = {
    **MATMUL_NO_MOP_SWEEP,
    **_SDPA_AXES,
    "dimensions": _sdpa_dimensions(SDPA_QKV_BLOCKS),
}
PERF_MATMUL_NO_MOP_TRANSPOSE_SWEEP = {
    **MATMUL_NO_MOP_TRANSPOSE_SWEEP,
    **_SDPA_AXES,
    "dimensions": _sdpa_dimensions(SDPA_QK_BLOCKS),
}

_PERF_AXES = dict(
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(**PERF_MATMUL_NO_MOP_SWEEP, **_PERF_AXES)
def test_perf_matmul_custom_no_mop_quasar(
    perf_report,
    math_fidelity,
    formats,
    dest_acc,
    dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_matmul_custom_no_mop_quasar(
        math_fidelity,
        formats,
        dest_acc,
        dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(**PERF_MATMUL_NO_MOP_TRANSPOSE_SWEEP, **_PERF_AXES)
def test_perf_matmul_custom_no_mop_transpose_quasar(
    perf_report,
    math_fidelity,
    formats,
    dest_acc,
    dimensions,
    unpack_transpose_faces,
    run_types,
    loop_factor,
    is_perf,
):
    run_matmul_custom_no_mop_transpose_quasar(
        math_fidelity,
        formats,
        dest_acc,
        dimensions,
        unpack_transpose_faces,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
