# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import ttnn

from .dsv41_bfp4 import bfp4_round_trip


def score_index_keys(queries: ttnn.Tensor, weights: ttnn.Tensor, keys: ttnn.Tensor) -> ttnn.Tensor:
    """Return unmasked BF16 [queries, keys] scores for one local query block.

    Consume TtV41IndexQuery outputs and the BF16 index history from key zero.
    Pass the result and absolute block start to select_index_keys for causal visibility.
    The intermediate holds 32 scores per query-key pair, so bound query blocks for long histories.
    """
    if (
        len(queries.shape) != 4
        or not queries.shape[2]
        or queries.shape != (1, 32, queries.shape[2], 128)
        or weights.shape != (1, 1, queries.shape[2], 32)
        or len(keys.shape) != 2
        or not keys.shape[0]
        or keys.shape[1] != 128
        or any(x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT for x in (queries, weights, keys))
    ):
        raise ValueError("Expected nonempty tiled BF16 queries [1,32,S,128], weights [1,1,S,32] and keys [K,128]")
    compute = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    dots = ttnn.matmul(
        queries, bfp4_round_trip(keys), transpose_b=True, dtype=ttnn.float32, compute_kernel_config=compute
    )
    gates = ttnn.permute(weights, (0, 3, 2, 1))
    weighted = ttnn.multiply(ttnn.relu(dots), ttnn.typecast(gates, ttnn.float32))
    scores = ttnn.sum(weighted, dim=1, keepdim=True)
    return ttnn.reshape(ttnn.typecast(scores, ttnn.bfloat16), (queries.shape[2], keys.shape[0]))
