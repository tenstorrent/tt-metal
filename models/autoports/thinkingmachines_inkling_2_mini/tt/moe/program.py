# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Program resources for the MoE phase. Rank-local W13 and W2 share the 288-channel split."""

import torch

from .. import packing

FP32_COPIES = (43, 45, 49)


def pack(weights, rank):
    if rank not in range(4):
        raise ValueError(rank)
    router = packing.column_tiles(weights["mlp.gate.weight"]).to(torch.bfloat16)
    bias = weights["mlp.gate.bias"].float().view(4, 1, 32).expand(4, 32, 32).contiguous()
    pair, down = packing.expert(weights, rank)
    return router, bias, pair.view(-1, 2304, 32).bfloat16(), down.view(-1, 288, 32).bfloat16()


def buffers(cores, *, gate_scratch=False, fold=False, mates=False):
    import ttnn

    from ..layer import buffer

    # The router retires before any expert partial is issued.
    # Keep independent counters for the DM and PACK producers.
    bias = (
        ttnn.CBDescriptor(
            total_size=4096,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=4096) for i in (43, 4)
            ],
        )
        if gate_scratch
        else buffer(cores, 43, ttnn.float32, 1)
    )
    # The score sender's final barrier precedes the top-eight
    # schedule and therefore every folded expert projection.
    scores = (
        ttnn.CBDescriptor(
            total_size=8192,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=4096) for i in (44, 53)
            ],
        )
        if fold
        else buffer(cores, 44, ttnn.float32, 2)
    )
    # Peer W13 packets occupy the gathered activation region only
    # after the preceding activation has retired and before ROWSEND.
    gathered = (
        ttnn.CBDescriptor(
            total_size=72 * 2048,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048) for i in (47, 56)
            ],
        )
        if mates
        else buffer(cores, 47, ttnn.bfloat16, 72)
    )
    return [
        buffer(cores, 42, ttnn.float32, 6),  # routing scratch and broadcast schedule
        bias,
        scores,  # sigmoid and biased scores
        buffer(cores, 45, ttnn.float32, 1),  # expert's routing weights per row
        buffer(cores, 46, ttnn.bfloat16, 2),  # ping-pong activation source
        gathered,
        buffer(cores, 48, ttnn.bfloat16, 72),  # down weights
        buffer(cores, 49, ttnn.float32, 1),  # down partial sum
        buffer(cores, 50, ttnn.float32, 1),  # wave count, first word only
    ]


def semaphores(cores):
    import ttnn

    return [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(5, 8)]
