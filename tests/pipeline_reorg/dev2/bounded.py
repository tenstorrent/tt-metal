# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark the stock TTSampling trace with all 32 rows live, no logprobs or penalties."""

import math
import os
import sys
from types import SimpleNamespace


def bounded_eligible(params):
    """Check stock parameter support only. This does not certify the stock tie behavior."""
    return len(params) == 32 and all(
        type(k) is int
        and 0 < p <= 1
        and 0 <= t < math.inf
        and 0 <= min_p <= 1
        and (t == 0 or k == 1 or (2 <= k <= 32 and min_p == 0))
        for k, p, t, min_p in params
    )


def _encode(params):
    if not bounded_eligible(params):
        raise ValueError("This batch requires the general trace or has invalid parameters")
    # TTSampling expects inverse temperature and its legacy greedy encoding.
    return tuple(zip(*[(1, 0.0, 1.0) if t == 0 or k == 1 else (k, p, 1 / t) for k, p, t, _ in params]))


def make_bounded(device, logits, vocab, params):
    """Construct before capture. Call update(new_params) outside capture and run() inside it."""
    import torch
    import ttnn

    if "TT_SOURCE" in os.environ:
        sys.path.append(os.environ["TT_SOURCE"])
    from models.common.sampling._utils import topk_would_route_to_large_indices
    from stock import TOPK_MAX_WIDTH, TTSampling

    shape = tuple(device.shape)
    width = int(logits.shape[-1])
    if shape not in ((1, 4), (1, 8)) or tuple(logits.shape) != (1, 1, 32, width):
        raise ValueError("Expected 1x4 or 1x8 mesh with per-chip shape [1,1,32,local_width]")
    padded = width * shape[1]
    if not 32 <= vocab <= padded or width % 32 or logits.dtype != ttnn.bfloat16 or logits.layout != ttnn.TILE_LAYOUT:
        raise ValueError("Expected tile-aligned BF16 shards covering the vocabulary")
    if shape[1] == 1:
        if TTSampling.num_single_device_vocab_splits(padded) is None:
            raise ValueError("No valid stock single-chip vocabulary split")
    elif width > TOPK_MAX_WIDTH and not topk_would_route_to_large_indices(logits, 32):
        raise ValueError("Stock top-k cannot handle this local width without the large-indices route")

    k, p, inv = _encode(params)
    args = SimpleNamespace(
        vocab_size=vocab,
        padded_vocab_size=padded,
        max_batch_size=32,
        max_top_k=32,
        cluster_shape=shape,
        sampling_all_gather_axis=1,
    )
    sampler = TTSampling(
        mesh_device=device,
        tt_ccl=None,
        args=args,
        k=torch.tensor(k, dtype=torch.int64),
        p=torch.tensor(p, dtype=torch.float32),
        temp=torch.tensor(inv, dtype=torch.float32),
    )
    output = ttnn.from_torch(
        torch.zeros((1, 1, 1, 32), dtype=torch.int32),
        device=device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )

    def update(new_params):
        k, p, inv = _encode(new_params)
        sampler.reset_params(k, p, inv, enable_log_probs=False)

    def run():
        ids, _ = sampler.forward(logits, tt_out_tok=output)
        return ids

    # Initialize each lane once with the stock per-slot seeds. The UINT32_MAX
    # skip sentinel then lets rand_tile advance during replay, as in SeedManager.
    run()
    skip = ttnn.from_torch(torch.full((32,), -1, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    ttnn.copy_host_to_device_tensor(skip, sampler.seeds_tt_tensor)
    return run, update
