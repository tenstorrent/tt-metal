# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only check of vLLM's shared layer layout. Run with VLLM_PLUGINS=""."""

import argparse
import json
import os
from math import ceil
from types import SimpleNamespace

import torch

from ..tt.hybrid import Inkling2ForCausalLM
from ..tt.hybrid_layout import allocation


def inspect(context, pool, batch, chunk):
    if os.environ.get("VLLM_PLUGINS") != "":
        raise ValueError('Use VLLM_PLUGINS="" for this CPU planner')
    from vllm.v1.core.kv_cache_utils import (
        _max_memory_usage_bytes_from_groups,
        _pool_bytes_per_block,
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout

    if not (1 <= batch <= 16 and 1 <= chunk <= context <= 1048576 and pool >= context):
        raise ValueError((context, pool, batch, chunk))
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        model_config=SimpleNamespace(
            max_model_len=context, hf_text_config=SimpleNamespace(num_hidden_layers=48), get_sliding_window=lambda: 1024
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=None,
        max_in_flight_tokens=2 * chunk,
        cache_config=SimpleNamespace(
            block_size=128,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
        ),
    )
    spec = Inkling2ForCausalLM.get_kv_cache_spec(config)
    groups = get_kv_cache_groups(config, spec)
    memory = _max_memory_usage_bytes_from_groups(config, groups)
    unit = _pool_bytes_per_block(config, groups)
    # TT worker's hybrid headroom and explicit-context floor, AR mode.
    floor = ceil(memory / unit) + 1 + batch
    blocks = max(ceil((pool + batch * (128 + 8 * 1024)) / 128), floor)
    plan = get_kv_cache_config_from_groups(config, groups, blocks * unit)
    if plan.num_blocks != blocks:
        raise AssertionError(plan.num_blocks)
    by_visit = {}
    offsets = {}
    for tensor in plan.kv_cache_tensors:
        for i, layer in enumerate(tensor.layers):
            start = tensor.offset + i * tensor.layer_stride
            visit = int(layer.split(".")[2])
            by_visit[visit] = offsets.setdefault(start, len(offsets))
    visits = [[int(layer.split(".")[2]) for layer in group.layer_names] for group in groups]
    if by_visit != {i: i // 6 for i in range(48)} or sorted(visits) != [list(range(g, 48, 6)) for g in range(6)]:
        raise AssertionError((by_visit, visits))
    if allocation([((blocks, 2, 128, 128), torch.bfloat16, by_visit[i]) for i in range(48)]) != blocks:
        raise AssertionError("Invalid physical page count")
    # TP4 BF16 KV, raw tap ring and two replicated FP32 convolution histories.
    page = 2 * 2 * 128 * 128 * 2 + 12 * 128 * 2 + 2 * 3 * 2304 * 4
    return dict(
        groups=visits,
        buffers=len(offsets),
        floor=floor,
        blocks=blocks,
        bytes_per_chip=blocks * len(offsets) * page,
        context=context,
        pool=pool,
        batch=batch,
        chunk=chunk,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=1048576)
    parser.add_argument("--pool", type=int)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=2048)
    args = parser.parse_args()
    print(json.dumps(inspect(args.context, args.pool or args.context, args.batch, args.chunk)))
