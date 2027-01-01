# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The check of one encoder layer on the ring against the reference, shared by `test_vision_attention.py` and
`test_vision_block.py` (`check_ring_layer`), with the rows it samples from each chip (`sampled_rows`)."""

from __future__ import annotations

import copy

import torch

import ttnn

from models.experimental.kimi_k3_moonvit_v2.tests import host_prep
from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    assert_quality,
    assert_quality_parts,
    logical_length_tensor,
    random_tensor,
    reference_rope,
    ring_parallel,
    running_label,
    sp_gather,
    sp_shard,
)
from models.experimental.kimi_k3_moonvit_v2.tests.goldens import to_fp32, use_sampled_attention
from models.experimental.kimi_k3_moonvit_v2.tt.bucket_config import BucketConfig
from models.experimental.kimi_k3_moonvit_v2.tt.host_config import RING_SIZE
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import (
    MoonViTConfig,
    compute_kernel_config,
    resolve_parallel,
)
from models.experimental.kimi_k3_moonvit_v2.tt.rope import TT_Rope

# Query rows per chip whose output the attention and block tests with real rows on every chip check
# (`grids.BUCKET_IMAGES_ON_EVERY_CHIP`).
SAMPLED_ROWS_PER_CHIP = 256


def sampled_rows(n: int, rows: int, per_chip: int = SAMPLED_ROWS_PER_CHIP, seed: int = 0) -> list[torch.Tensor]:
    """Per ring chip, sorted window-order indices of `per_chip` of the real rows it holds, for `n` real
    rows padded to `rows`: its first and last `per_chip // 4` real rows (where the image ends inside a
    tile on the last chip, the rows before the padding) and the rest drawn between them. A chip with
    fewer real rows gives all of them; one with none, an empty tensor."""
    share = rows // RING_SIZE
    edge = per_chip // 4
    generator = torch.Generator().manual_seed(seed)
    chips = []
    for chip in range(RING_SIZE):
        real = torch.arange(chip * share, min((chip + 1) * share, n))
        if len(real) <= per_chip:
            chips.append(real)
            continue
        middle = real[edge:-edge]
        drawn = middle[torch.randperm(len(middle), generator=generator)[: per_chip - 2 * edge]]
        chips.append(torch.cat([real[:edge], drawn, real[-edge:]]).sort().values)
    return chips


def assert_quality_per_chip(
    golden: torch.Tensor,
    actual: torch.Tensor,
    chips: list[torch.Tensor],
    pcc: float = 0.99,
    relative_rmse: float | None = None,
    label: str = "",
) -> None:
    """`assert_quality` on each chip's rows (`chips`, as `sampled_rows` gives them) of `golden` and
    `actual`, both window order. Every chip is checked and logged before any failure is raised, so a
    wrong chip cannot hide behind three right ones."""
    label = running_label(label)
    parts = []
    for chip, rows in enumerate(chips):
        assert len(rows), f"{label}: chip {chip} holds no real rows"
        parts.append((f"chip {chip} ({len(rows)} rows)", golden[rows], actual[rows]))
    assert_quality_parts(parts, pcc, relative_rmse, label)


def check_ring_layer(
    mesh_device,
    config: MoonViTConfig,
    reference,
    layer: int,
    bucket: BucketConfig,
    grid: list[tuple[int, int, int]],
    *,
    tt_class,
    reference_call,
    state_prefixes: tuple[str, ...] | None = None,
    input_dtype=ttnn.bfloat16,
    input_memory_config: ttnn.MemoryConfig,
    kernel_config=compute_kernel_config,
    relative_rmse: float,
    real_rows_from_each_chip: bool,
) -> None:
    """`tt_class` (built like `TT_Vision_Attention` with `kernel_config(mesh_device)`, loaded from encoder
    block `layer`, only the keys starting with `state_prefixes` when given) on the ring against
    `reference_call(block, x, cu_seqlens, max_seqlen, rope_freqs_cis)`. The device runs window-ordered rows, padded to
    `bucket`'s length, with its op configs. `input_memory_config` is where the layer's input sits in the model.

    The golden is the fp32 block (`goldens.to_fp32`): by default over every row, compared as a whole in raster order;
    with `real_rows_from_each_chip` (an image with real rows on every chip of the bucket) over `sampled_rows` of each
    chip only, each against every key (`goldens.use_sampled_attention`), and each chip's rows are checked on their
    own."""
    parallel = resolve_parallel(mesh_device, *ring_parallel(mesh_device), config)
    tt = tt_class(config, mesh_device=mesh_device, parallel=parallel, compute_kernel_config=kernel_config(mesh_device))
    block = reference.vision_tower.encoder.blocks[layer]
    state = block.state_dict()
    if state_prefixes is not None:
        state = {k: v for k, v in state.items() if k.startswith(state_prefixes)}
    tt.load_torch_state_dict(state)

    ((t, h, w),) = grid
    n = t * h * w
    kernel = config.merge_kernel_size
    x = random_tensor(n, config.hidden_size)
    golden_inputs = (to_fp32(copy.deepcopy(block)), x.float(), *reference_rope(reference, torch.tensor(grid)))
    if real_rows_from_each_chip:
        chips = sampled_rows(n, bucket.padded_length)
        query_rows = host_prep.window_order(t, h, w, kernel)[torch.cat(chips)].sort().values
        with torch.no_grad(), use_sampled_attention(query_rows):
            golden = reference_call(*golden_inputs)
    else:
        with torch.no_grad():
            golden = reference_call(*golden_inputs)

    tt_rope = TT_Rope(config, padded_length=bucket.padded_length, mesh_device=mesh_device, parallel=parallel)
    rope = tt_rope.write(*host_prep.rope_tables(config, t, h, w, bucket.padded_length))
    x_window = host_prep.to_window_order(x, t, h, w, kernel)
    logical_n = logical_length_tensor(mesh_device, n)
    x_device = ttnn.to_memory_config(
        sp_shard(x_window, mesh_device, bucket.padded_length, input_dtype), input_memory_config
    )
    out = tt(x_device, rope, logical_n, bucket.op_configs)
    out = sp_gather(out, mesh_device, n)
    if real_rows_from_each_chip:
        golden = host_prep.to_window_order(golden, t, h, w, kernel)
        assert_quality_per_chip(golden, out, chips, relative_rmse=relative_rmse)
    else:
        assert_quality(golden, host_prep.from_window_order(out, t, h, w, kernel), relative_rmse=relative_rmse)
