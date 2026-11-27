# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The GDN projections on one Galaxy chip with their weights DRAM-sharded as QWEN38_GDN_DRAM_READERS lays them out
(Task 65.4), in decode and in prefill, against torch.

The model gives each bank room for the same whole number of tiles per reader, and its weight keeps the logical width
(4120 / 2560 columns): the last banks hold fewer real tiles than they have room for. "padded" fills that room with
zero columns in torch first, as test_profile_gdn_dram_readers does.

Per-chip shapes at TP 4: gdn_in [M, 2560] x [2560, 4120] (qkv | z | a | b), gdn_out [M, 1536] x [1536, 2560].
Decode (M = 32): the DRAM-sharded matmul with num_workers_per_dram_bank readers (tp_common.sharded_decode_matmul).
Prefill (M = 128): the 2D prefill matmul that sharded_decode_matmul runs for M > 32, on the same weight.

Case ids: <proj>-<fill>-r<readers>-<decode|prefill>.
"""
import math

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc, is_blackhole
from models.demos.blackhole.qwen36.tt import tp_common as tpc

HIDDEN = 2560
PROJ = {"gdn_in": (HIDDEN, 4120), "gdn_out": (1536, HIDDEN)}  # proj -> (K, N)
MODE_M = {"decode": 32, "prefill": 128}


def _room_n(n, readers):
    """The width the model gives the banks (model_config._init_gdn_dram_sharded): whole tiles per bank and reader."""
    tiles_per_bank = math.ceil(math.ceil(n / tpc.TILE_SIZE) / tpc.DRAM_CORES)
    return math.ceil(tiles_per_bank / readers) * readers * tpc.DRAM_CORES * tpc.TILE_SIZE


@pytest.mark.parametrize("mode", list(MODE_M))
@pytest.mark.parametrize("readers", [1, 2, 3], ids=lambda r: f"r{r}")
@pytest.mark.parametrize("fill", ["model", "padded"])
@pytest.mark.parametrize("proj", list(PROJ))
def test_gdn_dram_sharded_layout(device, proj, fill, readers, mode):
    if readers > 1 and not is_blackhole():
        pytest.skip("More than one reader per DRAM bank is Blackhole-only")
    K, N = PROJ[proj]
    M = MODE_M[mode]
    room_n = _room_n(N, readers)
    torch.manual_seed(0)
    x = torch.randn(1, 1, M, K).bfloat16().float()
    w = torch.randn(1, 1, K, N).bfloat16().float()
    golden = x @ w
    w_dev = torch.nn.functional.pad(w, (0, room_n - N)) if fill == "padded" else w

    x_t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w_t = ttnn.from_torch(
        w_dev,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=tpc.create_dram_sharded_mem_config(K, room_n),
    )
    progcfg = tpc.create_dram_sharded_matmul_program_config(1, K, room_n)
    progcfg.num_workers_per_dram_bank = readers
    grid = tpc.prefill_grid_default()

    out = tpc.sharded_decode_matmul(
        x_t,
        w_t,
        tpc.COMPUTE_HIFI2,
        progcfg,
        tpc.create_activation_shard_config(K),
        lambda seq_len, k, n: tpc.create_prefill_matmul_program_config(seq_len, k, n, grid_size=grid),
        K,
    )
    result = ttnn.to_torch(out)[..., :N]
    for t in (out, x_t, w_t):
        ttnn.deallocate(t)

    finite = torch.isfinite(result).all().item()
    passing, pcc = comp_pcc(golden, result, 0.999) if finite else (False, "non-finite output")
    tiles = math.ceil(N / tpc.TILE_SIZE)
    room = room_n // tpc.TILE_SIZE // tpc.DRAM_CORES
    logger.info(f"{proj}-{fill}-r{readers}-{mode}: {room} tiles of room per bank, {tiles} real tiles, PCC {pcc}")
    assert passing, f"{proj}-{fill}-r{readers}-{mode}: {pcc}"
