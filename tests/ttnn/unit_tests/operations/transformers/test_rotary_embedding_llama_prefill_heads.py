# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.rotary_embedding_llama prefill: cos / sin reuse across heads.

The RELOAD_IMPL == 1 prefill kernels walk sequence tiles outer and heads inner, and the interleaved reader reads a
sequence tile's cos / sin rows from DRAM once (for its first head); later heads copy them from the previous row's CB
slot. The compute kernel sees the same tiles as with one head per call, so a multi-head call must be bit-identical to
the same heads run one at a time (one head: no reuse, the per-head order). Checked on the interleaved factory and on
the prefill-sharded one (sharded trans_mat, or sharded cos / sin), and against a torch reference (PCC).
"""

import pytest
import torch
from loguru import logger

import ttnn

PCC_VS_TORCH = 0.9999

# (mode, batch, heads, sequence length (None: 32 x the core count), head dim, cos / sin per head)
# interleaved: everything DRAM interleaved (interleaved factory); sharded_trans: HEIGHT-sharded trans_mat with
# interleaved cos / sin (prefill-sharded factory); sharded_cos_sin: HEIGHT-sharded cos / sin, one sequence tile per
# core (prefill-sharded factory, always RELOAD_IMPL == 1).
CASES = [
    ("interleaved", 1, 16, 32, 64, False),  # one sequence tile: heads split over cores, RELOAD_IMPL 0
    ("interleaved", 1, 16, 4096, 64, False),
    ("interleaved", 1, 8, 8192, 128, False),
    ("interleaved", 2, 16, 2048, 64, False),
    ("interleaved", 1, 2, 16384, 64, False),
    ("interleaved", 1, 8, 1024, 64, True),  # cos / sin per head: always RELOAD_IMPL 1
    ("sharded_trans", 1, 16, 4096, 64, False),
    ("sharded_trans", 1, 8, 8192, 128, False),
    ("sharded_cos_sin", 1, 8, None, 128, False),
    ("sharded_cos_sin", 1, 16, None, 64, False),
]
CASE_IDS = [f"{m}-b{b}-h{h}-s{s or 'grid'}-d{d}{'-perhead' if ph else ''}" for m, b, h, s, d, ph in CASES]


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.double().flatten(), b.double().flatten()]))[0, 1])


def _trans_mat():
    t = torch.zeros(1, 1, 32, 32)
    t[..., torch.arange(0, 32, 2), torch.arange(1, 32, 2)] = 1
    t[..., torch.arange(1, 32, 2), torch.arange(0, 32, 2)] = -1
    return t


def _cos_sin(heads, S, d, per_head, theta=10000.0):
    """Meta-layout rows: pair i's angle pos * theta^(-2i / d) in columns 2i and 2i + 1."""
    freqs = theta ** (-torch.arange(0, d, 2).float() / d)
    ang = (torch.arange(S).float()[:, None] * freqs[None]).repeat_interleave(2, dim=-1)[None, None]
    if per_head:
        ang = ang * (1.0 + 0.1 * torch.arange(heads).float())[None, :, None, None]
    return torch.cos(ang).bfloat16(), torch.sin(ang).bfloat16()


def run_case(device, case):
    """(x, cos, sin, full-call output, per-head outputs concatenated, repeat of the full call), all on the host."""
    mode, b, heads, S, d, per_head = CASES[case]
    grid = device.compute_with_storage_grid_size()
    n_cores = grid.x * grid.y
    cores = ttnn.num_cores_to_corerangeset(n_cores, grid, row_wise=True)
    S = S or 32 * n_cores
    dram = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def height_sharded(shard_h, shard_w):
        return ttnn.create_sharded_memory_config(
            shape=(shard_h, shard_w),
            core_grid=cores,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    g = torch.Generator().manual_seed(1000 + case)
    x = (torch.randn(b, heads, S, d, generator=g) * 2.0).bfloat16()
    cos, sin = _cos_sin(heads, S, d, per_head)
    trans = _trans_mat().bfloat16()
    if mode == "sharded_trans":
        ttrans = ttnn.from_torch(
            trans.repeat(1, 1, n_cores, 1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=height_sharded(32, 32),
        )
    else:
        ttrans = ttnn.from_torch(trans, **dram)

    def cos_sin_dev(c, s):
        tc, ts = ttnn.from_torch(c, **dram), ttnn.from_torch(s, **dram)
        if mode == "sharded_cos_sin":
            tc, ts = ttnn.to_memory_config(tc, height_sharded(32, d)), ttnn.to_memory_config(ts, height_sharded(32, d))
        return tc, ts

    def rope(xh, c, s):
        tc, ts = cos_sin_dev(c, s)
        tx = ttnn.from_torch(xh, **dram)
        return ttnn.to_torch(ttnn.experimental.rotary_embedding_llama(tx, tc, ts, ttrans, is_decode_mode=False))

    full = rope(x, cos, sin)
    again = rope(x, cos, sin)
    per_head_out = torch.cat(
        [
            rope(
                x[:, h : h + 1].contiguous(),
                cos[:, h : h + 1] if per_head else cos,
                sin[:, h : h + 1] if per_head else sin,
            )
            for h in range(heads)
        ],
        dim=1,
    )
    return x, cos, sin, full, per_head_out, again


@pytest.mark.parametrize("case", range(len(CASES)), ids=CASE_IDS)
def test_rotary_embedding_llama_prefill_heads_bit_identical(device, case):
    x, cos, sin, full, per_head_out, again = run_case(device, case)
    xf = x.float()
    rot = (xf.reshape(*x.shape[:-1], -1, 32) @ _trans_mat()[0, 0]).reshape(x.shape)
    ref = xf * cos.float() + rot * sin.float()
    pcc = _pcc(full.float(), ref)
    n_diff = int((full != per_head_out).sum())
    logger.info(f"{CASE_IDS[case]}: {n_diff} of {full.numel()} elements differ from per-head calls; PCC {pcc:.6f}")
    assert torch.equal(full, again), "a repeated call changed the output"
    assert n_diff == 0, f"{n_diff} elements differ from the same heads run one at a time"
    assert pcc >= PCC_VS_TORCH, f"PCC vs torch {pcc}"
