# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""One and two users' QSA rows on four chips (``fused/qsa_lanes``) against torch, on synthetic inputs: the block selection
(``select_blocks``: every row's blocks are its best TOPK, its open block has the right tokens) and the attention with the
out-projection beside it (``attend``)."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import (
    gdn_rows_solve,
    gr_span,
    lane_ccl,
    qsa_lanes,
    transient_l1,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

TP, ROWS, TOPK = 4, 4, 512
DIM, HEADS, CACHE, QG_WIDTH, QG_FIRST, SHARES = 256, 6, 65536, 3840, 8, 4
ON_MESH = [
    pytest.mark.parametrize("lanes", [1, 2, 4]),
    pytest.mark.timeout(500),
    pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True),
    pytest.mark.parametrize(
        "device_params", [{**DEVICE_PARAMS, "worker_l1_size": 1_460_288 - 48 * 1024}], indirect=True
    ),
]


def on_mesh(test):
    for mark in ON_MESH:
        test = mark(test)
    return test


def read(tensor):
    return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]


@on_mesh
def test_select_blocks(mesh_device, lanes):
    mesh, blocks = mesh_device, 16384
    lane_blocks = blocks + 32
    assert lane_ccl.prepare(mesh)
    rng = torch.Generator().manual_seed(5)
    keys = torch.randn(1, 1, lanes * lane_blocks, 128, generator=rng).to(torch.bfloat16)
    queries = torch.zeros(TP, 1, 32, 128)
    queries[:, :, : lanes * ROWS] = torch.randn(TP, 1, 1, 128, generator=rng)
    queries[:, :, : lanes * ROWS] += 0.6 * torch.randn(TP, 1, lanes * ROWS, 128, generator=rng)
    queries = queries.to(torch.bfloat16)
    keys_tt = upload(mesh, keys, ttnn.bfloat16)
    queries_tt = ttnn.from_torch(
        queries,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    for positions in (
        (32100, 32301, 8000, 32102), (300, 402, 32100, 0), (2046, 0, 1, 3), (2043, 65500, 65500, 12345), (1, 2047, 2048, 9),
    ):  # fmt: skip
        positions = positions[:lanes]
        page = torch.zeros(1, 1, 1, 32, dtype=torch.int64)
        page[..., :lanes] = torch.tensor(positions)
        positions_tt = upload(mesh, page, ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        for device in range(TP):
            union = qsa_lanes.select_blocks(
                queries_tt,
                keys_tt,
                positions_tt,
                cluster_axis=1,
                lanes=lanes,
                rows=ROWS,
                blocks=blocks,
                lane_blocks=lane_blocks,
            )
            got = read(union)[device].reshape(-1, union.shape[-1]).long() & 0xFFFFFFFF
            ttnn.deallocate(union)
            lists = (got.shape[0] - lanes) // lanes
            for user, position in enumerate(positions):
                masks = {}
                for i in range(lists):
                    count = int(got[lanes * lists + user, i])
                    for entry in got[user * lists + i, 16 : 16 + count].tolist():
                        block, tokens = entry >> 16, entry & 0xFFFF
                        assert not masks.get(block, 0) & tokens, "a row has a block twice"
                        masks[block] = masks.get(block, 0) | tokens
                own_keys = keys[0, 0, user * lane_blocks : user * lane_blocks + blocks].double()
                for row in range(ROWS):
                    complete, left = divmod(position + row + 1, 4)
                    scores = torch.relu(queries[:, 0, user * ROWS + row].double() @ own_keys[:complete].T).sum(0)
                    chosen = [b for b, m in masks.items() if b < complete and m >> 4 * row & 0xF == 0xF]
                    assert len(chosen) == min(complete, TOPK), (positions, user, row, len(chosen))
                    assert masks.get(complete, 0) >> 4 * row & 0xF == (1 << left) - 1, (positions, user, row)
                    if complete > TOPK:
                        least = float(scores.topk(TOPK).values[-1])
                        assert float(scores[chosen].min()) >= least * 0.99, (positions, user, row)
        logger.info(f"RESULT select at {positions}: every row's {TOPK} blocks")


def lists_of(masks_by_user):
    """The union lists ``attend`` reads, from {block: rows' token masks} of every user."""

    words, lanes = 16 + -(-(ROWS * TOPK + 2) // 16) * 16, len(masks_by_user)
    lists = torch.zeros(1, 1, lanes * TP * SHARES + lanes, words, dtype=torch.int64)
    for user, masks in enumerate(masks_by_user):
        parts = [[] for _ in range(TP * SHARES)]
        for block, mask in masks.items():
            parts[block % len(parts)].append(block << 16 | mask)
        for i, part in enumerate(parts):
            lists[0, 0, lanes * len(parts) + user, i] = len(part)
            lists[0, 0, user * len(parts) + i, 16 : 16 + len(part)] = torch.tensor(part, dtype=torch.int64)
    return lists


@on_mesh
def test_attend_with_out_projection(tp_harness, lanes):
    mesh = tp_harness.mesh_device
    attention = tp_harness.build_builder().build_backbone_layer(3).attention
    out = [w[0, 0, : HEADS * DIM, :2560].double() for w in read(attention.weights.out)]
    packed = gr_span.resources(mesh, lanes * ROWS).packed
    solve = gdn_rows_solve.lane_resources(mesh, lanes)
    transient_l1.group(mesh).allocate()
    rng = torch.Generator().manual_seed(5)
    cache = torch.randn(1, 1, lanes * CACHE, 2 * DIM, generator=rng)
    cache[..., DIM:] += 2.0
    cache = cache.to(torch.bfloat16)
    cache_tt = upload(mesh, cache, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    shard = ttnn.create_sharded_memory_config(
        (32, QG_WIDTH // 8),
        ttnn.CoreGrid(x=8, y=1),
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    # (positions, the part of a row's blocks that all rows share)
    total = lanes * ROWS
    for positions, common in (
        ((32100, 32301, 8000, 32102), 0.7),
        ((32100, 20001, 32103, 65500), 0.0),
        ((300, 402, 32100, 1), 1.0),
        ((0, 2046, 5, 12345), 0.5),
    ):
        positions = positions[:lanes]
        qk = torch.zeros(1, 32, 32, 2 * DIM)
        qk[0, :HEADS, : lanes * ROWS, DIM:] = torch.randn(HEADS, lanes * ROWS, DIM, generator=rng) + 1.0
        qk = qk.to(torch.bfloat16)
        qg = torch.randn(1, 1, 32, QG_WIDTH, generator=rng).to(torch.bfloat16)
        unions = []
        want = torch.zeros(lanes * ROWS, HEADS * DIM, dtype=torch.float64)
        for user, position in enumerate(positions):
            shared, masks = torch.randperm((position + 1) // 4, generator=rng)[: int(common * TOPK)], {}
            for row in range(ROWS):
                complete, left = divmod(position + row + 1, 4)
                own = torch.randperm(complete, generator=rng)
                if complete > TOPK:
                    own = torch.cat([shared, own[~torch.isin(own, shared)]])
                for block in own[:TOPK].tolist():
                    masks[block] = masks.get(block, 0) | 0xF << 4 * row
                if left:
                    masks[complete] = masks.get(complete, 0) | (1 << left) - 1 << 4 * row
            unions.append(masks)
            for row in range(ROWS):
                r = user * ROWS + row
                tokens = [4 * b + t for b, m in sorted(masks.items()) for t in range(4) if m >> 4 * row + t & 1]
                rows = cache[0, 0, user * CACHE + torch.tensor(tokens)].double()
                weights = torch.softmax(qk[0, :HEADS, r, DIM:].double() @ rows[:, DIM:].T / DIM**0.5, dim=-1)
                gate = torch.sigmoid(qg[0, 0, r, QG_FIRST * 32 :][: HEADS * 2 * DIM].double()).reshape(HEADS, 2, DIM)
                want[r] = (weights @ rows[:, :DIM] * gate[:, 1]).reshape(-1)
        l1 = ttnn.L1_MEMORY_CONFIG
        qk_tt = upload(mesh, qk, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
        qg_tt = upload(mesh, qg, ttnn.bfloat16, memory_config=shard)
        union = upload(mesh, lists_of(unions), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
        project = (solve, attention.weights.out, packed)
        for _ in range(3):
            qsa_lanes.attend(
                qk_tt,
                qg_tt,
                union,
                cache_tt,
                lanes=lanes,
                rows=ROWS,
                lane_rows=CACHE,
                qg_first=QG_FIRST,
                project=project,
            )
            errors = []
            for device, got in enumerate(read(packed)):
                got = (
                    got.reshape(TP, -1)[:, : total * 640]
                    .reshape(TP, 20, 2, total, 16)
                    .permute(3, 0, 1, 2, 4)
                    .reshape(total, 2560)
                )
                expected = want @ out[device]
                errors += ((got.double() - expected).norm(dim=1) / expected.norm(dim=1)).tolist()
            assert max(errors) < 0.012, (positions, errors)
        logger.info(
            f"RESULT attend at {positions}: unions {[len(m) for m in unions]}, worst row's error {max(errors):.4f}"
        )
