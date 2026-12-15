# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-G (D-715) on the MOCK device (real op validation + the real program cache; no kernel executes, so no value is checked here: G-G1a checks the bytes on a chip).
Gate: ``Taps`` allocates 5 x [1, 1, 32, 2048] bf16 TILE DRAM slots (655,360 B), and the tap of a GDN layer's block (the in-projection's L1 width-shard) or of a DRAM block is ONE ``ttnn.copy`` program that all five taps share
(only buffer addresses differ): +1 program-cache entry for the first tap, +0 for the other four and for every repeat, +0 for a layer / sub-block that is no tap.  Source B (the stream mean) adds the mean program only once.
Run through ``p1/run_mock_built.sh`` (the built tree's runtime: stock-op JIT needs matching headers): ``TB=<this tree> bash run_mock_built.sh tests/test_dfl_taps_mock_device.py``."""
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import hc_taps
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface

ROWS, K = iface.TILE_ROWS, iface.HIDDEN


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    m.enable_program_cache()
    yield m
    ttnn.close_mesh_device(m)


def up(mesh, mc, shape=(1, 1, ROWS, K)):
    return ttnn.from_torch(
        torch.zeros(*shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=mc,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def act_shard():
    return ttnn.create_sharded_memory_config(
        shape=(1, 1, ROWS, K),
        core_grid=ttnn.CoreGrid(x=8, y=4),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )


def test_slots_and_program_counts(mesh):
    taps = hc_taps.Taps(mesh, "A")
    assert len(taps.slots) == iface.NUM_TAPS and all(tuple(s.shape) == (1, 1, ROWS, K) for s in taps.slots)
    assert all(
        s.dtype == ttnn.bfloat16 and s.layout == ttnn.TILE_LAYOUT and s.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        for s in taps.slots
    )
    assert sum(ROWS * K * 2 for _ in taps.slots) == iface.taps_bytes()
    addr = [s.buffer_address() for s in taps.slots]

    blk, R = up(mesh, act_shard()), up(mesh, ttnn.DRAM_MEMORY_CONFIG, (1, 4, ROWS, K))
    n0 = mesh.num_program_cache_entries()
    taps.record(SimpleNamespace(index=19), "attn", blk, R)  # not a read layer
    taps.record(SimpleNamespace(index=20), "mlp", blk, R)  # a read layer, but the mlp read
    assert mesh.num_program_cache_entries() == n0 and taps.written == 0
    for li in iface.TAP_READ_LAYERS:
        taps.record(SimpleNamespace(index=li), "attn", blk, R)
    n1 = mesh.num_program_cache_entries()
    assert (
        taps.written == 5 and n1 == n0 + 1
    ), "the 5 sharded-source taps are ONE copy program (addresses are runtime args)"
    for _ in range(3):
        for li in iface.TAP_READ_LAYERS:
            taps.record(SimpleNamespace(index=li), "attn", blk, R)
    assert mesh.num_program_cache_entries() == n1
    blk_d = up(mesh, ttnn.DRAM_MEMORY_CONFIG)  # a QSA / non-direct layer: the block is DRAM interleaved
    for li in iface.TAP_READ_LAYERS:
        taps.record(SimpleNamespace(index=li), "attn", blk_d, R)
    assert mesh.num_program_cache_entries() == n1 + 1
    assert [s.buffer_address() for s in taps.slots] == addr, "stable slot addresses"


def test_source_b_adds_the_mean_program_once(mesh):
    taps = hc_taps.Taps(mesh, "B")
    blk, R = up(mesh, ttnn.DRAM_MEMORY_CONFIG), up(mesh, ttnn.DRAM_MEMORY_CONFIG, (1, 4, ROWS, K))
    n0 = mesh.num_program_cache_entries()
    for li in iface.TAP_READ_LAYERS:
        taps.record(SimpleNamespace(index=li), "attn", blk, R)
    assert (
        taps.written == 5 and mesh.num_program_cache_entries() <= n0 + 2
    )  # mean + copy (the DRAM -> DRAM copy may already be cached)
