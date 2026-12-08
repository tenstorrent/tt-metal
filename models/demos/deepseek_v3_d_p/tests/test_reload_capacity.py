# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Capacity probe (tt/runners/reload_capacity.py): does a 36-layer Mistral Large 4 rank fit one 4x4 tray half?

Host tests: the byte arithmetic and the layer-kind map. The device probe allocates, on a 4x4 tray half, the rank's
weights as stand-ins of the cached per-chip shapes (written beforehand by the host step,
``python -m models.demos.deepseek_v3_d_p.tt.runners.reload_capacity``, to ``$ML4_CAPACITY_SPECS``), the MoE block's
non-routed weights the cache does not hold, the rank's KV caches through GLM-5.3's DSA cache constructor (the one
the shared MLA adapter serves Mistral Large 4 with), and the largest layer-independent forward buffers, and logs the
DRAM view after each step. An out-of-memory error is the answer "does not fit"; otherwise the log gives the room
left.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from loguru import logger

from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.runners import reload_capacity as C


def test_shard_bytes_by_hand():
    # bf8: 1088 B a tile; bf4: 576 B a tile; bf16 TILE pads to whole tiles; ROW_MAJOR is the plain volume
    assert C.shard_bytes((64, 64), "DataType.BFLOAT8_B", "Layout.TILE") == 4 * 1088
    assert C.shard_bytes((1, 1, 6144, 6144), "DataType.BFLOAT4_B", "Layout.TILE") == 192 * 192 * 576
    assert C.shard_bytes((1, 1, 16, 32), "DataType.BFLOAT16", "Layout.TILE") == 1 * 2048
    assert C.shard_bytes((1, 1, 16, 32), "DataType.BFLOAT16", "Layout.ROW_MAJOR") == 16 * 32 * 2
    assert C.shard_bytes((3, 100), "DataType.UINT32", "Layout.ROW_MAJOR") == 1200


def test_ml4_layer_kinds_cover_the_model_from_the_cached_layers():
    cfg = mistral_large_4_hf_config()
    kinds = {C.layer_kind(cfg, l) for l in range(cfg.num_hidden_layers)}
    cached = {C.layer_kind(cfg, l): l for l in (0, 1, 3, 17, 35, 39)}
    # every layer is a cached kind or charged as a larger cached one (own indexer and KV branch)
    for kind in kinds - set(cached):
        assert C._upper_kind(kind, cached) in cached
    assert C.layer_kind(cfg, 0) == ("dense", "indexer", "kv", False)
    assert C.layer_kind(cfg, 39) == ("moe", "indexer", "no_kv", True)
    assert C.layer_kind(cfg, 3)[3] and not C.layer_kind(cfg, 1)[3]


# ----------------------------------------------------------------------------------------------------------------
# Device probe
# ----------------------------------------------------------------------------------------------------------------

CHUNK = 2560
SP, TP = 4, 4
ROWS_PER_CHIP = CHUNK // SP // TP  # query rows a chip scores in the indexer


def _forward_buffers(max_seq_len: int) -> dict:
    """Per-chip shapes of the largest layer-independent forward buffers of a 4x4 DSA + MoE stage at 2560-token
    chunks, from GLM-5.3's 4x4 accounting (q171.3.7 obs. 2, 4; same hidden size 6144): the MoE dispatch buffer
    (20,960 bf16 tokens), the routed-expert output (same rows, bf8), the DSA indexer score buffer (160 query rows x
    the window, bf16) and the SP-sharded RoPE tables."""
    import ttnn

    return {
        "moe_dispatch": ((1, 1, 20960, 6144), ttnn.bfloat16),
        "routed_out": ((1, 1, 20960, 6144), ttnn.bfloat8_b),
        "indexer_scores": ((1, 1, ROWS_PER_CHIP, max_seq_len), ttnn.bfloat16),
        "rope_cos_sin": ((2, 1, max_seq_len // SP, 64), ttnn.bfloat16),
    }


def _alloc(mesh, shape, dtype, layout=None):
    import ttnn

    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(shape)), dtype, layout or ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )


def _dtype(name):
    import ttnn

    return {
        "DataType.BFLOAT16": ttnn.bfloat16,
        "DataType.BFLOAT8_B": ttnn.bfloat8_b,
        "DataType.BFLOAT4_B": ttnn.bfloat4_b,
        "DataType.FLOAT32": ttnn.float32,
        "DataType.UINT32": ttnn.uint32,
    }[name]


def _layout(name):
    import ttnn

    return ttnn.TILE_LAYOUT if "TILE" in name else ttnn.ROW_MAJOR_LAYOUT


@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param((4, 4), marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"), id="4x4")],
    indirect=True,
)
@pytest.mark.parametrize("users", [1, 4], ids=["1user", "4users"])
@pytest.mark.parametrize("max_seq_len", [8192, 1064960], ids=["8k", "1m"])
@pytest.mark.parametrize("rank", [0, 1], ids=["rank0", "rank1"])
@pytest.mark.timeout(1200)
def test_ml4_36_layer_rank_allocation(mesh_device, rank, max_seq_len, users):
    import ttnn
    from models.common.utility_functions import is_blackhole
    from models.demos.common.prefill.adapter import PrefillRunParams
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
    from models.demos.deepseek_v3_d_p.tt.runners.reload_pipeline import dram_view

    if not is_blackhole():
        pytest.skip("Blackhole 4x4 tray half")
    specs_path = os.environ.get("ML4_CAPACITY_SPECS")
    if not specs_path:
        pytest.skip("set ML4_CAPACITY_SPECS to the host step's specs json")
    specs = C.read_specs(Path(specs_path))
    kinds = {tuple(json.loads(k)): v for k, v in specs.items() if k.startswith("[")}
    cfg = mistral_large_4_hf_config(max_seq=max_seq_len)
    first = 36 * rank
    layers = range(first, first + 36)
    out = {"rank": rank, "layers": [first, first + 36], "max_seq_len": max_seq_len, "users": users, "steps": []}

    def step(what):
        v = dram_view(mesh_device)
        out["steps"].append({"what": what, **v})
        logger.info(
            f"[capacity] {what}: allocated {v['allocated_per_bank'] / 2**20:.0f} MiB/bank, free "
            f"{v['free_per_bank'] / 2**20:.0f} MiB/bank, largest free {v['largest_free_per_bank'] / 2**20:.0f} MiB/bank "
            f"({v['num_banks']} banks of {v['total_per_bank'] / 2**20:.0f} MiB)"
        )

    held = []
    step("empty mesh")
    if rank == 0:
        for s in specs["globals"]:
            held.append(_alloc(mesh_device, s.shape, _dtype(s.dtype), _layout(s.layout)))
    for layer in layers:
        kind = C.layer_kind(cfg, layer)
        src = kind if kind in kinds else C._upper_kind(kind, kinds)
        for s in kinds[src]:
            held.append(_alloc(mesh_device, s.shape, _dtype(s.dtype), _layout(s.layout)))
        if kind[0] == "moe":
            # MoE block head weights read from the checkpoint, not cached: router [6144, 128] bf16 replicated and the
            # shared expert (gate, up, down; I = 6144) in bf8, charged TP-sharded only (an upper bound)
            held.append(_alloc(mesh_device, (6144, 128), ttnn.bfloat16))
            for shape in ((6144, 6144 // TP), (6144, 6144 // TP), (6144 // TP, 6144)):
                held.append(_alloc(mesh_device, shape, ttnn.bfloat8_b))
    step("weights")
    params = PrefillRunParams(
        mesh_shape=(SP, TP),
        num_layers=36,
        first_layer_idx=first,
        is_first_rank=rank == 0,
        is_last_rank=False,
        max_seq_len=max_seq_len,
        chunk_size=CHUNK,
        num_users=users,
        capacity_factor=8,
        num_links=2,
        gate_mode_name="GPT_DEVICE",
        kv_only_last_layer=False,
        weight_cache_path=None,
        tp_shard_kv=True,
        use_trace=True,
    )
    caches = GLM53Adapter().allocate_kv_cache(mesh_device=mesh_device, hf_config=cfg, params=params)
    step("kv caches")
    for name, (shape, dtype) in _forward_buffers(max_seq_len).items():
        held.append(_alloc(mesh_device, shape, dtype))
        step(f"+ {name}")
    log_dir = os.environ.get("ML4_CAPACITY_OUT")
    if log_dir:
        p = Path(log_dir) / f"capacity-rank{rank}-{max_seq_len}-{users}u.json"
        p.write_text(json.dumps(out, indent=1))
    del held, caches


@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param((4, 4), marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"), id="4x4")],
    indirect=True,
)
@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.timeout(1200)
def test_cached_layer_footprint_equals_stand_ins(mesh_device, layer):
    """The probe's stand-ins occupy what the real tensors do: a cached layer's tensorbins loaded onto the mesh take
    the same DRAM per bank as allocate_tensor_on_device of their per-chip specs."""
    import ttnn
    from models.common.utility_functions import is_blackhole
    from models.demos.deepseek_v3_d_p.tt.runners.reload_pipeline import dram_view

    if not is_blackhole():
        pytest.skip("Blackhole 4x4 tray half")
    cache = os.environ.get("ML4_CAPACITY_CACHE")
    if not cache:
        pytest.skip("set ML4_CAPACITY_CACHE to the Mistral Large 4 4x4 weight cache")
    specs = C.layer_specs(Path(cache), layer)
    base = dram_view(mesh_device)["allocated_per_bank"]
    real = [ttnn.load_tensor(p, device=mesh_device) for p in sorted(Path(cache).glob(f"layer_{layer}.*.tensorbin"))]
    real_bytes = dram_view(mesh_device)["allocated_per_bank"] - base
    del real
    base = dram_view(mesh_device)["allocated_per_bank"]
    stand = [_alloc(mesh_device, s.shape, _dtype(s.dtype), _layout(s.layout)) for s in specs]
    stand_bytes = dram_view(mesh_device)["allocated_per_bank"] - base
    del stand
    logger.info(
        f"[capacity] layer {layer}: real {real_bytes} B/bank, stand-ins {stand_bytes} B/bank, host count "
        f"{C.total_bytes(specs)} B/chip ({C.total_bytes(specs) / 8:.0f} B/bank over 8 banks)"
    )
    assert real_bytes == stand_bytes
