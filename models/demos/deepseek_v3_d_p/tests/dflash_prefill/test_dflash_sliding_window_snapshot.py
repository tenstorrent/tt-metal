# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Silicon tests for DFlash 2 MLA sliding-window ring write and Snapshot table export.

Exercises ``ttnn.experimental.deepseek_prefill.write_sliding_window_kv_cache`` (both scalar and
traceable 1-element tensor metadata forms) across:
  - short prompt (< 1024, non-32-aligned),
  - exact window (1024),
  - wrapped full chunks (2560 -> 5120) and short non-32-aligned tail (e.g. 2560 + 165, 99840 + 165),
  - bit-exact BFP8 preservation of older in-window rows sharing the partial boundary tile,
  - multi-slot / multi-layer isolation,
  - ``allocate_dflash_mla_sliding_window_kv_cache`` + ``populate_kv_chunk_address_table_dflash_snapshot``
    emitting a ``Snapshot`` config with ``max_sequence_length = 1024`` matching ``tt-blaze`` decode.
"""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.common.prefill.runners.migration import allgather_kv_stage_layout
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import kimi_k3_1_dflash2_mla_config
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    allocate_dflash_mla_sliding_window_kv_cache,
    populate_kv_chunk_address_table_dflash_snapshot,
)


pytestmark = [
    pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
    pytest.mark.parametrize(
        "mesh_device, device_params",
        [
            pytest.param(
                (4, 4),
                torus_x_device_params(fabric_payload_size=DeepSeekV3Config.FABRIC_PAYLOAD_SIZE),
                id="torus-x-4x4",
            )
        ],
        indirect=True,
    ),
]


def _meta_u32(val: int, mesh_device: ttnn.MeshDevice) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.tensor([[[[val]]]], dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _reference_ring_update(
    ref: torch.Tensor, chunk_bfp8: torch.Tensor, *, chunk_start: int, chunk_end: int, ring_size: int
) -> None:
    if chunk_end <= chunk_start:
        return
    tail_start = max(chunk_start, chunk_end - ring_size) if chunk_end > ring_size else chunk_start
    for pos in range(tail_start, chunk_end):
        ref[pos % ring_size] = chunk_bfp8[pos - chunk_start]


@pytest.mark.parametrize("use_metadata_tensors", [False, True], ids=["scalar", "tensor_meta"])
@pytest.mark.parametrize(
    "chunks",
    [
        # Short prompt (< 1024), non-32-aligned
        [(0, 165)],
        # Exact 1024
        [(0, 1024)],
        # Single chunk wrapping past 1024, non-32-aligned (tests double-hit on boundary tile!)
        [(0, 1029)],
        # Full 4x4 chunk (2560) + short non-32-aligned last chunk (165) -> 2725
        [(0, 2560), (2560, 2725)],
        # Multi-chunk wrapping multiple times, ending on non-32-aligned 100005
        [(97280, 99840), (99840, 100005)],
        # Resume within a chip's block, crossing the end of a slab or retaining older rows.
        [(0, 672), (672, 2901)],
        [(0, 1248), (1248, 1413)],
    ],
    ids=[
        "short_165",
        "exact_1024",
        "wrap_1029",
        "chunk2560_plus_165",
        "high_pos_100005",
        "resume_wrap",
        "resume_short",
    ],
)
def test_write_sliding_window_kv_cache_bit_exact(mesh_device, device_params, chunks, use_metadata_tensors):
    cfg = kimi_k3_1_dflash2_mla_config()
    ring_size = cfg.uniform_sliding_window
    assert ring_size == 1024
    num_users = 3
    num_layers = cfg.num_hidden_layers  # 5
    chunk_size = 2560
    width = cfg.latent_dim  # 576

    cache = allocate_dflash_mla_sliding_window_kv_cache(mesh_device, cfg, ring_size, num_users=num_users)
    target_slot = 1
    target_layer = 3

    torch.manual_seed(42)
    ref = torch.zeros(ring_size, width, dtype=torch.bfloat16)

    for step, (c_start, c_end) in enumerate(chunks):
        raw = torch.randn(1, 1, chunk_size, width, dtype=torch.bfloat16) * (0.5 + 0.1 * step)
        order = rotate_chunk_tokens(list(range(chunk_size)), c_start, 4)
        inp = ttnn.from_torch(
            raw[:, :, order, :],
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        # Round-trip input through BFP8 to get the exact quantized rows the kernel sees.
        inp_bfp8 = ttnn.to_torch(inp, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))[0, 0]
        inp_bfp8 = inp_bfp8[torch.argsort(torch.tensor(order))]
        _reference_ring_update(ref, inp_bfp8, chunk_start=c_start, chunk_end=c_end, ring_size=ring_size)

        if use_metadata_tensors:
            t_slot = _meta_u32(target_slot, mesh_device)
            t_start = _meta_u32(c_start, mesh_device)
            t_end = _meta_u32(c_end, mesh_device)
            ttnn.experimental.deepseek_prefill.write_sliding_window_kv_cache(
                cache, inp, t_slot, t_start, t_end, layer_idx=target_layer, num_layers=num_layers, sp_factor=4
            )
            ttnn.deallocate(t_slot)
            ttnn.deallocate(t_start)
            ttnn.deallocate(t_end)
        else:
            ttnn.experimental.deepseek_prefill.write_sliding_window_kv_cache(
                cache,
                inp,
                slot_idx=target_slot,
                layer_idx=target_layer,
                num_layers=num_layers,
                kv_actual_global=c_start,
                valid_global=c_end,
                sp_factor=4,
            )
        ttnn.deallocate(inp)

    # Read back cache from device 0 and verify every valid in-window row is BIT-EXACT!
    got_all = ttnn.to_torch(cache, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    # First chip holds [num_users * num_layers, 1, ring_size, width]
    chip0 = got_all[: num_users * num_layers, 0]
    got = chip0[target_slot * num_layers + target_layer]

    final_end = chunks[-1][1]
    if final_end >= ring_size:
        valid_rows = list(range(ring_size))
    else:
        valid_rows = list(range(final_end))

    max_diff = (got[valid_rows].float() - ref[valid_rows].float()).abs().max().item()
    assert max_diff == 0.0, f"expected bit-exact BFP8 match on {len(valid_rows)} rows, got max_diff={max_diff}"

    # Verify neighboring slots & layers were NOT touched (all zero).
    for s in range(num_users):
        for l in range(num_layers):
            if s == target_slot and l == target_layer:
                continue
            assert chip0[s * num_layers + l].abs().max().item() == 0.0, f"clobbered slot={s} layer={l}"

    # Verify Snapshot table export.
    layout = allgather_kv_stage_layout(
        mesh_device, int(cache.buffer_address()), tuple(mesh_device.shape), 93, num_layers
    )
    disagg = ttnn.experimental.disaggregation
    tcfg = disagg.KvChunkAddressTableConfig()
    tcfg.num_layers = 98
    tcfg.max_sequence_length = ring_size
    tcfg.num_slots = num_users
    tcfg.chunk_n_tokens = 32
    tcfg.chunk_size_bytes = (width // 32) * 1088
    tcfg.tensor_type = disagg.KvChunkTensorType.Snapshot
    table = disagg.KvChunkAddressTable({"dflash_latent": tcfg})
    populate_kv_chunk_address_table_dflash_snapshot(
        table,
        ring_size=ring_size,
        chunk_size_bytes=tcfg.chunk_size_bytes,
        num_users=num_users,
        config_id=table.config_id_of("dflash_latent"),
        stage_layout=layout,
    )
    pub = table.config(0)
    assert pub.tensor_type == disagg.KvChunkTensorType.Snapshot
    assert pub.max_sequence_length == 1024
    assert pub.num_slots == num_users
    assert pub.chunk_size_bytes == 19584
    loc0 = table.lookup(93, 0, 0, 0)
    loc31 = table.lookup(97, 992, num_users - 1, 0)
    assert loc0.size_bytes == 19584 and loc31.size_bytes == 19584
    assert loc0.device_group_index == loc31.device_group_index
    ttnn.deallocate(cache)


def test_ring_rejects_transposed_tiles_on_program_reuse(mesh_device, device_params, expect_error):
    def allocate(transposed):
        return ttnn.from_torch(
            torch.zeros(1, 1, 32, 576, dtype=torch.bfloat16),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            tile=ttnn.Tile([32, 32], transpose_tile=transposed),
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    cache, rows, transposed = allocate(False), allocate(False), allocate(True)

    def write(dst, src):
        ttnn.experimental.deepseek_prefill.write_sliding_window_kv_cache(
            dst, src, slot_idx=0, layer_idx=0, num_layers=1, kv_actual_global=0, valid_global=32
        )

    write(cache, rows)
    for dst, src in [(cache, transposed), (transposed, rows)]:
        with expect_error(RuntimeError, "standard 32x32"):
            write(dst, src)
