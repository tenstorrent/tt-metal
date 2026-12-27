# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read live Flash slabs through the same address table and UMD reader as the Blaze producer."""
import os
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import flash_stage_mesh
from models.demos.deepseek_v3_d_p.tests.test_kv_chunk_table import flash_stage_reader
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import FlashStage


@flash_stage_mesh
def test_gdp_export(mesh_device, device_params):
    mesh = mesh_device
    cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
    stage = FlashStage.build(cfg, int(os.environ["M5_RANK"]), forward_chunks=1, users=2)
    state = stage.allocate_caches(mesh)
    layout = stage.layout

    def upload(x, slab):
        # Shard the fixture by chip before uploading the native slab.
        host = ttnn.from_torch(
            x.transpose(1, 2).flatten(0, 1).flatten(1, 2).contiguous(),
            layout=slab.layout,
            dtype=slab.dtype,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(0, 1)),
        )
        ttnn.copy_host_to_device_tensor(host, slab)

    read = flash_stage_reader(mesh, stage, state, cfg)
    # Native convolution order groups Q, K0..K2 and V0..V2 across stored heads.
    order = [
        base + lane * width + j
        for lane in range(3)
        for base, width in ((0, 2), (6, 2), (12, 2), (18, 2), (24, 1), (27, 1), (30, 1))
        for j in range(width)
    ]
    slabs = state.kda_states
    recurrent = torch.zeros(4, 4, *slabs.recurrent.shape)
    recurrent[..., 64:] = float("nan")  # a wrong stride must never pass a migration check
    taps = torch.zeros(4, 4, *slabs.convolution.shape, dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(193)
    expected = {}
    for layer, slot in [(0, 0), (19, 1), (19, 0), (0, 1), (0, 0)]:
        carry = torch.randn(40, 64, 128, generator=g)
        conv = torch.randn(28160, 3, generator=g).bfloat16()
        batch = slot * slabs.num_layers + layer
        heads = recurrent[:, :, batch]
        history = torch.zeros(4, 4, 33, 192, dtype=torch.bfloat16)
        # Start with the checkpoint's Q, three K and three V projections.
        by_head = torch.cat([x.reshape(40, -1, 3) for x in conv.split((5120, 15360, 7680))], dim=1)
        for head in range(40):
            r, c, j = layout.head_owner(head)
            heads[r, c, j, :, :64] = carry[head].T
            history[r, c, j * 11 : (j + 1) * 11] = by_head[head].reshape(11, 64, 3).transpose(1, 2).reshape(11, 192)
        taps[:, :, batch, order] = history
        expected[layer, slot] = carry, conv
    upload(recurrent, slabs.recurrent)
    upload(taps, slabs.convolution)
    ttnn.synchronize_device(mesh)
    for (layer, slot), (carry, conv) in expected.items():
        live = read(layout.gdp[layer], slot, 2560)
        torch.testing.assert_close(live["gdp_state"], carry, atol=0, rtol=0)
        torch.testing.assert_close(live["conv_state"], conv, atol=0, rtol=0)
        print("Flash live GDP records", layout.gdp[layer], slot, 80, 440, flush=True)


@flash_stage_mesh
def test_dsa_export(mesh_device, device_params, request):
    """Load the final DSA layer and check both caches at the same live cut."""
    from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device

    mesh = mesh_device
    cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
    stage = FlashStage.build(cfg, int(os.environ["M5_RANK"]), forward_chunks=1, users=2)
    layer = stage.layout.dsa[-1]
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference

    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=(layer,))
    request.addfinalizer(ref.ckpt.close)
    state = stage.allocate_caches(mesh)
    att = stage.direct_mqa(mesh, cfg, ref.w[layer], layer)
    request.addfinalizer(att.release_sparse_mla_overlap_manager)
    read = flash_stage_reader(mesh, stage, state, cfg)
    generator = torch.Generator().manual_seed(45)
    saved = {}
    refs = [ref.new_state(5120) for _ in range(2)]
    for slot, start, length in ((1, 0, 2560), (0, 0, 672), (0, 672, 2560), (1, 2560, 641), (0, 0, 1)):
        x = torch.randn(2560, 5632, generator=generator, dtype=torch.bfloat16)
        order = rotate_chunk_tokens(list(range(2560)), start, 4)
        device_x = chunk_to_device(mesh, x[order][None, None], (2, 3))
        end = start + length
        output = att(device_x, state, slot=slot, start=start, end=end)
        ctx = ref.chunk_context(layer, start, length, refs[slot])
        ids = ref.component(layer, "indexer")(ctx, x[:length].float())
        ref.component(layer, "attention")(ctx, x[:length].float(), ids)
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(output)
        current = read(layer, slot, end)
        expected = ref.state_tensors(refs[slot], layer, end)
        assert current.keys() == expected.keys()
        for k, t in current.items():
            error = (t.float() - expected[k]).norm() / expected[k].norm()
            print("Flash live DSA", layer, slot, start, length, k, error.item(), flush=True)
            assert torch.isfinite(t).all() and error < 0.10
        if 1 - slot in saved:
            other_len, other = saved[1 - slot]
            for k, t in read(layer, 1 - slot, other_len).items():
                assert torch.equal(t, other[k])
        saved[slot] = (end, current)


@flash_stage_mesh
@pytest.mark.parametrize("forward_chunks", [1, 4])
def test_state_only(mesh_device, device_params, forward_chunks):
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.migration import migration_stages

    cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
    stage = FlashStage.build(
        cfg, int(os.environ["M5_RANK"]), forward_chunks=forward_chunks, users=FlashConfig.MAX_USERS
    )
    batches = FlashConfig.MAX_USERS * 20

    def usage():
        ttnn.synchronize_device(mesh_device)
        return ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank

    before = usage()
    state = stage.allocate_caches(mesh_device)
    allocated = usage() - before
    caches = (state.kvpe.storage, state.index)
    assert [t.dtype for t in caches] == [ttnn.fp8_e4m3, ttnn.bfloat8_b]
    assert [t.layout for t in caches] == [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT]
    assert [tuple(t.shape) for t in caches] == [(stage.token_slots() * 6, 1, 66560, w) for w in (656, 128)]
    rec, conv = state.kda_states.recurrent, state.kda_states.convolution
    assert tuple(rec.shape) == (batches, 3, 128, 128) and rec.dtype == ttnn.float32
    assert tuple(conv.shape) == (batches, 33, 192) and conv.dtype == ttnn.bfloat16
    allocations = (*caches, rec, conv)
    addresses = {t.buffer_address() for t in allocations}
    assert len(addresses) == len(allocations)
    assert [t.buffer_aligned_page_size() for t in allocations] == [704, 1088, 4096, 384]
    slabs = migration_stages(stage, state)
    assert [s.count for s in slabs] == [6, 6, 20, 20]
    model = sum(
        stage.layout.slab_bank_bytes(cid, slab.count, token_slots=stage.token_slots()) for cid, slab in enumerate(slabs)
    )
    print(
        f"Flash state F{forward_chunks} slot_count={stage.layout.slots} bank_bytes={allocated} estimated={model} addresses={sorted(addresses)}",
        flush=True,
    )
    # Per-buffer bank allocation granularity may round up the final pages.
    assert model <= allocated < model + (64 << 10)
    assert {s.base_addr for s in slabs} == addresses
