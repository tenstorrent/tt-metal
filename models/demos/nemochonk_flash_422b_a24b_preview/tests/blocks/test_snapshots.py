# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read live Flash slabs through the same address table and UMD reader as the Blaze producer."""
import os
from pathlib import Path

import torch

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layer_state import live_table
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import FlashStage


@stage_mesh
def test_gdp_export(mesh_device, device_params):
    mesh = mesh_device
    cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
    stage = FlashStage.build(cfg, int(os.environ["M5_RANK"]), forward_chunks=1, users=2)
    state = StageState.allocate(mesh, stage)
    layout = stage.layout

    def upload(x, dtype, storage):
        return ttnn.from_torch(
            x,
            layout=storage,
            dtype=dtype,
            device=mesh,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(0, 1)),
        )

    read = live_table(mesh, stage, state, cfg)
    # Compute order groups Q, K0..K2 and V0..V2 before the owner gathers each head's pages.
    order = [
        base + lane * width + j
        for lane in range(3)
        for base, width in ((0, 2), (6, 2), (12, 2), (18, 2), (24, 1), (27, 1), (30, 1))
        for j in range(width)
    ]
    g = torch.Generator().manual_seed(193)
    expected = {}
    for layer, slot in [(0, 0), (19, 1), (19, 0), (0, 1), (0, 0)]:
        carry = torch.randn(40, 64, 128, generator=g)
        conv = torch.randn(28160, 3, generator=g).bfloat16()
        heads = torch.zeros(4, 4, 3, 128, 64)
        history = torch.zeros(4, 4, 33, 192, dtype=torch.bfloat16)
        # Start with the checkpoint's Q, three K and three V projections.
        by_head = torch.cat([x.reshape(40, -1, 3) for x in conv.split((5120, 15360, 7680))], dim=1)
        for head in range(40):
            r, c, j = layout.head_owner(head)
            heads[r, c, j] = carry[head].T
            history[r, c, j * 11 : (j + 1) * 11] = by_head[head].reshape(11, 64, 3).transpose(1, 2).reshape(11, 192)
        src = upload(heads.reshape(4, 4, 384, 64), ttnn.float32, ttnn.TILE_LAYOUT)
        taps = history[:, :, torch.tensor(order).argsort()].contiguous()
        state.gdp.publish_taps(
            layer,
            slot,
            ttnn.reshape(src, (1, 3, 128, 64)),
            ttnn.reshape(upload(taps, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), (1, 33, 192)),
        )
        expected[layer, slot] = carry, conv
    ttnn.synchronize_device(mesh)
    for (layer, slot), (carry, conv) in expected.items():
        live = read(layout.gdp[layer], slot, 2560)
        torch.testing.assert_close(live["gdp_state"], carry, atol=0, rtol=0)
        torch.testing.assert_close(live["conv_state"], conv, atol=0, rtol=0)
        print("Flash live GDP records", layout.gdp[layer], slot, 80, 440, flush=True)


@stage_mesh
def test_dsa_export(mesh_device, device_params, request):
    """Load the final DSA layer and check both caches at the same live cut."""
    from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.dsa_attention import FlashDsa

    mesh = mesh_device
    cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
    stage = FlashStage.build(cfg, int(os.environ["M5_RANK"]), forward_chunks=1, users=2)
    layer = stage.layout.dsa[-1]
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[layer])
    request.addfinalizer(ref.ckpt.close)
    state = StageState.allocate(mesh, stage)
    att = FlashDsa(
        mesh,
        cfg,
        ref.w[layer],
        layer_idx=layer,
        first_layer_idx=stage.layout.layers[0],
        layer_num=len(stage.layout.layers),
        seq_len=stage.layout.padded_extent,
        slots=2,
    )
    request.addfinalizer(att.release_sparse_mla_overlap_manager)
    read = live_table(mesh, stage, state, cfg)
    generator = torch.Generator().manual_seed(45)
    saved = {}
    refs = [ref.new_state(5120) for _ in range(2)]
    for slot, start, length in ((1, 0, 2560), (0, 0, 672), (0, 672, 2560), (1, 2560, 641), (0, 0, 1)):
        x = torch.randn(2560, 5632, generator=generator, dtype=torch.bfloat16)
        order = rotate_chunk_tokens(list(range(2560)), start, 4)
        device_x = ttnn.from_torch(
            x[order][None, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
        )
        end = start + length
        output = att(device_x, state.dsa, slot=slot, start=start, end=end)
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
