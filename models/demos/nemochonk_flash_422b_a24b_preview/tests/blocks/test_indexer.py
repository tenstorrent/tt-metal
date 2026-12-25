# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

import ttnn
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache, striped_cache_to_host
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.indexer import FlashIndexer


@stage_mesh
def test_flash_indexer(mesh_device, device_params, monkeypatch):
    mesh = mesh_device
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[3]
    )
    idx = FlashIndexer.from_layer(mesh, ref.cfg, ref.w[3], layer_idx=3, first_layer_idx=3, layer_num=1, seq_len=5120)
    assert idx._idx_wq_b.dtype == idx._idx_wk.dtype == ttnn.bfloat16
    # Zero query heads give the same top-k, so the CPU check alone cannot
    # detect a regression to scoring the 24 padding columns on every key.
    observed = []
    score = ttnn.experimental.ring_indexer_score_dsa

    def check_score(q, k, gates, *args, **kwargs):
        assert tuple(q.shape) == (1, 8, 160, 128)
        assert tuple(gates.shape) == (1, 1, 160, 8)
        assert gates.dtype == ttnn.bfloat16 and k.dtype == ttnn.bfloat8_b
        observed.append(q.dtype)
        return score(q, k, gates, *args, **kwargs)

    monkeypatch.setattr(ttnn.experimental, "ring_indexer_score_dsa", check_score)
    cache_args = dict(
        kvpe_cache_head_dim=128,
        mesh_device=mesh,
        seq_len=5120,
        mesh_shape=list(mesh.shape),
        sp_axis=0,
        tp_axis=1,
        num_kvpe_cache_layers=1,
        dtype=ttnn.bfloat8_b,
    )
    cache = init_kvpe_cache(**cache_args)
    gathered = init_kvpe_cache(**cache_args)
    state = ref.new_state(5120)
    assert cache.dtype == ttnn.bfloat8_b
    g = torch.Generator().manual_seed(704)
    for start in [0, 2560]:
        x = torch.randn(2560, 5632, dtype=torch.bfloat16, generator=g)
        dev = ttnn.from_torch(
            x.view(1, 1, 2560, -1),
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3)),
        )
        out = idx.forward(dev, None, 640, start_pos=start, index_kv_cache=cache, actual_end=start + 2560)
        assert out.dtype == ttnn.uint32
        # The K3.1 column scatter reduces in a different order from the
        # direct row scatter. Check every 128-wide key after BFP8_B storage.
        with monkeypatch.context() as baseline:
            baseline.setattr(idx, "_sequence_sharded_keys", False)
            idx.write_k(dev, 640, start, index_kbuf=gathered, actual_end=start + 2560)
        direct, previous = (striped_cache_to_host(t, mesh, sp_axis=0).float() for t in (cache, gathered))
        rows = previous.norm(dim=-1)
        assert int((rows > 0).sum()) == start + 2560
        assert torch.equal(direct[rows == 0], previous[rows == 0])
        relative = (direct - previous).norm(dim=-1) / rows.clamp_min(1e-12)
        assert relative.max() <= 0.10
        assert torch.corrcoef(torch.stack([direct.flatten(), previous.flatten()]))[0, 1] >= 0.99
        got = (
            ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1)))
            .reshape(2560, -1)
            .int()
        )
        ctx = ref.chunk_context(3, start, 2560, state)
        expected = ref.component(3, "indexer")(ctx, x.float())
        mask = torch.zeros(2560, 5121, dtype=torch.bool)
        mask.scatter_(1, expected.long().clamp_min(-1) + 1, True)
        mask[:, 0] = False
        valid = got >= 0
        assert (valid.sum(1) == (expected >= 0).sum(1)).all()
        assert (got <= torch.arange(start, start + 2560)[:, None]).all()
        ordered = got.sort(1).values
        assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
        overlap = mask.gather(1, got.long() + 1).sum(1) / valid.sum(1)
        sparse = overlap[torch.arange(start, start + 2560) >= 2048]
        print("Indexer", start, float(sparse.mean()), float(sparse.min()))
        assert sparse.mean() >= 0.95 and sparse.min() >= 0.925
    assert observed == [ttnn.bfloat16, ttnn.bfloat16]
