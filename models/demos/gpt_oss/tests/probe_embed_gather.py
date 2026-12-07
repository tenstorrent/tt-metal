# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch probe: row gathers with ttnn.embedding (exactness, program-cache reuse across index data)."""
import torch
import ttnn
from loguru import logger

from models.demos.gpt_oss.demo.dflash_demo import parametrize_dflash_mesh


@parametrize_dflash_mesh()
def test_embed_gather(mesh_device, device_params):
    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    ndev = mesh_device.get_num_devices()
    for dt, W in ((ttnn.bfloat8_b, 2880), (ttnn.bfloat16, 2880), (ttnn.bfloat8_b, 720)):
        S = 4096
        xt = torch.randn(1, 1, S, W)
        x = ttnn.from_torch(xt, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep)
        ref_all = ttnn.to_torch(ttnn.get_device_tensors(ttnn.typecast(x, ttnn.bfloat16))[0]).float()[0, 0]
        counts = []
        for w0 in (0, 64, 1280, 2944):
            idx = torch.clamp(torch.arange(w0, w0 + 1088), max=S - 1).int()
            it = ttnn.from_torch(idx[None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device,
                                 mesh_mapper=rep)
            e = ttnn.embedding(it, x, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            e = ttnn.reshape(e, [1, 1, 1088, W])
            got = ttnn.to_torch(ttnn.get_device_tensors(e)[0]).float()[0, 0]
            diff = (got - ref_all[idx.long()]).abs().max().item()
            counts.append(mesh_device.num_program_cache_entries())
            logger.info(f"EMBED dt={dt} W={W} w0={w0} shape={list(e.shape)} maxdiff={diff}")
            e.deallocate(True)
            it.deallocate(True)
        logger.info(f"EMBED progcache {counts}")
    # masked, sharded indices + column-mask multiply
    S, W = 1024, 2880
    xt = torch.randn(1, 1, S, W)
    x = ttnn.from_torch(xt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep)
    idx = torch.randint(0, S, (ndev, 1, 1088)).int()
    msk = (torch.rand(ndev, 1, 1088, 1) > 0.5).float()
    it = ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device,
                         mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0))
    mt = ttnn.from_torch(msk, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                         mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0))
    logger.info(f"EMBED shard idx shape {list(it.shape)} mask {list(mt.shape)}")
    e = ttnn.reshape(ttnn.embedding(ttnn.reshape(it, [1, 1088]), x, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16),
                     [1, 1, 1088, W])
    m = ttnn.multiply(e, mt)
    ref_all = ttnn.to_torch(ttnn.get_device_tensors(ttnn.typecast(x, ttnn.bfloat16))[0]).float()[0, 0]
    for d, dv in enumerate(ttnn.get_device_tensors(m)):
        got = ttnn.to_torch(dv).float()[0, 0]
        ref = ref_all[idx[d, 0].long()] * msk[d, 0]
        logger.info(f"EMBED masked dev {d} maxdiff {(got - ref).abs().max().item()}")
