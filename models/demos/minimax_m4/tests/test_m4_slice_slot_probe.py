# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Probe (P12): does reading slot s's prefix from a [slots,1,rows,W] cache add a program per slot?

Scalar ttnn.slice vs the tensor-starts overload, on the two M4 cache formats (latent ROW_MAJOR bf16, index_k TILE
bfloat8_b). Logs program-cache growth and checks values."""

import pytest
import torch
from loguru import logger

import ttnn


def _cache(mesh, shape, dtype, layout):
    t = torch.randn(shape).bfloat16()
    return t, ttnn.from_torch(t, device=mesh, dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


@pytest.mark.m4_probe
@pytest.mark.parametrize("mesh_device", [(8, 1)], indirect=True)
def test_slice_slot_probe(mesh_device):
    m = mesh_device
    out = {}
    for name, (dtype, layout, w) in {
        "latent": (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, 256),
        "index_k": (ttnn.bfloat8_b, ttnn.TILE_LAYOUT, 128),
    }.items():
        ref, c = _cache(m, (4, 1, 256, w), dtype, layout)
        rows = 128
        # scalar starts
        n0 = m.num_program_cache_entries()
        for s in range(4):
            y = ttnn.slice(c, [s, 0, 0, 0], [s + 1, 1, rows, w])
        scalar = m.num_program_cache_entries() - n0
        # tensor starts
        n0 = m.num_program_cache_entries()
        err = None
        try:
            for s in range(4):
                st = ttnn.from_torch(
                    torch.tensor([s, 0, 0, 0], dtype=torch.int32),
                    device=m,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(m),
                )
                en = ttnn.from_torch(
                    torch.tensor([s + 1, 1, rows, w], dtype=torch.int32),
                    device=m,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(m),
                )
                y = ttnn.slice(c, st, en)
                got = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(m, dim=0))[:1].float()
                want = ref[s : s + 1, :, :rows].float()
                pcc = torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1].item()
                assert pcc > 0.99, f"{name} slot {s} pcc {pcc}"
        except Exception as e:  # noqa: BLE001 - probe: report, don't fail
            err = repr(e)[:300]
        tensor = m.num_program_cache_entries() - n0
        out[name] = (scalar, tensor, err)
        logger.info(
            f"[slice probe] {name}: scalar starts +{scalar} programs over 4 slots; "
            f"tensor starts +{tensor}; err={err}"
        )
    logger.info(f"[slice probe] RESULT {out}")
