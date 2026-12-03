# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``kv_store/device.py`` ``zero_fill`` on the 8x4 mesh: what it costs to make a pool finite when it is built.

    test_zero_fill   a small pool of each kind (2 frames) is filled and read back from every chip: every byte zero;
                     then a pool of the SERVING size (HY4_ZF_FRAMES latent frames of HY4_ZF_LAYERS layer slots, and
                     the key store of 8 slots of HY4_ZF_POSITIONS positions x HY4_ZF_FULL full-indexer layers) is
                     allocated and filled: seconds and GB a chip a second, logged. Nothing else is on the device.

Mock Galaxy (HY4_MOCK=1): the programs are compiled, nothing runs. Lines start with HY4_ZF."""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.kv_store import device as dv
from models.experimental.hy4_preview.fused.kv_store import frames as fr
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
FRAMES = int(os.environ.get("HY4_ZF_FRAMES", "379"))
LAYERS = int(os.environ.get("HY4_ZF_LAYERS", "79"))  # (78 layers and the drafter's)
FULL = int(os.environ.get("HY4_ZF_FULL", str(fr.INDEX.layers)))
POSITIONS = int(os.environ.get("HY4_ZF_POSITIONS", "786432"))

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device", [(dict(pb.device_params()), (8, 4))], indirect=True, ids=["8x4"]
)


def kinds():
    lat = fr.Kind("latent", LAYERS, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
    return lat, fr.Kind("index", FULL, fr.INDEX.width, fr.INDEX.shard_bytes, 0)


@galaxy
@pytest.mark.timeout(0)
def test_zero_fill(mesh_device):
    mesh = mesh_device
    lat, idx = kinds()
    whole = ttnn.ConcatMeshToTensor(mesh, dim=0)
    # small, read back: raw DRAM before the fill (logged), zeros after it
    for kind in (lat, idx):
        store = fr.Store(kind, 2, 1)
        t = dv.allocate(mesh, store.geometry, store.slots)
        ttnn.synchronize_device(mesh)
        if not MOCK:
            before = ttnn.to_torch(t, mesh_composer=whole).contiguous()
            before = before.view(torch.uint8) if kind.row_stride else before.float()
            was = int((before != 0).sum())
        dv.zero_fill(t)
        ttnn.synchronize_device(mesh)
        if not MOCK:
            after = ttnn.to_torch(t, mesh_composer=whole).contiguous()
            after = after.view(torch.uint8) if kind.row_stride else after.float()
            left = int((after != 0).sum())
            logger.info(
                f"HY4_ZF {kind.name} pool of 2 frames x {kind.layers} layer slots on 32 chips: {was} of {before.numel()} "
                f"values not zero as allocated, {left} after the fill"
            )
            assert left == 0, f"{kind.name}: {left} values are not zero after the fill"
        t.deallocate(True)
    # the serving size, timed
    stores = (fr.Store(lat, FRAMES, 1), fr.Store(idx, 8, POSITIONS // fr.FRAME_TOKENS))
    total_s, total_b = 0.0, 0
    for store in stores:
        t = dv.allocate(mesh, store.geometry, store.slots)
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        dv.zero_fill(t)
        ttnn.synchronize_device(mesh)
        s = time.perf_counter() - t0
        t1 = time.perf_counter()
        dv.zero_fill(t)  # (again: the program is compiled and cached now)
        ttnn.synchronize_device(mesh)
        s2 = time.perf_counter() - t1
        total_s, total_b = total_s + s, total_b + store.bytes_per_chip()
        logger.info(
            f"HY4_ZF {store.kind.name} store {store.slots} x {store.cap} frames x {store.kind.layers} layer slots, "
            f"{store.bytes_per_chip() / 2**20:.0f} MiB a chip on 32 chips: filled in {s:.2f} s the first time (with the "
            f"program's compile), {s2:.2f} s again ({store.bytes_per_chip() / 2**30 / max(s2, 1e-9):.1f} GiB a chip a second)"
        )
        t.deallocate(True)
    logger.info(
        f"HY4_ZF the pool of a serving model ({FRAMES} latent frames and the key store, {total_b / 2**20:.0f} MiB a chip): "
        f"{total_s:.1f} s of the build"
    )
