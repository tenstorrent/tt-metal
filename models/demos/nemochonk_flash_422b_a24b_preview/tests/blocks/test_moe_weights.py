# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Real MXFP4 W1/W2. Compare the device gather with direct host packing."""

import os
import time

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import (
    flat_face_map,
    flat_weights_module,
    gather,
    gather_batches,
)
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.reference.weights import Checkpoint, RoutedExperts
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.adapter import FlashAdapter
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache


@stage_mesh
def test_flash_gather(mesh_device, device_params):
    mesh = mesh_device
    fw = flat_weights_module()
    ckpt = Checkpoint(os.environ["M5_CHECKPOINT"])
    ex = RoutedExperts(ckpt, "layers.5", 512, torch.bfloat16, False)
    w = [tuple(ex.weight(i, k).T.contiguous() for k in ("w1", "w2")) for i in (0, 511)]
    layout = fw.moe_block_utils.flat_routed_expert_plan(
        mesh, 1536, 7168, len(w), 512, 2560, weights_bf8=False, pin=1, layout=fw.flat_layout(relu2_softcap=True)
    ).as_dict()
    assert layout["nongated"]
    srcs = [
        ttnn.from_torch(
            a.reshape(1, 1, *a.shape),
            dtype=ttnn.bfloat4_b,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        for pair in w
        for a in pair
    ]
    fm = flat_face_map(1536, 7168, len(w), layout)
    for name, regs in zip(("w_gu", "w_d"), fw.flat_weight_regions(w, layout), strict=True):
        expected = fw.bank_sharded([regs], 8, ttnn.bfloat4_b, mesh, replicate=True)
        dst = fw.uninitialized_bank_sharded(len(regs), regs[0].shape[0], 8, ttnn.bfloat4_b, mesh)
        for first, end, maps in gather_batches({name: fm[name]}, 48 * 224, len(w), 1, nongated=True):
            rows, local = maps[name]
            gather(mesh, srcs[2 * first : 2 * end], local, dst, pages=rows)
        want = ttnn.to_torch(ttnn.get_device_tensors(expected)[0])
        for chip in ttnn.get_device_tensors(dst):
            assert torch.equal(ttnn.to_torch(chip), want)
        ttnn.deallocate(dst)
        ttnn.deallocate(expected)


@stage_mesh
def test_routed_source_cache(mesh_device, device_params, monkeypatch, tmp_path):
    """A warm source hit bypasses dequantization and returns identical owner bytes."""
    monkeypatch.setenv("PREFILL_TTNN_CACHE", str(tmp_path))
    mesh = mesh_device
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[5]
    )
    root = FlashAdapter().weight_cache_path((4, 4))
    folder = claim_routed_cache(root, ref.ckpt, mesh.arch())
    op = FlashMoE(mesh, 5, ref.w[5], cache_path=folder)

    def read():
        t = time.perf_counter()
        y = op._host_sources([0], nongated=True)
        ttnn.synchronize_device(mesh)
        print("Flash cache time", time.perf_counter() - t, flush=True)
        return [ttnn.to_torch(x).clone() for s in y for x in ttnn.get_device_tensors(s)]

    def reject(*args):
        raise AssertionError("unexpected host preprocessing")

    x = read()
    with monkeypatch.context() as mp:
        mp.setattr(ref.w[5]["experts"], "weight", reject)
        y = read()
    op.cache = None
    z = read()
    for a, b, c in zip(x, y, z, strict=True):
        assert torch.equal(a, b) and torch.equal(a, c)
    ref.ckpt.close()
