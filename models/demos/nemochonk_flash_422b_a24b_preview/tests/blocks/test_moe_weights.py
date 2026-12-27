# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Real MXFP4 W1/W2. Compare the device gather with direct host packing."""

import os
import time

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.moe_block.test_flat_gather import check_device_gather
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import flat_face_map, flat_weights_module
from models.demos.nemochonk_flash_422b_a24b_preview.reference.weights import Checkpoint, RoutedExperts
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.adapter import FlashAdapter
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache


@stage_mesh
def test_flash_gather(mesh_device, device_params, request):
    mesh = mesh_device
    fw = flat_weights_module()
    ckpt = Checkpoint(os.environ["M5_CHECKPOINT"])
    request.addfinalizer(ckpt.close)
    ex = RoutedExperts(ckpt, "layers.5", 512, torch.bfloat16, False)
    w = [tuple(ex.weight(i, k).T.contiguous() for k in ("w1", "w2")) for i in (0, 511)]
    layout = fw.moe_block_utils.flat_routed_expert_plan(
        mesh, 1536, 7168, len(w), 512, 2560, weights_bf8=False, pin=1, layout=fw.flat_layout(relu2_softcap=True)
    ).as_dict()
    assert layout["nongated"]
    fm = flat_face_map(1536, 7168, len(w), layout)
    check_device_gather(mesh, layout, fm, w, per=1, all_chips=True)


@stage_mesh
def test_routed_source_cache(mesh_device, device_params, monkeypatch, tmp_path, layer_reference):
    """A warm source hit bypasses dequantization and returns identical owner bytes."""
    monkeypatch.setenv("PREFILL_TTNN_CACHE", str(tmp_path))
    mesh = mesh_device
    ref = layer_reference(5)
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
