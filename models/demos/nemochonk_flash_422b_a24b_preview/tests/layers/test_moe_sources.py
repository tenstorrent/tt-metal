# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read back one real expert on every owner before and after caching a uniform conversion."""

import os
from tempfile import TemporaryDirectory

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import to_mesh_order
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_conversion import checkpoint_experts
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache


def _check(mesh, layer, weights, mode, folder):
    expected, correction = checkpoint_experts(weights, mode)
    down_rows = 7168 if mode == "full-both" else 0
    lanes = 2 + int(correction is not None) + int(bool(down_rows))
    local = 31
    for turn in ("cold", "warm", "partial"):
        moe = FlashMoE(mesh, layer, weights, routed_conversion=mode, cache_path=folder)
        if turn == "partial":
            missing = "up_proj" if correction is None else ("down_residual" if down_rows else "up_residual")
            (file,) = folder.rglob(f"layer_{layer}.local_{local}_{missing}_*.tensorbin")
            file.unlink()
        sources = moe._host_sources([local], nongated=True, down_rows=down_rows)
        try:
            assert len(sources) == lanes and len(list(folder.rglob("*.tensorbin"))) == lanes
            assert ("converted" in vars(moe._stream)) == (turn != "warm")
            if turn != "warm":
                batch, corrections = moe._stream.converted
                assert (
                    not batch.pairs
                    and not getattr(corrections, "delta", {})
                    and not getattr(corrections, "down_delta", {})
                )
            assert all(w.dtype == ttnn.bfloat4_b and w.layout == ttnn.TILE_LAYOUT for w in sources)
            owners = moe.checkpoint_ids.view(16, 32)[:, local].tolist()
            order = to_mesh_order(owners, mesh.shape, moe.options.sp_axis)
            parts = [ttnn.get_device_tensors(t) for t in sources]
            assert all(len(seq) == len(order) == 16 for seq in parts)
            for chip, expert in enumerate(order):
                up, down = (expected.weight(expert, key) for key in ("w1", "w2"))
                matrices = [up, down] if correction is None else [up, correction.delta[expert], down]
                if down_rows:
                    matrices.append(correction.down_delta[expert])
                for name, (shards, value) in enumerate(zip(parts, matrices, strict=True)):
                    actual = ttnn.to_torch(shards[chip]).float()
                    assert tuple(actual.shape) == (1, 1, *value.T.shape)
                    assert torch.equal(actual[0, 0], value.T), (turn, chip, expert, name)
            print(f"Flash sources mode={mode} layer={layer} {turn} owners=16 matrices={lanes * 16}", flush=True)
            del parts
        finally:
            for t in sources:
                ttnn.deallocate(t)
            ttnn.synchronize_device(mesh)


@stage_mesh
@pytest.mark.parametrize("mode", ("projected", "full-both", "half-w1"))
@pytest.mark.timeout(1200)
@torch.inference_mode()
def test_routed_tensorbins(mesh_device, device_params, tmp_path, mode):
    layer = (5, 38)[int(os.environ["M5_RANK"])]
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[layer]
    )
    try:
        # A private empty cache for this parameter. No serving tensorbin is modified.
        with TemporaryDirectory(dir=tmp_path) as tmp:
            folder = claim_routed_cache(tmp, ref.ckpt, mesh_device.arch())
            _check(mesh_device, layer, ref.w[layer], mode, folder)
    finally:
        ref.ckpt.close()
