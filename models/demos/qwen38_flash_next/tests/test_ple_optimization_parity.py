# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TEN-51: Legacy versus tiled PLE convolution parity on Galaxy."""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, per_device
from models.demos.qwen38_flash_next.tt.ple import PLEConfig, Qwen38PLE


def make_models(mesh):
    config = ref.text_config()
    cfg = PLEConfig.from_args(config)

    hf = ref.ple(config, seed=17, lightweight=True)
    weights = ref.state_dict(hf)

    legacy = Qwen38PLE(mesh, cfg, weights, use_tiled_conv=False)
    optimized = Qwen38PLE(mesh, cfg, weights, use_tiled_conv=True)
    return cfg, legacy, optimized


def distribute(mesh, x):
    return ttnn.from_torch(
        x.contiguous(),
        device=mesh,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(
            mesh,
            dims=(0, None),
            mesh_shape=tuple(mesh.shape),
        ),
    )


def inputs(mesh, cfg, n, seed):
    g = torch.Generator().manual_seed(seed)
    dp = mesh.shape[0]

    h = torch.randn(dp, 1, n, cfg.channels, generator=g).to(torch.bfloat16)

    e = torch.randn(dp, 1, n, cfg.embed_dim, generator=g).to(torch.bfloat16)

    return distribute(mesh, h), distribute(mesh, e)


def assert_parity(mesh, a, b, name):
    aa = per_device(mesh, a)
    bb = per_device(mesh, b)

    dp, tp = mesh.shape

    for row in range(dp):
        for col in range(tp):
            torch.testing.assert_close(
                aa[row, col].float(),
                bb[row, col].float(),
                rtol=0.02,
                atol=0.02,
                msg=f"{name}: DP row={row}, TP col={col}",
            )


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("prefill_len", [16, 32, 64])
def test_ple_optimization_parity(mesh_device, prefill_len):
    cfg, legacy, optimized = make_models(mesh_device)

    h, e = inputs(mesh_device, cfg, prefill_len, 100 + prefill_len)

    out_old, hist_old = legacy.forward(h, e)
    out_new, hist_new = optimized.forward(h, e)

    assert_parity(mesh_device, out_old, out_new, "prefill output")
    assert_parity(mesh_device, hist_old, hist_new, "prefill history")

    ttnn.deallocate(out_old)
    ttnn.deallocate(out_new)
    ttnn.deallocate(h)
    ttnn.deallocate(e)

    for step in range(4):
        h, e = inputs(mesh_device, cfg, 1, 200 + step)

        out_old, next_old = legacy.forward(h, e, history=hist_old)
        out_new, next_new = optimized.forward(h, e, history=hist_new)

        assert_parity(mesh_device, out_old, out_new, f"decode {step} output")
        assert_parity(mesh_device, next_old, next_new, f"decode {step} history")

        ttnn.deallocate(out_old)
        ttnn.deallocate(out_new)
        ttnn.deallocate(h)
        ttnn.deallocate(e)

        ttnn.deallocate(hist_old)
        ttnn.deallocate(hist_new)

        hist_old = next_old
        hist_new = next_new

    ttnn.deallocate(hist_old)
    ttnn.deallocate(hist_new)
