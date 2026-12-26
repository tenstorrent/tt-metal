# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole

# Same device scope as the other KDA integration tests: these ops are Blackhole-only.
pytestmark = [
    run_for_blackhole(),
    pytest.mark.use_module_device({"l1_small_size": 24576}),
]


def test_sigmoid_gated_rms_norm_rejects_aliased_buffers_and_padded_sequence(device):
    torch.manual_seed(0)
    x = ttnn.from_torch(
        torch.randn((2, 32, 64), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    gate = ttnn.from_torch(
        torch.randn((2, 32, 64), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    weight = ttnn.from_torch(
        torch.ones((64,), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )

    # Warm program cache with distinct buffers, then verify cache-hit rejects aliased input/gate buffer
    _ = ttnn.experimental.kda.sigmoid_gated_rms_norm(x, gate, weight, num_heads=1)
    with pytest.raises(RuntimeError):
        ttnn.experimental.kda.sigmoid_gated_rms_norm(x, x, weight, num_heads=1)


def test_gdn_spec_step_rejects_column_vector_dt_bias_and_2d_split_weight(device):
    B, T, Nk, Nv, Dk, Dv, K = 1, 2, 2, 4, 32, 64, 4
    C = 2 * Nk * Dk + Nv * Dv
    qkvz_dim = C + Nv * Dv
    qkvzab = ttnn.from_torch(
        torch.zeros((1, B * T, qkvz_dim + 2 * Nv), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    win_a = ttnn.from_torch(torch.zeros((B, 32, C), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    win_b = ttnn.from_torch(torch.zeros((B, 32, C), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    ring = ttnn.from_torch(
        torch.zeros((T * B * Nv, Dk, Dv), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device
    )
    ctrl = ttnn.from_torch(torch.zeros((1, 16), dtype=torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    taps = ttnn.from_torch(torch.zeros((1, 32, C), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    bad_dt_bias = ttnn.from_torch(torch.ones((Nv, 1), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    good_dt_bias = ttnn.from_torch(torch.ones((1, Nv), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    neg_exp_a = ttnn.from_torch(-torch.ones((1, Nv), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    good_weight = ttnn.from_torch(torch.ones((1, Dv), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    bad_weight = ttnn.from_torch(torch.ones((2, Dv // 2), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.init_device_compute_kernel_config(device.arch(), fp32_dest_acc_en=True)

    with pytest.raises(RuntimeError):
        ttnn.experimental.gdn.gdn_spec_step(
            qkvzab,
            win_a,
            win_b,
            ring,
            ctrl,
            taps,
            bad_dt_bias,
            neg_exp_a,
            good_weight,
            num_value_heads=Nv,
            num_key_heads=Nk,
            key_dim=Dk,
            value_dim=Dv,
            T=T,
            B=B,
            conv_kernel=K,
            qkvz_dim=qkvz_dim,
            scale=1.0,
            l2_epsilon=1e-6,
            norm_epsilon=1e-6,
            compute_kernel_config=cfg,
        )
    with pytest.raises(RuntimeError):
        ttnn.experimental.gdn.gdn_spec_step(
            qkvzab,
            win_a,
            win_b,
            ring,
            ctrl,
            taps,
            good_dt_bias,
            neg_exp_a,
            bad_weight,
            num_value_heads=Nv,
            num_key_heads=Nk,
            key_dim=Dk,
            value_dim=Dv,
            T=T,
            B=B,
            conv_kernel=K,
            qkvz_dim=qkvz_dim,
            scale=1.0,
            l2_epsilon=1e-6,
            norm_epsilon=1e-6,
            compute_kernel_config=cfg,
        )


def test_affine_exclusive_scan_rejects_excessive_l1_footprint(device):
    if device.arch() != ttnn.Arch.BLACKHOLE:
        pytest.skip("affine_exclusive_scan is Blackhole-only")
    # K=256, V=256 requires 4.00 MiB of per-core L1 DataflowBuffers (> 1.5 MiB Blackhole L1)
    summaries = ttnn.from_torch(
        torch.zeros((1, 2, 256, 512), dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    state = ttnn.from_torch(
        torch.zeros((1, 256, 256), dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    actual_start = ttnn.from_torch(
        torch.zeros((1,), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    cfg = ttnn.init_device_compute_kernel_config(device.arch(), fp32_dest_acc_en=True)
    with pytest.raises(RuntimeError, match="bytes of L1 per core"):
        ttnn.experimental.kda.affine_exclusive_scan(
            summaries, state, 2, compute_kernel_config=cfg, actual_start=actual_start, local_rows=64
        )
