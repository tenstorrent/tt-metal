"""Lab: the shared expert's output RMSNorm at the tail's input shape ([rows, 8192] bf16 TILE, DRAM) - candidates timed on
one chip: composite (square / mean / rsqrt / mul / mul), rms_norm_pre_all_gather + rms_norm_post_all_gather."""
import os
import pytest
import torch
import ttnn
from models.common.utility_functions import comp_pcc


@pytest.mark.parametrize("rows", [160, 320])
@pytest.mark.parametrize("variant", ["pre_post", "composite"])
def test_norm(device, rows, variant):
    H = 8192
    x = torch.randn(1, 1, rows, H)
    g = 1 + 0.5 * torch.randn(H)
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    g_t = ttnn.from_torch(g.reshape(1, 1, 1, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    g_rm = ttnn.from_torch(g.reshape(1, 1, H // 32, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ck = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    for _ in range(6):
        if variant == "pre_post":
            st = ttnn.rms_norm_pre_all_gather(tx, compute_kernel_config=ck, dtype=ttnn.bfloat16)
            y = ttnn.rms_norm_post_all_gather(tx, st, epsilon=1e-6, weight=g_rm, compute_kernel_config=ck)
        else:
            ms = ttnn.mean(ttnn.multiply(tx, tx), dim=-1, keepdim=True)
            y = ttnn.multiply(ttnn.multiply(tx, ttnn.rsqrt(ttnn.add(ms, 1e-6))), g_t)
        ttnn.synchronize_device(device)
    ok, pcc = comp_pcc(ref, ttnn.to_torch(y).float(), 0.999)
    print(f"E6N {variant} rows {rows}: pcc {pcc}")
    assert ok
