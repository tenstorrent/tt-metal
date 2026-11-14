import pytest
import torch

import ttnn
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu


@pytest.mark.parametrize("m", [256, 1024])
def test_fused_routed_swiglu_fused_swiglu(device, m):
    torch.manual_seed(90)

    hidden = 2560
    inter = 640
    epd = 16
    width = inter * epd

    # Input and per-device packed expert weights.
    x = torch.randn(1, 1, m, hidden, dtype=torch.bfloat16)
    gate = torch.randn(1, 1, hidden, width, dtype=torch.bfloat16)
    up = torch.randn(1, 1, hidden, width, dtype=torch.bfloat16)

    combined = torch.cat(
        [gate.reshape(hidden, width), up.reshape(hidden, width)],
        dim=-1,
    )
    fused_host = prepare_for_fused_swiglu(combined, ndev=1, gate_is_first=True).reshape(1, 1, hidden, 2 * width)

    def to_device(t, dtype):
        return ttnn.from_torch(
            t,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            dtype=dtype,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    x_tt = to_device(x, ttnn.bfloat16)
    gate_tt = to_device(gate, ttnn.bfloat8_b)
    up_tt = to_device(up, ttnn.bfloat8_b)
    fused_tt = to_device(fused_host, ttnn.bfloat8_b)

    compute_cfg = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )

    gate_out = ttnn.matmul(
        x_tt,
        gate_tt,
        compute_kernel_config=compute_cfg,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    up_out = ttnn.matmul(
        x_tt,
        up_tt,
        compute_kernel_config=compute_cfg,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    reference = ttnn.mul(
        gate_out,
        up_out,
        input_tensor_a_activations=[ttnn.UnaryOpType.SILU],
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    grid = device.compute_with_storage_grid_size()
    mm_cfg = ttnn.MinimalMatmulConfig(
        M_block_size=8,
        K_block_size=8,
        N_block_size=16,
        subblock_h=1,
        subblock_w=4,
        compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
    )

    fused = ttnn.experimental.minimal_matmul(
        input_tensor=x_tt,
        weight_tensor=fused_tt,
        config=mm_cfg,
        compute_kernel_config=compute_cfg,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
        fuse_swiglu=True,
    )

    assert tuple(fused.shape) == (1, 1, m, width)

    ref = ttnn.to_torch(reference).float()
    got = ttnn.to_torch(fused).float()

    a = ref.flatten()
    b = got.flatten()
    a = a - a.mean()
    b = b - b.mean()
    pcc = torch.dot(a, b) / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b))
    max_err = (ref - got).abs().max().item()

    print(f"fused routed SwiGLU m={m}: PCC={pcc.item():.8f}, " f"max_abs_error={max_err:.6f}")

    assert torch.isfinite(pcc)
    assert pcc.item() >= 0.9995

    for t in (
        fused,
        reference,
        gate_out,
        up_out,
        x_tt,
        gate_tt,
        up_tt,
        fused_tt,
    ):
        ttnn.deallocate(t)
