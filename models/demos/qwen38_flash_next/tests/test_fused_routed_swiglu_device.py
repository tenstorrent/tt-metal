import pytest
import torch

import ttnn
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu


@pytest.mark.parametrize("m", [256, 1024])
def test_fused_routed_swiglu_fused_kernel_parity(device, m):
    torch.manual_seed(90)

    hidden = 2560
    inter = 640
    epd = 16
    width = inter * epd

    x = torch.randn(1, 1, m, hidden, dtype=torch.bfloat16)
    gate = torch.randn(1, 1, hidden, width, dtype=torch.bfloat16)
    up = torch.randn(1, 1, hidden, width, dtype=torch.bfloat16)

    combined = torch.cat(
        [
            gate.reshape(hidden, width),
            up.reshape(hidden, width),
        ],
        dim=-1,
    )

    packed = prepare_for_fused_swiglu(
        combined,
        ndev=1,
        gate_is_first=True,
    ).reshape(1, 1, hidden, 2 * width)

    def to_device(tensor, dtype):
        return ttnn.from_torch(
            tensor,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            dtype=dtype,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    x_tt = to_device(x, ttnn.bfloat16)
    gate_tt = to_device(gate, ttnn.bfloat8_b)
    up_tt = to_device(up, ttnn.bfloat8_b)
    fused_tt = to_device(packed, ttnn.bfloat8_b)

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

    # Use float64 to avoid numerical errors in PCC accumulation.
    expected = ttnn.to_torch(reference).double().flatten()
    actual = ttnn.to_torch(fused).double().flatten()

    assert torch.isfinite(expected).all()
    assert torch.isfinite(actual).all()

    max_abs_error = (expected - actual).abs().max().item()

    expected_centered = expected - expected.mean()
    actual_centered = actual - actual.mean()

    denominator = torch.linalg.vector_norm(expected_centered) * torch.linalg.vector_norm(actual_centered)

    assert denominator.item() > 0, "PCC denominator is zero"

    pcc = (
        torch.dot(
            expected_centered,
            actual_centered,
        )
        / denominator
    )

    print(f"m={m}: " f"PCC={pcc.item():.8f}, " f"max_abs_error={max_abs_error:.6f}")

    assert torch.isfinite(pcc)
    assert -1.00000001 <= pcc.item() <= 1.00000001
    assert pcc.item() >= 0.9995
    difference = actual - expected

    relative_l2 = (torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(expected).clamp_min(1e-12)).item()

    rmse = torch.sqrt(torch.mean(difference.square())).item()
    reference_rms = torch.sqrt(torch.mean(expected.square())).item()
    normalized_rmse = rmse / max(reference_rms, 1e-12)

    print(f"m={m}: " f"relative_l2={relative_l2:.8f}, " f"normalized_rmse={normalized_rmse:.8f}")

    assert relative_l2 < 0.02

    for tensor in (
        fused,
        reference,
        gate_out,
        up_out,
        x_tt,
        gate_tt,
        up_tt,
        fused_tt,
    ):
        ttnn.deallocate(tensor)
