# SPDX-License-Identifier: Apache-2.0
"""Single-Blackhole coverage for the *current* direct Top16 -> Top10 router.

The former cutoff/subtract/TopK refinement is not part of moe.py anymore.
"""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tt.moe import COMPUTE_SOFTMAX_FP32

E = 512
K = 10


def _make_logits(n, scale, scenario):
    g = torch.Generator().manual_seed(33 + n)
    logits = torch.randn((1, 1, n, E), generator=g, dtype=torch.float32) * scale
    if scenario == "separated":
        logits[..., :K] += 10.0 * scale
    elif scenario == "near_tie":
        # Nine clear winners; five close candidates compete for slot ten.
        logits = (-2.0 + 0.1 * torch.randn((1, 1, n, E), generator=g)) * scale
        logits[..., :9] = torch.linspace(3.0, 2.0, 9) * scale
        offsets = torch.tensor([0.0004, 0.0002, 0.0, -0.0002, -0.0004])
        logits[..., 9:14] = (1.0 + offsets) * scale
        top11 = torch.topk(logits, k=11, dim=-1)
        assert torch.all((top11.indices[..., 9:11] >= 9) & (top11.indices[..., 9:11] < 14))
        assert torch.all(top11.values[..., 9] - top11.values[..., 10] <= 0.001 * scale)
    elif scenario == "negative":
        logits = -logits.abs()
    else:
        raise ValueError(scenario)
    return logits


@pytest.mark.parametrize("n", [32, 128])
@pytest.mark.parametrize("scale", [1.0, 0.01, 0.0001])
@pytest.mark.parametrize("scenario", ["separated", "near_tie", "negative"])
def test_moe_router_multicore_k10_boundary_device(device, n, scale, scenario):
    """Run production TTNN ops on one device; verify FP32 scores and weights.

    BF16-equal logits can legitimately select different experts from FP32
    TopK, so exact index agreement is required only for strict boundaries.
    """
    host = _make_logits(n, scale, scenario)
    tensors = []

    def own(t):
        tensors.append(t)
        return t

    try:
        logits = own(ttnn.from_torch(host, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device))
        bf16 = own(ttnn.typecast(logits, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG))
        row_major = own(ttnn.to_layout(bf16, ttnn.ROW_MAJOR_LAYOUT))
        indices16 = own(ttnn.experimental.topk_large_indices(row_major, k=16))
        indices16_tiled = own(ttnn.to_layout(indices16, ttnn.TILE_LAYOUT))
        indices10 = own(ttnn.slice(indices16_tiled, [0, 0, 0, 0], [1, 1, n, K]))
        selected = own(ttnn.gather(logits, dim=-1, index=indices10))
        weights = own(ttnn.softmax(selected, dim=-1, numeric_stable=True, compute_kernel_config=COMPUTE_SOFTMAX_FP32))

        actual_ids = ttnn.to_torch(indices10).long()
        actual_scores = ttnn.to_torch(selected).float()
        actual_weights = ttnn.to_torch(weights).float()

        assert actual_ids.shape == (1, 1, n, K)
        assert actual_weights.shape == (1, 1, n, K)
        assert torch.all((actual_ids >= 0) & (actual_ids < E))
        assert torch.all(
            torch.sort(actual_ids, dim=-1).values[..., 1:] != torch.sort(actual_ids, dim=-1).values[..., :-1]
        )

        expected_scores = torch.gather(host, -1, actual_ids)
        torch.testing.assert_close(actual_scores, expected_scores, atol=1e-5 * scale, rtol=1e-5)
        expected_weights = torch.softmax(expected_scores, dim=-1)
        torch.testing.assert_close(actual_weights, expected_weights, atol=1e-2, rtol=1e-2)

        # Selection is BF16-based; permit only candidates within one BF16
        # quantization step of the FP32 TopK cutoff.
        reference = torch.topk(host, k=K, dim=-1)
        bf16_error = (host - host.to(torch.bfloat16).float()).abs().amax(dim=-1, keepdim=True)
        tolerance = 2.0 * bf16_error + 1e-6 * scale
        assert torch.all(expected_scores >= reference.values[..., -1:] - tolerance)

        # When the FP32 cutoff gap exceeds possible BF16 rounding errors,
        # selected expert sets must match the FP32 reference exactly.
        top11 = torch.topk(host, k=K + 1, dim=-1)
        strict = (top11.values[..., K - 1] - top11.values[..., K]) > (2 * bf16_error.squeeze(-1))
        ref_sorted = torch.sort(reference.indices, dim=-1).values
        got_sorted = torch.sort(actual_ids, dim=-1).values
        assert torch.all((ref_sorted == got_sorted).all(dim=-1) | ~strict)
        if scenario == "near_tie":
            assert torch.all((actual_ids[..., :9] >= 0) & (actual_ids[..., :9] < 9))
            assert torch.all((actual_ids[..., 9] >= 9) & (actual_ids[..., 9] < 14))
    finally:
        for tensor in reversed(tensors):
            ttnn.deallocate(tensor)
