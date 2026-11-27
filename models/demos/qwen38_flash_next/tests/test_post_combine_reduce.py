# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Post-combine reduce reader regression tests."""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tt.sparse_moe import expert_dispatch_table


def to_device(tensor, device, dtype):
    return ttnn.from_torch(
        tensor,
        device=device,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


@pytest.mark.parametrize("num_tokens", [64, 1024, 2048, 4096])
@pytest.mark.parametrize(
    "routing",
    ["all_local", "mixed", "none_local", "sentinel", "random"],
)
def test_post_combine_reduce_bitwise(device, num_tokens, routing):
    torch.manual_seed(42)

    hidden = 2560
    top_k = 10
    n_experts = 512

    table = expert_dispatch_table(n_experts, 8, 4)[0]

    local_ids = torch.where(table[:n_experts] != -1)[0]
    remote_ids = torch.where(table[:n_experts] == -1)[0]

    assert len(local_ids) >= top_k
    assert len(remote_ids) >= top_k
    assert table[n_experts].item() == -1

    combine = torch.randn(
        1,
        1,
        num_tokens,
        top_k,
        hidden,
        dtype=torch.bfloat16,
    )

    weights = torch.rand(
        1,
        1,
        num_tokens,
        top_k,
        1,
        dtype=torch.bfloat16,
    )

    indices = torch.stack([torch.randperm(n_experts)[:top_k] for _ in range(num_tokens)])

    if routing == "all_local":
        indices = local_ids[:top_k].repeat(num_tokens, 1)

    elif routing == "mixed":
        indices[:, ::2] = local_ids[:5]
        indices[:, 1::2] = remote_ids[:5]

    elif routing == "none_local":
        indices = remote_ids[:top_k].repeat(num_tokens, 1)

    elif routing == "sentinel":
        indices[-13:, :] = n_experts
        weights[:, :, -13:, :, :] = 0

    combine_tt = to_device(combine, device, ttnn.bfloat16)
    weights_tt = to_device(weights, device, ttnn.bfloat16)

    indices_tt = to_device(
        indices.unsqueeze(0).to(torch.uint16),
        device,
        ttnn.uint16,
    )

    table_tt = to_device(
        table.unsqueeze(0).to(torch.int32),
        device,
        ttnn.int32,
    )

    op = ttnn.experimental.deepseek_prefill.post_combine_reduce

    def run(batch_reader):
        return op(
            combine_tt,
            weights_tt,
            indices_tt,
            table_tt,
            expert_dim=3,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            batch_reader=batch_reader,
        )

    baseline = run(False)
    optimized = run(True)

    assert baseline.shape == optimized.shape
    assert baseline.layout == optimized.layout

    baseline_host = ttnn.to_torch(baseline)
    optimized_host = ttnn.to_torch(optimized)

    assert torch.isfinite(baseline_host).all()
    assert torch.isfinite(optimized_host).all()

    assert torch.equal(
        baseline_host.contiguous().view(torch.int16),
        optimized_host.contiguous().view(torch.int16),
    ), f"Post-combine reduce bitwise mismatch: {num_tokens}, {routing}"

    for tensor in (
        baseline,
        optimized,
        combine_tt,
        weights_tt,
        indices_tt,
        table_tt,
    ):
        ttnn.deallocate(tensor)

    print(f"Post-combine reduce bitwise PASS: " f"tokens={num_tokens}, routing={routing}")


@pytest.mark.parametrize("num_tokens", [64, 1024, 4096])
def test_post_combine_reduce_no_dispatch_table(device, num_tokens):
    """Batched reads must preserve the GPT-OSS-style no-dispatch path."""
    torch.manual_seed(42)

    hidden = 2560
    top_k = 10

    combine = torch.randn(
        1,
        1,
        num_tokens,
        top_k,
        hidden,
        dtype=torch.bfloat16,
    )
    weights = torch.rand(
        1,
        1,
        num_tokens,
        top_k,
        1,
        dtype=torch.bfloat16,
    )

    # Exercise zero weights, including entirely inactive tokens.
    weights[:, :, :, ::2, :] = 0
    weights[:, :, -8:, :, :] = 0

    combine_tt = to_device(combine, device, ttnn.bfloat16)
    weights_tt = to_device(weights, device, ttnn.bfloat16)

    op = ttnn.experimental.deepseek_prefill.post_combine_reduce

    def run(batch_reader):
        return op(
            combine_tt,
            weights_tt,
            expert_dim=3,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            batch_reader=batch_reader,
        )

    baseline = run(False)
    optimized = run(True)

    assert baseline.shape == optimized.shape
    assert baseline.layout == optimized.layout

    b = ttnn.to_torch(baseline)
    o = ttnn.to_torch(optimized)

    assert torch.isfinite(b).all()
    assert torch.isfinite(o).all()

    assert torch.equal(
        b.contiguous().view(torch.int16),
        o.contiguous().view(torch.int16),
    ), f"Post-combine reduce no-dispatch mismatch: tokens={num_tokens}"

    for tensor in (baseline, optimized, combine_tt, weights_tt):
        ttnn.deallocate(tensor)

    print(f"Post-combine reduce NO-DISPATCH PASS: tokens={num_tokens}")


@pytest.mark.parametrize("num_tokens", [64, 1024])
def test_post_combine_reduce_program_cache(device, num_tokens):
    """Cached programs must consume current routing and input buffers."""
    torch.manual_seed(42)

    device.enable_program_cache()

    hidden = 2560
    top_k = 10
    n_experts = 512

    table = expert_dispatch_table(n_experts, 8, 4)[0]

    local_ids = torch.where(table[:n_experts] != -1)[0]
    remote_ids = torch.where(table[:n_experts] == -1)[0]

    table_tt = to_device(
        table.unsqueeze(0).to(torch.int32),
        device,
        ttnn.int32,
    )

    op = ttnn.experimental.deepseek_prefill.post_combine_reduce

    cache_entries = None
    previous_inputs = None

    for routing in (
        "all_local",
        "none_local",
        "mixed",
        "sentinel",
        "random",
        "all_local",
    ):
        combine = torch.randn(
            1,
            1,
            num_tokens,
            top_k,
            hidden,
            dtype=torch.bfloat16,
        )

        weights = torch.rand(
            1,
            1,
            num_tokens,
            top_k,
            1,
            dtype=torch.bfloat16,
        )

        indices = torch.stack([torch.randperm(n_experts)[:top_k] for _ in range(num_tokens)])

        if routing == "all_local":
            indices = local_ids[:top_k].repeat(num_tokens, 1)

        elif routing == "none_local":
            indices = remote_ids[:top_k].repeat(num_tokens, 1)

        elif routing == "mixed":
            indices[:, ::2] = local_ids[:5]
            indices[:, 1::2] = remote_ids[:5]

        elif routing == "sentinel":
            indices[-13:, :] = n_experts
            weights[:, :, -13:, :, :] = 0

        combine_tt = to_device(combine, device, ttnn.bfloat16)
        weights_tt = to_device(weights, device, ttnn.bfloat16)
        indices_tt = to_device(
            indices.unsqueeze(0).to(torch.uint16),
            device,
            ttnn.uint16,
        )

        # Keep previous inputs alive until new buffers are allocated,
        # preventing immediate reuse of their device addresses.
        current_inputs = (combine_tt, weights_tt, indices_tt)

        if previous_inputs is not None:
            for tensor in previous_inputs:
                ttnn.deallocate(tensor)

        previous_inputs = current_inputs

        def run(batch_reader):
            return op(
                combine_tt,
                weights_tt,
                indices_tt,
                table_tt,
                expert_dim=3,
                output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                batch_reader=batch_reader,
            )

        baseline = run(False)
        optimized = run(True)

        ttnn.synchronize_device(device)

        current_entries = device.num_program_cache_entries()

        if cache_entries is None:
            cache_entries = current_entries
        else:
            assert current_entries == cache_entries, (
                f"Unexpected cache growth for routing={routing}: " f"{cache_entries} -> {current_entries}"
            )

        b = ttnn.to_torch(baseline)
        o = ttnn.to_torch(optimized)

        assert baseline.shape == optimized.shape
        assert baseline.layout == optimized.layout
        assert torch.isfinite(b).all()
        assert torch.isfinite(o).all()

        assert torch.equal(
            b.contiguous().view(torch.int16),
            o.contiguous().view(torch.int16),
        ), (
            f"Post-combine reduce cached execution mismatch: " f"tokens={num_tokens}, routing={routing}"
        )

        ttnn.deallocate(baseline)
        ttnn.deallocate(optimized)

        print(f"Post-combine reduce CACHE PASS: tokens={num_tokens}, " f"routing={routing}, entries={current_entries}")

    for tensor in previous_inputs:
        ttnn.deallocate(tensor)

    ttnn.deallocate(table_tt)


def test_post_combine_reduce_l1_capacity(device, expect_error):
    """Reject oversized batched CBs without affecting streaming."""
    num_tokens = 32
    hidden = 2560
    top_k = 512

    combine = torch.ones(
        (1, 1, num_tokens, top_k, hidden),
        dtype=torch.bfloat16,
    )
    weights = torch.ones(
        (1, 1, num_tokens, top_k, 1),
        dtype=torch.bfloat16,
    )

    combine_tt = to_device(combine, device, ttnn.bfloat16)
    weights_tt = to_device(weights, device, ttnn.bfloat16)

    op = ttnn.experimental.deepseek_prefill.post_combine_reduce

    try:
        baseline = op(
            combine_tt,
            weights_tt,
            expert_dim=3,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            batch_reader=False,
        )

        try:
            result = ttnn.to_torch(baseline)
            assert torch.isfinite(result).all()
        finally:
            ttnn.deallocate(baseline)

        with expect_error(
            RuntimeError,
            "post_combine_reduce: circular buffers require",
        ):
            op(
                combine_tt,
                weights_tt,
                expert_dim=3,
                output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                batch_reader=True,
            )
    finally:
        ttnn.deallocate(combine_tt)
        ttnn.deallocate(weights_tt)
