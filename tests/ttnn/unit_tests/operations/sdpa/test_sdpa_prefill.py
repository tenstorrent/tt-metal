# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math
import torch
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import (
    comp_pcc,
)
import ttnn
from loguru import logger
import pytest
from tests.ttnn.unit_tests.operations.sdpa.sdpa_test_utils import run_sdpa_block_mask


def fa_rand(*shape):
    normal_1 = torch.randn(shape)
    normal_2 = torch.randn(shape) * 10
    bernoulli = torch.bernoulli(torch.full(shape, 0.001))
    return normal_1 + normal_2 * bernoulli


def create_sliding_window_mask_prefill(b, nh, seq_len, sliding_window=0, is_causal=True):
    """
    Create attention mask for sliding window attention in prefill mode.

    Args:
        b: batch size
        nh: number of heads
        seq_len: sequence length
        sliding_window: sliding window size
        is_causal: whether to apply causal constraint

    Returns:
        attn_mask: [b, nh, seq_len, seq_len] mask with -inf for positions outside window
    """
    attn_mask = torch.zeros((b, nh, seq_len, seq_len))

    for i in range(b):
        for q_pos in range(seq_len):
            if is_causal:
                # Causal sliding window: spans from (q_pos - sliding_window + 1) to q_pos (inclusive)
                window_end = q_pos + 1  # exclusive (causal constraint)
                window_start = max(0, window_end - sliding_window) if sliding_window > 0 else 0

                # Mask positions before sliding window start
                if window_start > 0:
                    attn_mask[i, :, q_pos, :window_start] = torch.finfo(torch.float32).min

                # Mask positions after current position (causal constraint)
                if q_pos + 1 < seq_len:
                    attn_mask[i, :, q_pos, q_pos + 1 :] = torch.finfo(torch.float32).min
            else:
                # Non-causal sliding window: centered on diagonal with half before and half after
                half_window = sliding_window // 2 if sliding_window > 0 else seq_len // 2
                window_start = max(0, q_pos - half_window)
                window_end = min(seq_len, q_pos + half_window + 1)  # exclusive

                # Mask positions outside the sliding window
                if window_start > 0:
                    attn_mask[i, :, q_pos, :window_start] = torch.finfo(torch.float32).min
                if window_end < seq_len:
                    attn_mask[i, :, q_pos, window_end:] = torch.finfo(torch.float32).min

    return attn_mask


def reference_sdpa_with_attention_sinks(Q, K, V, S, is_causal=True, sliding_window=0):
    """
    Reference implementation of scaled dot product attention with attention sinks.

    Args:
        Q: Query tensor [b, nh, s, d]
        K: Key tensor [b, nh, s, d]
        V: Value tensor [b, nh, s, d]
        S: Attention sink tensor [b, nh] - one sink value per head (broadcast to all queries)
        is_causal: Whether to apply causal masking
        sliding_window: Sliding window size (0 = no sliding window)
    Returns:
        Output tensor [b, nh, s, d]
    """
    b, nh, s, d = Q.shape
    assert K.shape == (b, nh, s, d)
    assert V.shape == (b, nh, s, d)
    assert S.shape == (1, nh, 1, 1), f"Expected S shape {(1, nh, 1, 1)}, got {S.shape}"

    # Compute attention scores: QK = Q @ K^T
    # Q: [b, nh, s, d], K: [b, nh, s, d] -> QK: [b, nh, s, s]
    QK = torch.matmul(Q, K.transpose(-2, -1))

    # Scale
    sm_scale = 1.0 / math.sqrt(d)
    QK = QK * sm_scale

    # Apply causal mask if needed
    if is_causal or sliding_window > 0:
        mask = create_sliding_window_mask_prefill(b, nh, s, sliding_window, is_causal)
        QK = QK + mask

    if S is not None:
        # Broadcast attention sink values to all query positions
        # S: [b, nh] -> [b, nh, s, 1]
        S_broadcast = S.repeat_interleave(b, dim=0)
        S_broadcast = S_broadcast.repeat_interleave(s, dim=-2)
        S_broadcast = S_broadcast * sm_scale

        # Concatenate attention sink scores
        # QK: [b, nh, s, s], S_broadcast: [b, nh, s, 1] -> QK_with_sink: [b, nh, s, s+1]
        QK = torch.cat([QK, S_broadcast], dim=-1)

    # Apply softmax over extended dimension (including sink)
    W = torch.softmax(QK, dim=-1)

    if S is not None:
        # Slice off attention sink weights (they don't contribute to output)
        W = W[..., :-1]  # [b, nh, s, s]

    # Compute final output
    output = torch.matmul(W, V)  # [b, nh, s, d]

    return output


def reference_flash_attention_with_sinks(Q, K, V, S, is_causal=True, q_chunk_size=32, k_chunk_size=32):
    """
    Flash Attention implementation with attention sinks using chunked processing.

    Args:
        Q: Query tensor [b, nh, s, d]
        K: Key tensor [b, nh, s, d]
        V: Value tensor [b, nh, s, d]
        S: Attention sink tensor [b, nh] - one sink value per head (or None)
        is_causal: Whether to apply causal masking
        q_chunk_size: Size of Q chunks for tiling
        k_chunk_size: Size of K chunks for tiling

    Returns:
        Output tensor [b, nh, s, d]
    """
    b, nh, s, d = Q.shape
    assert K.shape == (b, nh, s, d)
    assert V.shape == (b, nh, s, d)
    assert S.shape == (1, nh, 1, 1), f"Expected S shape {(1, nh, 1, 1)}, got {S.shape}"

    # Compute scale
    sm_scale = 1.0 / math.sqrt(d)
    S = S.repeat_interleave(b, dim=0)

    # Initialize output accumulator
    output = torch.zeros_like(Q)

    # Process in Q chunks
    num_q_chunks = (s + q_chunk_size - 1) // q_chunk_size

    for q_chunk_idx in range(num_q_chunks):
        q_start = q_chunk_idx * q_chunk_size
        q_end = min(q_start + q_chunk_size, s)
        q_chunk_len = q_end - q_start

        Q_chunk = Q[:, :, q_start:q_end, :]  # [b, nh, q_chunk_len, d]

        # Initialize running statistics for this Q chunk
        running_max = torch.full((b, nh, q_chunk_len, 1), float("-inf"), device=Q.device, dtype=Q.dtype)
        running_sum = torch.zeros((b, nh, q_chunk_len, 1), device=Q.device, dtype=Q.dtype)
        running_output = torch.zeros((b, nh, q_chunk_len, d), device=Q.device, dtype=Q.dtype)

        # Process K chunks (all chunks up to and including current Q chunk for causal)
        # For causal attention, we attend to all K positions up to each Q position
        max_k_chunks = (
            (q_end + k_chunk_size - 1) // k_chunk_size if is_causal else (s + k_chunk_size - 1) // k_chunk_size
        )
        for k_chunk_idx in range(max_k_chunks):
            k_start = k_chunk_idx * k_chunk_size
            k_end = min(k_start + k_chunk_size, s)

            # Only process if this K chunk contains tokens that should be attended to (causal constraint)
            if is_causal and k_start >= q_end:
                break

            K_chunk = K[:, :, k_start:k_end, :]  # [b, nh, k_chunk_len, d]
            V_chunk = V[:, :, k_start:k_end, :]  # [b, nh, k_chunk_len, d]

            # Compute attention scores for this QK chunk pair
            QK = torch.matmul(Q_chunk, K_chunk.transpose(-2, -1)) * sm_scale  # [b, nh, q_chunk_len, k_chunk_len]

            # Apply causal mask if needed
            if is_causal:
                q_indices = torch.arange(q_start, q_end, device=Q.device)[:, None]
                k_indices = torch.arange(k_start, k_end, device=Q.device)[None, :]
                causal_mask = q_indices < k_indices
                QK = QK.masked_fill(causal_mask[None, None, :, :], float("-inf"))

            # Compute max for this chunk (handling -inf properly)
            chunk_max = QK.max(dim=-1, keepdim=True).values  # [b, nh, q_chunk_len, 1]

            # Update running max
            new_max = torch.maximum(running_max, chunk_max)

            # Rescale previous statistics if we're not on the first K chunk
            if k_chunk_idx > 0 or torch.any(running_max > float("-inf")):
                exp_diff_prev = torch.exp(running_max - new_max)
                # Handle -inf cases
                exp_diff_prev = torch.nan_to_num(exp_diff_prev, nan=0.0, posinf=0.0, neginf=0.0)
                running_sum = running_sum * exp_diff_prev
                running_output = running_output * exp_diff_prev

            # Compute softmax for current chunk
            QK_exp = torch.exp(QK - new_max)
            # Handle -inf cases (masked positions)
            QK_exp = torch.nan_to_num(QK_exp, nan=0.0, posinf=0.0, neginf=0.0)

            chunk_sum = QK_exp.sum(dim=-1, keepdim=True)

            # Update running sum
            running_sum = running_sum + chunk_sum

            # Accumulate weighted values
            running_output = running_output + torch.matmul(QK_exp, V_chunk)

            # Update running max
            running_max = new_max
        if S is not None:
            # Process attention sink as a virtual K chunk
            # S shape: [b, nh, 1, 1] -> broadcast to [b, nh, q_chunk_len, 1]
            S_scaled = S * sm_scale
            S_chunk = S_scaled.repeat_interleave(q_chunk_len, dim=-2)  # [b, nh, q_chunk_len, 1]

            # Update running max with sink values
            new_max = torch.maximum(running_max, S_chunk)

            # Rescale previous statistics
            exp_diff_prev = torch.exp(running_max - new_max)
            exp_diff_prev = torch.nan_to_num(exp_diff_prev, nan=0.0, posinf=0.0, neginf=0.0)
            running_sum = running_sum * exp_diff_prev
            running_output = running_output * exp_diff_prev

            # Add sink contribution to sum (sink doesn't contribute to output)
            sink_exp = torch.exp(S_chunk - new_max)
            running_sum = running_sum + sink_exp

        # Final normalization
        output[:, :, q_start:q_end, :] = running_output / running_sum

    # Output is already in [b, nh, s, d] format
    return output


def run_test_sdpa_tt(
    device,
    b,
    nh,
    nkv,
    s,
    d,
    q_chunk_size,
    k_chunk_size,
    dtype,
    use_high_precision_compute=False,
    rmse_threshold=None,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
):
    torch.manual_seed(1234)

    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=q_chunk_size,
        k_chunk_size=k_chunk_size,
        exp_approx_mode=True,
    )

    if use_high_precision_compute:
        compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
    else:
        compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=True,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )

    Q = fa_rand(b, nh, s, d)
    K = fa_rand(b, nkv, s, d)
    V = fa_rand(b, nkv, s, d)

    tt_Q = ttnn.from_torch(
        Q, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=memory_config, device=device, pad_value=0.0
    )
    tt_K = ttnn.from_torch(
        K, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=memory_config, device=device, pad_value=0.0
    )
    tt_V = ttnn.from_torch(
        V, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=memory_config, device=device, pad_value=0.0
    )
    tt_back = ttnn.transformer.scaled_dot_product_attention(
        tt_Q, tt_K, tt_V, is_causal=True, program_config=program_config, compute_kernel_config=compute_kernel_config
    )
    tt_back = ttnn.to_torch(tt_back)
    # Slice out any tile-padding
    tt_back = tt_back[:, :, :s, :]

    K_repeated = torch.cat([K[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)  # b, nh, d, S
    V_repeated = torch.cat([V[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)  # b, nh, d, S
    gt = torch.nn.functional.scaled_dot_product_attention(Q, K_repeated, V_repeated, is_causal=True)

    out_pass, out_pcc = comp_pcc(gt, tt_back, 0.994)
    logger.debug(f"python vs pytorch: {out_pcc}")
    rmse = torch.sqrt(((gt - tt_back) ** 2).mean()).item()
    logger.debug(f"rmse: {rmse}")
    if rmse_threshold is not None:
        assert rmse < rmse_threshold
    else:
        assert out_pass


def run_sdpa_noncausal(
    device,
    b,
    nh,
    nkv,
    sq,
    d,
    q_chunk_size,
    k_chunk_size,
    dtype,
    sk=None,
    use_mask=True,
    rmse_threshold=None,
    bcast_mask_batch_dim=False,
    bcast_mask_head_dim=True,
):
    torch.manual_seed(1234)
    if sk is None:
        sk = sq

    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=q_chunk_size,
        k_chunk_size=k_chunk_size,
        exp_approx_mode=True,
    )

    compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )

    Q = fa_rand(b, nh, sq, d)
    K = fa_rand(b, nkv, sk, d)
    V = fa_rand(b, nkv, sk, d)
    # Generate random non-causal attention mask
    tt_mask = None
    mask = None
    if use_mask:
        mask = torch.bernoulli(
            torch.full(
                (
                    1 if bcast_mask_batch_dim else b,
                    1 if bcast_mask_head_dim else nh,
                    sq,
                    sk,
                ),
                0.25,
            )
        )
        mask = mask * -1e9
        tt_mask = ttnn.from_torch(mask, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)

    tt_Q = ttnn.from_torch(Q, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0)
    tt_K = ttnn.from_torch(K, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0)
    tt_V = ttnn.from_torch(V, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0)
    tt_back = ttnn.transformer.scaled_dot_product_attention(
        tt_Q,
        tt_K,
        tt_V,
        is_causal=False,
        attn_mask=tt_mask,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
    )
    tt_back = ttnn.to_torch(tt_back)
    # Slice out any tile-padding
    tt_back = tt_back[:, :, :sq, :]

    if nkv > 1 and nkv != nh:
        assert nh % nkv == 0
        K = K.reshape(b, nkv, 1, sk, d).repeat(1, 1, nh // nkv, 1, 1).reshape(b, nh, sk, d)
        V = V.reshape(b, nkv, 1, sk, d).repeat(1, 1, nh // nkv, 1, 1).reshape(b, nh, sk, d)

    gt = torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=False, attn_mask=mask)

    out_pass, out_pcc = comp_pcc(gt, tt_back, 0.994)
    logger.debug(f"python vs pytorch: {out_pcc}")
    rmse = torch.sqrt(((gt - tt_back) ** 2).mean()).item()
    logger.debug(f"rmse: {rmse}")
    if rmse_threshold is not None:
        assert rmse < rmse_threshold

    assert out_pass


def run_test_sdpa_sliding_window(
    device, b, nh, nkv, s, d, q_chunk_size, k_chunk_size, dtype, sliding_window, is_causal=True, rmse_threshold=None
):
    """Test sliding window attention in prefill mode."""
    torch.manual_seed(1234)

    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=q_chunk_size,
        k_chunk_size=k_chunk_size,
        exp_approx_mode=True,
    )

    compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=True,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )

    Q = fa_rand(b, nh, s, d)
    K = fa_rand(b, nkv, s, d)
    V = fa_rand(b, nkv, s, d)

    tt_Q = ttnn.from_torch(Q, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0)
    tt_K = ttnn.from_torch(K, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0)
    tt_V = ttnn.from_torch(V, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0)

    tt_back = ttnn.transformer.scaled_dot_product_attention(
        tt_Q,
        tt_K,
        tt_V,
        is_causal=is_causal,
        sliding_window_size=sliding_window,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
    )
    tt_back = ttnn.to_torch(tt_back)
    # Slice out any tile-padding
    tt_back = tt_back[:, :, :s, :]

    # Create reference with sliding window mask
    K_repeated = torch.cat([K[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)  # b, nh, s, s
    V_repeated = torch.cat([V[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)  # b, nh, s, s

    # Create sliding window mask
    sliding_window_mask = create_sliding_window_mask_prefill(b, nh, s, sliding_window, is_causal)

    gt = torch.nn.functional.scaled_dot_product_attention(
        Q, K_repeated, V_repeated, attn_mask=sliding_window_mask, is_causal=False
    )

    out_pass, out_pcc = comp_pcc(gt, tt_back, 0.994)
    logger.debug(f"python vs pytorch: {out_pcc}")
    rmse = torch.sqrt(((gt - tt_back) ** 2).mean()).item()
    logger.debug(f"rmse: {rmse}")
    if rmse_threshold is not None:
        assert rmse < rmse_threshold
    else:
        assert out_pass


def run_test_sdpa_with_attention_sink(
    device,
    b,
    nh,
    nkv,
    s,
    d,
    q_chunk_size,
    k_chunk_size,
    dtype,
    is_causal=True,
    sink_values=None,
    rmse_threshold=None,
    fp32_dest_acc_en=False,
):
    """Test SDPA with attention sinks using per-head sink values."""
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=q_chunk_size,
        k_chunk_size=k_chunk_size,
        exp_approx_mode=True,
    )

    compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=True,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=False,
    )

    Q = fa_rand(b, nh, s, d)
    K = fa_rand(b, nkv, s, d)
    V = fa_rand(b, nkv, s, d)

    # Create per-head attention sink values
    # Shape: [1, nh, 1, 1] - one value per head,
    if sink_values is None:
        S_per_head = torch.rand(1, nh) * 4.0  # Random values scaled by to make closer to real distribution
    else:
        S_per_head = torch.tensor(sink_values).reshape(1, nh)

    # Prepare attention sink tensor for device: [1, nh, 1, 1]
    S_padded = S_per_head.reshape(1, nh, 1, 1)

    tt_Q = ttnn.from_torch(Q, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0)
    tt_K = ttnn.from_torch(K, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0)
    tt_V = ttnn.from_torch(V, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0)
    tt_S = ttnn.from_torch(S_padded, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0)

    tt_back = ttnn.transformer.scaled_dot_product_attention(
        tt_Q,
        tt_K,
        tt_V,
        is_causal=is_causal,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        attention_sink=tt_S,
    )
    tt_back = ttnn.to_torch(tt_back)
    # Slice out any tile-padding
    tt_back = tt_back[:, :, :s, :]

    # Compute reference with GQA expansion
    K_repeated = torch.cat([K[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)
    V_repeated = torch.cat([V[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)

    # Compute reference output using per-head sink values
    gt = reference_sdpa_with_attention_sinks(
        Q,
        K_repeated,
        V_repeated,
        S_padded,
        is_causal=is_causal,
    )
    gt_flash = reference_flash_attention_with_sinks(
        Q,
        K_repeated,
        V_repeated,
        S_padded,
        is_causal=is_causal,
        q_chunk_size=q_chunk_size,
        k_chunk_size=k_chunk_size,
    )

    out_pass, out_pcc = comp_pcc(gt, gt_flash, 0.99)
    logger.debug(f"python vs python(flash): {out_pcc}")
    rmse = torch.sqrt(((gt - gt_flash) ** 2).mean()).item()
    logger.debug(f"rmse: {rmse}")
    if rmse_threshold is not None:
        assert rmse < rmse_threshold, f"RMSE {rmse} exceeds threshold {rmse_threshold}"
    else:
        assert out_pass, f"PCC check failed: {out_pcc}"

    out_pass, out_pcc = comp_pcc(gt_flash, tt_back, 0.99)
    logger.debug(f"pytorch vs tt: {out_pcc}")
    rmse = torch.sqrt(((gt_flash - tt_back) ** 2).mean()).item()
    logger.debug(f"rmse: {rmse}")

    if rmse_threshold is not None:
        assert rmse < rmse_threshold, f"RMSE {rmse} exceeds threshold {rmse_threshold}"
    else:
        assert out_pass, f"PCC check failed: {out_pcc}"


# ---------------------------------------------------------------------------
# Test functions with reduced parametrizations for fast post-commit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b], ids=["bfp8"])
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG], ids=["dram_interleaved"])
@pytest.mark.parametrize("q_chunk_size", [128], ids=["q128"])
@pytest.mark.parametrize("k_chunk_size", [128], ids=["k128"])
@pytest.mark.parametrize(
    "b, nh, nkv, s, d",
    ([1, 8, 1, 2048, 128],),
)
def test_sdpa_tt(device, b, nh, nkv, s, d, q_chunk_size, k_chunk_size, dtype, memory_config):
    if (s % q_chunk_size != 0) or (s % k_chunk_size != 0):
        pytest.skip("s must be divisible by q_chunk_size and k_chunk_size")
    if nh == 8 and q_chunk_size == 128 and k_chunk_size == 128:
        pytest.skip("Can cause OOM if profiling is enabled.")
    rmse_threshold = 0.0092 if (dtype == ttnn.bfloat8_b or dtype == ttnn.bfloat4_b) else 0.0093
    run_test_sdpa_tt(
        device,
        b,
        nh,
        nkv,
        s,
        d,
        q_chunk_size,
        k_chunk_size,
        dtype,
        rmse_threshold=rmse_threshold,
        memory_config=memory_config,
    )


@pytest.mark.parametrize("dtype", [ttnn.bfloat16], ids=["bf16"])
@pytest.mark.parametrize("q_chunk_size", [128], ids=["q128"])
@pytest.mark.parametrize("k_chunk_size", [128], ids=["k128"])
@pytest.mark.parametrize(
    "b, nh, nkv, s, d",
    ([1, 8, 1, 2048, 128],),
)
def test_sdpa_noncausal(device, b, nh, nkv, s, d, q_chunk_size, k_chunk_size, dtype):
    if (s % q_chunk_size != 0) or (s % k_chunk_size != 0):
        pytest.skip("s must be divisible by q_chunk_size and k_chunk_size")
    if s > 2048 and (q_chunk_size == 128 or k_chunk_size == 128):
        pytest.skip("Bad PCC for small chunks")
    rmse_threshold = 0.0069
    run_sdpa_noncausal(device, b, nh, nkv, s, d, q_chunk_size, k_chunk_size, dtype, rmse_threshold=rmse_threshold)


def run_sdpa_noncausal_randn_bias(device, b, nh, s, d, torch_dtype, ttnn_dtype):
    torch.manual_seed(1234)

    scale = 1.0 / math.sqrt(d)  # 0.125 for d=64

    Q = torch.randn(b, nh, s, d, dtype=torch_dtype)
    K = torch.randn(b, nh, s, d, dtype=torch_dtype)
    V = torch.randn(b, nh, s, d, dtype=torch_dtype)
    attn_bias = torch.randn(b, nh, s, s, dtype=torch_dtype)

    tt_Q = ttnn.from_torch(
        Q, dtype=ttnn_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_K = ttnn.from_torch(
        K, dtype=ttnn_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_V = ttnn.from_torch(
        V, dtype=ttnn_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_bias = ttnn.from_torch(
        attn_bias, dtype=ttnn_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    tt_Q = ttnn.to_layout(tt_Q, ttnn.TILE_LAYOUT)
    tt_K = ttnn.to_layout(tt_K, ttnn.TILE_LAYOUT)
    tt_V = ttnn.to_layout(tt_V, ttnn.TILE_LAYOUT)
    tt_bias = ttnn.to_layout(tt_bias, ttnn.TILE_LAYOUT)

    tt_back = ttnn.transformer.scaled_dot_product_attention(
        tt_Q,
        tt_K,
        tt_V,
        attn_mask=tt_bias,
        is_causal=False,
        scale=scale,
        sliding_window_size=None,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_back = ttnn.to_torch(tt_back)

    gt = torch.nn.functional.scaled_dot_product_attention(
        Q,
        K,
        V,
        attn_mask=attn_bias,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
    )

    out_pass, out_pcc = comp_pcc(gt, tt_back, 0.99)
    logger.debug(f"b={b} nh={nh} s={s} d={d} dtype={torch_dtype} | PCC={out_pcc}")
    assert out_pass


@pytest.mark.parametrize(
    "b, nh, s, d",
    ([1, 12, 197, 64],),
)
def test_sdpa_noncausal_randn_bias(device, b, nh, s, d):
    run_sdpa_noncausal_randn_bias(device, b, nh, s, d, torch.bfloat16, ttnn.bfloat16)


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b], ids=["bfp8"])
@pytest.mark.parametrize("q_chunk_size", [128], ids=["q128"])
@pytest.mark.parametrize("k_chunk_size", [128], ids=["k128"])
@pytest.mark.parametrize(
    "b, nh, nkv, s, d",
    ([1, 8, 1, 2048, 128],),
)
def test_sdpa_tt_with_program_cache(device, b, nh, nkv, s, d, q_chunk_size, k_chunk_size, dtype):
    if (s % q_chunk_size != 0) or (s % k_chunk_size != 0):
        pytest.skip("s must be divisible by q_chunk_size and k_chunk_size")
    if nh == 8 and q_chunk_size == 128 and k_chunk_size == 128:
        pytest.skip("Can cause OOM if profiling is enabled.")

    for _ in range(2):
        run_test_sdpa_tt(device, b, nh, nkv, s, d, q_chunk_size, k_chunk_size, dtype)

    assert device.num_program_cache_entries() == 1


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b], ids=["bfp8"])
@pytest.mark.parametrize("q_chunk_size", [256], ids=["q256"])
@pytest.mark.parametrize("k_chunk_size", [256], ids=["k256"])
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, sliding_window",
    (
        [1, 8, 1, 2048, 128, 128],
        [1, 8, 1, 8192, 128, 512],
    ),
)
def test_sdpa_sliding_window(device, b, nh, nkv, s, d, dtype, q_chunk_size, k_chunk_size, sliding_window):
    """Test sliding window attention functionality in SDPA prefill."""
    if (s % q_chunk_size != 0) or (s % k_chunk_size != 0):
        pytest.skip("s must be divisible by q_chunk_size and k_chunk_size")
    if sliding_window >= s:
        pytest.skip("sliding_window must be smaller than sequence length")

    rmse_threshold = 0.01
    run_test_sdpa_sliding_window(
        device, b, nh, nkv, s, d, q_chunk_size, k_chunk_size, dtype, sliding_window, rmse_threshold=rmse_threshold
    )


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b], ids=["bfp8"])
@pytest.mark.parametrize(
    "b, nh, nkv, s, d, q_chunk_size, k_chunk_size, sliding_window, is_causal",
    (
        [1, 8, 1, 2048, 128, 256, 256, 130, True],
        [1, 8, 1, 1024, 128, 256, 256, 130, False],
    ),
)
def test_sdpa_sliding_window_streaming_parity(
    device, b, nh, nkv, s, d, q_chunk_size, k_chunk_size, sliding_window, is_causal, dtype
):
    """Covers streaming sliding-window cases that previously fell back to legacy compute."""
    rmse_threshold = 0.01
    run_test_sdpa_sliding_window(
        device,
        b,
        nh,
        nkv,
        s,
        d,
        q_chunk_size,
        k_chunk_size,
        dtype,
        sliding_window,
        is_causal=is_causal,
        rmse_threshold=rmse_threshold,
    )


@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_dest", "fp32_dest"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16], ids=["bf16"])
@pytest.mark.parametrize("is_causal", [True, False], ids=["causal", "noncausal"])
@pytest.mark.parametrize("q_chunk_size", [32], ids=["q32"])
@pytest.mark.parametrize("k_chunk_size", [128], ids=["k128"])
@pytest.mark.parametrize(
    "b, nh, nkv, s, d",
    ([1, 8, 1, 256, 32],),
)
def test_sdpa_with_attention_sink(
    device, b, nh, nkv, s, d, dtype, is_causal, q_chunk_size, k_chunk_size, fp32_dest_acc_en, reset_seeds
):
    """Test SDPA with per-head attention sinks on device."""
    if (s % q_chunk_size != 0) or (s % k_chunk_size != 0):
        pytest.skip("s must be divisible by q_chunk_size and k_chunk_size")
    if nh % nkv != 0:
        pytest.skip("nkv must divide nh")

    rmse_threshold = 0.02
    run_test_sdpa_with_attention_sink(
        device,
        b,
        nh,
        nkv,
        s,
        d,
        q_chunk_size,
        k_chunk_size,
        dtype,
        is_causal=is_causal,
        rmse_threshold=rmse_threshold,
        fp32_dest_acc_en=fp32_dest_acc_en,
    )


# output_concat_heads: SDPA writing [b x 1 x s x nh*d] directly, against SDPA followed by nlp_concat_heads.
# Rows dropped from the logical length in the view case; not a tile multiple, so the last tile is partial.
CONCAT_HEADS_VIEW_PAD_ROWS = 27


@pytest.mark.parametrize("pad_rows", [0, CONCAT_HEADS_VIEW_PAD_ROWS], ids=["full", "view"])
@pytest.mark.parametrize(
    "b, nh, s, d",
    [(1, 8, 1024, 64), (1, 32, 1824, 64), (2, 4, 512, 128)],
    ids=["b1_nh8_s1024_d64", "b1_nh32_s1824_d64", "b2_nh4_s512_d128"],
)
def test_sdpa_output_concat_heads(device, b, nh, s, d, pad_rows):
    """The fused layout must be bit-identical to nlp_concat_heads on the valid rows."""
    torch.manual_seed(0)
    valid = s - pad_rows
    dim = nh * d
    padded = ttnn.Shape([b, nh, s, d])
    q, k, v = (
        ttnn.from_torch(torch.randn(b, nh, s, d), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        for _ in range(3)
    )
    if valid != s:
        logical = ttnn.Shape([b, nh, valid, d])
        q, k, v = (ttnn.reshape(t, logical, padded) for t in (q, k, v))

    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=128,
        k_chunk_size=128,
        exp_approx_mode=False,
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
    )
    sdpa_kwargs = dict(
        attn_mask=None, is_causal=False, program_config=program_config, compute_kernel_config=compute_kernel_config
    )

    ref = ttnn.transformer.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
    if valid != s:
        ref = ttnn.reshape(ref, padded, padded)
    ref = ttnn.reshape(ttnn.experimental.nlp_concat_heads(ref), (b, s, dim))

    out = ttnn.transformer.scaled_dot_product_attention(q, k, v, output_concat_heads=True, **sdpa_kwargs)
    assert tuple(out.shape) == (b, 1, valid, dim)
    if valid != s:
        full = ttnn.Shape([b, 1, s, dim])
        out = ttnn.reshape(out, full, full)
    out = ttnn.reshape(out, (b, s, dim))

    ref_torch, out_torch = ttnn.to_torch(ref), ttnn.to_torch(out)
    assert out_torch.shape == ref_torch.shape == (b, s, dim)
    n_diff = int((out_torch[:, :valid] != ref_torch[:, :valid]).sum())
    assert torch.equal(out_torch[:, :valid], ref_torch[:, :valid]), f"{n_diff} of the valid elements differ"


def _run_sdpa_with_sink_fp32_dest_acc(device, sink_dtype):
    b, nh, nkv, s, d = 1, 8, 1, 256, 64
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=64,
        k_chunk_size=128,
        exp_approx_mode=False,
    )
    compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    Q, K, V = fa_rand(b, nh, s, d), fa_rand(b, nkv, s, d), fa_rand(b, nkv, s, d)
    S = (torch.rand(1, nh) * 4.0).reshape(1, nh, 1, 1)
    to_dev = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0)
    tt_out = ttnn.transformer.scaled_dot_product_attention(
        to_dev(Q, ttnn.bfloat16),
        to_dev(K, ttnn.bfloat16),
        to_dev(V, ttnn.bfloat16),
        is_causal=True,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        attention_sink=to_dev(S, sink_dtype),
    )
    gt = reference_sdpa_with_attention_sinks(Q, K.repeat(1, nh, 1, 1), V.repeat(1, nh, 1, 1), S, is_causal=True)
    return ttnn.to_torch(tt_out)[:, :, :s, :], gt


def test_sdpa_attention_sink_bf16_with_fp32_dest_acc(device, reset_seeds):
    tt_out, gt = _run_sdpa_with_sink_fp32_dest_acc(device, ttnn.bfloat16)
    passing, pcc = comp_pcc(gt, tt_out, 0.994)
    assert passing, pcc


@pytest.mark.parametrize("sink_dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bfp8", "bfp4"])
def test_sdpa_attention_sink_rejects_block_float_with_fp32_dest_acc(device, sink_dtype, expect_error):
    with expect_error(RuntimeError, "Attention sink must be BF16 when fp32_dest_acc_en=true"):
        _run_sdpa_with_sink_fp32_dest_acc(device, sink_dtype)


# The nightly prefill file sweeps the masked fraction and chunk sizes at S 2048 and 4096.
@pytest.mark.parametrize(
    "s, nkv, bcast_heads, q_chunk_size, k_chunk_size, p_masked",
    [(1024, 8, True, 128, 128, 0.5), (1024, 2, False, 128, 256, 0.75)],
)
def test_sdpa_noncausal_block_mask(device, s, nkv, bcast_heads, q_chunk_size, k_chunk_size, p_masked):
    run_sdpa_block_mask(device, 1, 8, nkv, s, 128, q_chunk_size, k_chunk_size, p_masked, bcast_heads)


def test_sdpa_block_mask_needs_matching_shape(device, expect_error):
    s, d = 1024, 128
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(), q_chunk_size=128, k_chunk_size=128
    )
    q, k, v = (
        ttnn.from_torch(fa_rand(1, 1, s, d), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        for _ in range(3)
    )
    mask = ttnn.from_torch(torch.zeros(1, 1, s, s), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    bad_map = ttnn.from_torch(
        torch.ones(1, 1, s // 128, s // 128 + 1, dtype=torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "attn_mask_block_map must be"):
        ttnn.transformer.scaled_dot_product_attention(
            q, k, v, is_causal=False, attn_mask=mask, program_config=program_config, attn_mask_block_map=bad_map
        )


# One map row (2048 int32 flags, 8 KB) is larger than the whole K CB (two bfp8 tiles), so map sampling must not use it.
@pytest.mark.parametrize("p_masked", [0.25, 0.75], ids=["chain_keeps", "map_used"])
def test_sdpa_block_map_row_larger_than_k_cb(device, p_masked):
    torch.manual_seed(5)
    b, nh, nkv, sq, sk, d, chunk = 1, 8, 1, 128, 65536, 32, 32
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=chunk,
        k_chunk_size=chunk,
        exp_approx_mode=True,
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
    )
    Q, K, V = fa_rand(b, nh, sq, d), fa_rand(b, nkv, sk, d), fa_rand(b, nkv, sk, d)
    masked = torch.bernoulli(torch.full((b, 1, sq // chunk, sk // chunk), p_masked))
    masked[..., 0] = 0
    mask = masked.repeat_interleave(chunk, dim=2).repeat_interleave(chunk, dim=3) * -1e9
    tt_q = ttnn.from_torch(Q, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    tt_k = ttnn.from_torch(K, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    tt_v = ttnn.from_torch(V, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    tt_mask = ttnn.from_torch(mask, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    tt_map = ttnn.from_torch((masked == 0).to(torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    outs = []
    for m in (None, tt_map):
        out = ttnn.transformer.scaled_dot_product_attention(
            tt_q,
            tt_k,
            tt_v,
            is_causal=False,
            attn_mask=tt_mask,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
            attn_mask_block_map=m,
        )
        outs.append(ttnn.to_torch(out))
    K_rep, V_rep = (x.repeat(1, nh // nkv, 1, 1) for x in (K, V))
    gt = torch.nn.functional.scaled_dot_product_attention(Q, K_rep, V_rep, attn_mask=mask)
    for out in outs:
        out_pass, out_pcc = comp_pcc(gt, out, 0.99)
        logger.debug(f"python vs pytorch: {out_pcc}")
        assert out_pass
    assert (outs[0] - outs[1]).abs().max().item() < 0.02


@pytest.mark.parametrize("mode", ["windowed", "sliding_window"])
def test_sdpa_block_map_rejects_windowed_and_sliding(device, mode, expect_error):
    s, d = 512, 128
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(), q_chunk_size=128, k_chunk_size=128
    )
    q, k, v = (
        ttnn.from_torch(fa_rand(1, 1, s, d), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        for _ in range(3)
    )
    block_map = ttnn.from_torch(
        torch.tensor([[[[1, 0, 0, 1]] * 4]], dtype=torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    if mode == "windowed":
        cu = ttnn.from_torch(
            torch.tensor([0, s], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        )
        kwargs = dict(cu_window_seqlens=cu)
    else:
        kwargs = dict(sliding_window_size=256)
    with expect_error(RuntimeError, "attn_mask_block_map cannot be combined"):
        ttnn.transformer.scaled_dot_product_attention(
            q, k, v, is_causal=False, program_config=program_config, attn_mask_block_map=block_map, **kwargs
        )


@pytest.mark.parametrize(
    "s, d, is_causal, chunk_size, math_fidelity, math_approx_mode, exp_approx_mode",
    [
        (32, 32, False, 32, ttnn.MathFidelity.HiFi4, False, False),
        (64, 64, True, None, ttnn.MathFidelity.HiFi2, True, None),
        (128, 64, True, 32, ttnn.MathFidelity.HiFi4, False, False),
    ],
    ids=["accurate_exp", "fp32_dest_default_config", "accurate_exp_k_chunks"],
)
def test_sdpa_fp32_dest_wide_score_rows(
    device, s, d, is_causal, chunk_size, math_fidelity, math_approx_mode, exp_approx_mode
):
    """With fp32 scores, the row max must equal each row's peak exactly: scores spanning 2^±12 scales
    put a bf16-rounded max hundreds of units from the peak once scaled, which zeroed whole rows."""
    torch.manual_seed(20261110)
    q, k, v = (
        (torch.randn(1, 1, s, d) * torch.exp2(torch.randint(-12, 13, (1, 1, s, d)).float())).bfloat16()
        for _ in range(3)
    )
    expected = torch.nn.functional.scaled_dot_product_attention(q.double(), k.double(), v.double(), is_causal=is_causal)

    program_config = None
    if chunk_size is not None:
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
            q_chunk_size=chunk_size,
            k_chunk_size=chunk_size,
            exp_approx_mode=exp_approx_mode,
        )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=math_fidelity,
        math_approx_mode=math_approx_mode,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    tt_q, tt_k, tt_v = (
        ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in (q, k, v)
    )
    actual = ttnn.to_torch(
        ttnn.transformer.scaled_dot_product_attention(
            tt_q,
            tt_k,
            tt_v,
            is_causal=is_causal,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
        )
    ).double()

    zero_rows = (actual == 0).all(-1).reshape(-1).nonzero().reshape(-1).tolist()
    assert not zero_rows, f"rows {zero_rows} are all zero"
    relative_rms = ((actual - expected).square().sum() / expected.square().sum()).sqrt().item()
    assert relative_rms < 0.02, f"relative RMS error {relative_rms:.4f} against a float64 reference"


@pytest.mark.parametrize("q_chunk_size, k_chunk_size", [(256, 512), (192, 192)], ids=["q256_k512", "q192_k192"])
def test_sdpa_min_blocked_pack_tiles(device, q_chunk_size, k_chunk_size):
    """Every min_blocked_pack_tiles setting packs the same values, and each one is its own cached program."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 8, 1536, 128) for _ in range(3))
    tt_q, tt_k, tt_v = (
        ttnn.from_torch(t, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16) for t in (q, k, v)
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
    )
    outputs = []
    for min_blocked_pack_tiles in (None, 2, 8):
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            min_blocked_pack_tiles=min_blocked_pack_tiles,
        )
        out = ttnn.transformer.scaled_dot_product_attention(
            tt_q,
            tt_k,
            tt_v,
            is_causal=False,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
        )
        outputs.append(ttnn.to_torch(out))
    passing, pcc = comp_pcc(torch.nn.functional.scaled_dot_product_attention(q, k, v), outputs[0], 0.999)
    assert passing, pcc
    for out in outputs[1:]:
        assert torch.equal(out, outputs[0])
    assert device.num_program_cache_entries() == 3


@pytest.mark.parametrize("q_chunk_size, k_chunk_size", [(0, 128), (128, 0)])
def test_sdpa_block_map_rejects_zero_chunk_size(device, expect_error, q_chunk_size, k_chunk_size):
    # The block-map shape check divides the sequence lengths by the chunk sizes.
    s, d = 256, 64
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=q_chunk_size,
        k_chunk_size=k_chunk_size,
    )
    q, k, v = (
        ttnn.from_torch(fa_rand(1, 1, s, d), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        for _ in range(3)
    )
    mask = ttnn.from_torch(torch.zeros(1, 1, s, s), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    block_map = ttnn.from_torch(torch.ones(1, 1, 2, 2, dtype=torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "q_chunk_size .* and k_chunk_size .* must be greater than 0"):
        ttnn.transformer.scaled_dot_product_attention(
            q, k, v, is_causal=False, attn_mask=mask, program_config=program_config, attn_mask_block_map=block_map
        )


@pytest.mark.parametrize("v_heads", [0, 4])
def test_flash_mla_prefill_rejects_bad_v_heads(device, expect_error, v_heads):
    # The K/V chain grouping divides Q heads by V heads.
    s = 128
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(), q_chunk_size=32, k_chunk_size=32
    )
    q = ttnn.from_torch(fa_rand(1, 2, s, 96), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    k = ttnn.from_torch(fa_rand(1, 1, s, 96), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    v = ttnn.from_torch(fa_rand(1, v_heads, s, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "Q num_heads must be >= V num_heads"):
        ttnn.transformer.flash_mla_prefill(q, k, v, is_causal=False, program_config=program_config)


def _paged(x, block_size, perm):
    """[b, nkv, s, d] -> shuffled [b * s / block_size, nkv, block_size, d] blocks (perm[i] is block i's slot)."""
    b, nkv, s, d = x.shape
    blocks = x.reshape(b, nkv, s // block_size, block_size, d).transpose(1, 2).reshape(-1, nkv, block_size, d)
    return blocks[perm.argsort()]


@pytest.mark.parametrize("kv_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bfp8"])
@pytest.mark.parametrize(
    "chunk_len, chunk_start, block_size, flexible",
    [(33, 0, 32, False), (50, 64, 64, False), (33, 64, 64, True), (50, 0, 32, True)],
    ids=[
        "len33_start0_block32",
        "len50_start64_block64",
        "len33_start64_block64_tensor",
        "len50_start0_block32_tensor",
    ],
)
def test_chunked_sdpa_stale_kv_past_chunk_end(device, kv_dtype, chunk_len, chunk_start, block_size, flexible):
    """inf or NaN in the cache rows past the chunk's end (an uncleared or reused paged block) must not change the
    output. A chunk length that isn't a multiple of 32 reads those rows as the rest of the last K tile."""
    torch.manual_seed(0)
    nh, nkv, s, d = 2, 1, 512, 64  # page table rows must be a multiple of 32 bytes
    end = chunk_start + chunk_len
    q = torch.randn(1, nh, chunk_len, d)
    k, v = torch.randn(1, nkv, s, d), torch.randn(1, nkv, s, d)
    past = torch.arange(s).view(1, 1, s, 1) >= end
    perm = torch.randperm(s // block_size, generator=torch.Generator().manual_seed(1))
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(), q_chunk_size=32, k_chunk_size=64
    )
    tt_q = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    page_table = ttnn.from_torch(perm.view(1, -1).to(torch.int32), device=device)
    if flexible:
        start = dict(
            chunk_start_idx_tensor=ttnn.from_torch(torch.tensor([chunk_start], dtype=torch.int32), device=device)
        )
    else:
        start = dict(chunk_start_idx=chunk_start)

    def run(stale):
        tt_k, tt_v = (
            ttnn.from_torch(
                _paged(x.masked_fill(past, stale), block_size, perm),
                dtype=kv_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=device,
            )
            for x in (k, v)
        )
        out = ttnn.transformer.chunked_scaled_dot_product_attention(
            tt_q, tt_k, tt_v, page_table, program_config=program_config, **start
        )
        return ttnn.to_torch(out).float()

    clean = run(0.0)
    mask = torch.arange(end).view(1, -1) > torch.arange(chunk_start, end).view(-1, 1)
    scores = (q @ k[:, :, :end].transpose(-1, -2)) * d**-0.5
    expected = torch.softmax(scores.masked_fill(mask, float("-inf")), -1) @ v[:, :, :end]
    passing, pcc = comp_pcc(expected, clean, 0.99 if kv_dtype == ttnn.bfloat16 else 0.98)
    assert passing, pcc
    for stale in (float("inf"), float("nan")):
        out = run(stale)
        diff = (out - clean).abs()
        assert torch.equal(
            out, clean
        ), f"rows past the chunk = {stale}: max abs diff {diff.nan_to_num(0).max():.3g}, {diff.isnan().sum()} NaN"


@pytest.mark.parametrize("is_causal", [True, False], ids=["causal", "noncausal"])
@pytest.mark.parametrize("s", [33, 70, 100])
def test_sdpa_nonfinite_kv_tile_padding(device, s, is_causal):
    """NaN or inf in the tile padding of K and V (what ttnn.divide leaves there for 0 / 0) must not change the
    output: the padded positions are masked by adding -inf, and NaN + -inf is NaN."""
    torch.manual_seed(0)
    nh, d = 2, 64
    q, k, v = (torch.randn(1, nh, s, d) for _ in range(3))
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(), q_chunk_size=32, k_chunk_size=64
    )
    tt_q = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    def run(padding):
        tt_k, tt_v = (
            ttnn.fill_implicit_tile_padding(
                ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device), padding
            )
            for x in (k, v)
        )
        out = ttnn.transformer.scaled_dot_product_attention(
            tt_q, tt_k, tt_v, is_causal=is_causal, program_config=program_config
        )
        return ttnn.to_torch(out).float()

    clean = run(0.0)
    passing, pcc = comp_pcc(torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal), clean, 0.99)
    assert passing, pcc
    for padding in (float("nan"), float("inf")):
        out = run(padding)
        diff = (out - clean).abs()
        assert torch.equal(
            out, clean
        ), f"K/V padding = {padding}: max abs diff {diff.nan_to_num(0).max():.3g}, {diff.isnan().sum()} NaN"


@pytest.mark.parametrize("n, l", [(33, 20), (70, 50)], ids=["n33_l20", "n70_l50"])
@pytest.mark.parametrize("k_chunk_size", [64, 128], ids=["k64", "k128"])
def test_joint_sdpa_nonfinite_kv_tile_padding(device, n, l, k_chunk_size):
    """NaN or inf in the tile padding of K, V, joint K and joint V must not change either output: the padded
    positions are masked by adding -inf, and NaN + -inf is NaN."""
    torch.manual_seed(0)
    nh, d = 2, 64
    q, k, v = (torch.randn(1, nh, n, d) for _ in range(3))
    jq, jk, jv = (torch.randn(1, nh, l, d) for _ in range(3))
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=32,
        k_chunk_size=k_chunk_size,
    )
    tt_q, tt_jq = (ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for x in (q, jq))

    def run(padding):
        tt_k, tt_v, tt_jk, tt_jv = (
            ttnn.fill_implicit_tile_padding(
                ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device), padding
            )
            for x in (k, v, jk, jv)
        )
        out, joint_out = ttnn.transformer.joint_scaled_dot_product_attention(
            tt_q, tt_k, tt_v, tt_jq, tt_jk, tt_jv, joint_strategy="rear", program_config=program_config
        )
        return torch.cat([ttnn.to_torch(out), ttnn.to_torch(joint_out)], dim=2).float()

    clean = run(0.0)
    cat = [torch.cat(pair, dim=2) for pair in ((q, jq), (k, jk), (v, jv))]
    passing, pcc = comp_pcc(torch.nn.functional.scaled_dot_product_attention(*cat), clean, 0.99)
    assert passing, pcc
    for padding in (float("nan"), float("inf")):
        out = run(padding)
        diff = (out - clean).abs()
        assert torch.equal(
            out, clean
        ), f"K/V padding = {padding}: max abs diff {diff.nan_to_num(0).max():.3g}, {diff.isnan().sum()} NaN"
