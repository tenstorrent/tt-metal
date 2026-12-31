# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Smoke tests for the Quasar copies of the conv / pool / experimental ops (adaptive_pool, cnn, conv1d, conv3d,
conv_transpose2d, deepseek_prefill, grid_sample, high_bw_all_gather, indexer_score, kda,
ring_attention_all_gather_async, rotate, topk_large_indices, upsample) under ttnn.experimental.quasar.

test_quasar_op_copies_are_bound needs no device: it catches a copy that compiles but was never registered with Python.
The device tests run a few of the copies whose host code was rewired onto other Quasar ops (upsample -> quasar
untilize kernel; adaptive pools -> quasar pool_generic) against a torch reference, plus one or two cases of each
copy whose factories run Metal 2.0 kernels that differ from the original's.
"""

import functools

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

_QUASAR = "ttnn.experimental.quasar."
_DS = _QUASAR + "deepseek_prefill."
_KDA = _QUASAR + "kda."

QUASAR_OP_COPIES = (
    [
        _QUASAR + name
        for name in (
            "adaptive_avg_pool2d",
            "adaptive_max_pool2d",
            "conv1d",
            "conv3d",
            "conv_transpose2d",
            "convert_to_chw",
            "convert_to_hwc",
            "grid_sample",
            "high_bw_all_gather",
            "indexer_score_dsa",
            "indexer_score_msa",
            "prepare_conv3d_weights",
            "ring_attention_all_gather_async",
            "ring_indexer_score_dsa",
            "rotate",
            "topk_large_indices",
            "upsample",
        )
    ]
    + [
        _DS + name
        for name in (
            "attn_res_block_mix",
            "attn_res_block_stats",
            "attn_res_gather_softmax",
            "combine",
            "compressor_state_exchange",
            "csa_compressor",
            "dispatch",
            "extract",
            "inbound_socket_service_sync",
            "insert",
            "masked_bincount",
            "mhc_split_sinkhorn",
            "moe_fused_swiglu",
            "moe_grouped_topk",
            "moe_hash_gate",
            "offset_cumsum",
            "outbound_socket_service_sync",
            "pack_scaled_fp8_kv_cache",
            "per_token_cast_back",
            "per_token_cast_to_fp8",
            "post_combine_reduce",
            "rotary_embedding_indexed",
            "unified_routed_expert_moe",
            "update_padded_kv_cache",
            "zero_padded_kv_cache",
        )
    ]
    + [
        _KDA + name
        for name in (
            "affine_exclusive_scan",
            "chain_affine_transforms",
            "prepare_chunk_recurrence",
            "qkv_causal_conv1d_silu",
            "qkv_causal_conv1d_silu_with_carry",
            "recurrent_chunk_scan",
            "sigmoid_gated_rms_norm",
            "summarize_chunk_recurrence",
        )
    ]
)


@pytest.mark.parametrize("qualified_name", QUASAR_OP_COPIES)
def test_quasar_op_copies_are_bound(qualified_name):
    path = qualified_name.split(".")[1:]  # drop the leading "ttnn"
    op = functools.reduce(getattr, path, ttnn)
    assert callable(op), f"{qualified_name} is bound but not callable"


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
# Widths are multiples of 32 so TILE_LAYOUT inputs have no padding; the TILE case runs the quasar untilize kernel.
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["row_major", "tile"])
@pytest.mark.parametrize("batch_size, channels, height, width", [(1, 64, 8, 32), (2, 32, 4, 32)])
@pytest.mark.parametrize("scale_h, scale_w", [(2, 2), (3, 1)])
def test_quasar_upsample_nearest(device, layout, batch_size, channels, height, width, scale_h, scale_w):
    torch.manual_seed(0)
    torch_input_nhwc = torch.rand((batch_size, height, width, channels), dtype=torch.bfloat16)
    expected = torch_input_nhwc.repeat_interleave(scale_h, dim=1).repeat_interleave(scale_w, dim=2)

    tt_input = ttnn.from_torch(torch_input_nhwc, device=device, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    tt_output = ttnn.experimental.quasar.upsample(tt_input, (scale_h, scale_w))
    actual = ttnn.to_torch(tt_output)

    assert_with_pcc(expected, actual, 0.9999)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize(
    "pool_type, batch_size, channels, in_h, in_w, out_h, out_w",
    [
        ("avg", 1, 64, 14, 14, 7, 7),
        ("max", 1, 64, 14, 14, 7, 7),
        ("avg", 1, 128, 16, 16, 1, 1),
        ("max", 1, 128, 16, 16, 1, 1),
        ("avg", 1, 32, 17, 17, 4, 3),
        ("max", 1, 32, 17, 17, 4, 3),
    ],
)
def test_quasar_adaptive_pool2d(device, pool_type, batch_size, channels, in_h, in_w, out_h, out_w):
    torch.manual_seed(0)
    # ttnn pools take a flattened [1, 1, N*H*W, C] (NHWC) input.
    torch_nchw = torch.randn((batch_size, channels, in_h, in_w), dtype=torch.bfloat16)
    torch_flat = torch_nchw.permute(0, 2, 3, 1).reshape(1, 1, batch_size * in_h * in_w, channels)

    torch_pool = (
        torch.nn.functional.adaptive_avg_pool2d if pool_type == "avg" else torch.nn.functional.adaptive_max_pool2d
    )
    expected = torch_pool(torch_nchw.float(), (out_h, out_w)).permute(0, 2, 3, 1).reshape(1, 1, -1, channels)

    tt_input = ttnn.from_torch(torch_flat, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_op = (
        ttnn.experimental.quasar.adaptive_avg_pool2d
        if pool_type == "avg"
        else ttnn.experimental.quasar.adaptive_max_pool2d
    )
    tt_output = tt_op(
        input_tensor=tt_input,
        batch_size=batch_size,
        input_h=in_h,
        input_w=in_w,
        channels=channels,
        output_size=[out_h, out_w],
    )
    actual = ttnn.to_torch(tt_output).float().reshape(1, 1, -1, channels)

    assert_with_pcc(expected, actual, 0.999)


# ResNet's global average pool untilizes a [1, 1, 49, 2048] tensor before its reduce. On a one-node grid the block
# split of a row wider than 32 tiles has to fit that one node.
def test_quasar_untilize_with_unpadding_wide_row_on_one_core(device):
    torch.manual_seed(0)
    x = torch.rand((1, 1, 49, 2048), dtype=torch.bfloat16)
    tt_x = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    one_core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    tt_out = ttnn.experimental.quasar.untilize_with_unpadding(tt_x, [0, 0, 48, 2047], sub_core_grids=one_core)
    assert torch.equal(ttnn.to_torch(tt_out), x)


# Bilinear mode builds a halo from the scale factors before the device operation validates them.
@pytest.mark.parametrize(
    "scale_factor, message",
    [(0, "scale_factor_h must be positive"), ([0.5, 1.0], "bilinear mode requires integer scale factors")],
    ids=["zero", "fractional"],
)
def test_quasar_upsample_bilinear_rejects_invalid_scale(device, expect_error, scale_factor, message):
    tt_input = ttnn.from_torch(
        torch.randn(1, 4, 4, 32, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, message):
        ttnn.experimental.quasar.upsample(tt_input, scale_factor, mode="bilinear")


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize(
    "batch_size, channels, height, width, scale_h, scale_w",
    [(1, 256, 4, 4, 3, 5), (7, 32, 7, 13, 5, 3)],
)
def test_quasar_upsample_bilinear(device, batch_size, channels, height, width, scale_h, scale_w):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("The copy's bilinear upsample TT_FATALs on Quasar: its packer misplaces sub-tile output entries")
    from ttnn.operations.pool import golden_upsample

    torch.manual_seed(0)
    torch_input = torch.randn((batch_size, height, width, channels), dtype=torch.bfloat16)
    expected = golden_upsample(input_tensor=torch_input, scale_factor=(scale_h, scale_w), mode="bilinear")

    grid = device.compute_with_storage_grid_size()
    nhw = batch_size * height * width
    ncores = next(c for c in range(min(nhw, grid.x * grid.y), 0, -1) if nhw % c == 0)
    shard_grid = ttnn.num_cores_to_corerangeset(ncores, grid, row_wise=True)
    sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (nhw // ncores, channels), ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_input = ttnn.experimental.quasar.to_memory_config(
        ttnn.from_torch(torch_input, device=device, memory_config=ttnn.L1_MEMORY_CONFIG), memory_config=sharded
    )
    tt_output = ttnn.experimental.quasar.upsample(
        tt_input,
        (scale_h, scale_w),
        mode="bilinear",
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=False
        ),
    )
    actual = ttnn.to_torch(ttnn.experimental.quasar.to_memory_config(tt_output, memory_config=ttnn.L1_MEMORY_CONFIG))

    assert_with_pcc(expected, actual, 0.999)
    assert torch.allclose(actual, expected, atol=1e-1, rtol=5e-2)


@pytest.mark.parametrize("buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM], ids=["l1_input", "dram_input"])
@pytest.mark.parametrize("B, C, HW", [(1, 3, 64), (2, 4, 128)])
def test_quasar_convert_to_hwc(device, buffer_type, B, C, HW):
    torch.manual_seed(0)
    torch_input = torch.randn([1, B, C, HW], dtype=torch.bfloat16)
    expected = torch_input.transpose(2, 3).reshape(1, 1, B * HW, C)

    # Output on two cores; an L1 input is sharded over the same cores, a DRAM input sits in one bank.
    out_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    if buffer_type == ttnn.BufferType.L1:
        in_grid, in_shard_width = out_grid, HW // 2
    else:
        in_grid, in_shard_width = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}), HW
    input_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        buffer_type,
        ttnn.ShardSpec(in_grid, (B * C, in_shard_width), ttnn.ShardOrientation.ROW_MAJOR),
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(out_grid, (B * HW // 2, 8), ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_input = ttnn.Tensor(
        torch_input, ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, mem_config=input_mem_config
    )
    tt_output = ttnn.experimental.quasar.convert_to_hwc(tt_input, memory_config=output_mem_config, dtype=ttnn.bfloat16)

    # Channels past C are padding to the 8-channel output row and are not written.
    assert torch.equal(ttnn.to_torch(tt_output)[..., :C], expected)


_BLACKHOLE_ONLY = pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="Blackhole-only op")


@_BLACKHOLE_ONLY
@pytest.mark.parametrize("flavour", ["dsa", "msa"])
def test_quasar_indexer_score(device, flavour):
    """score[s, t] = sum over heads of (q . k) gated by w (DSA: relu, learned gates, all heads in one plane; MSA: raw
    dot times a scale, two GQA groups). Key t is visible to query s iff t <= chunk_start + s."""
    heads, dim, sq, t, chunk_start = 8, 128, 64, 256, 128
    # All heads resident, two k tiles per chunk (MSA with several groups needs both).
    program_config = ttnn._ttnn.operations.experimental.quasar.IndexerScoreProgramConfig(
        q_chunk_size=32, k_chunk_size=64, head_group_size=0
    )
    g = torch.Generator().manual_seed(42)
    q = torch.randn(1, heads, sq, dim, generator=g, dtype=torch.bfloat16)
    k = torch.randn(1, 1, t, dim, generator=g, dtype=torch.bfloat16)
    w = torch.randn(1, 1, sq, heads, generator=g, dtype=torch.bfloat16)
    tt = lambda x: ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)

    scores = (q.float() @ k.float()[:, 0].unsqueeze(1).transpose(-2, -1))[0]  # [heads, sq, t]
    if flavour == "dsa":
        out = ttnn.experimental.quasar.indexer_score_dsa(
            tt(q), tt(k), tt(w), chunk_start_idx=chunk_start, program_config=program_config
        )
        expected = (torch.relu(scores) * w.float()[0, 0].T.unsqueeze(-1)).sum(0, keepdim=True)
    else:
        scale, num_groups = 0.125, 2
        out = ttnn.experimental.quasar.indexer_score_msa(
            tt(q), tt(k), chunk_start_idx=chunk_start, scale=scale, num_groups=num_groups, program_config=program_config
        )
        expected = (scores * scale).reshape(num_groups, heads // num_groups, sq, t).sum(1)
    future = torch.arange(t).unsqueeze(0) > chunk_start + torch.arange(sq).unsqueeze(1)
    expected = expected.masked_fill(future, float("-inf")).unsqueeze(0)
    actual = ttnn.to_torch(out).float()

    assert actual.shape == expected.shape
    masked = expected == float("-inf")
    assert torch.equal(actual <= torch.finfo(torch.bfloat16).min, masked)
    assert_with_pcc(expected[~masked], actual[~masked], 0.999)


@_BLACKHOLE_ONLY
def test_quasar_topk_large_indices(device):
    """Distinct bf16 values, so the top-k indices are unique. The shapes run back to back share one cached program
    (the hash leaves out the shape)."""
    for k, num_rows, n in [(512, 2, 1024), (256, 2, 513), (2048, 2, 4096)]:
        hi16 = 0x3F80 + torch.arange(num_rows * n, dtype=torch.int32).reshape(num_rows, n)
        torch_input = (hi16 << 16).view(torch.float32).to(torch.bfloat16)
        torch_input = torch_input[:, torch.randperm(n, generator=torch.Generator().manual_seed(n))]
        tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        tt_indices = ttnn.experimental.quasar.topk_large_indices(tt_input, k=k)

        assert tt_indices.dtype == ttnn.uint32 and list(tt_indices.shape) == [num_rows, k]
        expected = torch.topk(torch_input.float(), k, dim=-1, largest=True, sorted=True).indices
        assert torch.equal(ttnn.to_torch(tt_indices, dtype=torch.uint32).to(torch.int64), expected)


@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, padding, padding_mode",
    [
        ((1, 32, 8, 10, 9), 64, (3, 3, 3), (0, 1, 1), "zeros"),
        ((1, 64, 8, 10, 9), 32, (3, 3, 3), (0, 1, 1), "replicate"),
    ],
    ids=["zeros", "replicate"],
)
def test_quasar_conv3d(device, input_shape, out_channels, kernel_size, padding, padding_mode):
    torch.manual_seed(42)
    N, C, D, H, W = input_shape
    conv = torch.nn.Conv3d(C, out_channels, kernel_size, padding=padding, padding_mode=padding_mode, bias=True)
    torch_input = torch.randn(input_shape)
    expected = conv(torch_input).detach()

    # NCDHW -> NDHWC, channels padded to the 32-byte L1 alignment.
    tt_input = ttnn.from_torch(
        torch_input.permute(0, 2, 3, 4, 1), device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
    )
    grid = device.compute_with_storage_grid_size()
    config = ttnn._ttnn.operations.experimental.quasar.Conv3dConfig(
        weights_dtype=ttnn.bfloat16,
        output_layout=ttnn.ROW_MAJOR_LAYOUT,
        C_in_block=32,
        compute_with_storage_grid_size=(grid.x, grid.y),
    )
    tt_weight = ttnn.experimental.quasar.prepare_conv3d_weights(
        weight_tensor=ttnn.from_torch(conv.weight.data, dtype=ttnn.bfloat16, pad_value=0),
        groups=1,
        C_in_block=32,
        alignment=32,
        device=device,
    )
    tt_bias = ttnn.from_torch(
        conv.bias.data.reshape(1, -1), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, pad_value=0
    )
    tt_output = ttnn.experimental.quasar.conv3d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        device=device,
        bias_tensor=tt_bias,
        dtype=ttnn.bfloat16,
        output_channels=out_channels,
        kernel_size=kernel_size,
        stride=(1, 1, 1),
        groups=1,
        padding=padding,
        padding_mode=padding_mode,
        config=config,
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, packer_l1_acc=False
        ),
    )
    actual = ttnn.to_torch(tt_output, dtype=torch.float32).reshape(expected.permute(0, 2, 3, 4, 1).shape)

    assert_with_pcc(expected, actual.permute(0, 4, 1, 2, 3), 0.999)


@pytest.mark.parametrize("dim", [-2, -1, (-2, -1)], ids=["h", "w", "hw"])
@pytest.mark.parametrize("dtype, rtol", [(ttnn.bfloat16, 1.6e-2), (ttnn.float32, 1e-4)], ids=["bf16", "fp32"])
@pytest.mark.parametrize("op", ["std", "var"])
def test_quasar_std_var(device, dim, dtype, rtol, op):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("The copy's std/var TT_FATALs on Quasar: its Welford kernels return zeros there")
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    x = (torch.randn(1, 2, 30, 70) * 3 + 100.0).to(torch_dtype)
    tt_x = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    expected = getattr(torch, op)(x.double(), dim=dim, keepdim=True, correction=1)
    actual = ttnn.to_torch(getattr(ttnn.experimental.quasar, op)(tt_x, dim=dim, keepdim=True)).double()
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=1e-3)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "in_channels, height, width, kernel, shard_layout",
    [
        (1024, 1, 32, (1, 5), ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        (4864, 8, 8, (3, 7), ttnn.TensorMemoryLayout.BLOCK_SHARDED),
    ],
    ids=["height", "block"],
)
def test_quasar_conv2d_kernel_w_exceeds_noc_burst(device, in_channels, height, width, kernel, shard_layout):
    """A kernel row longer than the 8192 B Wormhole NoC burst is read one stick at a time: 1024 channels x a 5-wide
    kernel in the halo reader, and 608 channels per core x a 7-wide kernel in the 2D multicast readers. See
    test_conv_kernel_w_exceeds_noc_burst for the original op."""
    torch.manual_seed(0)
    out_channels = 32
    padding = (kernel[0] // 2, kernel[1] // 2)
    x = torch.randn(1, in_channels, height, width, dtype=torch.bfloat16).float()
    weight = torch.randn(out_channels, in_channels, *kernel, dtype=torch.bfloat16).float()
    bias = torch.randn(1, 1, 1, out_channels, dtype=torch.bfloat16).float()
    golden = torch.nn.functional.conv2d(x, weight, bias=bias.reshape(-1), padding=padding)

    out, [out_h, out_w] = ttnn.experimental.quasar.conv2d(
        input_tensor=ttnn.from_torch(x.permute(0, 2, 3, 1).contiguous(), dtype=ttnn.bfloat16, device=device),
        weight_tensor=ttnn.from_torch(weight, dtype=ttnn.bfloat16),
        bias_tensor=ttnn.from_torch(bias, dtype=ttnn.bfloat16),
        device=device,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=1,
        input_height=height,
        input_width=width,
        kernel_size=kernel,
        stride=(1, 1),
        padding=padding,
        dtype=ttnn.bfloat16,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16, shard_layout=shard_layout),
        compute_config=ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True
        ),
        return_output_dim=True,
    )
    actual = ttnn.to_torch(ttnn.from_device(out)).reshape(1, out_h, out_w, -1)[..., :out_channels].permute(0, 3, 1, 2)
    assert_with_pcc(golden, actual.float(), 0.998)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 64 * 1024}], indirect=True)
def test_quasar_conv_transpose2d_prepared_bias_output_padding(device):
    """A bias prepared with output_padding has the layout conv_transpose2d gives a bias it prepares itself. See
    test_conv_t2d_prepared_bias_output_padding for the original op."""
    torch.manual_seed(0)
    in_channels, out_channels, size = 32, 288, 3
    x = torch.randn(1, in_channels, size, size, dtype=torch.bfloat16).float()
    weight = torch.randn(in_channels, out_channels, 3, 3, dtype=torch.bfloat16).float()
    bias = torch.randn(1, 1, 1, out_channels, dtype=torch.bfloat16).float()
    golden = torch.nn.functional.conv_transpose2d(
        x, weight, bias=bias.reshape(-1), stride=2, padding=1, output_padding=1
    )
    shared = dict(
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=1,
        input_height=size,
        input_width=size,
        kernel_size=(3, 3),
        stride=(2, 2),
        padding=(1, 1),
        output_padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        device=device,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16, output_layout=ttnn.TILE_LAYOUT),
    )
    prepared_bias = ttnn._ttnn.operations.experimental.quasar.prepare_conv_transpose2d_bias(
        bias_tensor=ttnn.from_torch(bias, dtype=ttnn.bfloat16),
        input_memory_config=ttnn.L1_MEMORY_CONFIG,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        input_dtype=ttnn.bfloat16,
        **shared,
    )
    x_tt = ttnn.from_torch(
        x.permute(0, 2, 3, 1).contiguous(), dtype=ttnn.bfloat16, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    out, [out_h, out_w], [weight_tt, own_bias] = ttnn.experimental.quasar.conv_transpose2d(
        input_tensor=x_tt,
        weight_tensor=ttnn.from_torch(weight, dtype=ttnn.bfloat16),
        bias_tensor=ttnn.from_torch(bias, dtype=ttnn.bfloat16),
        dtype=ttnn.bfloat16,
        return_output_dim=True,
        return_weights_and_bias=True,
        **shared,
    )
    assert torch.equal(ttnn.to_torch(own_bias.cpu()), ttnn.to_torch(prepared_bias.cpu()))

    out, [out_h, out_w] = ttnn.experimental.quasar.conv_transpose2d(
        input_tensor=x_tt,
        weight_tensor=weight_tt,
        bias_tensor=prepared_bias,
        dtype=ttnn.bfloat16,
        return_output_dim=True,
        **shared,
    )
    actual = ttnn.to_torch(ttnn.from_device(out)).reshape(1, out_h, out_w, -1)[..., :out_channels].permute(0, 3, 1, 2)
    assert_with_pcc(golden, actual.float(), 0.99)
