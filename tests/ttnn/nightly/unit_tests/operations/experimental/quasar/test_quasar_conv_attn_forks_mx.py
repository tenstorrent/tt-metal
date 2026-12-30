# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""MX (OCP microscaling) operands through the Quasar conv / attention / matmul forks (issue #62742).

What runs with MX:
  * conv2d (and conv1d / conv_transpose2d, which lower to the same programs): MX weights and bias (prepared on the
    host), an MX TILE activation (the halo unpacks it to bfloat16) and an MX output (packed from Float16_b / Float32
    intermediates). The 1x1 matmul path unpacks an MX bias to bfloat16 first.
  * scaled_dot_product_attention: MX Q / K / V. scaled_dot_product_attention_decode: MX K / V (Q stays bfloat16).
  * deepseek_prefill extract / insert and kda indexed_entry_copy: whole-tile copies.
  * matmul factories and options test_matmul_mx.py does not reach: batched height-sharded DRAM, DRAM-sharded with a
    bias / an activation / MX in0 and output, fused activation.

What is rejected on the host (pinned below): MXFP4 operands of the conv and attention kernels (they fuse the matmul
with other LLK steps and do not undo its 2x-packed MXFP4 src format), a row-major MX output, MX weights for conv3d,
MX inputs for joint SDPA and pool2d.

Run on the Quasar simulator:
    source <sim>/env.sh && pytest \
        tests/ttnn/nightly/unit_tests/operations/experimental/quasar/test_quasar_conv_attn_forks_mx.py
"""

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.mx_test_utils import (
    check,
    mx_round_trip,
    pcc_floor,
    skip_unless_quasar,
    to_device,
)
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.test_matmul_batched_dram_sharded_fused_bias import (
    run_dram_sharded_matmul,
)

qsr = ttnn.experimental.quasar
qsr_cpp = ttnn._ttnn.operations.experimental.quasar  # program-config types live on the C++ module
TILE = 32

TWO_DTYPES = [ttnn.mxfp8_e4m3, ttnn.mxint8]


@pytest.fixture(autouse=True)
def _quasar_only(device):
    skip_unless_quasar(device)


# ----------------------------------------------------------------------------------------------------
# conv2d
# ----------------------------------------------------------------------------------------------------

CONV_H = CONV_W = 8
CONV_CIN = CONV_COUT = 32


def _conv_inputs(kernel, bias, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(1, CONV_H, CONV_W, CONV_CIN)
    w = torch.randn(CONV_COUT, CONV_CIN, kernel, kernel)
    b = torch.randn(1, 1, 1, CONV_COUT) if bias else None
    return x, w, b


def _conv_golden(x_nhwc, w, b, kernel):
    ref = torch.nn.functional.conv2d(
        x_nhwc.permute(0, 3, 1, 2).float(),
        w.to(torch.bfloat16).float(),
        bias=b.to(torch.bfloat16).float().reshape(-1) if b is not None else None,
        padding=kernel // 2,
    )
    return ref.permute(0, 2, 3, 1).reshape(1, 1, CONV_H * CONV_W, CONV_COUT)


def _run_conv(device, x, w, b, kernel, in_dtype, w_dtype, out_dtype, **config):
    if in_dtype == ttnn.bfloat16:
        tt_x = ttnn.from_torch(x.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    else:
        tt_x = to_device(device, x.reshape(1, 1, CONV_H * CONV_W, CONV_CIN), in_dtype)
    out = qsr.conv2d(
        input_tensor=tt_x,
        weight_tensor=ttnn.from_torch(w.to(torch.bfloat16), dtype=ttnn.bfloat16),
        bias_tensor=ttnn.from_torch(b.to(torch.bfloat16), dtype=ttnn.bfloat16) if b is not None else None,
        in_channels=CONV_CIN,
        out_channels=CONV_COUT,
        device=device,
        kernel_size=(kernel, kernel),
        stride=(1, 1),
        padding=(kernel // 2, kernel // 2),
        batch_size=1,
        input_height=CONV_H,
        input_width=CONV_W,
        conv_config=ttnn.Conv2dConfig(
            weights_dtype=w_dtype, shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED, **config
        ),
        dtype=out_dtype,
    )
    assert out.dtype == out_dtype
    out = ttnn.to_torch(out)
    return out.reshape(1, 1, -1, out.shape[-1])[:, :, : CONV_H * CONV_W, :CONV_COUT]


# The weights are quantized after the host re-lays them out as the [K, N] matmul matrix, so the golden uses the
# unquantized weights and the block-float PCC floor the model conv tests use.
CONV_WEIGHTS_PCC = 0.98


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_conv2d_mx_weights_and_bias(device, dtype):
    x, w, b = _conv_inputs(kernel=3, bias=True)
    out = _run_conv(device, x, w, b, 3, ttnn.bfloat16, dtype, ttnn.bfloat16)
    check(_conv_golden(x.to(torch.bfloat16), w, b, 3), out, CONV_WEIGHTS_PCC)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("dtype", [ttnn.mxfp8_e4m3, ttnn.mxint8, ttnn.mxfp4])
def test_conv2d_mx_output(device, dtype):
    """ACT_TILIZED and the matmul partials stay Float16_b; only the final pack is MX (MXFP4 included)."""
    x, w, b = _conv_inputs(kernel=3, bias=True)
    out = _run_conv(device, x, w, b, 3, ttnn.bfloat16, ttnn.bfloat16, dtype)
    check(mx_round_trip(_conv_golden(x.to(torch.bfloat16), w, b, 3), dtype), out, pcc_floor(dtype))


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_conv2d_mx_input_weights_output(device):
    dtype = ttnn.mxfp8_e4m3
    x, w, _ = _conv_inputs(kernel=3, bias=False)
    out = _run_conv(device, x, w, None, 3, dtype, dtype, dtype)
    x_seen = mx_round_trip(x.reshape(1, 1, CONV_H * CONV_W, CONV_CIN), dtype).reshape(x.shape)
    check(mx_round_trip(_conv_golden(x_seen, w, None, 3), dtype), out, CONV_WEIGHTS_PCC)


def test_conv2d_1x1_matmul_path_mx_weights_and_bias(device):
    """The 1x1 conv runs as quasar linear, which takes a bfloat16 bias only: the MX-prepared bias is unpacked first."""
    x, w, b = _conv_inputs(kernel=1, bias=True)
    out = _run_conv(device, x, w, b, 1, ttnn.bfloat16, ttnn.mxfp8_e4m3, ttnn.bfloat16)
    check(_conv_golden(x.to(torch.bfloat16), w, b, 1), out, CONV_WEIGHTS_PCC)


def test_conv2d_rejects_mxfp4_weights(device, expect_error):
    x, w, _ = _conv_inputs(kernel=3, bias=False)
    with expect_error(RuntimeError, "conv2d does not support MXFP4 operands"):
        _run_conv(device, x, w, None, 3, ttnn.bfloat16, ttnn.mxfp4, ttnn.bfloat16)


def test_conv2d_rejects_row_major_mx_output(device, expect_error):
    x, w, _ = _conv_inputs(kernel=3, bias=False)
    with expect_error(RuntimeError, "output_layout=ROW_MAJOR is not supported for an MX output"):
        _run_conv(device, x, w, None, 3, ttnn.bfloat16, ttnn.bfloat16, ttnn.mxint8, output_layout=ttnn.ROW_MAJOR_LAYOUT)


def test_conv_transpose2d_rejects_mxfp4_weights(device, expect_error):
    torch.manual_seed(0)
    x = torch.randn(1, CONV_H, CONV_W, CONV_CIN).to(torch.bfloat16)
    w = torch.randn(CONV_CIN, CONV_COUT, 2, 2).to(torch.bfloat16)
    with expect_error(RuntimeError, "conv_transpose2d does not support MXFP4 operands"):
        qsr.conv_transpose2d(
            input_tensor=ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
            weight_tensor=ttnn.from_torch(w, dtype=ttnn.bfloat16),
            device=device,
            in_channels=CONV_CIN,
            out_channels=CONV_COUT,
            batch_size=1,
            input_height=CONV_H,
            input_width=CONV_W,
            kernel_size=(2, 2),
            stride=(2, 2),
            conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.mxfp4),
        )


def test_conv3d_rejects_mx_weights(device, expect_error):
    torch.manual_seed(0)
    x = torch.randn(1, 2, 4, 4, TILE).to(torch.bfloat16)  # N, T, H, W, C row-major
    w = torch.randn(TILE, TILE)  # prepared [K, N] weight matrix
    with expect_error(RuntimeError, "conv3d does not support MX weights"):
        qsr.conv3d(
            input_tensor=ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
            weight_tensor=to_device(device, w, ttnn.mxfp8_e4m3),
            device=device,
            dtype=ttnn.bfloat16,
            output_channels=TILE,
            kernel_size=(1, 1, 1),
        )


def test_convert_to_chw_rejects_mx_row_major_output(device, expect_error):
    """The output is row-major, so an MX input needs an explicit non-MX dtype (the default is the input's)."""
    hw, c = 2 * TILE, TILE
    shard = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
            (hw, c),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    x = to_device(device, torch.randn(1, 1, hw, c), ttnn.mxfp8_e4m3, memory_config=shard)
    # TensorSpec refuses the row-major MX output spec before the op's own check is reached.
    with expect_error(RuntimeError, "Only TILE layout is supported"):
        qsr.convert_to_chw(x)


# ----------------------------------------------------------------------------------------------------
# scaled dot product attention
# ----------------------------------------------------------------------------------------------------

SDPA_NH, SDPA_SEQ, SDPA_D, SDPA_CHUNK = 2, 2 * TILE, 2 * TILE, TILE


def _sdpa_compute_config():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
    )


def _sdpa_program_config(device, q_chunk=SDPA_CHUNK, k_chunk=SDPA_CHUNK):
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=q_chunk,
        k_chunk_size=k_chunk,
        exp_approx_mode=False,
    )


def _run_sdpa(device, q_dtype, kv_dtype):
    torch.manual_seed(0)
    scale = SDPA_D**-0.5
    q, k, v = (torch.randn(1, SDPA_NH, SDPA_SEQ, SDPA_D) for _ in range(3))
    out = qsr.transformer.scaled_dot_product_attention(
        to_device(device, q, q_dtype),
        to_device(device, k, kv_dtype),
        to_device(device, v, kv_dtype),
        is_causal=False,
        scale=scale,
        program_config=_sdpa_program_config(device),
        compute_kernel_config=_sdpa_compute_config(),
    )
    assert out.dtype == q_dtype
    golden = torch.nn.functional.scaled_dot_product_attention(
        mx_round_trip(q, q_dtype), mx_round_trip(k, kv_dtype), mx_round_trip(v, kv_dtype), scale=scale
    )
    return mx_round_trip(golden, q_dtype), ttnn.to_torch(out)


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_sdpa_mx_kv(device, dtype):
    golden, out = _run_sdpa(device, ttnn.bfloat16, dtype)
    check(golden, out, pcc_floor(dtype))


def test_sdpa_mx_qkv(device):
    dtype = ttnn.mxfp8_e4m3
    golden, out = _run_sdpa(device, dtype, dtype)
    check(golden, out, pcc_floor(dtype))


def test_sdpa_rejects_mxfp4(device, expect_error):
    with expect_error(RuntimeError, "SDPA does not support MXFP4 inputs"):
        _run_sdpa(device, ttnn.bfloat16, ttnn.mxfp4)


def test_joint_sdpa_rejects_mx(device, expect_error):
    torch.manual_seed(0)
    spatial = [to_device(device, torch.randn(1, SDPA_NH, SDPA_SEQ, SDPA_D), ttnn.mxint8) for _ in range(3)]
    joint = [to_device(device, torch.randn(1, SDPA_NH, TILE, SDPA_D), ttnn.mxint8) for _ in range(3)]
    with expect_error(RuntimeError, "Joint SDPA does not support MX inputs"):
        qsr.transformer.joint_scaled_dot_product_attention(
            *spatial, *joint, joint_strategy="rear", program_config=_sdpa_program_config(device)
        )


DEC_NH, DEC_NKV, DEC_CACHE, DEC_D, DEC_CUR_POS = 8, 1, 256, 2 * TILE, 150


def _run_sdpa_decode(device, q_dtype, kv_dtype):
    torch.manual_seed(0)
    scale = DEC_D**-0.5
    q = torch.randn(1, 1, DEC_NH, DEC_D)
    k = torch.randn(1, DEC_NKV, DEC_CACHE, DEC_D)
    v = torch.randn(1, DEC_NKV, DEC_CACHE, DEC_D)
    out = qsr.transformer.scaled_dot_product_attention_decode(
        to_device(device, q, q_dtype),
        to_device(device, k, kv_dtype),
        to_device(device, v, kv_dtype),
        cur_pos_tensor=ttnn.from_torch(torch.tensor([DEC_CUR_POS], dtype=torch.int32), dtype=ttnn.int32, device=device),
        scale=scale,
        program_config=_sdpa_program_config(device, q_chunk=0, k_chunk=128),
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False
        ),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    qq = mx_round_trip(q, q_dtype)[0, 0]  # [nh, d]
    kk = mx_round_trip(k, kv_dtype)[0, :, : DEC_CUR_POS + 1].repeat_interleave(DEC_NH // DEC_NKV, dim=0)
    vv = mx_round_trip(v, kv_dtype)[0, :, : DEC_CUR_POS + 1].repeat_interleave(DEC_NH // DEC_NKV, dim=0)
    weights = torch.softmax(torch.einsum("hd,hnd->hn", qq, kk) * scale, dim=-1)
    golden = torch.einsum("hn,hnd->hd", weights, vv)[None, None]
    return golden, ttnn.to_torch(out)[:, :, :DEC_NH, :]


# ----------------------------------------------------------------------------------------------------
# Whole-tile copies: deepseek_prefill extract / insert, kda indexed_entry_copy
# ----------------------------------------------------------------------------------------------------


def _uint32(device, values):
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_deepseek_extract_mx(device, dtype):
    torch.manual_seed(0)
    starts, counts, expert = [0, 32, 64, 96], [32, 32, 32, 32], 2
    g = to_device(device, torch.randn(4 * TILE, 2 * TILE), dtype)
    out = qsr.deepseek_prefill.extract(
        g,
        _uint32(device, starts),
        _uint32(device, counts),
        _uint32(device, list(range(len(starts)))),
        local_expert_id=expert,
        max_dispatched_tokens_per_expert=TILE,
    )
    assert out.dtype == dtype
    expected = ttnn.to_torch(g)[starts[expert] : starts[expert] + TILE, :]
    assert torch.equal(ttnn.to_torch(out)[:TILE, :].float(), expected.float())


def test_deepseek_insert_mx(device):
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(0)
    starts, counts, expert = [0, 32, 64, 96], [32, 32, 32, 32], 1
    g = to_device(device, torch.randn(4 * TILE, 2 * TILE), dtype)
    local = to_device(device, torch.randn(TILE, 2 * TILE), dtype)
    expected = ttnn.to_torch(g).clone()
    expected[starts[expert] : starts[expert] + TILE, :] = ttnn.to_torch(local)
    out = qsr.deepseek_prefill.insert(
        g,
        local,
        _uint32(device, starts),
        _uint32(device, counts),
        _uint32(device, list(range(len(starts)))),
        local_expert_id=expert,
    )
    assert out.dtype == dtype
    assert torch.equal(ttnn.to_torch(out).float(), expected.float())


def test_kda_indexed_entry_copy_mx(device):
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(0)
    entry = 2
    source = to_device(device, torch.randn(4, 1, TILE, 2 * TILE), dtype)
    destination = to_device(device, torch.zeros(1, 1, TILE, 2 * TILE), dtype)
    out = qsr.kda.indexed_entry_copy(source, destination, _uint32(device, [entry]), index_scale=1, index_offset=0)
    assert out.dtype == dtype
    assert torch.equal(ttnn.to_torch(out).float(), ttnn.to_torch(source)[entry : entry + 1].float())


# ----------------------------------------------------------------------------------------------------
# pool2d: MX input is rejected (the window kernels read bfloat16 row-major sticks)
# ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("pool", ["max", "avg"])
def test_pool2d_rejects_mx_input(device, expect_error, pool):
    h = w = 8
    x = to_device(device, torch.randn(1, 1, h * w, TILE), ttnn.mxfp8_e4m3)
    kwargs = dict(input_tensor=x, batch_size=1, input_h=h, input_w=w, channels=TILE, kernel_size=[2, 2], stride=[2, 2])
    with expect_error(RuntimeError, "pool2d does not support MX input tensors"):
        if pool == "max":
            qsr.max_pool2d(**kwargs, padding=[0, 0], dilation=[1, 1])
        else:
            qsr.avg_pool2d(**kwargs, padding=[0, 0])


# ----------------------------------------------------------------------------------------------------
# matmul: factories and options test_matmul_mx.py does not reach
# ----------------------------------------------------------------------------------------------------


def test_matmul_dram_sharded_mx_weight_fused_bias(device):
    out, golden = run_dram_sharded_matmul(device, bias=True, fused_activation=None, in1_dtype=ttnn.mxfp8_e4m3)
    check(golden.float(), out.float(), pcc_floor(ttnn.bfloat16))


def test_matmul_dram_sharded_mx_weight_relu(device):
    out, golden = run_dram_sharded_matmul(
        device,
        bias=False,
        fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
        in1_dtype=ttnn.mxint8,
    )
    check(torch.relu(golden).float(), out.float(), pcc_floor(ttnn.bfloat16))


@pytest.mark.parametrize(
    "in_dtype, out_dtype",
    [(ttnn.mxfp8_e4m3, ttnn.mxfp8_e4m3), (ttnn.mxfp4, ttnn.bfloat16)],
    ids=["mxfp8_in0_in1_out", "mxfp4_pair"],
)
def test_matmul_dram_sharded_mx_in0_and_output(device, in_dtype, out_dtype):
    """MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig with MX on both operands (and the output)."""
    num_banks = device.dram_grid_size().x
    grid = device.compute_with_storage_grid_size()
    if num_banks > grid.x * grid.y:
        pytest.skip(f"needs one worker core per DRAM bank: {num_banks} banks, {grid.x}x{grid.y} grid")
    m, k, n = TILE, 4 * TILE * num_banks, 2 * TILE * num_banks
    workers = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(num_banks)]
    worker_grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers])
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_banks - 1, 0))})

    def width_sharded(grid, buffer_type, shard_shape):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            buffer_type,
            ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
        )

    torch.manual_seed(0)
    a = torch.randn(1, 1, m, k)
    b = torch.randn(1, 1, k, n)
    out = qsr.matmul(
        to_device(device, a, in_dtype, width_sharded(worker_grid, ttnn.BufferType.L1, [m, k // num_banks])),
        to_device(device, b, in_dtype, width_sharded(dram_grid, ttnn.BufferType.DRAM, [k, n // num_banks])),
        program_config=qsr_cpp.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=1, per_core_M=m // TILE, per_core_N=n // TILE // num_banks, fused_activation=None
        ),
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1),
        dtype=out_dtype,
    )
    assert out.dtype == out_dtype
    golden = mx_round_trip(a, in_dtype) @ mx_round_trip(b, in_dtype)
    check(mx_round_trip(golden, out_dtype), ttnn.to_torch(out), pcc_floor(in_dtype, out_dtype))


@pytest.mark.parametrize(
    "in_dtype, out_dtype",
    [(ttnn.mxfp8_e4m3, ttnn.bfloat16), (ttnn.mxfp4, ttnn.bfloat16), (ttnn.mxint8, ttnn.mxint8)],
    ids=["mxfp8", "mxfp4_pair", "mxint8_out"],
)
def test_matmul_unified_fused_relu(device, in_dtype, out_dtype):
    """Fused activation after an MX matmul: for MXFP4 it is the first step after mm_uninit restored the src format."""
    torch.manual_seed(0)
    a = torch.randn(1, 1, 2 * TILE, 2 * TILE)
    b = torch.randn(1, 1, 2 * TILE, 2 * TILE)
    out = qsr.matmul(
        to_device(device, a, in_dtype),
        to_device(device, b, in_dtype),
        dtype=out_dtype,
        program_config=qsr_cpp.MatmulUnifiedProgramConfig(fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)),
    )
    assert out.dtype == out_dtype
    golden = torch.relu(mx_round_trip(a, in_dtype) @ mx_round_trip(b, in_dtype))
    check(mx_round_trip(golden, out_dtype), ttnn.to_torch(out), pcc_floor(in_dtype, out_dtype))


def test_matmul_mcast_1d_fused_relu_mx(device):
    grid = device.compute_with_storage_grid_size()
    if grid.x < 4:
        pytest.skip(f"needs a 4x1 grid, device has {grid.x}x{grid.y}")
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(0)
    a = torch.randn(1, 1, TILE, 4 * TILE)
    b = torch.randn(1, 1, 4 * TILE, 8 * TILE)
    out = qsr.matmul(
        to_device(device, a, dtype),
        to_device(device, b, dtype),
        dtype=ttnn.bfloat16,
        program_config=qsr_cpp.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(4, 1),
            in0_block_w=2,
            out_subblock_h=1,
            out_subblock_w=2,
            out_block_h=1,
            out_block_w=2,
            per_core_M=1,
            per_core_N=2,
            fuse_batch=True,
            fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
            mcast_in0=True,
        ),
    )
    golden = torch.relu(mx_round_trip(a, dtype) @ mx_round_trip(b, dtype))
    check(golden.to(torch.bfloat16), ttnn.to_torch(out), pcc_floor(dtype))
