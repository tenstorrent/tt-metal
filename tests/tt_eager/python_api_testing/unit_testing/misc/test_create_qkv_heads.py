# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
from loguru import logger

from models.common.utility_functions import tt2torch_tensor, comp_pcc
import torch
import ttnn


def run_create_qkv_heads_test(
    batch,
    seq_len,
    num_q_heads,
    num_kv_heads,
    head_dim,
    dtype,
    cores_h,
    cores_w,
    device,
    transpose_k,
    in_mem_config=None,
    out_mem_config=None,
    core_x=0,
    core_y=0,
    orientation=ttnn.ShardOrientation.ROW_MAJOR,
):
    torch.manual_seed(1234)

    q_shape = [batch, 1, seq_len, num_kv_heads, num_q_heads // num_kv_heads * head_dim]
    k_shape = [batch, 1, seq_len, num_kv_heads, head_dim]
    v_shape = [batch, 1, seq_len, num_kv_heads, head_dim]

    # torch reference vectors
    if dtype == ttnn.float32:
        torch_dtype = torch.float32
    else:
        torch_dtype = torch.bfloat16

    Q = torch.randn(q_shape, dtype=torch_dtype)
    K = torch.randn(k_shape, dtype=torch_dtype)
    V = torch.randn(v_shape, dtype=torch_dtype)
    QKV = torch.concat([Q.flatten(-2, -1), K.flatten(-2, -1), V.flatten(-2, -1)], -1)
    QKV_interleaved = torch.concat([Q, K, V], -1).flatten(-2, -1)

    in0_shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(core_x, core_y),
                    ttnn.CoreCoord(core_x + cores_w - 1, core_y + cores_h - 1),
                ),
            }
        ),
        [
            seq_len,
            QKV.shape[-1] // cores_w,
        ],
        orientation,
    )

    in0_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, in0_shard_spec)
    in0_t = ttnn.Tensor(QKV_interleaved, dtype).to(ttnn.TILE_LAYOUT).to(device, in0_mem_config)

    out_shard_spec = in0_shard_spec
    out_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, out_shard_spec)
    q, k, v = ttnn.experimental.create_qkv_heads(
        in0_t,
        num_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        transpose_k_heads=transpose_k,
        memory_config=out_mem_config,
    )

    assert list(q.padded_shape) == [batch, num_q_heads, seq_len, head_dim]
    if transpose_k:
        assert list(k.padded_shape) == [batch, num_kv_heads, head_dim, seq_len]
    else:
        assert list(k.padded_shape) == [batch, num_kv_heads, seq_len, head_dim]

    assert list(v.padded_shape) == [batch, num_kv_heads, seq_len, head_dim]

    pyt_got_back_rm_q = tt2torch_tensor(q)
    pyt_got_back_rm_k = tt2torch_tensor(k)
    pyt_got_back_rm_v = tt2torch_tensor(v)

    (ref_q, ref_k, ref_v) = torch.split(
        QKV, [num_q_heads * head_dim, num_kv_heads * head_dim, num_kv_heads * head_dim], dim=-1
    )
    # Additional shuffling for Q, K, V heads
    ref_q = torch.reshape(ref_q, [batch, seq_len, num_q_heads, head_dim]).transpose(-3, -2)
    ref_k = torch.reshape(ref_k, [batch, seq_len, num_kv_heads, head_dim]).transpose(-3, -2)
    ref_v = torch.reshape(ref_v, [batch, seq_len, num_kv_heads, head_dim]).transpose(-3, -2)

    if transpose_k:
        ref_k = torch.transpose(ref_k, -2, -1)

    if dtype == ttnn.float32:
        assert torch.equal(ref_q, pyt_got_back_rm_q), "Float32 Q values changed"
        assert torch.equal(ref_k, pyt_got_back_rm_k), "Float32 K values changed"
        assert torch.equal(ref_v, pyt_got_back_rm_v), "Float32 V values changed"

    if dtype == ttnn.bfloat8_b:
        pcc = 0.99
    else:
        pcc = 1.0

    passing_pcc_q, output_pcc_q = comp_pcc(ref_q, pyt_got_back_rm_q, pcc)
    logger.debug(f"Q passing={passing_pcc_q}")
    logger.debug(f"Q output pcc={output_pcc_q}")

    passing_pcc_k, output_pcc_k = comp_pcc(ref_k, pyt_got_back_rm_k, pcc)
    logger.debug(f"K passing={passing_pcc_k}")
    logger.debug(f"K output pcc={output_pcc_k}")

    passing_pcc_v, output_pcc_v = comp_pcc(ref_v, pyt_got_back_rm_v, pcc)
    logger.debug(f"V passing={passing_pcc_v}")
    logger.debug(f"V output pcc={output_pcc_v}")

    assert passing_pcc_q
    assert passing_pcc_k
    assert passing_pcc_v


@pytest.mark.parametrize("device_params", [{"l1_small_size": 8192}], indirect=True)
@pytest.mark.parametrize(
    "dtype",
    (ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32),
    ids=["BFLOAT8_B", "BFLOAT16", "FLOAT32"],
)
@pytest.mark.parametrize(
    "transpose_k",
    (True, False),
)
@pytest.mark.parametrize(
    "batch, seq_len, num_q_heads, num_kv_heads, head_dim, cores_h, cores_w",
    (
        (7, 224, 8, 8, 64, 7, 8),
        (7, 384, 8, 8, 64, 7, 8),
        (7, 224, 16, 16, 64, 7, 8),
        (7, 384, 16, 16, 64, 7, 8),
        (7, 384, 16, 8, 64, 7, 8),
        (7, 384, 12, 6, 64, 7, 6),
        (7, 384, 12, 12, 64, 7, 6),
    ),
)
def test_nlp_create_qkv_heads_test(
    batch,
    seq_len,
    num_q_heads,
    num_kv_heads,
    head_dim,
    transpose_k,
    cores_h,
    cores_w,
    dtype,
    device,
):
    run_create_qkv_heads_test(
        batch, seq_len, num_q_heads, num_kv_heads, head_dim, dtype, cores_h, cores_w, device, transpose_k
    )


def run_create_q_and_kv_heads_test(
    batch,
    q_seq_len,
    kv_seq_len,
    num_q_heads,
    num_kv_heads,
    head_dim,
    dtype,
    cores_h,
    cores_w,
    device,
    transpose_k,
    in_mem_config=None,
    out_mem_config=None,
    core_x=0,
    core_y=0,
    orientation=ttnn.ShardOrientation.ROW_MAJOR,
):
    torch.manual_seed(1234)

    q_shape = [batch, 1, q_seq_len, num_q_heads, head_dim]
    k_shape = [batch, 1, kv_seq_len, num_kv_heads, head_dim]
    v_shape = [batch, 1, kv_seq_len, num_kv_heads, head_dim]

    # torch reference vectors
    if dtype == ttnn.float32:
        torch_dtype = torch.float32
    else:
        torch_dtype = torch.bfloat16

    Q = torch.randn(q_shape, dtype=torch_dtype)
    K = torch.randn(k_shape, dtype=torch_dtype)
    V = torch.randn(v_shape, dtype=torch_dtype)

    KV = torch.concat([K.flatten(-2, -1), V.flatten(-2, -1)], -1)
    KV_interleaved = torch.concat([K, V], -1).flatten(-2, -1)
    Q_flattened = Q.flatten(-2, -1)

    shard_grid = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(
                ttnn.CoreCoord(core_x, core_y),
                ttnn.CoreCoord(core_x + cores_w - 1, core_y + cores_h - 1),
            ),
        }
    )
    kv_shard_spec = ttnn.ShardSpec(
        shard_grid,
        [
            kv_seq_len,
            KV_interleaved.shape[-1] // cores_w,
        ],
        orientation,
    )

    q_shard_spec = ttnn.ShardSpec(
        shard_grid,
        [
            q_seq_len,
            Q_flattened.shape[-1] // cores_w,
        ],
        orientation,
    )

    kv_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, kv_shard_spec)
    kv_t = ttnn.Tensor(KV_interleaved, dtype).to(ttnn.TILE_LAYOUT).to(device, kv_mem_config)

    q_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, q_shard_spec)
    q_t = ttnn.Tensor(Q_flattened, dtype).to(ttnn.TILE_LAYOUT).to(device, q_mem_config)

    out_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)

    q, k, v = ttnn.experimental.create_qkv_heads_from_separate_tensors(
        q_t,
        kv_t,
        num_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        transpose_k_heads=transpose_k,
        memory_config=out_mem_config,
    )

    assert list(q.padded_shape) == [batch, num_q_heads, q_seq_len, head_dim]
    if transpose_k:
        assert list(k.padded_shape) == [batch, num_kv_heads, head_dim, kv_seq_len]
    else:
        assert list(k.padded_shape) == [batch, num_kv_heads, kv_seq_len, head_dim]

    assert list(v.padded_shape) == [batch, num_kv_heads, kv_seq_len, head_dim]

    pyt_got_back_rm_q = tt2torch_tensor(q)
    pyt_got_back_rm_k = tt2torch_tensor(k)
    pyt_got_back_rm_v = tt2torch_tensor(v)

    (ref_k, ref_v) = torch.split(KV, [num_kv_heads * head_dim, num_kv_heads * head_dim], dim=-1)

    # Additional shuffling for Q, K, V heads
    ref_q = torch.reshape(Q_flattened, [batch, q_seq_len, num_q_heads, head_dim]).transpose(-3, -2)
    ref_k = torch.reshape(ref_k, [batch, kv_seq_len, num_kv_heads, head_dim]).transpose(-3, -2)
    ref_v = torch.reshape(ref_v, [batch, kv_seq_len, num_kv_heads, head_dim]).transpose(-3, -2)

    if transpose_k:
        ref_k = torch.transpose(ref_k, -2, -1)

    if dtype == ttnn.float32:
        assert torch.equal(ref_q, pyt_got_back_rm_q), "Float32 Q values changed"
        assert torch.equal(ref_k, pyt_got_back_rm_k), "Float32 K values changed"
        assert torch.equal(ref_v, pyt_got_back_rm_v), "Float32 V values changed"

    if dtype == ttnn.bfloat8_b:
        pcc = 0.99
    else:
        pcc = 1.0

    passing_pcc_q, output_pcc_q = comp_pcc(ref_q, pyt_got_back_rm_q, pcc)
    logger.debug(f"Q passing={passing_pcc_q}")
    logger.debug(f"Q output pcc={output_pcc_q}")

    passing_pcc_k, output_pcc_k = comp_pcc(ref_k, pyt_got_back_rm_k, pcc)
    logger.debug(f"K passing={passing_pcc_k}")
    logger.debug(f"K output pcc={output_pcc_k}")

    passing_pcc_v, output_pcc_v = comp_pcc(ref_v, pyt_got_back_rm_v, pcc)
    logger.debug(f"V passing={passing_pcc_v}")
    logger.debug(f"V output pcc={output_pcc_v}")

    assert passing_pcc_q
    assert passing_pcc_k
    assert passing_pcc_v


@pytest.mark.parametrize(
    "dtype",
    (ttnn.bfloat8_b, ttnn.bfloat16),
    ids=["BFLOAT8_B", "BFLOAT16"],
)
@pytest.mark.parametrize(
    "transpose_k",
    (True, False),
)
@pytest.mark.parametrize(
    "batch, q_seq_len, kv_seq_len, num_q_heads, num_kv_heads, head_dim, cores_h, cores_w",
    (
        (2, 4096, 96, 8, 8, 64, 2, 8),
        (2, 1024, 96, 8, 8, 96, 2, 8),
        (2, 256, 96, 8, 8, 160, 2, 8),
        (2, 64, 96, 8, 8, 160, 2, 4),
        (2, 64, 96, 8, 8, 160, 2, 8),
    ),
)
def test_nlp_create_q_and_kv_heads_separate_test(
    batch,
    q_seq_len,
    kv_seq_len,
    num_q_heads,
    num_kv_heads,
    head_dim,
    transpose_k,
    cores_h,
    cores_w,
    dtype,
    device,
):
    run_create_q_and_kv_heads_test(
        batch, q_seq_len, kv_seq_len, num_q_heads, num_kv_heads, head_dim, dtype, cores_h, cores_w, device, transpose_k
    )


def _skip_unless_grid_fits(device, core_x, core_y, cores_w, cores_h):
    grid = device.compute_with_storage_grid_size()
    if core_x + cores_w > grid.x or core_y + cores_h > grid.y:
        pytest.skip(f"Grid {grid.x}x{grid.y} cannot hold a {cores_w}x{cores_h} rectangle at ({core_x}, {core_y})")


@pytest.mark.parametrize("device_params", [{"l1_small_size": 8192}], indirect=True)
@pytest.mark.parametrize("orientation", (ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR))
@pytest.mark.parametrize("core_x, core_y", ((1, 0), (0, 1), (1, 1)))
def test_create_qkv_heads_offset_grid(device, orientation, core_x, core_y):
    """Block-sharded create_qkv_heads on a rectangle that does not start at (0, 0)."""
    cores_h, cores_w = 2, 2
    _skip_unless_grid_fits(device, core_x, core_y, cores_w, cores_h)
    run_create_qkv_heads_test(
        2,
        64,
        4,
        4,
        64,
        ttnn.bfloat16,
        cores_h,
        cores_w,
        device,
        False,
        core_x=core_x,
        core_y=core_y,
        orientation=orientation,
    )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 8192}], indirect=True)
@pytest.mark.parametrize("orientation", (ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR))
@pytest.mark.parametrize("core_x, core_y", ((1, 0), (0, 1), (1, 1)))
def test_create_qkv_heads_from_separate_tensors_offset_grid(device, orientation, core_x, core_y):
    """Block-sharded create_qkv_heads_from_separate_tensors on an offset rectangle."""
    cores_h, cores_w = 2, 2
    _skip_unless_grid_fits(device, core_x, core_y, cores_w, cores_h)
    run_create_q_and_kv_heads_test(
        2,
        64,
        64,
        4,
        4,
        64,
        ttnn.bfloat16,
        cores_h,
        cores_w,
        device,
        False,
        core_x=core_x,
        core_y=core_y,
        orientation=orientation,
    )


@pytest.mark.parametrize(
    "q_grid, kv_grid, kv_origin",
    (
        ((4, 2), (4, 2), (4, 0)),
        ((8, 2), (4, 2), (0, 0)),
        ((2, 2), (4, 2), (0, 0)),
    ),
    ids=["kv_on_other_cores", "kv_grid_narrower_than_q", "kv_grid_wider_than_q"],
)
def test_create_q_and_kv_heads_separate_rejects_mismatched_grids(q_grid, kv_grid, kv_origin, device, expect_error):
    # The op runs on Q's shard grid and reads each KV shard from the core's own L1, so a KV tensor
    # sharded over other cores must be rejected instead of returning K and V read from the wrong L1.
    batch, q_seq_len, kv_seq_len, num_heads, head_dim = 2, 64, 96, 8, 64
    q = torch.randn([batch, 1, q_seq_len, num_heads * head_dim], dtype=torch.bfloat16)
    kv = torch.randn([batch, 1, kv_seq_len, 2 * num_heads * head_dim], dtype=torch.bfloat16)

    def block_sharded(t, grid, origin, shard_h):
        spec = ttnn.ShardSpec(
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(
                        ttnn.CoreCoord(origin[0], origin[1]),
                        ttnn.CoreCoord(origin[0] + grid[0] - 1, origin[1] + grid[1] - 1),
                    )
                }
            ),
            [shard_h, t.shape[-1] // grid[0]],
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)
        return ttnn.Tensor(t, ttnn.bfloat16).to(ttnn.TILE_LAYOUT).to(device, mem_config)

    q_t = block_sharded(q, q_grid, (0, 0), q_seq_len)
    kv_t = block_sharded(kv, kv_grid, kv_origin, kv_seq_len)
    with expect_error(RuntimeError, "same core grid"):
        ttnn.experimental.create_qkv_heads_from_separate_tensors(
            q_t,
            kv_t,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            transpose_k_heads=False,
            memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1),
        )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 8192}], indirect=True)
def test_create_qkv_heads_fp32_transpose_k_exact(device):
    """Splitting heads and transposing K only move values, so float32 must come back bit-exact."""
    cores_h, cores_w = 2, 8
    _skip_unless_grid_fits(device, 0, 0, cores_w, cores_h)
    run_create_qkv_heads_test(2, 64, 8, 8, 64, ttnn.float32, cores_h, cores_w, device, True)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 8192}], indirect=True)
def test_create_qkv_heads_from_separate_tensors_fp32_transpose_k_exact(device):
    """Splitting heads and transposing K only move values, so float32 must come back bit-exact."""
    cores_h, cores_w = 2, 8
    _skip_unless_grid_fits(device, 0, 0, cores_w, cores_h)
    run_create_q_and_kv_heads_test(2, 64, 64, 8, 8, 64, ttnn.float32, cores_h, cores_w, device, True)
