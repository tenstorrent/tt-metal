# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
from loguru import logger

from models.common.utility_functions import tt2torch_tensor, comp_pcc
import torch
import ttnn

"""
Test for nlp_create_qkv_heads_boltz operation
"""


def run_nlp_create_qkv_heads_boltz_test(batch, seq_len, head_dim, n_heads, dtype, in0_mem_config, device):
    torch.manual_seed(1234)

    ## input tensor
    heads_num = n_heads

    qkvg_shape = [batch, seq_len, seq_len, heads_num * head_dim * 3]
    qkvg = torch.randn(qkvg_shape)

    # Extract Q, K, V as contiguous blocks
    ref_q = qkvg[:, :, :, : heads_num * head_dim]  # [batch, 1, seq_len, heads_num*head_dim]
    ref_k = qkvg[:, :, :, heads_num * head_dim : 2 * heads_num * head_dim]  # [batch, 1, seq_len, heads_num*head_dim]
    ref_v = qkvg[:, :, :, 2 * heads_num * head_dim :]  # [batch, 1, seq_len, heads_num*head_dim]

    ref_q = torch.reshape(ref_q, [seq_len, seq_len, heads_num, head_dim]).permute(2, 0, 1, 3)
    ref_k = torch.reshape(ref_k, [seq_len, seq_len, heads_num, head_dim]).permute(2, 0, 1, 3)
    ref_v = torch.reshape(ref_v, [seq_len, seq_len, heads_num, head_dim]).permute(2, 0, 1, 3)

    ## ttnn
    qkvg_ttnn = ttnn.Tensor(qkvg, dtype).to(ttnn.TILE_LAYOUT).to(device, in0_mem_config)

    ## experimental op method
    q_ttnn, k_ttnn, v_ttnn = ttnn.experimental.nlp_create_qkv_heads_boltz(
        qkvg_ttnn,
        num_heads=heads_num,
        num_kv_heads=heads_num,
        transpose_k_heads=False,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # Check memory of inputs and outputs
    assert qkvg_ttnn.memory_config().buffer_type == in0_mem_config.buffer_type
    logger.debug(f"qkvg: {qkvg_ttnn.memory_config().buffer_type} and {qkvg_ttnn.get_dtype()}")
    logger.debug(f"q: {q_ttnn.memory_config().buffer_type} and {q_ttnn.get_dtype()}")
    logger.debug(f"k: {k_ttnn.memory_config().buffer_type} and {k_ttnn.get_dtype()}")
    logger.debug(f"v: {v_ttnn.memory_config().buffer_type} and {v_ttnn.get_dtype()}")

    # Convert TTNN tensors to PyTorch tensors for comparison
    q_from_ttnn = tt2torch_tensor(q_ttnn)
    k_from_ttnn = tt2torch_tensor(k_ttnn)
    v_from_ttnn = tt2torch_tensor(v_ttnn)

    # Quality checks - check all heads
    out_pass_q, output_pcc_q = comp_pcc(q_from_ttnn, ref_q, pcc=0.99)
    out_pass_k, output_pcc_k = comp_pcc(k_from_ttnn, ref_k, pcc=0.99)
    out_pass_v, output_pcc_v = comp_pcc(v_from_ttnn, ref_v, pcc=0.99)

    assert out_pass_q, f"Q tensor quality check failed with PCC: {output_pcc_q}"
    assert out_pass_k, f"K tensor quality check failed with PCC: {output_pcc_k}"
    assert out_pass_v, f"V tensor quality check failed with PCC: {output_pcc_v}"


@pytest.mark.parametrize(
    "in0_mem_config",
    (ttnn.DRAM_MEMORY_CONFIG,),
    ids=["in0_DRAM"],
)
@pytest.mark.parametrize(
    "dtype",
    (ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b),
    ids=["FLOAT32", "BFLOAT16", "BFLOAT8_B"],
)
@pytest.mark.parametrize(
    "batch, seq_len, n_heads, head_dim",
    [(1, 768, 4, 32), (1, 704, 4, 32), (1, 1408, 4, 32)],
    ids=[
        "batch1_seq768_heads4_headdim32",
        "batch1_seq704_heads4_headdim32",
        "batch1_seq1408_heads4_headdim32",
    ],
)

# Test with different configurations: batch size, sequence length, number of heads, head dimension
@pytest.mark.timeout(120)
def test_nlp_create_qkv_heads_boltz(batch, seq_len, n_heads, head_dim, dtype, in0_mem_config, request, device):
    run_nlp_create_qkv_heads_boltz_test(batch, seq_len, head_dim, n_heads, dtype, in0_mem_config, device)


@pytest.mark.timeout(120)
def test_nlp_create_qkv_heads_boltz_program_cache(device):
    # override_runtime_arguments must re-derive per-dispatch state on every cache hit. Re-allocating the
    # input between runs (via the dummy tensor) shifts buffer addresses; a stale-address bug fails PCC.
    dtype = ttnn.bfloat16
    mem_config = ttnn.DRAM_MEMORY_CONFIG
    for _ in range(2):
        # Same shape twice -> cache HIT on the 2nd run, but different buffer addresses.
        run_nlp_create_qkv_heads_boltz_test(1, 768, 32, 4, dtype, mem_config, device)
        # Different shape -> a second distinct cache entry, then a HIT on its own 2nd run.
        run_nlp_create_qkv_heads_boltz_test(1, 704, 32, 4, dtype, mem_config, device)
        dummy_shape = [1, 1, 32, 32]
        py_dummy_tensor = torch.randn(dummy_shape)
        tt_dummy_tensor = ttnn.Tensor(py_dummy_tensor, dtype).to(ttnn.TILE_LAYOUT).to(device, mem_config)

    # Two shapes -> exactly two program-cache entries; the hit path must not grow the cache.
    assert device.num_program_cache_entries() == 2


@pytest.mark.timeout(120)
def test_nlp_create_qkv_heads_boltz_transpose_k_float32(device):
    """The K transpose of a FLOAT32 input must keep more than bfloat16 precision."""
    torch.manual_seed(1234)
    seq_len, n_heads, head_dim = 64, 4, 32
    qkvg = torch.randn([1, seq_len, seq_len, n_heads * head_dim * 3])
    ref_k = qkvg[:, :, :, n_heads * head_dim : 2 * n_heads * head_dim]
    ref_k = torch.reshape(ref_k, [seq_len, seq_len, n_heads, head_dim]).permute(2, 0, 1, 3).transpose(-2, -1)

    qkvg_ttnn = ttnn.from_torch(qkvg, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    _, k_ttnn, _ = ttnn.experimental.nlp_create_qkv_heads_boltz(
        qkvg_ttnn,
        num_heads=n_heads,
        num_kv_heads=n_heads,
        transpose_k_heads=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    k = ttnn.to_torch(k_ttnn)
    ref_k = ref_k.reshape(k.shape)

    # The transpose passes through Dst: Tf32 keeps relative error within 2**-10, Float16_b would reach 2**-8.
    torch.testing.assert_close(k, ref_k, rtol=2**-9, atol=0)


def run_sharded_nlp_create_qkv_heads_boltz_test(num_q_heads, num_kv_heads, read_from_input_tensor_kv, dtype, device):
    """Width-sharded fused (or Q + KV) input of one tile row into height-sharded Q, K, V heads.

    The outputs are passed in: the sharded reader moves whole heads of a single tile row, one head per output shard.
    """
    torch.manual_seed(1234)
    seq_len, batch, head_dim = 1, 32, 64
    grid = device.compute_with_storage_grid_size()
    num_cores = num_kv_heads
    in_grid = ttnn.num_cores_to_corerangeset(num_cores, grid, True)

    Q = torch.randn([seq_len, 1, batch, num_cores, num_q_heads // num_cores * head_dim])
    K = torch.randn([seq_len, 1, batch, num_cores, num_kv_heads // num_cores * head_dim])
    V = torch.randn([seq_len, 1, batch, num_cores, num_kv_heads // num_cores * head_dim])

    def width_sharded(t):
        shard_spec = ttnn.ShardSpec(
            in_grid, [seq_len * batch, t.shape[-1] // num_cores], ttnn.ShardOrientation.ROW_MAJOR
        )
        mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec)
        return ttnn.Tensor(t, dtype).to(ttnn.TILE_LAYOUT).to(device, mem_config)

    if read_from_input_tensor_kv:
        ref_q = Q.flatten(-2, -1)
        ref_k, ref_v = K.flatten(-2, -1), V.flatten(-2, -1)
        in0_t = width_sharded(torch.concat([Q], -1).flatten(-2, -1))
        in1_t = width_sharded(torch.concat([K, V], -1).flatten(-2, -1))
    else:
        ref_q, ref_k, ref_v = Q.flatten(-2, -1), K.flatten(-2, -1), V.flatten(-2, -1)
        in0_t = width_sharded(torch.concat([Q, K, V], -1).flatten(-2, -1))
        in1_t = None

    def height_sharded(num_heads):
        shard_spec = ttnn.ShardSpec(
            ttnn.num_cores_to_corerangeset(num_heads, grid, True), [batch, head_dim], ttnn.ShardOrientation.ROW_MAJOR
        )
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

    out_mem_config = height_sharded(num_q_heads)
    outputs = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([seq_len, num_heads, batch, head_dim]),
            dtype,
            ttnn.TILE_LAYOUT,
            device,
            height_sharded(num_heads),
        )
        for num_heads in (num_q_heads, num_kv_heads, num_kv_heads)
    ]
    q, k, v = ttnn.experimental.nlp_create_qkv_heads_boltz(
        in0_t,
        in1_t,
        num_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        transpose_k_heads=False,
        memory_config=out_mem_config,
        output_tensors=outputs,
    )

    pcc = 0.99 if dtype == ttnn.bfloat8_b else 1.0
    for out, ref, num_heads in ((q, ref_q, num_q_heads), (k, ref_k, num_kv_heads), (v, ref_v, num_kv_heads)):
        ref = torch.reshape(ref, [seq_len, batch, num_heads, head_dim]).transpose(-3, -2)
        passing, output_pcc = comp_pcc(tt2torch_tensor(out), ref, pcc)
        assert passing, output_pcc


@pytest.mark.parametrize("dtype", (ttnn.bfloat16, ttnn.bfloat8_b), ids=["BFLOAT16", "BFLOAT8_B"])
@pytest.mark.parametrize(
    "num_q_heads, num_kv_heads, read_from_input_tensor_kv",
    ((16, 1, False), (16, 1, True), (32, 2, False), (32, 2, True), (16, 8, False), (16, 8, True)),
)
@pytest.mark.timeout(120)
def test_sharded_nlp_create_qkv_heads_boltz(num_q_heads, num_kv_heads, read_from_input_tensor_kv, dtype, device):
    run_sharded_nlp_create_qkv_heads_boltz_test(num_q_heads, num_kv_heads, read_from_input_tensor_kv, dtype, device)


@pytest.mark.timeout(120)
def test_sharded_nlp_create_qkv_heads_boltz_program_cache(device):
    # The cache hit must re-point the input shard bases and the output buffers after the dummy tensor shifts them.
    for _ in range(2):
        run_sharded_nlp_create_qkv_heads_boltz_test(16, 8, False, ttnn.bfloat16, device)
        run_sharded_nlp_create_qkv_heads_boltz_test(32, 2, True, ttnn.bfloat16, device)
        dummy = (
            ttnn.Tensor(torch.randn([1, 1, 32, 32]), ttnn.bfloat16)
            .to(ttnn.TILE_LAYOUT)
            .to(device, ttnn.L1_MEMORY_CONFIG)
        )
    assert device.num_program_cache_entries() == 2
