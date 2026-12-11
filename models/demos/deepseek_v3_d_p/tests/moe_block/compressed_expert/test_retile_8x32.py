# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Retile bridge for compressed routed-expert matmuls in prefill.

compressed_custom_mm on main takes [8, 32] activation tiles; prefill activations are 32x32 tiles. The bridge splits
each 32x32 tile into four [8, 32] tiles, runs the compute on them, and joins the [8, 32] results back
(kernels/retile_8x32.hpp). It goes away once compressed_custom_mm takes [32, 32] activation tiles.

test_retile_8x32_copy checks the retile alone: the compute is a copy through DEST, so the output must equal the input
bit for bit. test_retile_8x32_custom_mm puts a matmul in the middle: custom_mm, the non-compressed twin of
compressed_custom_mm. test_retile_8x32_compressed_mm swaps it for compressed_custom_mm on per-tile compressed weights
(synthetic format maps). Single core, bf16 activations.
"""

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn

# Host-side compression utilities (decode-agnostic): per-tile packing and the kernel's format table.
from models.demos.deepseek_v3_b1.compressed_tensor import CompressedTensor
from models.demos.deepseek_v3_b1.micro_ops.matmul_custom_compressed.op import gen_metadata_for_core
from tt_py_test_utils_common.moe_block_op_checks import PERF_RUNS, median_us, op_device_times
from tt_py_test_utils_common.utility_functions import comp_pcc

KERNELS = "models/demos/deepseek_v3_d_p/tests/moe_block/compressed_expert/kernels"
TILE_8x32_BYTES = 8 * 32 * 2  # bf16


def _cb_8x32(buffer_index, num_tiles, core_grid):
    """A bf16 [8, 32]-tile staging CB, not tensor-backed."""
    return ttnn.CBDescriptor(
        total_size=num_tiles * TILE_8x32_BYTES,
        core_ranges=core_grid,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=buffer_index,
                data_format=ttnn.bfloat16,
                page_size=TILE_8x32_BYTES,
                tile=ttnn.TileDescriptor(ttnn.Tile([8, 32])),
            )
        ],
    )


def _meta_tensor(ct, core_grid, k_tiles, out_w, device):
    """compressed_custom_mm's per-tile format table, one per core, in L1 (the decode op's encoder, gen_metadata_for_core)."""
    words = [
        gen_metadata_for_core(ct.get_assignment_per_shard(c), k_tiles, out_w)
        for c in ttnn.corerange_to_cores(core_grid)
    ]
    num_words = len(words[0])
    assert all(len(w) == num_words for w in words)
    meta = torch.tensor(words, dtype=torch.uint32).view(torch.uint8).reshape(len(words), num_words * 4)
    return ttnn.from_torch(
        meta,
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(core_grid, [1, num_words * 4], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )


def _retile_8x32_run(a, out, compute_kernel, w=None, no_copies=False):
    """out = compute(a) through 32x32 -> [8, 32] -> compute -> [8, 32] -> 32x32 on a's shard grid.

    compute_kernel works one [8, K] row slice at a time; with weights w it is a matmul, out [M, N]; without, a copy,
    out [M, K]. w: a ttnn tensor (sharded [K, N], 32x32 tiles) or a CompressedTensor (+ its per-tile format table);
    resident in L1 either way. Either a or out may be in [8, 32] tiles instead, which skips that
    side's retile (the split or the join alone is then checked against the host's [8, 32] tilizer).
    """
    for t in (a, out):
        assert t.dtype == ttnn.bfloat16, "bf16 only"
        assert list(t.tile.tile_shape) in ([32, 32], [8, 32])
    core_grid = a.memory_config().shard_spec.grid
    rows, k = a.memory_config().shard_spec.shape
    out_rows, n = out.memory_config().shard_spec.shape
    assert out_rows == rows and rows % 32 == 0 and k % 32 == 0 and n % 32 == 0
    compressed = isinstance(w, CompressedTensor)
    if w is None:
        assert n == k, "copy: output shard == input shard"
    elif compressed:
        assert list(w.shape) == [k, n], "compressed weights: one [K, N] shard (one core)"
    else:
        assert list(w.memory_config().shard_spec.shape) == [k, n], "weights: one [K, N] shard per core"
    k_tiles, out_w = k // 32, n // 32
    meta = _meta_tensor(w, core_grid, k_tiles, out_w, a.device()) if compressed else None

    in_cb, w_cb, in_8_cb, out_8_cb, out_cb = 0, 1, 2, 3, 16
    args = [
        ("in_cb", in_cb),
        ("w_cb", w_cb),
        ("in_8_cb", in_8_cb),
        ("out_8_cb", out_8_cb),
        ("out_cb", out_cb),
        ("k_tiles", k_tiles),
        ("out_w", out_w),
        ("row_tiles", rows // 32),
        # a compressed shard is one CB page
        ("w_tiles", 0 if w is None else 1 if compressed else k_tiles * out_w),
        ("meta_addr", meta.buffer_address() if compressed else 0),
        ("in_8x32", int(list(a.tile.tile_shape) == [8, 32])),
        ("out_8x32", int(list(out.tile.tile_shape) == [8, 32])),
        ("no_copies", int(no_copies)),
    ]

    def kernel(name, config):
        return ttnn.KernelDescriptor(
            kernel_source=f"{KERNELS}/{name}",
            core_ranges=core_grid,
            named_compile_time_args=args,
            runtime_args=[],
            config=config,
        )

    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(in_cb, a),
        ttnn.cb_descriptor_from_sharded_tensor(out_cb, out),
        _cb_8x32(in_8_cb, 2 * k_tiles, core_grid),
        _cb_8x32(out_8_cb, 2 * out_w, core_grid),
    ]
    tensors = [a, out]
    if compressed:
        cbs += w.cb_descriptor_from_compressed_tensor(w_cb)
        tensors = [a, w.get_data_tensor(), meta, out]
    elif w is not None:
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(w_cb, w))
        tensors = [a, w, out]
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel("retile_split_reader.cpp", ttnn.ReaderConfigDescriptor()),
            kernel("retile_join_writer.cpp", ttnn.WriterConfigDescriptor()),
            kernel(
                compute_kernel,
                ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False),
            ),
        ],
        semaphores=[],
        cbs=cbs,
    )
    return ttnn.generic_op(tensors, program)


def _single_core_l1(device, shape, dtype, torch_tensor=None, tile_h=32):
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, list(shape), ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16) if torch_tensor is None else torch_tensor,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mem_config,
        tile=ttnn.Tile([tile_h, 32]),
    )


@pytest.mark.parametrize("in_tile,out_tile", [(32, 32), (32, 8), (8, 32)], ids=["roundtrip", "split_only", "join_only"])
@pytest.mark.parametrize("M,K", [(32, 64), (64, 256), (32, 2048), (128, 2048), (32, 6144)])
def test_retile_8x32_copy(device, M, K, in_tile, out_tile):
    """roundtrip: the whole bridge. split_only / join_only: one side tilized on the host in [8, 32] tiles."""
    torch.manual_seed(0)
    torch_a = torch.randn((M, K), dtype=torch.bfloat16)
    a = _single_core_l1(device, (M, K), ttnn.bfloat16, torch_a, tile_h=in_tile)
    out = _single_core_l1(device, (M, K), ttnn.bfloat16, tile_h=out_tile)
    out = ttnn.to_torch(_retile_8x32_run(a, out, "retile_copy_compute.cpp"))
    mismatched = (out != torch_a).sum().item()
    assert mismatched == 0, f"{mismatched} of {M * K} elements differ"


# GLM-5.3 routed expert: gate/up K = H = 6144, down K = I = 2048. N is a slice of a core's columns (<= 16 tiles: the
# Dense DEST layout in half-sync DEST).
@pytest.mark.parametrize("w_dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b], ids=["bfp4", "bfp8"])
@pytest.mark.parametrize(
    "M,K,N",
    [
        (32, 256, 64),
        (64, 2048, 256),
        (32, 2048, 512),
        (128, 2048, 64),
        (32, 6144, 64),
    ],  # K = 6144: x and W must fit one L1
)
def test_retile_8x32_custom_mm(device, M, K, N, w_dtype):
    """x [M, K] @ W [K, N]: 32x32 x -> [8, 32] -> custom_mm (non-compressed) -> [8, 32] -> 32x32 out."""
    torch.manual_seed(0)
    torch_x = torch.randn((M, K), dtype=torch.bfloat16)
    torch_w = torch.randn((K, N), dtype=torch.bfloat16) / K**0.5
    x = _single_core_l1(device, (M, K), ttnn.bfloat16, torch_x)
    w = _single_core_l1(device, (K, N), w_dtype, torch_w)
    out = _single_core_l1(device, (M, N), ttnn.bfloat16)
    out = ttnn.to_torch(_retile_8x32_run(x, out, "retile_custom_mm_compute.cpp", w=w))

    # Reference on the weights as the device holds them (block-float quantized).
    expected = torch_x.float() @ ttnn.to_torch(w).float()
    passing, pcc = comp_pcc(expected, out.float(), 0.99)
    logger.info(f"M={M} K={K} N={N} {w_dtype}: {pcc}")
    assert passing, pcc


# Per-tile format shares (bfp8, bfp4, bfp2, zero). glm: the GLM-5.3 routed-expert BSPM archive, all layers
# (target_3_75_32x32).
FORMAT_SHARES = {
    "bfp8": (1, 0, 0, 0),
    "bfp4": (0, 1, 0, 0),
    "mixed": (0.25, 0.25, 0.25, 0.25),
    "glm": (0, 0.695, 0.249, 0.056),
}


def _random_assignment(k_tiles, n_tiles, shares, seed=0):
    """A (k_tiles, n_tiles) per-tile format map, CompressedTensor codes (0 bfp8, 1 bfp4, 2 bfp2, 3 zero), with these
    shares, tiles placed at random."""
    counts = np.floor(np.array(shares) * k_tiles * n_tiles).astype(int)
    counts[int(np.argmax(shares))] += k_tiles * n_tiles - counts.sum()
    codes = np.repeat(np.arange(4), counts)
    np.random.default_rng(seed).shuffle(codes)
    return codes.reshape(k_tiles, n_tiles).astype(np.uint8)


@pytest.mark.parametrize("formats", list(FORMAT_SHARES))
@pytest.mark.parametrize("M,K,N", [(32, 256, 64), (64, 2048, 256), (32, 2048, 512), (128, 2048, 64), (32, 6144, 64)])
def test_retile_8x32_compressed_mm(device, M, K, N, formats):
    """x [M, K] @ W [K, N]: 32x32 x -> [8, 32] -> compressed_custom_mm -> [8, 32] -> 32x32 out."""
    torch.manual_seed(0)
    torch_x = torch.randn((M, K), dtype=torch.bfloat16)
    torch_w = torch.randn((K, N)) / K**0.5
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    w = CompressedTensor(
        torch_w,
        _random_assignment(K // 32, N // 32, FORMAT_SHARES[formats]),
        device=device,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(core_grid, [K, N], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )
    x = _single_core_l1(device, (M, K), ttnn.bfloat16, torch_x)
    out = _single_core_l1(device, (M, N), ttnn.bfloat16)
    out = ttnn.to_torch(_retile_8x32_run(x, out, "retile_compressed_mm_compute.cpp", w=w))

    # Reference on the weights as compressed (each tile in its format, zero tiles zero).
    expected = torch_x.float() @ w.to_torch().float()
    passing, pcc = comp_pcc(expected, out.float(), 0.99)
    logger.info(f"M={M} K={K} N={N} {formats} {w.tile_counts}: {pcc}")
    assert passing, pcc


# Device time of the three middles at the same shapes. copy: the retile's own cost (out [M, K]); custom_mm: bfp4
# weights; compressed: the glm format map. Logged, not gated. Single core, all weights resident in L1.
@pytest.mark.parametrize("copies", [True, False], ids=["retile", "no_copies"])
@pytest.mark.parametrize("compute", ["copy", "custom_mm", "compressed"])
@pytest.mark.parametrize("M,K,N", [(32, 2048, 256), (128, 2048, 64), (32, 6144, 64)])
def test_retile_8x32_perf(device, M, K, N, compute, copies):
    """no_copies: the split and join skip their copies (timing the compute and CB flow alone; output is garbage)."""
    torch.manual_seed(0)
    torch_x = torch.randn((M, K), dtype=torch.bfloat16)
    torch_w = torch.randn((K, N)) / K**0.5
    x = _single_core_l1(device, (M, K), ttnn.bfloat16, torch_x)
    if compute == "copy":
        kernel, w, out_n = "retile_copy_compute.cpp", None, K
    elif compute == "custom_mm":
        kernel, w, out_n = "retile_custom_mm_compute.cpp", _single_core_l1(device, (K, N), ttnn.bfloat4_b, torch_w), N
    else:
        core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        w = CompressedTensor(
            torch_w,
            _random_assignment(K // 32, N // 32, FORMAT_SHARES["glm"]),
            device=device,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(core_grid, [K, N], ttnn.ShardOrientation.ROW_MAJOR),
            ),
        )
        kernel, out_n = "retile_compressed_mm_compute.cpp", N
    out = _single_core_l1(device, (M, out_n), ttnn.bfloat16)
    _retile_8x32_run(x, out, kernel, w=w, no_copies=not copies)  # (warm: program build)

    def run():
        for _ in range(PERF_RUNS):
            _retile_8x32_run(x, out, kernel, w=w, no_copies=not copies)

    t = op_device_times(device, run, {"retile": KERNELS})["retile"][-PERF_RUNS:]
    assert len(t) == PERF_RUNS, f"{len(t)} programs profiled, expected {PERF_RUNS}"
    us = median_us(t)
    slices = M // 8
    logger.info(
        f"PERF {compute:10s} {'retile' if copies else 'no_copies':9s} M={M:3d} K={K} N={N:3d}: {us:7.1f} us median (min {min(t) / 1e3:.1f}, "
        f"max {max(t) / 1e3:.1f}); {us / slices:.2f} us per 8-row slice"
    )


# ---------------------------------------------------------------------------------------------------------------------
# [32, 32] activation tiles: compressed_custom_mm with full_in0 (the LLK of 6a4bf941338, ported) - no retile
# ---------------------------------------------------------------------------------------------------------------------


def _compressed_weights(device, torch_w, formats, seed=0):
    """torch_w [K, N] compressed on one core (one [K, N] shard), tiles in the formats of FORMAT_SHARES[formats]."""
    k, n = torch_w.shape
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    return CompressedTensor(
        torch_w,
        _random_assignment(k // 32, n // 32, FORMAT_SHARES[formats], seed),
        device=device,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(core_grid, [k, n], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )


def mm_32x32(x, w, out, rt_per_call=None):
    """out [M, N] = x [M, K] @ w on x's shard grid, x and out in 32x32 tiles, w one [K, N] shard: a CompressedTensor
    (compressed_custom_mm, full_in0) or a ttnn tensor in one format (the standard matmul_block_k, the baseline).

    rt_per_call: x tile-rows per matmul call (rt_dim); default as many as DEST holds (8 // out_w)."""
    compressed = isinstance(w, CompressedTensor)
    core_grid = x.memory_config().shard_spec.grid
    rows, k = x.memory_config().shard_spec.shape
    out_rows, n = out.memory_config().shard_spec.shape
    w_shape = list(w.shape) if compressed else list(w.memory_config().shard_spec.shape)
    assert out_rows == rows and rows % 32 == 0 and w_shape == [k, n]
    assert x.dtype in (ttnn.bfloat16, ttnn.bfloat8_b) and out.dtype == ttnn.bfloat16, "x bf16 or bfp8, out bf16"
    for t in (x, out):
        assert list(t.tile.tile_shape) == [32, 32]
    k_tiles, out_w, row_tiles = k // 32, n // 32, rows // 32
    rt_per_call = rt_per_call or max(1, 8 // out_w)
    meta = _meta_tensor(w, core_grid, k_tiles, out_w, x.device()) if compressed else None

    in_cb, w_cb, out_cb = 0, 1, 16
    args = [
        ("in_cb", in_cb),
        ("w_cb", w_cb),
        ("out_cb", out_cb),
        ("in_tiles", row_tiles * k_tiles),
        ("w_tiles", 1 if compressed else k_tiles * out_w),  # (a compressed shard is one CB page)
        ("k_tiles", k_tiles),
        ("out_w", out_w),
        ("row_tiles", row_tiles),
        ("rt_per_call", rt_per_call),
        ("meta_addr", meta.buffer_address() if compressed else 0),
    ]

    def kernel(name, config):
        return ttnn.KernelDescriptor(
            kernel_source=f"{KERNELS}/{name}",
            core_ranges=core_grid,
            named_compile_time_args=args,
            runtime_args=[],
            config=config,
        )

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel("sharded_reader.cpp", ttnn.ReaderConfigDescriptor()),
            kernel(
                "compressed_mm_32x32_compute.cpp" if compressed else "matmul_32x32_compute.cpp",
                ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False),
            ),
        ],
        semaphores=[],
        cbs=[
            ttnn.cb_descriptor_from_sharded_tensor(in_cb, x),
            ttnn.cb_descriptor_from_sharded_tensor(out_cb, out),
            *(
                w.cb_descriptor_from_compressed_tensor(w_cb)
                if compressed
                else [ttnn.cb_descriptor_from_sharded_tensor(w_cb, w)]
            ),
        ],
    )
    tensors = [x, w.get_data_tensor(), meta, out] if compressed else [x, w, out]
    return ttnn.generic_op(tensors, program)


# x_dtype: bfp8 as in production (the flat expert's x and h after the tilize), or bf16.
X_DTYPES = {"x_bfp8": ttnn.bfloat8_b, "x_bf16": ttnn.bfloat16}


# K = 6144 is GLM gate/up in one call (kt_dim 192); K = 8128 is the kt_dim 254 cap. (96, 2048, 128): two tile-rows a
# call, then one.
@pytest.mark.parametrize("x_dtype", list(X_DTYPES))
@pytest.mark.parametrize("formats", list(FORMAT_SHARES))
@pytest.mark.parametrize("rt", ["max_rt", "rt1"])
@pytest.mark.parametrize(
    "M,K,N",
    [
        (32, 256, 64),
        (64, 2048, 256),
        (128, 2048, 64),
        (96, 2048, 128),
        (32, 4096, 64),
        (32, 6144, 64),
        (64, 6144, 32),
        (32, 8128, 32),
    ],
)
def test_compressed_mm_32x32(device, M, K, N, rt, formats, x_dtype):
    """x [M, K] @ W [K, N]: 32x32 x -> compressed_custom_mm (full_in0, rt_dim tile-rows a call) -> 32x32 out."""
    torch.manual_seed(0)
    torch_x = torch.randn((M, K), dtype=torch.bfloat16)
    w = _compressed_weights(device, torch.randn((K, N)) / K**0.5, formats)
    x = _single_core_l1(device, (M, K), X_DTYPES[x_dtype], torch_x)
    out = _single_core_l1(device, (M, N), ttnn.bfloat16)
    out = ttnn.to_torch(mm_32x32(x, w, out, rt_per_call=1 if rt == "rt1" else None))

    expected = ttnn.to_torch(x).float() @ w.to_torch().float()
    passing, pcc = comp_pcc(expected, out.float(), 0.99)
    logger.info(f"32x32 M={M} K={K} N={N} {rt} {formats} {x_dtype} {w.tile_counts}: {pcc}")
    assert passing, pcc


# Bytes of a compressed tile by CompressedTensor code (0 bfp8, 1 bfp4, 2 bfp2, 3 zero: no bytes).
COMPRESSED_TILE_BYTES = (1088, 576, 320, 0)
W_PAGE = 16  # the K-block kernel's weight CB page: every compressed tile size is a multiple of it


def mm_32x32_kblock(x, w, out, k_block, fp32=False, full_sync=False):
    """out = x @ w as the flat routed expert blocks K: one compressed_custom_mm call per k_block K tiles, all of them
    accumulating into the same DEST tiles. x [M, K] (bf16 or bfp8), w a one-core CompressedTensor [K, N]; fp32 /
    full_sync: the DEST accumulation and sync mode (the M x N output tiles must fit the sync region)."""
    device = x.device()
    core_grid = x.memory_config().shard_spec.grid
    m, k = x.shape
    n = w.shape[1]
    k_tiles, out_w, row_tiles = k // 32, n // 32, m // 32
    assert k_tiles % k_block == 0 and row_tiles * out_w <= (16 if full_sync else 8) // (2 if fp32 else 1)
    n_blocks = k_tiles // k_block

    # x K-block-major: block b is x[:, b*k_block*32 : (b+1)*k_block*32], its [row_tiles][k_block] tiles together
    x_host = ttnn.to_torch(x)
    x_blocked = x_host.reshape(m, n_blocks, k_block * 32).permute(1, 0, 2).reshape(n_blocks * m, k_block * 32)
    x_blk = _single_core_l1(device, tuple(x_blocked.shape), x.dtype, x_blocked)

    # The table: n_blocks block sizes (16-byte pages), then each block's per-tile format metadata
    codes = np.asarray(w.get_assignment_per_shard(ttnn.CoreCoord(0, 0))).reshape(k_tiles, out_w)
    pages, metas = [], []
    for b in range(n_blocks):
        blk = codes[b * k_block : (b + 1) * k_block]
        size = sum(COMPRESSED_TILE_BYTES[int(c)] for c in blk.flat)
        assert size % W_PAGE == 0
        pages.append(size // W_PAGE)
        metas.append(gen_metadata_for_core(blk.flatten(), k_block, out_w))
    meta_words = max(len(mw) for mw in metas) + 1  # (+1: a block's metadata read may look one word past its end)
    words = pages + [v for mw in metas for v in mw + [0] * (meta_words - len(mw))]
    meta_bytes = torch.tensor(words, dtype=torch.uint32).view(torch.uint8).reshape(1, len(words) * 4)
    meta = ttnn.from_torch(
        meta_bytes,
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(core_grid, [1, len(words) * 4], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )

    in_cb, w_cb, out_cb = 0, 1, 16
    w_bytes = sum(pages) * W_PAGE
    args = [
        ("in_cb", in_cb),
        ("w_cb", w_cb),
        ("out_cb", out_cb),
        ("in_tiles", n_blocks * row_tiles * k_block),
        ("w_tiles", sum(pages)),
        ("k_block", k_block),
        ("n_blocks", n_blocks),
        ("out_w", out_w),
        ("row_tiles", row_tiles),
        ("meta_addr", meta.buffer_address()),
        ("meta_words", meta_words),
    ]

    def kernel(name, config):
        return ttnn.KernelDescriptor(
            kernel_source=f"{KERNELS}/{name}",
            core_ranges=core_grid,
            named_compile_time_args=args,
            runtime_args=[],
            config=config,
        )

    (w_desc,) = w.cb_descriptor_from_compressed_tensor(w_cb)
    w_desc.total_size = max(w.max_shard_size, W_PAGE)
    w_desc.format_descriptors = [
        ttnn.CBFormatDescriptor(
            buffer_index=w_cb,
            data_format=ttnn.bfloat8_b,
            page_size=W_PAGE,
            tile=ttnn.TileDescriptor(ttnn.Tile([32, 32])),
        )
    ]
    assert w_bytes <= w_desc.total_size
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel("sharded_reader.cpp", ttnn.ReaderConfigDescriptor()),
            kernel(
                "compressed_mm_kblock_compute.cpp",
                ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=fp32, dst_full_sync_en=full_sync
                ),
            ),
        ],
        semaphores=[],
        cbs=[
            ttnn.cb_descriptor_from_sharded_tensor(in_cb, x_blk),
            ttnn.cb_descriptor_from_sharded_tensor(out_cb, out),
            w_desc,
        ],
    )
    return ttnn.generic_op([x_blk, w.get_data_tensor(), meta, out], program)


# K blocks of 8 tiles, as the flat routed expert streams gate/up (kKBlk); K = 6144 is GLM gate/up, 2048 its down.
@pytest.mark.parametrize("x_dtype", list(X_DTYPES))
@pytest.mark.parametrize("formats", list(FORMAT_SHARES))
@pytest.mark.parametrize("k_block", [8, 2, 32])
@pytest.mark.parametrize("M,K,N", [(32, 256, 64), (64, 2048, 128), (128, 2048, 64), (32, 2048, 256), (32, 6144, 64)])
def test_compressed_mm_kblock(device, M, K, N, k_block, formats, x_dtype):
    """K-block accumulation: one compressed call per k_block K tiles into the same DEST tiles must give the same bits
    as one call over all of K, and match x @ W."""
    if (K // 32) % k_block:
        pytest.skip(f"K = {K} is not a whole number of {k_block}-tile blocks")
    torch.manual_seed(0)
    torch_x = torch.randn((M, K), dtype=torch.bfloat16)
    w = _compressed_weights(device, torch.randn((K, N)) / K**0.5, formats)
    x = _single_core_l1(device, (M, K), X_DTYPES[x_dtype], torch_x)
    blocked = ttnn.to_torch(mm_32x32_kblock(x, w, _single_core_l1(device, (M, N), ttnn.bfloat16), k_block)).float()
    whole = ttnn.to_torch(mm_32x32(x, w, _single_core_l1(device, (M, N), ttnn.bfloat16))).float()

    expected = ttnn.to_torch(x).float() @ w.to_torch().float()
    _, pcc = comp_pcc(expected, blocked, 0.99)
    max_diff = (blocked - whole).abs().max().item()
    logger.info(f"kblock M={M} K={K} N={N} k_block={k_block} {formats} {x_dtype}: pcc {pcc}, vs one call {max_diff}")
    assert pcc >= 0.99, pcc
    assert torch.equal(blocked, whole), f"K blocks differ from one call over K: max |diff| {max_diff}"


# The flat routed expert's DEST modes: gate/up accumulates in fp32, half-sync (4 tiles: GLM-5.3's row passes of two
# row tiles x one gate/up pair) or full-sync (8 tiles: wide 16-column-unit blocks); down in fp32 full-sync with the
# combine. bf16_full: 16 Default tiles a call.
DEST_MODES = {"fp32_half": (True, False), "fp32_full": (True, True), "bf16_full": (False, True)}


@pytest.mark.parametrize("x_dtype", list(X_DTYPES))
@pytest.mark.parametrize("formats", ["bfp4", "glm"])
@pytest.mark.parametrize(
    "dest,M,K,N",
    [
        ("fp32_half", 64, 2048, 64),
        ("fp32_half", 128, 2048, 32),
        ("fp32_half", 32, 6144, 128),
        ("fp32_full", 64, 2048, 128),
        ("fp32_full", 32, 2048, 256),
        ("bf16_full", 128, 2048, 128),
        ("bf16_full", 64, 2048, 256),
    ],
)
def test_compressed_mm_kblock_dest(device, dest, M, K, N, formats, x_dtype):
    """K blocks of 8 in production's DEST modes. fp32: matches x @ W more closely than the same blocks accumulated in
    a 16-bit DEST (so it really accumulates in fp32). bf16_full: bit-identical to one call over K a tile-row."""
    fp32, full_sync = DEST_MODES[dest]
    torch.manual_seed(0)
    torch_x = torch.randn((M, K), dtype=torch.bfloat16)
    w = _compressed_weights(device, torch.randn((K, N)) / K**0.5, formats)
    x = _single_core_l1(device, (M, K), X_DTYPES[x_dtype], torch_x)
    expected = ttnn.to_torch(x).float() @ w.to_torch().float()

    def run(fp32, full_sync):
        out = _single_core_l1(device, (M, N), ttnn.bfloat16)
        return ttnn.to_torch(mm_32x32_kblock(x, w, out, 8, fp32=fp32, full_sync=full_sync)).float()

    out = run(fp32, full_sync)
    _, pcc = comp_pcc(expected, out, 0.99)
    err = (out - expected).abs().mean().item()
    if fp32:
        ref = run(False, False)  # (the same blocks in a 16-bit half-sync DEST: <= 8 tiles always fit)
        ref_err = (ref - expected).abs().mean().item()
    else:
        ref = ttnn.to_torch(mm_32x32(x, w, _single_core_l1(device, (M, N), ttnn.bfloat16), rt_per_call=1)).float()
        ref_err = (ref - expected).abs().mean().item()
    logger.info(
        f"kblock {dest} M={M} K={K} N={N} {formats} {x_dtype}: pcc {pcc}, mean |err| {err:.3e} "
        f"(16-bit / one call: {ref_err:.3e})"
    )
    assert pcc >= 0.99, pcc
    if fp32:
        assert err < ref_err, f"fp32 DEST no closer to x @ W than a 16-bit one: {err} vs {ref_err}"
    else:
        assert torch.equal(out, ref), "full-sync K blocks differ from one call over K"


BFP4_TILE_BYTES = 576  # (the flat expert's weight ring: bfp4-tile pages, one slot of a block's bfp4 size a block)


def mm_32x32_ring(x, w, out, k_block, kmajor=False, per_row=False, fp32=False):
    """out = x @ w with the flat routed expert's addressing: every compressed K block in its own fixed bfp4-sized slot
    of a weight ring (bfp4-tile pages), found by tile index, nothing popped. x is laid K-block-major (kmajor False:
    gate/up's x blocks) or k-major [K tiles][M tiles] (kmajor True: down's h), the latter read one call per row tile
    with per_row. Every block must fit its slot: no bfp8 tile."""
    device = x.device()
    core_grid = x.memory_config().shard_spec.grid
    m, k = x.shape
    n = w.shape[1]
    k_tiles, out_w, row_tiles = k // 32, n // 32, m // 32
    assert k_tiles % k_block == 0
    n_blocks = k_tiles // k_block
    slot_bytes = k_block * out_w * BFP4_TILE_BYTES

    # x: K-block-major ([b][row][k in block]) or k-major ([k][row]) tiles, as one [row tiles x K-ish] shard
    x_host = ttnn.to_torch(x)
    tiles = x_host.reshape(row_tiles, 32, k_tiles, 32).permute(0, 2, 1, 3)  # [r][k] tiles
    if kmajor:
        order = tiles.permute(1, 0, 2, 3)  # [k][r]
    else:
        order = tiles.reshape(row_tiles, n_blocks, k_block, 32, 32).permute(1, 0, 2, 3, 4)  # [b][r][k]
    x_arr = order.reshape(-1, 32)  # [tiles x 32, 32]: tile i is rows 32 i .. (CB order)
    x_dev = _single_core_l1(device, tuple(x_arr.shape), x.dtype, x_arr)

    # W: block b's compressed bytes at the start of slot b
    codes = np.asarray(w.get_assignment_per_shard(ttnn.CoreCoord(0, 0))).reshape(k_tiles, out_w)
    assert not (codes == 0).any(), "a bfp8 tile can overflow its block's bfp4-sized slot"
    data = ttnn.to_torch(w.get_data_tensor()).reshape(-1).to(torch.uint8)
    slots = torch.zeros(n_blocks * slot_bytes, dtype=torch.uint8)
    metas, src = [], 0
    for b in range(n_blocks):
        blk = codes[b * k_block : (b + 1) * k_block]
        size = sum(COMPRESSED_TILE_BYTES[int(c)] for c in blk.flat)
        slots[b * slot_bytes : b * slot_bytes + size] = data[src : src + size]
        src += size
        metas.append(gen_metadata_for_core(blk.flatten(), k_block, out_w))
    meta_words = max(len(mw) for mw in metas) + 1
    words = [v for mw in metas for v in mw + [0] * (meta_words - len(mw))]

    def l1_bytes(t):
        return ttnn.from_torch(
            t.reshape(1, -1),
            dtype=ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(core_grid, [1, t.numel()], ttnn.ShardOrientation.ROW_MAJOR),
            ),
        )

    w_dev = l1_bytes(slots)
    meta = l1_bytes(torch.tensor(words, dtype=torch.uint32).view(torch.uint8))

    in_cb, w_cb, out_cb = 0, 1, 16
    w_pages = n_blocks * k_block * out_w
    args = [
        ("in_cb", in_cb),
        ("w_cb", w_cb),
        ("out_cb", out_cb),
        ("in_tiles", n_blocks * row_tiles * k_block),
        ("w_tiles", w_pages),
        ("k_block", k_block),
        ("n_blocks", n_blocks),
        ("out_w", out_w),
        ("row_tiles", row_tiles),
        ("meta_addr", meta.buffer_address()),
        ("meta_words", meta_words),
        ("kmajor", int(kmajor)),
        ("per_row", int(per_row)),
    ]

    def kernel(name, config):
        return ttnn.KernelDescriptor(
            kernel_source=f"{KERNELS}/{name}",
            core_ranges=core_grid,
            named_compile_time_args=args,
            runtime_args=[],
            config=config,
        )

    w_desc = ttnn.cb_descriptor_from_sharded_tensor(w_cb, w_dev)
    w_desc.format_descriptors = [
        ttnn.CBFormatDescriptor(
            buffer_index=w_cb,
            data_format=ttnn.bfloat4_b,
            page_size=BFP4_TILE_BYTES,
            tile=ttnn.TileDescriptor(ttnn.Tile([32, 32])),
        )
    ]
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel("sharded_reader.cpp", ttnn.ReaderConfigDescriptor()),
            kernel(
                "compressed_mm_ring_compute.cpp",
                ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=fp32),
            ),
        ],
        semaphores=[],
        cbs=[
            ttnn.cb_descriptor_from_sharded_tensor(in_cb, x_dev),
            ttnn.cb_descriptor_from_sharded_tensor(out_cb, out),
            w_desc,
        ],
    )
    return ttnn.generic_op([x_dev, w_dev, meta, out], program)


# The flat expert's two addressing patterns: gate/up (K blocks of 8, x K-block-major) and down (GLM-5.3: K blocks of
# 2 x 6 columns, h k-major, one call a row tile). Ring slots are bfp4-sized, so the weights have no bfp8 tile.
@pytest.mark.parametrize("x_dtype", list(X_DTYPES))
@pytest.mark.parametrize("formats", ["bfp4", "glm"])
@pytest.mark.parametrize(
    "mode,M,K,N,k_block",
    [
        ("gate_up", 128, 2048, 64, 8),
        ("gate_up", 32, 6144, 64, 8),
        ("down_rows", 128, 2048, 64, 2),
        ("down_rows", 64, 1024, 128, 4),
        ("down_one_call", 64, 2048, 96, 2),
        ("down_rows", 32, 2048, 192, 2),
    ],
)
def test_compressed_mm_ring(device, mode, M, K, N, k_block, formats, x_dtype):
    """Indexed ring slots (+ k-major activations) through the stride / tile-index API, fp32 DEST as the flat expert
    uses, against x @ W."""
    torch.manual_seed(0)
    torch_x = torch.randn((M, K), dtype=torch.bfloat16)
    w = _compressed_weights(device, torch.randn((K, N)) / K**0.5, formats)
    x = _single_core_l1(device, (M, K), X_DTYPES[x_dtype], torch_x)
    expected = ttnn.to_torch(x).float() @ w.to_torch().float()
    fp32 = (M // 32) * (N // 32) <= 4
    out = mm_32x32_ring(
        x,
        w,
        _single_core_l1(device, (M, N), ttnn.bfloat16),
        k_block,
        kmajor=mode != "gate_up",
        per_row=mode == "down_rows",
        fp32=fp32,
    )
    out = ttnn.to_torch(out).float()
    _, pcc = comp_pcc(expected, out, 0.99)
    logger.info(f"ring {mode} M={M} K={K} N={N} k_block={k_block} {formats} {x_dtype} fp32={fp32}: pcc {pcc}")
    assert pcc >= 0.999, pcc


# The 32x32 weight variants: plain bfp4 through the standard matmul (the flat expert's path today, the baseline);
# compressed_custom_mm with every tile bfp4 (the compressed LLK, no format mixing); compressed with the glm format map.
WEIGHTS_32x32 = ["plain_bfp4", "compressed_bfp4", "compressed_glm"]


def _weights_32x32(device, torch_w, kind):
    if kind == "plain_bfp4":
        return _single_core_l1(device, tuple(torch_w.shape), ttnn.bfloat4_b, torch_w.bfloat16())
    return _compressed_weights(device, torch_w, kind.removeprefix("compressed_"))


def _dequantized(w):
    return w.to_torch().float() if isinstance(w, CompressedTensor) else ttnn.to_torch(w).float()


@pytest.mark.parametrize("x_dtype", list(X_DTYPES))
@pytest.mark.parametrize(
    "M,K,N", [(32, 256, 64), (64, 2048, 256), (128, 2048, 64), (96, 2048, 128), (32, 4096, 64), (32, 6144, 64)]
)
def test_mm_32x32_compare(device, M, K, N, x_dtype):
    """Accuracy of the three 32x32 weight variants on the same x and W: PCC against the weights each one holds (kernel
    correctness) and against the original fp32 W (what the format costs). Plain and compressed bfp4 must agree."""
    torch.manual_seed(0)
    torch_x = torch.randn((M, K), dtype=torch.bfloat16)
    # (bf16-representable, so plain and compressed quantize the same values to bfp4)
    torch_w = (torch.randn((K, N)) / K**0.5).bfloat16().float()
    x = _single_core_l1(device, (M, K), X_DTYPES[x_dtype], torch_x)
    x_held = ttnn.to_torch(x).float()  # (x as the device holds it: bfp8-quantized with x_bfp8)
    exact = torch_x.float() @ torch_w
    outs = {}
    for kind in WEIGHTS_32x32:
        w = _weights_32x32(device, torch_w, kind)
        out = ttnn.to_torch(mm_32x32(x, w, _single_core_l1(device, (M, N), ttnn.bfloat16))).float()
        own = x_held @ _dequantized(w)
        _, pcc_own = comp_pcc(own, out, 0.99)
        _, pcc_exact = comp_pcc(exact, out, 0.0)
        outs[kind] = (out, _dequantized(w), pcc_own)
        logger.info(
            f"ACC {x_dtype} {kind:15s} M={M:3d} K={K} N={N:3d}: pcc vs own x, W {pcc_own:.6f}, "
            f"vs bf16 x, fp32 W {pcc_exact:.6f}"
        )
    for kind, (_, _, pcc_own) in outs.items():
        assert pcc_own >= 0.99, f"{kind}: {pcc_own}"
    (plain, w_plain, _), (comp, w_comp, _) = outs["plain_bfp4"], outs["compressed_bfp4"]
    same_w = torch.equal(w_plain, w_comp)
    diff = (plain - comp).abs()
    assert same_w and torch.equal(
        plain, comp
    ), "compressed_custom_mm on all-bfp4 weights must match the standard matmul"
    logger.info(
        f"ACC {x_dtype} plain vs compressed bfp4: same weights {same_w}, outputs bit-equal {torch.equal(plain, comp)}, "
        f"max |diff| {diff.max().item():.3g} (output max |y| {plain.abs().max().item():.3g})"
    )


@pytest.mark.parametrize("x_dtype", list(X_DTYPES))
@pytest.mark.parametrize("kind", WEIGHTS_32x32)
@pytest.mark.parametrize("M,K,N", [(32, 2048, 256), (128, 2048, 64), (64, 4096, 64)])
def test_mm_32x32_perf(device, M, K, N, kind, x_dtype):
    """Device time of the three 32x32 weight variants (and of test_retile_8x32_perf's shapes). Logged, not gated."""
    torch.manual_seed(0)
    w = _weights_32x32(device, torch.randn((K, N)) / K**0.5, kind)
    x = _single_core_l1(device, (M, K), X_DTYPES[x_dtype], torch.randn((M, K), dtype=torch.bfloat16))
    out = _single_core_l1(device, (M, N), ttnn.bfloat16)
    mm_32x32(x, w, out)  # (warm: program build)

    def run():
        for _ in range(PERF_RUNS):
            mm_32x32(x, w, out)

    t = op_device_times(device, run, {"mm": KERNELS})["mm"][-PERF_RUNS:]
    assert len(t) == PERF_RUNS, f"{len(t)} programs profiled, expected {PERF_RUNS}"
    us = median_us(t)
    logger.info(
        f"PERF 32x32 {x_dtype} {kind:15s} M={M:3d} K={K} N={N:3d}: {us:7.1f} us median (min {min(t) / 1e3:.1f}, "
        f"max {max(t) / 1e3:.1f}); {2 * M * K * N / us / 1e6:.2f} TFLOP/s"
    )
