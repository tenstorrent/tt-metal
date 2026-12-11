# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark: the flat routed expert's matmul calls, plain bfp4 vs compressed_custom_mm, at production call shapes
(kernels/call_bench_compute.cpp). Single core, operands resident in L1. Time per repetition is the slope between
reps=1 and reps=REPS (launch overhead removed). Logged, not gated."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_b1.compressed_tensor import CompressedTensor
from models.demos.deepseek_v3_b1.micro_ops.matmul_custom_compressed.op import gen_metadata_for_core
from tt_py_test_utils_common.moe_block_op_checks import median_us, op_device_times
from tt_py_test_utils_common.utility_functions import comp_pcc

_spec = importlib.util.spec_from_file_location("retile", Path(__file__).parent / "test_retile_8x32.py")
rt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rt)

REPS = 16
RUNS = 5


def _codes(kt, ct, k_block, kind, seed=0):
    if kind in ("plain_bfp4", "comp_bfp4"):
        return np.ones((kt, ct), np.uint8)
    if kind == "comp_bfp2":
        return np.full((kt, ct), 2, np.uint8)
    codes = rt._random_assignment(kt, ct, rt.FORMAT_SHARES["glm"], seed)
    if kind == "comp_glm_sorted":  # formats clustered inside each K block: bfp4 run, then bfp2, then zero
        blocks = codes.reshape(kt // k_block, k_block * ct)
        codes = np.sort(blocks, axis=1).reshape(kt, ct)
    return codes


def _program(device, mode, kind, x_dev, w_dev, meta, meta_words, out, k_block, n_blocks, out_w, row_tiles, reps):
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    compressed = kind != "plain_bfp4"
    in_cb, w_cb, out_cb = 0, 1, 16
    args = [
        ("in_cb", in_cb),
        ("w_cb", w_cb),
        ("out_cb", out_cb),
        ("in_tiles", n_blocks * row_tiles * k_block),
        ("w_tiles", n_blocks * k_block * out_w),
        ("k_block", k_block),
        ("n_blocks", n_blocks),
        ("out_w", out_w),
        ("row_tiles", row_tiles),
        ("meta_addr", meta.buffer_address() if compressed else 0),
        ("meta_words", meta_words),
        ("mode", mode),
        ("reps", reps),
        ("compressed", int(compressed)),
    ]

    def kernel(name, config):
        return ttnn.KernelDescriptor(
            kernel_source=f"{rt.KERNELS}/{name}",
            core_ranges=core_grid,
            named_compile_time_args=args,
            runtime_args=[],
            config=config,
        )

    w_desc = ttnn.cb_descriptor_from_sharded_tensor(w_cb, w_dev)
    if compressed:
        w_desc.format_descriptors = [
            ttnn.CBFormatDescriptor(
                buffer_index=w_cb,
                data_format=ttnn.bfloat4_b,
                page_size=rt.BFP4_TILE_BYTES,
                tile=ttnn.TileDescriptor(ttnn.Tile([32, 32])),
            )
        ]
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel("sharded_reader.cpp", ttnn.ReaderConfigDescriptor()),
            kernel(
                "call_bench_compute.cpp",
                ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, dst_full_sync_en=mode == 1
                ),
            ),
        ],
        semaphores=[],
        cbs=[
            ttnn.cb_descriptor_from_sharded_tensor(in_cb, x_dev),
            ttnn.cb_descriptor_from_sharded_tensor(out_cb, out),
            w_desc,
        ],
    )
    tensors = [x_dev, w_dev, out] + ([meta] if compressed else [])
    return lambda: ttnn.generic_op(tensors, program)


KINDS = ["plain_bfp4", "comp_bfp4", "comp_bfp2", "comp_glm", "comp_glm_sorted"]


# gate_up: GLM-5.3 gate/up core (2 rows x [gate|up] 2 tiles, K=6144 in blocks of 8). down: GLM-5.3 down core (6
# columns, K=2048 in blocks of 2, 4 row tiles, one call per row tile and block). down_flash: GLM-5.3-Flash (4 columns,
# blocks of 4).
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "shape,M,K,N,k_block",
    [("gate_up", 64, 6144, 64, 8), ("down", 128, 2048, 192, 2), ("down_flash", 128, 2048, 128, 4)],
)
def test_call_bench(device, shape, M, K, N, k_block, kind):
    torch.manual_seed(0)
    mode = 0 if shape == "gate_up" else 1
    k_tiles, out_w, row_tiles = K // 32, N // 32, M // 32
    n_blocks = k_tiles // k_block
    torch_x = torch.randn((M, K), dtype=torch.bfloat16)
    torch_w = torch.randn((K, N)) / K**0.5
    x = rt._single_core_l1(device, (M, K), ttnn.bfloat8_b, torch_x)

    # x in CB order: K-block-major [b][r][k] (gate/up) or k-major [k][r] (down)
    tiles = ttnn.to_torch(x).reshape(row_tiles, 32, k_tiles, 32).permute(0, 2, 1, 3)
    if mode == 1:
        order = tiles.permute(1, 0, 2, 3)
    else:
        order = tiles.reshape(row_tiles, n_blocks, k_block, 32, 32).permute(1, 0, 2, 3, 4)
    x_dev = rt._single_core_l1(device, (order.numel() // 32, 32), ttnn.bfloat8_b, order.reshape(-1, 32))
    x_ref = ttnn.to_torch(x).float()

    codes = _codes(k_tiles, out_w, k_block, kind)
    meta, meta_words = None, 0
    if kind == "plain_bfp4":
        w_dev = rt._single_core_l1(device, (K, N), ttnn.bfloat4_b, torch_w.bfloat16())
        w_ref = ttnn.to_torch(w_dev).float()
    else:
        core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        w = CompressedTensor(
            torch_w,
            codes,
            device=device,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(core_grid, [K, N], ttnn.ShardOrientation.ROW_MAJOR),
            ),
        )
        w_ref = w.to_torch().float()
        data = ttnn.to_torch(w.get_data_tensor()).reshape(-1).to(torch.uint8)
        slot_bytes = k_block * out_w * rt.BFP4_TILE_BYTES
        slots = torch.zeros(n_blocks * slot_bytes, dtype=torch.uint8)
        metas, src = [], 0
        for b in range(n_blocks):
            blk = codes[b * k_block : (b + 1) * k_block]
            size = sum(rt.COMPRESSED_TILE_BYTES[int(c)] for c in blk.flat)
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

    out = rt._single_core_l1(device, (M, N), ttnn.bfloat16)
    common = (device, mode, kind, x_dev, w_dev, meta, meta_words, out, k_block, n_blocks, out_w, row_tiles)
    one, many = _program(*common, 1), _program(*common, REPS)

    one()
    _, pcc = comp_pcc(x_ref @ w_ref, ttnn.to_torch(out).float(), 0.99)
    assert pcc >= 0.999, pcc
    many()

    def run():
        for _ in range(RUNS):
            one()
        for _ in range(RUNS):
            many()

    t = op_device_times(device, run, {"b": rt.KERNELS})["b"][-2 * RUNS :]
    t1, tn = median_us(t[:RUNS]), median_us(t[RUNS:])
    per_rep = (tn - t1) / (REPS - 1)
    tile_mults = row_tiles * k_tiles * out_w
    counts = np.bincount(codes.flatten(), minlength=4)
    logger.info(
        f"BENCH {shape:10s} {kind:16s} kblk={k_block} ct={out_w} rows={row_tiles}: {per_rep:7.2f} us/rep, "
        f"{per_rep * 1e3 / tile_mults:6.2f} ns/tile-mult (1 rep {t1:.1f} us, {REPS} reps {tn:.1f} us; "
        f"codes bfp4/bfp2/zero {counts[1]}/{counts[2]}/{counts[3]}; pcc {pcc:.5f})"
    )
