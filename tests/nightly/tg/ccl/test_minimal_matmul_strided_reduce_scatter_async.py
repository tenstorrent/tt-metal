# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import ttnn
from loguru import logger
from models.common.utility_functions import is_wormhole_b0

from tests.nightly.t3000.ccl.test_minimal_matmul_strided_reduce_scatter_async import (
    MinimalMatmulStridedReduceScatterTestConfig,
    create_global_semaphores,
    run_minimal_matmul_strided_reduce_scatter_impl,
)
from tests.ttnn.utils_for_testing import assert_program_cache_flat
from tt_py_test_utils_common.utility_functions import comp_pcc


def _make_fabric_router_config(max_packet_payload_size_bytes):
    config = ttnn._ttnn.fabric.FabricRouterConfig()
    config.max_packet_payload_size_bytes = max_packet_payload_size_bytes
    return config


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("num_links", [2], ids=["2link"])
@pytest.mark.parametrize("cluster_axis", [0, 1], ids=["axis_0", "axis_1"])
@pytest.mark.parametrize(
    "test_config",
    [
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=128,
                K=256,
                N=1024,
                dim=3,
                mm_block_m=64,
                mm_block_k=64,
                mm_block_n=64,
                mm_core_grid=ttnn.CoreCoord(8, 2),
                chunk_width_in_mm_blocks=1,
            ),
            id="medium_Nwt4_cwimb1",
            marks=pytest.mark.skip(reason="run manually"),
        ),
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=512,
                K=512,
                N=2048,
                dim=3,
                mm_block_m=128,
                mm_block_k=128,
                mm_block_n=128,
                mm_core_grid=ttnn.CoreCoord(8, 2),
                chunk_width_in_mm_blocks=2,
            ),
            id="large_Nwt8_cwimb2",
            marks=pytest.mark.skip(reason="run manually"),
        ),
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=512,
                K=256,
                N=2560,
                dim=3,
                mm_block_m=64,
                mm_block_k=64,
                mm_block_n=64,
                mm_core_grid=ttnn.CoreCoord(8, 2),
                chunk_width_in_mm_blocks=4,
            ),
            id="large_Nwt10_cwimb4",
            marks=pytest.mark.skip(reason="run manually"),
        ),
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=4096,
                K=512,
                N=2048,
                dim=3,
                mm_block_m=256,
                mm_block_k=256,
                mm_block_n=256,
                mm_core_grid=ttnn.CoreCoord(8, 4),
                chunk_width_in_mm_blocks=1,
            ),
            id="xlarge_4k_Nwt8_cwimb1",
            marks=pytest.mark.skip(reason="run manually"),
        ),
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=4096,
                K=512,
                N=4096,
                dim=3,
                mm_block_m=256,
                mm_block_k=256,
                mm_block_n=256,
                mm_core_grid=ttnn.CoreCoord(8, 4),
                chunk_width_in_mm_blocks=2,
            ),
            id="xlarge_4k_Nwt16_cwimb2",
            marks=pytest.mark.skip(reason="run manually"),
        ),
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=3072,
                K=512,
                N=4096,
                dim=3,
                mm_block_m=256,
                mm_block_k=256,
                mm_block_n=256,
                mm_core_grid=ttnn.CoreCoord(8, 6),
                chunk_width_in_mm_blocks=2,
            ),
            id="xlarge_4k_y6_Nwt16_cwimb2",
            marks=pytest.mark.skip(reason="run manually"),
        ),
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=512,
                K=256,
                N=1536,
                dim=3,
                mm_block_m=128,
                mm_block_k=64,
                mm_block_n=256,
                mm_core_grid=ttnn.CoreCoord(6, 2),
                chunk_width_in_mm_blocks=1,
            ),
            id="non_div_Wt_6x2_cwimb1",
            marks=pytest.mark.skip(reason="run manually"),
        ),
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=3072,
                K=512,
                N=5120,
                dim=3,
                mm_block_m=256,
                mm_block_k=128,
                mm_block_n=256,
                mm_core_grid=ttnn.CoreCoord(5, 6),
                chunk_width_in_mm_blocks=2,
                num_workers_per_link=4,
            ),
            id="non_div_Wt_large_5x6_cwimb2_rs4",
            marks=pytest.mark.skip(reason="run manually"),
        ),
        # Blackhole-only: BH compute grid is 12x10 (vs wormhole's 8x8).
        # x12_y8: 96 MM cores, RS cores at row 8 (within BH's 10-row grid).
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=9472,
                K=3456,
                N=5120,
                dim=3,
                mm_block_m=256,
                mm_block_k=128,
                mm_block_n=256,
                mm_core_grid=ttnn.CoreCoord(12, 8),
                chunk_width_in_mm_blocks=1,
                num_workers_per_link=5,
            ),
            id="bh_xlarge_9472_3456_5120_x12_y8_cwimb1_rs5",
            marks=pytest.mark.skip(reason="run manually"),
        ),
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=9472,
                K=3456,
                N=5120,
                dim=3,
                mm_block_m=256,
                mm_block_k=128,
                mm_block_n=256,
                mm_core_grid=ttnn.CoreCoord(8, 7),
                chunk_width_in_mm_blocks=2,
                num_workers_per_link=3,
            ),
            id="xlarge_9472_3456_5120_y7_cwimb1_rs3_fullgrid",
        ),
        # LTX video FFN ff2 (RowParallel reduce-scatter): per-device [4864,4096]@[4096,4096]
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=4864,
                K=4096,
                N=4096,
                dim=3,
                mm_block_m=256,
                mm_block_k=256,
                mm_block_n=256,
                mm_core_grid=ttnn.CoreCoord(12, 8),
                chunk_width_in_mm_blocks=1,
                subblock_h=2,
                subblock_w=2,
                num_workers_per_link=3,
            ),
            id="ltx_ff2_4864_4096_4096_x12_y8_b888",
        ),
        # Same 8/8/8 blocking, but handed over through a 2-block window. Unwindowed it does not fit:
        # the 19x11 tile resident shard leaves less L1 than 8/8/8's ~1.05 MB of matmul CBs need, and
        # the op throws at program validation. The window shrinks the shard to 2*8 x 11 tiles, which
        # is what makes the blocking reachable at all.
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=4864,
                K=4096,
                N=4096,
                dim=3,
                mm_block_m=256,
                mm_block_k=256,
                mm_block_n=256,
                mm_core_grid=ttnn.CoreCoord(12, 8),
                chunk_width_in_mm_blocks=1,
                subblock_h=2,
                subblock_w=2,
                num_workers_per_link=3,
                mm_window_blocks=2,
            ),
            id="ltx_ff2_4864_4096_4096_x12_y8_b888_window2",
        ),
        # LTX ff2, tuned: on the (12,8) grid (rows 8-9 reserved for RS workers)
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=4864,
                K=4096,
                N=4096,
                dim=3,
                mm_block_m=128,  # 4 tiles
                mm_block_k=160,  # 5 tiles
                mm_block_n=224,  # 7 tiles
                mm_core_grid=ttnn.CoreCoord(12, 8),
                chunk_width_in_mm_blocks=1,
                subblock_h=4,
                subblock_w=1,
                num_workers_per_link=3,
            ),
            id="ltx_ff2_4864_4096_4096_x12_y8_b457",
        ),
        # Same shape/blocking, but the MM output is handed over through a rolling 3-block L1 window
        # instead of staying fully resident. Mt_per_core=19 with mm_block_ht=4 gives 5 M blocks per
        # core, so a 3-deep window really does recycle slots (blocks 3,4 reuse slots 0,1) and
        # exercises the RS->MM credit path. Only the RS output is PCC-checked; see the impl.
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=4864,
                K=4096,
                N=4096,
                dim=3,
                mm_block_m=128,
                mm_block_k=160,
                mm_block_n=224,
                mm_core_grid=ttnn.CoreCoord(12, 8),
                chunk_width_in_mm_blocks=1,
                subblock_h=4,
                subblock_w=1,
                num_workers_per_link=3,
                mm_window_blocks=3,
            ),
            id="ltx_ff2_4864_4096_4096_x12_y8_b457_window3",
        ),
        # Control for the window: W == M_blocks_per_core (5), so no slot is ever recycled and the
        # matmul's credit wait never fires. Isolates the windowed ADDRESSING (row remap on both
        # sides, shortened output tensor) from the recycling handshake — if this passes and window3
        # fails, the addressing is right and the bug is in the credit path.
        pytest.param(
            MinimalMatmulStridedReduceScatterTestConfig(
                M=4864,
                K=4096,
                N=4096,
                dim=3,
                mm_block_m=128,
                mm_block_k=160,
                mm_block_n=224,
                mm_core_grid=ttnn.CoreCoord(12, 8),
                chunk_width_in_mm_blocks=1,
                subblock_h=4,
                subblock_w=1,
                num_workers_per_link=3,
                mm_window_blocks=5,
            ),
            id="ltx_ff2_4864_4096_4096_x12_y8_b457_window5_norecycle",
        ),
        # Larger M (11520) on the same (12,8) grid. Mt_per_core=45 with mm_block_ht=4 gives 12 M
        # blocks per core. Without a window the resident shard is 45x14 tiles = 1,290,240 B, leaving
        # only ~171 KB of the 1,461,504 B L1 bank for circular buffers — less than the RS workers
        # alone need (~213 KB), so EVERY blocking fails the CB-vs-L1 clash check. This unwindowed
        # entry is kept as the demonstration of that; the windowed ones below are the fix.
        *[
            pytest.param(
                MinimalMatmulStridedReduceScatterTestConfig(
                    M=11520,
                    K=3456,
                    N=5120,
                    dim=3,
                    mm_block_m=128,
                    mm_block_k=160,
                    mm_block_n=224,
                    mm_core_grid=ttnn.CoreCoord(12, 8),
                    chunk_width_in_mm_blocks=1,
                    subblock_h=4,
                    subblock_w=1,
                    num_workers_per_link=3,
                    mm_window_blocks=w,
                ),
                id=f"x11520_3456_5120_x12_y8_b457_{'nowindow' if w is None else f'window{w}'}",
            )
            for w in (None, 2, 3, 4)
        ],
    ],
)
@pytest.mark.parametrize(
    "mem_config_input, mem_config_mm, mem_config_rs",
    [
        (
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        )
    ],
)
@pytest.mark.parametrize(
    "enable_trace, num_iters",
    [
        (False, 1),
        # Run the op twice back-to-back (no trace): iter 0 pays program build/first-dispatch
        (False, 2),
    ],
    ids=["check", "iter2"],
)
@pytest.mark.parametrize(
    "rs_mode",
    [
        "fused",
        # Unfused: run the standalone minimal_matmul (its own profiler op = the standalone matmul time) followed
        "separate_strided",
        "separate",
    ],
)
@pytest.mark.parametrize(
    "device_params, topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 1531456}, ttnn.Topology.Ring),
        pytest.param(
            {
                "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING,
                "fabric_router_config": _make_fabric_router_config(8192),
                "trace_region_size": 1531456,
            },
            ttnn.Topology.Ring,
            marks=pytest.mark.skipif(is_wormhole_b0(), reason="fabric_router_config=8192 not supported on wormhole_b0"),
        ),
    ],
    indirect=["device_params"],
    ids=["fabric_ring", "fabric_ring_8kib_payload"],
)
def test_minimal_matmul_strided_reduce_scatter_async(
    mesh_device,
    test_config,
    num_links,
    mem_config_input,
    mem_config_mm,
    mem_config_rs,
    enable_trace,
    topology,
    num_iters,
    rs_mode,
    cluster_axis,
):
    cfg = test_config

    if is_wormhole_b0() and (cfg.mm_core_grid.x > 8 or cfg.mm_core_grid.y > 8):
        pytest.skip("core grid exceeds wormhole_b0 compute grid (8x8), blackhole-only config (BH grid is 12x10)")
    if mesh_device.shape[cluster_axis] == 1:
        pytest.skip(f"cluster_axis={cluster_axis} has only 1 device in this mesh, reduce-scatter ring size must be > 1")

    TILE_SIZE = 32
    Nt = cfg.N // TILE_SIZE
    Nt_per_core = Nt // cfg.mm_core_grid.x
    assert Nt_per_core >= (
        cfg.mm_block_n // TILE_SIZE
    ), f"block_n size is {cfg.mm_block_n // TILE_SIZE} tiles, but only {Nt_per_core} tiles of work per core"

    run_minimal_matmul_strided_reduce_scatter_impl(
        mesh_device,
        cfg.M,
        cfg.K,
        cfg.N,
        cfg.dim,
        num_links,
        cfg.input_dtype,
        cfg.layout,
        mem_config_input,
        mem_config_mm,
        mem_config_rs,
        topology=topology,
        enable_trace=enable_trace,
        num_iters=num_iters,
        num_workers_per_link=cfg.num_workers_per_link,
        mm_block_m=cfg.mm_block_m,
        mm_block_k=cfg.mm_block_k,
        mm_block_n=cfg.mm_block_n,
        subblock_h=cfg.subblock_h,
        subblock_w=cfg.subblock_w,
        mm_core_grid=cfg.mm_core_grid,
        chunk_width_in_mm_blocks=cfg.chunk_width_in_mm_blocks,
        rs_mode=rs_mode,
        cluster_axis=cluster_axis,
        mm_window_blocks=cfg.mm_window_blocks,
    )


# dim=2: the reduce-scatter along the rows (device d keeps rows d * M / ring ... of the sum, all columns). The
# configs cover slices aligned with the matmul's core rows (12x8 grid) and slices that straddle core rows with ghost
# rows past M (12x6 grid: 6 tile rows per core over 32 tile rows), with and without the rolling L1 window, and a
# MAGI-2-like shape (N = 3072 on the 12x8 grid). `rows`: the row counts run in turn on one program (the row count is
# a runtime arg when num_workers_per_link is explicit).
ROW_SCATTER_CONFIGS = [
    pytest.param(
        dict(K=512, N=3072, grid=(12, 8), blocks=(128, 128, 256), workers=3, rows=(1024,)),
        id="aligned_12x8",
    ),
    pytest.param(
        dict(K=512, N=1536, grid=(12, 6), blocks=(64, 128, 128), workers=3, rows=(1024, 2048)),
        id="straddle_12x6_rows_free",
    ),
    pytest.param(
        dict(K=1536, N=3072, grid=(12, 8), blocks=(128, 256, 256), workers=3, rows=(2048, 4096), sub=(2, 2)),
        id="magi2_like_12x8_rows_free",
    ),
]


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("num_links", [2], ids=["2link"])
@pytest.mark.parametrize("cluster_axis", [0, 1], ids=["axis_0", "axis_1"])
@pytest.mark.parametrize("cfg", ROW_SCATTER_CONFIGS)
@pytest.mark.parametrize("mm_window_blocks", [None, 2], ids=["dram", "window2"])
@pytest.mark.parametrize("rs_mode", ["fused", "separate"])
@pytest.mark.parametrize(
    "device_params, topology",
    [({"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 1531456}, ttnn.Topology.Ring)],
    indirect=["device_params"],
    ids=["fabric_ring"],
)
@pytest.mark.skipif(is_wormhole_b0(), reason="Blackhole 12x10 grid configs")
def test_minimal_matmul_strided_reduce_scatter_rows(
    mesh_device, num_links, cluster_axis, cfg, mm_window_blocks, rs_mode, topology
):
    """The fused matmul + reduce-scatter along the rows (dim=2) against torch; rs_mode="separate" times the matmul and
    reduce_scatter_minimal_async on the rows for comparison."""
    if rs_mode == "separate" and mm_window_blocks is not None:
        pytest.skip("the window is a fused-op option")
    dram = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    block_m, block_k, block_n = cfg["blocks"]
    sub_h, sub_w = cfg.get("sub", (1, 1))
    for M in cfg["rows"]:
        run_minimal_matmul_strided_reduce_scatter_impl(
            mesh_device,
            M,
            cfg["K"],
            cfg["N"],
            2,  # dim
            num_links,
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            dram,
            dram,
            dram,
            topology=topology,
            num_iters=2,
            num_workers_per_link=cfg["workers"],
            mm_block_m=block_m,
            mm_block_k=block_k,
            mm_block_n=block_n,
            subblock_h=sub_h,
            subblock_w=sub_w,
            mm_core_grid=ttnn.CoreCoord(*cfg["grid"]),
            chunk_width_in_mm_blocks=1,
            rs_mode=rs_mode,
            cluster_axis=cluster_axis,
            mm_window_blocks=mm_window_blocks,
            allowed_pcc=0.9995,
        )


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize(
    "device_params, topology",
    [({"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 1531456}, ttnn.Topology.Ring)],
    indirect=["device_params"],
    ids=["fabric_ring"],
)
@pytest.mark.parametrize(
    "M, addcmul, expected_error_message",
    [
        pytest.param(1056, False, "to be a multiple of ring_size", id="rows_not_divisible"),
        pytest.param(1024, True, "fused addcmul supports dim=3 only", id="addcmul_rejected"),
    ],
)
@pytest.mark.skipif(is_wormhole_b0(), reason="Blackhole 12x10 grid configs")
def test_minimal_matmul_strided_reduce_scatter_rows_rejected(
    mesh_device, topology, M, addcmul, expected_error_message, expect_error
):
    """dim=2 needs M / ring_size to be whole tiles and has no fused addcmul."""
    dram = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    with expect_error(RuntimeError, expected_error_message):
        run_minimal_matmul_strided_reduce_scatter_impl(
            mesh_device,
            M,
            512,
            1536,
            2,  # dim
            2,
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            dram,
            dram,
            dram,
            topology=topology,
            mm_block_m=64,
            mm_block_k=128,
            mm_block_n=128,
            subblock_h=1,
            subblock_w=1,
            mm_core_grid=ttnn.CoreCoord(12, 6),
            chunk_width_in_mm_blocks=1,
            cluster_axis=0,
            addcmul_scalar=0.5 if addcmul else None,
            check_correctness=False,
        )


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("num_links", [2], ids=["2link"])
@pytest.mark.parametrize(
    "device_params, topology",
    [({"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 1531456}, ttnn.Topology.Ring)],
    indirect=["device_params"],
    ids=["fabric_ring"],
)
@pytest.mark.parametrize(
    "mm_window_blocks, pass_counter_buffers, counter_row_slots, l1_via, expected_error_message",
    [
        # An L1 MM output without a window is rejected at validation: unwindowed, the resident
        # shard's L1-floor erosion breaks LATER programs' circular buffers (issue #52863), so the
        # op requires the caller to bound it.
        pytest.param(None, True, None, "explicit", "requires mm_window_blocks", id="l1_nowindow_rejected"),
        # The same rejection when the L1 MM output is INHERITED: an omitted memory_config_mm
        # resolves to the input's memory config inside the matmul, so an L1 input with no explicit
        # request is the same unwindowed footgun and must not slip past the predicate.
        pytest.param(None, True, None, "inherited", "requires mm_window_blocks", id="l1_inherited_nowindow_rejected"),
        # A zero window is rejected: it would build a zero-height MM-output shard.
        pytest.param(0, True, None, "explicit", "must be >= 1", id="l1_window0_rejected"),
        # The windowed handoff without the caller-owned counter arrays is likewise rejected: the
        # per-program fallback allocation permanently lowers the L1 floor.
        pytest.param(
            2, False, None, "explicit", "caller-owned mm_progress_counters", id="l1_window2_no_counters_rejected"
        ),
        # The credit-array requirement checked on its own (with both omitted, validation always
        # fails on the progress array first and this requirement would be unreachable).
        pytest.param(
            2,
            "progress_only",
            None,
            "explicit",
            "caller-owned mm_credit_counters",
            id="l1_window2_no_credit_rejected",
        ),
        # Counter arrays with too-narrow rows (1 slot, when progress rows need one per compute-grid
        # core) are rejected by the size validation.
        pytest.param(2, True, 1, "explicit", "uint32 slots per row", id="l1_window2_undersized_counters_rejected"),
        # The same call with a window and both counter arrays is the supported L1 handoff.
        pytest.param(2, True, None, "explicit", None, id="l1_window2"),
    ],
)
def test_minimal_matmul_strided_reduce_scatter_l1_handoff(
    mesh_device,
    num_links,
    topology,
    mm_window_blocks,
    pass_counter_buffers,
    counter_row_slots,
    l1_via,
    expected_error_message,
    expect_error,
):
    """Explicit coverage for the opt-in L1 MM-output handoff (mem_config_mm = L1)."""
    mem_config_dram = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    mem_config_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    # "explicit": DRAM input, L1 memory_config_mm. "inherited": L1 input, memory_config_mm omitted —
    # the matmul then inherits the input's L1 config as its output config.
    mem_config_input = mem_config_l1 if l1_via == "inherited" else mem_config_dram
    mem_config_mm = None if l1_via == "inherited" else mem_config_l1

    def run():
        run_minimal_matmul_strided_reduce_scatter_impl(
            mesh_device,
            512,  # M
            512,  # K
            2048,  # N
            3,  # dim
            num_links,
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            mem_config_input,
            mem_config_mm,
            mem_config_dram,
            topology=topology,
            enable_trace=False,
            num_iters=1,
            mm_block_m=128,
            mm_block_k=128,
            mm_block_n=128,
            subblock_h=1,
            subblock_w=1,
            mm_core_grid=ttnn.CoreCoord(8, 2),
            chunk_width_in_mm_blocks=2,
            rs_mode="fused",
            cluster_axis=1,
            mm_window_blocks=mm_window_blocks,
            pass_counter_buffers=pass_counter_buffers,
            counter_row_slots=counter_row_slots,
        )

    if expected_error_message is not None:
        with expect_error(RuntimeError, expected_error_message):
            run()
    else:
        run()


@pytest.mark.skip(reason="Sweep test - skipped from nightly")
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize(
    "subblock_h, subblock_w",
    [
        (1, 1),
        (2, 1),
        (1, 2),
        (2, 2),
        (4, 1),
        (1, 4),
    ],
    ids=["sh1_sw1", "sh2_sw1", "sh1_sw2", "sh2_sw2", "sh4_sw1", "sh1_sw4"],
)
@pytest.mark.parametrize(
    "mem_config_input, mem_config_mm, mem_config_rs",
    [
        (
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        )
    ],
    ids=["DRAM_memconfig"],
)
@pytest.mark.parametrize(
    "device_params, topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 1531456}, ttnn.Topology.Ring),
        pytest.param(
            {
                "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING,
                "fabric_router_config": _make_fabric_router_config(8192),
                "trace_region_size": 1531456,
            },
            ttnn.Topology.Ring,
            marks=pytest.mark.skipif(is_wormhole_b0(), reason="fabric_router_config=8192 not supported on wormhole_b0"),
        ),
    ],
    indirect=["device_params"],
    ids=["fabric_ring", "fabric_ring_8kib_payload"],
)
def test_minimal_matmul_strided_reduce_scatter_async_bh_large_packet(
    mesh_device,
    subblock_h,
    subblock_w,
    mem_config_input,
    mem_config_mm,
    mem_config_rs,
    topology,
):
    cluster_axis = 0
    if is_wormhole_b0():
        pytest.skip("Blackhole-only config: compute grid 12x8 exceeds wormhole_b0 limit (8x8)")
    if mesh_device.shape[cluster_axis] == 1:
        pytest.skip(f"cluster_axis={cluster_axis} has only 1 device in this mesh, reduce-scatter ring size must be > 1")

    run_minimal_matmul_strided_reduce_scatter_impl(
        mesh_device,
        M=9472,
        K=3456,
        N=5120,
        dim=3,
        num_links=2,
        input_dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mem_config_input=mem_config_input,
        mem_config_mm=mem_config_mm,
        mem_config_rs=mem_config_rs,
        topology=topology,
        enable_trace=False,
        num_iters=1,
        num_workers_per_link=5,
        num_buffers_per_channel=None,
        mm_block_m=256,
        mm_block_k=128,
        mm_block_n=256,
        subblock_h=subblock_h,
        subblock_w=subblock_w,
        mm_core_grid=ttnn.CoreCoord(12, 8),
        chunk_width_in_mm_blocks=1,
        rs_core_grid_offset=ttnn.CoreCoord(0, 8),
        rs_mode="fused",
        cluster_axis=cluster_axis,
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_acc=True,
    )


# --------------------------------------------------------------------------- Block-shape sweep: fixed LTX video ff2
_SWEEP_M, _SWEEP_K, _SWEEP_N = 2656, 3456, 5120
_SWEEP_GRID = (12, 8)
# Hand the MM output to the RS through a rolling L1 window this many M blocks deep (clamped to the
# number of blocks a core actually has). 2 is the shallowest depth that still lets the matmul run a
# block ahead of the readers, and measured perf is flat in this knob, so it is chosen to give the
# circular buffers as much of the L1 bank as possible.
_SWEEP_WINDOW_BLOCKS = 2
_DEFAULT_BLOCK_RANGE = tuple(range(2, 17))  # 2..16 tiles (used per-axis when its env var is unset)
_DST_MAX_TILES = 4  # matches the subblocks the other configs in this file use (sh*sw <= 4)
# Evaluated at collection so the sweep skips (without opening a device) unless a driver set the env.
_HAS_SWEEP_ENV = any(os.environ.get(v) for v in ("SWEEP_M_BLOCKS", "SWEEP_K_BLOCKS", "SWEEP_N_BLOCKS"))


def _parse_block_env(name):
    """Parse a block-size range env var: 'lo:hi' (inclusive) or 'a,b,c'. Returns None if unset."""
    import os

    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    raw = raw.strip()
    if ":" in raw:
        lo, hi = (int(x) for x in raw.split(":"))
        return tuple(range(lo, hi + 1))
    return tuple(int(x) for x in raw.split(",") if x.strip())


def _largest_valid_subblock(block_m_t, block_n_t, dst_max_tiles=_DST_MAX_TILES):
    """Largest (subblock_h, subblock_w) that divides the block and fits the DST register;
    ties broken toward a balanced (square-ish) subblock."""
    best = (1, 1)
    for sh in range(1, block_m_t + 1):
        if block_m_t % sh:
            continue
        for sw in range(1, block_n_t + 1):
            if block_n_t % sw or sh * sw > dst_max_tiles:
                continue
            cur, bp = sh * sw, best[0] * best[1]
            if cur > bp or (cur == bp and abs(sh - sw) < abs(best[0] - best[1])):
                best = (sh, sw)
    return best


def _gen_block_sweep_configs():
    import math

    m_blocks = _parse_block_env("SWEEP_M_BLOCKS")
    k_blocks = _parse_block_env("SWEEP_K_BLOCKS")
    n_blocks = _parse_block_env("SWEEP_N_BLOCKS")
    if m_blocks is None and k_blocks is None and n_blocks is None:
        return []  # no sweep requested -> empty parameter set skips cleanly (keeps nightly clean)
    m_blocks = m_blocks or _DEFAULT_BLOCK_RANGE
    k_blocks = k_blocks or _DEFAULT_BLOCK_RANGE
    n_blocks = n_blocks or _DEFAULT_BLOCK_RANGE

    TILE = 32
    gx, gy = _SWEEP_GRID
    mt_per_core = math.ceil((_SWEEP_M // TILE) / gy)  # fused RS-matmul: M on grid.y (no transpose)
    kt = _SWEEP_K // TILE
    nt_per_core = (_SWEEP_N // TILE) // gx  # matches the Nt_per_core assert in the impl/test
    configs = []
    for bm in m_blocks:
        if bm > mt_per_core:
            continue
        for bk in k_blocks:
            if bk > kt:
                continue
            for bn in n_blocks:
                if bn > nt_per_core:
                    continue
                # Whether a blocking's circular buffers actually fit in L1 alongside the resident
                # window is left to the device to decide: the sweep loop catches and logs the ones
                # it rejects. Predicting it here needs a model of every CB both programs create,
                # which is easy to get wrong and drifts as those factories change.
                window = min(_SWEEP_WINDOW_BLOCKS, math.ceil(mt_per_core / bm))
                sh, sw = _largest_valid_subblock(bm, bn)
                configs.append(
                    MinimalMatmulStridedReduceScatterTestConfig(
                        M=_SWEEP_M,
                        K=_SWEEP_K,
                        N=_SWEEP_N,
                        dim=3,
                        mm_block_m=bm * TILE,
                        mm_block_k=bk * TILE,
                        mm_block_n=bn * TILE,
                        mm_core_grid=ttnn.CoreCoord(gx, gy),
                        chunk_width_in_mm_blocks=1,
                        subblock_h=sh,
                        subblock_w=sw,
                        num_workers_per_link=3,
                        mm_window_blocks=window,
                    )
                )
    return configs


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("num_links", [2], ids=["2link"])
@pytest.mark.parametrize("cluster_axis", [0], ids=["axis_0"])
# One batch runs ~100 blockings back-to-back, far past pytest.ini's 300s per-test timeout. Without
# this the test is killed mid-batch and the driver silently gets results only for the configs that
# ran before the cutoff — biased toward the low K/N end, since that is the iteration order.
@pytest.mark.timeout(0)
@pytest.mark.skipif(
    not _HAS_SWEEP_ENV, reason="block sweep: set SWEEP_{M,K,N}_BLOCKS env (drive with run_ff2_block_sweep.py)"
)
@pytest.mark.parametrize(
    "mem_config_input, mem_config_mm, mem_config_rs",
    [
        (
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        )
    ],
    ids=["DRAM"],
)
@pytest.mark.parametrize("enable_trace, num_iters", [(False, 1)], ids=["check"])
@pytest.mark.parametrize("rs_mode", ["fused"])
@pytest.mark.parametrize(
    "device_params, topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 1531456}, ttnn.Topology.Ring),
        pytest.param(
            {
                "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING,
                "fabric_router_config": _make_fabric_router_config(8192),
                "trace_region_size": 1531456,
            },
            ttnn.Topology.Ring,
            marks=pytest.mark.skipif(is_wormhole_b0(), reason="fabric_router_config=8192 not supported on wormhole_b0"),
        ),
    ],
    indirect=["device_params"],
    ids=["fabric_ring", "fabric_ring_8kib_payload"],
)
def test_minimal_matmul_strided_reduce_scatter_block_sweep(
    mesh_device,
    num_links,
    mem_config_input,
    mem_config_mm,
    mem_config_rs,
    enable_trace,
    topology,
    num_iters,
    rs_mode,
    cluster_axis,
):
    if is_wormhole_b0() and (_SWEEP_GRID[0] > 8 or _SWEEP_GRID[1] > 8):
        pytest.skip("core grid exceeds wormhole_b0 compute grid (8x8), blackhole-only sweep")
    if mesh_device.shape[cluster_axis] == 1:
        pytest.skip(f"cluster_axis={cluster_axis} has only 1 device in this mesh")

    configs = _gen_block_sweep_configs()
    if not configs:
        pytest.skip("no SWEEP_{M,K,N}_BLOCKS env set; drive with run_ff2_block_sweep.py")

    skipped = []
    # Run every config back-to-back on the SAME device (opened once by the fixture) so the sweep is not dominated
    for idx, cfg in enumerate(configs):
        logger.info(
            f"[block sweep {idx + 1}/{len(configs)}] M_block={cfg.mm_block_m // 32} "
            f"K_block={cfg.mm_block_k // 32} N_block={cfg.mm_block_n // 32} "
            f"subblock=({cfg.subblock_h},{cfg.subblock_w})"
        )
        # A config the L1 filter let through can still be rejected on device. Log and carry on
        # rather than aborting: the batch's remaining configs are still worth timing, and bailing
        # here would leave the driver with no profiler CSV at all for this batch.
        try:
            run_minimal_matmul_strided_reduce_scatter_impl(
                mesh_device,
                cfg.M,
                cfg.K,
                cfg.N,
                cfg.dim,
                num_links,
                cfg.input_dtype,
                cfg.layout,
                mem_config_input,
                mem_config_mm,
                mem_config_rs,
                topology=topology,
                enable_trace=enable_trace,
                num_iters=num_iters,
                num_workers_per_link=cfg.num_workers_per_link,
                mm_block_m=cfg.mm_block_m,
                mm_block_k=cfg.mm_block_k,
                mm_block_n=cfg.mm_block_n,
                subblock_h=cfg.subblock_h,
                subblock_w=cfg.subblock_w,
                mm_core_grid=cfg.mm_core_grid,
                chunk_width_in_mm_blocks=cfg.chunk_width_in_mm_blocks,
                rs_mode=rs_mode,
                cluster_axis=cluster_axis,
                check_correctness=False,  # perf sweep: skip golden matmul + PCC
                mm_window_blocks=cfg.mm_window_blocks,
            )
        except Exception as e:
            skipped.append((cfg.mm_block_m // 32, cfg.mm_block_k // 32, cfg.mm_block_n // 32))
            logger.warning(f"[block sweep] config failed on device, skipping: {str(e).splitlines()[0]}")

    if skipped:
        logger.warning(f"[block sweep] {len(skipped)}/{len(configs)} configs failed on device: {skipped}")


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("num_links", [2], ids=["2link"])
@pytest.mark.parametrize("cluster_axis", [0, 1], ids=["axis_0", "axis_1"])
@pytest.mark.parametrize(
    "device_params, topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 1531456}, ttnn.Topology.Ring),
    ],
    indirect=["device_params"],
    ids=["fabric_ring"],
)
def test_minimal_matmul_strided_reduce_scatter_fused_concat_non_aligned(mesh_device, num_links, cluster_axis, topology):
    """MMRS fused concat with non-tile-aligned Ka and Kb (TG/galaxy).

    K=32 per device (logical), Ka=11 (non-aligned prefix), Kb=21 (non-aligned suffix).
    Weight is per-segment tile-padded: prefix rows [0..11) real, zeros to tile 32,
    suffix rows [32..53) real, zeros to tile 64.  K_padded=64 (2 tiles), mm_block_k=64.
    """
    if mesh_device.shape[cluster_axis] == 1:
        pytest.skip(f"cluster_axis={cluster_axis} has only 1 device in this mesh, reduce-scatter ring size must be > 1")

    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    run_minimal_matmul_strided_reduce_scatter_impl(
        mesh_device,
        M=128,
        K=32,  # logical per-device K: Ka=11 + Kb=21
        N=512,
        dim=3,
        num_links=num_links,
        input_dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mem_config_input=mem_config,
        mem_config_mm=mem_config,
        mem_config_rs=mem_config,
        topology=topology,
        mm_block_m=128,
        mm_block_k=64,  # K_padded=64=2t, 2 divides 2
        mm_block_n=64,
        subblock_h=1,
        subblock_w=1,
        mm_core_grid=ttnn.CoreCoord(8, 2),
        chunk_width_in_mm_blocks=1,
        rs_mode="fused",
        cluster_axis=cluster_axis,
        fused_concat=True,
        fused_concat_ka=11,  # Ka=11: non-tile-aligned prefix (padded to 32)
    )


def _run_on_pair(mesh, cluster_axis, num_links, rs_mode, topology):
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    run_minimal_matmul_strided_reduce_scatter_impl(
        mesh,
        M=128,
        K=256,
        N=1024,
        dim=3,
        num_links=num_links,
        input_dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mem_config_input=mem_config,
        mem_config_mm=mem_config,
        mem_config_rs=mem_config,
        topology=topology,
        mm_block_m=64,
        mm_block_k=64,
        mm_block_n=64,
        subblock_h=1,
        subblock_w=1,
        mm_core_grid=ttnn.CoreCoord(8, 2),
        chunk_width_in_mm_blocks=1,
        rs_mode=rs_mode,
        cluster_axis=cluster_axis,
    )


def _pair(mesh_device, cluster_axis):
    """A 2-device submesh along cluster_axis, and the number of fabric links that forward between its devices."""
    pair = mesh_device.create_submesh(ttnn.MeshShape((2, 1) if cluster_axis == 0 else (1, 2)))
    other = ttnn.MeshCoordinate(1, 0) if cluster_axis == 0 else ttnn.MeshCoordinate(0, 1)
    links = ttnn.get_forwarding_link_indices(
        pair, pair.get_fabric_node_id(ttnn.MeshCoordinate(0, 0)), pair.get_fabric_node_id(other)
    )
    logger.info(f"cluster_axis {cluster_axis} pair: {len(links)} forwarding links {list(links)}")
    assert len(links) >= 2, f"a ring pair needs a link per direction, the pair has {len(links)}"
    return pair, len(links)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("cluster_axis", [0, 1], ids=["axis_0", "axis_1"])
@pytest.mark.parametrize("links_used", ["one", "most", "too_many"])
@pytest.mark.parametrize("rs_mode", ["fused", "separate_strided"])
@pytest.mark.parametrize(
    "device_params, topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 1531456}, ttnn.Topology.Ring),
    ],
    indirect=["device_params"],
    ids=["fabric_ring"],
)
def test_minimal_matmul_strided_reduce_scatter_ring_on_a_2_device_pair(
    mesh_device, cluster_axis, links_used, rs_mode, topology, expect_error
):
    """Ring on a pair carved from the mesh: the axis does not wrap, so each device has one neighbour and both ring
    directions target it, each on its own links (the backward mux takes link + num_links). num_links is 1, or the
    most the pair's forwarding links allow (half of them), or one more, which is refused. The fused op and the
    standalone strided reduce-scatter."""
    pair, links = _pair(mesh_device, cluster_axis)
    if links_used == "most" and links // 2 == 1:
        pytest.skip(f"the pair has {links} forwarding links, so the most it splits is the 'one' case")
    num_links = {"one": 1, "most": links // 2, "too_many": links // 2 + 1}[links_used]
    if links_used == "too_many":
        with expect_error(RuntimeError, "A 2-device ring pair runs each direction on its own links"):
            _run_on_pair(pair, cluster_axis, num_links, rs_mode, topology)
    else:
        _run_on_pair(pair, cluster_axis, num_links, rs_mode, topology)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("cluster_axis", [0, 1], ids=["axis_0", "axis_1"])
@pytest.mark.parametrize(
    "device_params, topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 1531456}, ttnn.Topology.Ring),
        ({"fabric_config": ttnn.FabricConfig.FABRIC_2D, "trace_region_size": 1531456}, ttnn.Topology.Ring),
    ],
    indirect=["device_params"],
    ids=["fabric_1d", "fabric_2d"],
)
def test_minimal_matmul_strided_reduce_scatter_ring_on_a_2_device_pair_other_fabrics(
    mesh_device, cluster_axis, topology
):
    """The fused op on a pair under a linear 1D fabric and a 2D fabric, which resolve the pair's forwarding links
    through the control plane's forwarding direction."""
    pair, _ = _pair(mesh_device, cluster_axis)
    _run_on_pair(pair, cluster_axis, 1, "fused", topology)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize(
    "device_params, topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_Y, "trace_region_size": 1531456}, ttnn.Topology.Ring),
    ],
    indirect=["device_params"],
    ids=["fabric_2d_torus_y"],
)
@pytest.mark.skipif(is_wormhole_b0(), reason="this serving group runs on Blackhole Galaxy")
def test_minimal_matmul_strided_reduce_scatter_ring_on_a_4x2_submesh_pair_axis(mesh_device, topology):
    """The fused op on the 2-device axis 1 of a (4, 2) submesh under FABRIC_2D_TORUS_Y with num_links 1: a 4x2
    serving group's tensor-parallel axis, which wraps on axis 0 only."""
    _run_on_pair(mesh_device.create_submesh(ttnn.MeshShape((4, 2))), 1, 1, "fused", topology)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("cluster_axis", [0, 1], ids=["axis_0", "axis_1"])
@pytest.mark.parametrize(
    "device_params, topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 1531456}, ttnn.Topology.Ring),
    ],
    indirect=["device_params"],
    ids=["fabric_ring"],
)
def test_minimal_matmul_strided_reduce_scatter_no_counters_cache_hit(mesh_device, cluster_axis, topology):
    """Program cache hits without caller-owned counters, as gpt_oss calls the op: each chip's op-owned counter scratch
    is its own buffer, so the per-chip programs do not merge and every hit patches one program per chip (each
    iteration runs on new inputs)."""
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    run_minimal_matmul_strided_reduce_scatter_impl(
        mesh_device,
        M=512,
        K=256,
        N=512,
        dim=3,
        num_links=1,
        input_dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mem_config_input=mem_config,
        mem_config_mm=mem_config,
        mem_config_rs=mem_config,
        topology=topology,
        mm_block_m=64,
        mm_block_k=64,
        mm_block_n=64,
        subblock_h=1,
        subblock_w=1,
        mm_core_grid=ttnn.CoreCoord(8, 2),
        chunk_width_in_mm_blocks=1,
        rs_mode="fused",
        cluster_axis=cluster_axis,
        num_iters=3,
        pass_counter_buffers=False,
        check_program_cache=True,
    )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("cluster_axis", [0, 1], ids=["axis_0", "axis_1"])
@pytest.mark.parametrize("mm_window_blocks", [None, 2], ids=["progress", "progress_credit"])
@pytest.mark.parametrize("rows", [(512,), (512, 640)], ids=["fixed_rows", "rows_free"])
@pytest.mark.parametrize(
    "device_params, topology",
    [
        (
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 16 * 1024 * 1024},
            ttnn.Topology.Ring,
        ),
    ],
    indirect=["device_params"],
    ids=["fabric_ring"],
)
def test_minimal_matmul_strided_reduce_scatter_moved_buffers_on_cache_hit(
    mesh_device, cluster_axis, mm_window_blocks, rows, topology
):
    """Program-cache hits of the fused op (with a bias, a fused-concat second input, the addcmul and a caller-owned RS
    output) whose tensors and counter arrays sit at new addresses with new contents. A hit rewrites every tensor
    address and the counter slots that changed since the last call, so the calls move everything (A -> B), move it back
    (B -> A, where a stale counter record would skip the rewrite), move one tensor at a time, and finally run on
    reallocated tensors. Each output must match torch and, byte for byte, a fresh-cache run of the same inputs. With the
    caller-owned counters the calls run one program merged over the ring's devices (asserted by the gtest
    MinimalMatmulStridedReduceScatterProgramsTest.CallerCountersMergeOneProgram, not here).
    rows_free: an explicit worker count keeps the rows out of the key, so sets D and E (640 rows) hit the entry built
    at 512 rows, alternating with A (D -> A -> E -> D), and the reallocated set has 640 rows.
    fixed_rows: dispatch retargets the recorded slots in place, so the hits then go on around a trace capture + replay
    and around loading another set of sub-devices and back, each still byte-equal to a fresh-cache run."""
    import torch

    K, N = 256, 512
    num_workers_per_link = 1 if len(rows) > 1 else None
    ring = mesh_device.shape[cluster_axis]
    slice_n = N // ring
    mm_core_grid = ttnn.CoreCoord(8, 2)
    dram = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    grid = mesh_device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    counter_slots = grid.x * grid.y
    counter_mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(all_cores, [1, counter_slots], ttnn.ShardOrientation.ROW_MAJOR),
    )
    weight_dims = [None, None]
    weight_dims[cluster_axis] = 0

    def upload(t, mesh_mapper):
        return ttnn.from_torch(
            t,
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=dram,
            mesh_mapper=mesh_mapper,
        )

    def counters():
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([counter_slots, counter_slots]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh_device, counter_mem
        )

    def tensor_set(M):
        host = {
            "x": torch.randn([1, 1, M, K // 2]),  # the fused concat's prefix
            "x_suffix": torch.randn([1, 1, M, K // 2]),
            "weight": torch.randn([ring, 1, K, N]),  # one [K, N] slice per ring position
            "bias": torch.randn([ring, 1, 1, N]),
            "residual": torch.randn([1, 1, M, slice_n]),
            "gate": torch.randn([1, 1, 1, slice_n]),
        }
        replicate = ttnn.ReplicateTensorToMesh(mesh_device)
        shard = ttnn.ShardTensor2dMesh(mesh_device, dims=weight_dims, mesh_shape=tuple(mesh_device.shape))
        dev = {name: upload(t, shard if name in ("weight", "bias") else replicate) for name, t in host.items()}
        dev["rs_output"] = upload(torch.zeros([1, 1, M, slice_n]), replicate)
        dev["progress"] = counters()
        if mm_window_blocks is not None:
            dev["credit"] = counters()
        return host, dev

    torch.manual_seed(0)
    sets = {"A": tensor_set(rows[0]), "B": tensor_set(rows[0])}
    if len(rows) > 1:
        sets.update(D=tensor_set(rows[1]), E=tensor_set(rows[1]))
    slots = list(sets["A"][1])
    shared = [n for n in slots if len({s[1][n].buffer_address() for s in sets.values()}) < len(sets)]
    assert not shared, f"sets {list(sets)} share addresses for {shared}"
    semaphores = [create_global_semaphores(mesh_device, all_cores, 0) for _ in range(2)]
    barriers = [ttnn.create_global_semaphore(mesh_device, all_cores, 0) for _ in range(2)]
    compute_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    matmul_config = ttnn.MinimalMatmulConfig(
        M_block_size=2,
        K_block_size=2,
        N_block_size=2,
        subblock_h=1,
        subblock_w=1,
        compute_with_storage_grid_size=mm_core_grid,
    )
    calls = [0]

    def launch(pick):
        dev = {name: sets[pick[name]][1][name] for name in slots}
        s = calls[0] % 2
        calls[0] += 1
        mm_out, rs_out = ttnn.experimental.minimal_matmul_strided_reduce_scatter_async(
            [dev["x"], dev["x_suffix"]],
            dev["weight"],
            3,
            semaphores[s],
            ttnn.CoreCoord(0, mm_core_grid.y),
            num_links=1,
            memory_config_mm=dram,
            rs_output_mem_config=dram,
            topology=topology,
            cluster_axis=cluster_axis,
            bias=dev["bias"],
            config=matmul_config,
            compute_kernel_config=compute_config,
            barrier_semaphore=barriers[s],
            num_workers_per_link=num_workers_per_link,
            chunk_width_in_mm_blocks=1,
            optional_rs_output_tensor=dev["rs_output"],
            fused_ternary_scalar=1.0,
            addcmul_input_tensor1=dev["residual"],
            addcmul_input_tensor2=dev["gate"],
            mm_window_blocks=mm_window_blocks,
            mm_progress_counters=dev["progress"],
            mm_credit_counters=dev.get("credit"),
        )
        return mm_out, rs_out

    def per_device(mm_out, rs_out):
        outs = [rs_out] if mm_window_blocks is not None else [rs_out, mm_out]
        return [[ttnn.to_torch(t) for t in ttnn.get_device_tensors(o)] for o in outs]

    def run(pick):
        """Runs `pick` (slot -> set) and returns the per-device MM and RS outputs; the RS output is a set's buffer,
        so it is read back before a later call overwrites it. The MM output is checked unwindowed only (windowed, it
        holds the last blocks per core)."""
        mm_out, rs_out = launch(pick)
        ttnn.synchronize_device(mesh_device)
        return mm_out, rs_out, per_device(mm_out, rs_out)

    def fresh_run(pick, label):
        """A fresh-cache run of `pick`, checked against torch; returns its per-device outputs."""
        mesh_device.disable_and_clear_program_cache()
        mesh_device.enable_program_cache()
        _, rs_out, outs = run(pick)
        host = {name: sets[pick[name]][0][name] for name in ("x", "x_suffix", "weight", "bias", "residual", "gate")}
        x = torch.cat([host["x"], host["x_suffix"]], dim=3)
        reduced = x @ host["weight"].sum(dim=0) + host["bias"].sum(dim=0)
        golden = [
            torch.addcmul(host["residual"], chunk, host["gate"], value=1.0)
            for chunk in torch.chunk(reduced, ring, dim=3)
        ]
        # Concatenate the ring's slices along N; the other mesh axis holds copies and is dropped.
        concat_mesh_shape = list(mesh_device.shape)
        concat_mesh_shape[1 - cluster_axis] = 1
        concat_dims = [3, 3]
        concat_dims[1 - cluster_axis] = 0
        torch_out = ttnn.to_torch(
            rs_out,
            mesh_composer=ttnn.create_mesh_composer(
                mesh_device, ttnn.MeshComposerConfig(concat_dims, ttnn.MeshShape(concat_mesh_shape))
            ),
        )
        for position, chunk in enumerate(torch.chunk(torch_out, ring, dim=3)):
            passed, pcc = comp_pcc(golden[position], chunk, 0.99)
            assert passed, f"{label} ring position {position} RS FAILED: PCC {pcc}"
        return outs

    def assert_matches_fresh(got, fresh, label):
        differ = [
            (o, dev)
            for o in range(len(fresh))
            for dev in range(len(fresh[o]))
            if not torch.equal(got[o][dev], fresh[o][dev])
        ]
        assert not differ, f"{label}: (output, device) pairs differ from a fresh-cache run: {differ[:8]}"

    def all_of(k):
        return {name: k for name in slots}

    all_a = all_of("A")
    picks = [all_a, all_of("B"), all_a] + [{**all_a, name: "B"} for name in slots]
    if len(rows) > 1:
        picks += [all_of("D"), all_a, all_of("E"), all_of("D")]
    fresh = [fresh_run(pick, f"call {i} {pick}") for i, pick in enumerate(picks)]

    def hit(pick):
        entries = mesh_device.num_program_cache_entries()
        outs = run(pick)
        assert mesh_device.num_program_cache_entries() == entries, f"{pick} was not a program-cache hit"
        return outs

    mesh_device.disable_and_clear_program_cache()
    mesh_device.enable_program_cache()
    hits = [run(picks[0])] + [hit(pick) for pick in picks[1:]]  # MM outputs kept alive: each lands at a new address
    for i, (pick, (_, _, outs)) in enumerate(zip(picks, hits)):
        assert_matches_fresh(outs, fresh[i], f"call {i} {pick}")

    sets["C"] = tensor_set(rows[-1])  # allocated before A is freed, so no slot can land on an address it held
    old = {s[1][n].buffer_address() for k, s in sets.items() if k != "C" for n in slots}
    reused = [n for n in slots if sets["C"][1][n].buffer_address() in old]
    assert not reused, f"the reallocated set reuses earlier addresses for {reused}"
    for t in sets.pop("A")[1].values():
        ttnn.deallocate(t)
    all_c = all_of("C")
    _, _, realloc_hit = hit(all_c)
    fresh_c = fresh_run(all_c, "reallocated")
    assert_matches_fresh(realloc_hit, fresh_c, "reallocated")
    if len(rows) > 1:
        return

    all_b = all_of("B")
    fresh_b = fresh_run(all_b, "B")
    mesh_device.disable_and_clear_program_cache()
    mesh_device.enable_program_cache()
    run(all_c)
    assert_matches_fresh(hit(all_b)[2], fresh_b, "hit before the trace")
    entries = mesh_device.num_program_cache_entries()
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = launch(all_c)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        assert mesh_device.num_program_cache_entries() == entries, "the trace capture was not a program-cache hit"
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        assert_matches_fresh(per_device(*traced), fresh_c, "trace replay")
        assert_matches_fresh(hit(all_b)[2], fresh_b, "hit after the trace capture")
        assert_matches_fresh(hit(all_c)[2], fresh_c, "second hit after the trace capture")
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        assert_matches_fresh(per_device(*traced), fresh_c, "trace replay after eager hits")
    finally:
        ttnn.release_trace(mesh_device, trace_id)

    other = mesh_device.create_sub_device_manager([ttnn.SubDevice([all_cores])], 0)
    mesh_device.load_sub_device_manager(other)
    mesh_device.clear_loaded_sub_device_manager()
    mesh_device.remove_sub_device_manager(other)
    assert_matches_fresh(hit(all_b)[2], fresh_b, "hit after a sub-device switch")
    assert_matches_fresh(hit(all_c)[2], fresh_c, "second hit after a sub-device switch")


# Production blockings the models adopted from the 2026-08-24 windowed-handoff sweep (see
# fused_mmrs_configs). Kept OUT of test_minimal_matmul_strided_reduce_scatter_async's test_config
# list on purpose: that test crosses every config with 2 cluster axes x 2 iteration settings x
# 3 rs_modes x 2 router configs (24 runs each, 264 total for these 11), and the separate modes do
# not exercise the window at all. The dedicated test below runs each blocking exactly once,
# fused, on the TP ring axis the sweeps used.
ADOPTED_BLOCKING_CONFIGS = [
    # Flux2 @1024px MMRS shapes (single-stream proj_out and double-stream ff2), at the blockings
    # the 2026-08-24 sweep picked under the windowed L1 handoff (see fused_mmrs_configs).
    # M_block is small on purpose: these shapes have only 4-5 M tile-rows per core, so the
    # window can only rotate with M_block <= ceil(Mt_per_core / 2).
    pytest.param(
        MinimalMatmulStridedReduceScatterTestConfig(
            M=1152,
            K=3072,
            N=6144,
            dim=3,
            mm_block_m=96,  # 3 tiles
            mm_block_k=192,  # 6 tiles
            mm_block_n=256,  # 8 tiles
            mm_core_grid=ttnn.CoreCoord(12, 8),
            chunk_width_in_mm_blocks=1,
            subblock_h=1,
            subblock_w=4,
            num_workers_per_link=5,
            mm_window_blocks=2,
        ),
        id="flux2_projout_1152_3072_6144_x12y8_b368_window2",
    ),
    pytest.param(
        MinimalMatmulStridedReduceScatterTestConfig(
            M=1024,
            K=2304,
            N=6144,
            dim=3,
            mm_block_m=64,  # 2 tiles
            mm_block_k=128,  # 4 tiles
            mm_block_n=256,  # 8 tiles
            mm_core_grid=ttnn.CoreCoord(12, 8),
            chunk_width_in_mm_blocks=1,
            subblock_h=2,
            subblock_w=2,
            num_workers_per_link=5,
            mm_window_blocks=2,
        ),
        id="flux2_ff2_1024_2304_6144_x12y8_b248_window2",
    ),
    # LTX stage_1 ff2 and Wan2.2 720p quad-galaxy ff2 (M = 9472/4), at the blockings the 2026-08-24 windowed-handoff
    # sweep picked (see fused_mmrs_configs).
    pytest.param(
        MinimalMatmulStridedReduceScatterTestConfig(
            M=1216,
            K=4096,
            N=4096,
            dim=3,
            mm_block_m=128,  # 4 tiles
            mm_block_k=256,  # 8 tiles
            mm_block_n=192,  # 6 tiles
            mm_core_grid=ttnn.CoreCoord(12, 8),
            chunk_width_in_mm_blocks=1,
            subblock_h=2,
            subblock_w=2,
            num_workers_per_link=5,
            mm_window_blocks=2,
        ),
        id="ltx_stage1_ff2_1216_4096_4096_x12y8_b486_window2",
    ),
    pytest.param(
        MinimalMatmulStridedReduceScatterTestConfig(
            M=4864,
            K=4096,
            N=4096,
            dim=3,
            mm_block_m=256,  # 8 tiles
            mm_block_k=128,  # 4 tiles
            mm_block_n=192,  # 6 tiles
            mm_core_grid=ttnn.CoreCoord(12, 8),
            chunk_width_in_mm_blocks=1,
            subblock_h=2,
            subblock_w=2,
            num_workers_per_link=5,
            mm_window_blocks=2,
        ),
        id="ltx_stage2_ff2_4864_4096_4096_x12y8_b846_window2",
    ),
    pytest.param(
        MinimalMatmulStridedReduceScatterTestConfig(
            M=2368,
            K=3456,
            N=5120,
            dim=3,
            mm_block_m=192,  # 6 tiles
            mm_block_k=96,  # 3 tiles
            mm_block_n=256,  # 8 tiles
            mm_core_grid=ttnn.CoreCoord(12, 8),
            chunk_width_in_mm_blocks=1,
            subblock_h=2,
            subblock_w=2,
            num_workers_per_link=5,
            mm_window_blocks=2,
        ),
        id="wan720p_quad_ff2_2368_3456_5120_x12y8_b638_window2",
    ),
    # Aang ff2 shapes (a2v and SR), at the 2026-08-24 windowed-handoff sweep winners
    # (see fused_mmrs_configs; windowed beats the DRAM-swept best on both).
    pytest.param(
        MinimalMatmulStridedReduceScatterTestConfig(
            M=2656,
            K=3456,
            N=5120,
            dim=3,
            mm_block_m=192,  # 6 tiles
            mm_block_k=96,  # 3 tiles
            mm_block_n=256,  # 8 tiles
            mm_core_grid=ttnn.CoreCoord(12, 8),
            chunk_width_in_mm_blocks=1,
            subblock_h=2,
            subblock_w=2,
            num_workers_per_link=5,
            mm_window_blocks=2,
        ),
        id="aang_a2v_ff2_2656_3456_5120_x12y8_b638_window2",
    ),
    pytest.param(
        MinimalMatmulStridedReduceScatterTestConfig(
            M=11520,
            K=3456,
            N=5120,
            dim=3,
            mm_block_m=192,  # 6 tiles
            mm_block_k=128,  # 4 tiles
            mm_block_n=256,  # 8 tiles
            mm_core_grid=ttnn.CoreCoord(12, 8),
            chunk_width_in_mm_blocks=1,
            subblock_h=2,
            subblock_w=2,
            num_workers_per_link=5,
            mm_window_blocks=2,
        ),
        id="aang_sr_ff2_11520_3456_5120_x12y8_b648_window2",
    ),
    pytest.param(
        MinimalMatmulStridedReduceScatterTestConfig(
            M=1664,
            K=3456,
            N=5120,
            dim=3,
            mm_block_m=128,  # 4 tiles
            mm_block_k=192,  # 6 tiles
            mm_block_n=256,  # 8 tiles
            mm_core_grid=ttnn.CoreCoord(12, 8),
            chunk_width_in_mm_blocks=1,
            subblock_h=2,
            subblock_w=2,
            num_workers_per_link=5,
            mm_window_blocks=2,
        ),
        id="aang_a2v1080_ff2_1664_3456_5120_x12y8_b468_window2",
    ),
    pytest.param(
        MinimalMatmulStridedReduceScatterTestConfig(
            M=7200,
            K=3456,
            N=5120,
            dim=3,
            mm_block_m=192,  # 6 tiles
            mm_block_k=128,  # 4 tiles
            mm_block_n=256,  # 8 tiles
            mm_core_grid=ttnn.CoreCoord(12, 8),
            chunk_width_in_mm_blocks=1,
            subblock_h=2,
            subblock_w=2,
            num_workers_per_link=5,
            mm_window_blocks=2,
        ),
        id="aang_sr1080_ff2_7200_3456_5120_x12y8_b648_window2",
    ),
    # Wan2.2 720p ff2 single-galaxy and MiniMax-H3 ff2, 2026-08-24 windowed-sweep winners.
    pytest.param(
        MinimalMatmulStridedReduceScatterTestConfig(
            M=9472,
            K=3456,
            N=5120,
            dim=3,
            mm_block_m=256,  # 8 tiles
            mm_block_k=96,  # 3 tiles
            mm_block_n=256,  # 8 tiles
            mm_core_grid=ttnn.CoreCoord(12, 8),
            chunk_width_in_mm_blocks=1,
            subblock_h=2,
            subblock_w=2,
            num_workers_per_link=5,
            mm_window_blocks=2,
        ),
        id="wan720p_ff2_9472_3456_5120_x12y8_b838_window2",
    ),
    pytest.param(
        MinimalMatmulStridedReduceScatterTestConfig(
            M=4768,
            K=3584,
            N=5376,
            dim=3,
            mm_block_m=256,  # 8 tiles
            mm_block_k=224,  # 7 tiles
            mm_block_n=224,  # 7 tiles
            mm_core_grid=ttnn.CoreCoord(12, 8),
            chunk_width_in_mm_blocks=1,
            subblock_h=4,
            subblock_w=1,
            num_workers_per_link=5,
            mm_window_blocks=2,
        ),
        id="minimax_ff2_4768_3584_5376_x12y8_b877_window2",
    ),
]


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("num_links", [2], ids=["2link"])
@pytest.mark.parametrize(
    "device_params, topology",
    [({"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 1531456}, ttnn.Topology.Ring)],
    indirect=["device_params"],
    ids=["fabric_ring"],
)
@pytest.mark.parametrize("test_config", ADOPTED_BLOCKING_CONFIGS)
def test_minimal_matmul_strided_reduce_scatter_adopted_blockings(mesh_device, num_links, topology, test_config):
    """One fused PCC run per adopted production blocking, at the sweep's exact geometry."""
    cfg = test_config

    if is_wormhole_b0() and (cfg.mm_core_grid.x > 8 or cfg.mm_core_grid.y > 8):
        pytest.skip("core grid exceeds wormhole_b0 compute grid (8x8), blackhole-only config (BH grid is 12x10)")

    mem_config_dram = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    run_minimal_matmul_strided_reduce_scatter_impl(
        mesh_device,
        cfg.M,
        cfg.K,
        cfg.N,
        cfg.dim,
        num_links,
        cfg.input_dtype,
        cfg.layout,
        mem_config_dram,
        mem_config_dram,
        mem_config_dram,
        topology=topology,
        enable_trace=False,
        num_iters=1,
        num_workers_per_link=cfg.num_workers_per_link,
        mm_block_m=cfg.mm_block_m,
        mm_block_k=cfg.mm_block_k,
        mm_block_n=cfg.mm_block_n,
        subblock_h=cfg.subblock_h,
        subblock_w=cfg.subblock_w,
        mm_core_grid=cfg.mm_core_grid,
        chunk_width_in_mm_blocks=cfg.chunk_width_in_mm_blocks,
        rs_mode="fused",
        cluster_axis=0,
        mm_window_blocks=cfg.mm_window_blocks,
    )


# MiniMax-H3 ff2 (K=3584, N=5376, reduce-scatter over the 4-device TP ring): the row count is a runtime
# quantity, so one program serves every served length (74..470 tile rows per chip).

H3_FF2_K = 3584
H3_FF2_N = 5376
# 12x8 matmul grid, (6, 4, 8) blocking, subblock (2, 2), 2-block L1 window, 5 RS workers per link.
H3_FF2_BLOCKING = dict(M_block_size=6, K_block_size=4, N_block_size=8, subblock_h=2, subblock_w=2)
H3_FF2_MM_GRID = ttnn.CoreCoord(12, 8)
H3_FF2_NUM_LINKS = 2
H3_FF2_RS_WORKERS_PER_LINK = 5
H3_FF2_WINDOW_BLOCKS = 2
# 5 s 16:9 first (the warm length), then the smallest served length and three more up to the cap.
H3_TILE_ROWS = (148, 74, 287, 427, 470)
H3_CAPACITY_TILE_ROWS = 470
H3_DEVICE_PARAMS = {"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 1531456}


class _H3FusedFf2:
    """One H3 ff2 MMRS layer on the mesh: fixed weights, counter arrays and two alternating
    semaphore sets. `run` takes activations of any row count."""

    def __init__(self, mesh_device, cluster_axis, dtype=ttnn.bfloat16, seed=0):
        import torch

        self.mesh_device = mesh_device
        self.cluster_axis = cluster_axis
        self.ring = mesh_device.shape[cluster_axis]
        self.dtype = dtype
        self.slice_n = H3_FF2_N // self.ring
        self.calls = 0
        self.dram = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
        self.l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

        torch.manual_seed(seed)
        torch_weight = torch.randn([self.ring, 1, H3_FF2_K, H3_FF2_N], dtype=torch.float32)
        shard_dims = [None, None]
        shard_dims[cluster_axis] = 0
        self.weight = ttnn.from_torch(
            torch_weight,
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=dtype,
            memory_config=self.dram,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=shard_dims, mesh_shape=tuple(mesh_device.shape)),
        )
        # The ring sums the per-device partial products, so the golden is x @ sum_d(W_d).
        self.torch_weight_sum = torch_weight.sum(dim=0)
        self.torch_gate = torch.randn([1, 1, 1, self.slice_n], dtype=torch.float32)
        self.gate = self._replicate(self.torch_gate)

        grid = mesh_device.compute_with_storage_grid_size()
        all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        slots = grid.x * grid.y
        counter_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(all_cores, [1, slots], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.progress_counters = ttnn.allocate_tensor_on_device(
            ttnn.Shape([slots, slots]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh_device, counter_mem
        )
        self.credit_counters = ttnn.allocate_tensor_on_device(
            ttnn.Shape([slots, slots]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh_device, counter_mem
        )
        self.semaphores = [create_global_semaphores(mesh_device, all_cores, 0) for _ in range(2)]
        self.barriers = [ttnn.create_global_semaphore(mesh_device, all_cores, 0) for _ in range(2)]

        self.compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.matmul_config = ttnn.MinimalMatmulConfig(**H3_FF2_BLOCKING, compute_with_storage_grid_size=H3_FF2_MM_GRID)

    def _replicate(self, torch_tensor):
        # Converted and tilized on the host: keeps the NaN poison and runs no tilize program on
        # the device, so the program cache only ever sees the MMRS op.
        return ttnn.from_torch(
            torch_tensor,
            device=self.mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=self.dtype,
            memory_config=self.dram,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            preserve_nan_values=True,
        )

    def inputs(self, rows, residual_rows=None):
        """Fresh activations and residual for `rows`; the residual may be taller (NaN beyond rows)."""
        import torch

        residual_rows = residual_rows or rows
        torch_x = torch.randn([1, 1, rows, H3_FF2_K], dtype=torch.float32)
        torch_a = torch.randn([1, 1, residual_rows, self.slice_n], dtype=torch.float32)
        torch_a[:, :, rows:, :] = float("nan")
        reduced = torch_x @ self.torch_weight_sum
        golden = [
            torch.addcmul(torch_a[:, :, :rows, :], chunk, self.torch_gate, value=1.0)
            for chunk in torch.chunk(reduced, self.ring, dim=3)
        ]
        return self._replicate(torch_x), self._replicate(torch_a), golden

    def run(self, x, residual, rs_output=None):
        s = self.calls % 2
        self.calls += 1
        _, out = ttnn.experimental.minimal_matmul_strided_reduce_scatter_async(
            x,
            self.weight,
            3,
            self.semaphores[s],
            ttnn.CoreCoord(0, H3_FF2_MM_GRID.y),
            num_links=H3_FF2_NUM_LINKS,
            memory_config_mm=self.l1,
            rs_output_mem_config=self.dram,
            rs_intermediate_mem_config=self.dram,
            topology=ttnn.Topology.Ring,
            cluster_axis=self.cluster_axis,
            config=self.matmul_config,
            compute_kernel_config=self.compute_config,
            barrier_semaphore=self.barriers[s],
            num_workers_per_link=H3_FF2_RS_WORKERS_PER_LINK,
            chunk_width_in_mm_blocks=1,
            optional_rs_output_tensor=rs_output,
            fused_ternary_scalar=1.0,
            addcmul_input_tensor1=residual,
            addcmul_input_tensor2=self.gate,
            mm_progress_counters=self.progress_counters,
            mm_window_blocks=H3_FF2_WINDOW_BLOCKS,
            mm_credit_counters=self.credit_counters,
        )
        return out

    def to_torch(self, out):
        """Concatenate the ring's slices along N; the other mesh axis is replicated and dropped."""
        concat_mesh_shape = list(self.mesh_device.shape)
        concat_mesh_shape[1 - self.cluster_axis] = 1
        concat_dims = [3, 3]
        concat_dims[1 - self.cluster_axis] = 0
        return ttnn.to_torch(
            out,
            mesh_composer=ttnn.create_mesh_composer(
                self.mesh_device, ttnn.MeshComposerConfig(concat_dims, ttnn.MeshShape(concat_mesh_shape))
            ),
        )

    def check(self, out, golden, rows, allowed_pcc=0.99):
        import torch

        torch_out = self.to_torch(out)[:, :, :rows, :]
        pccs = []
        for device_id, chunk in enumerate(torch.chunk(torch_out, self.ring, dim=3)):
            passed, pcc = comp_pcc(golden[device_id], chunk, allowed_pcc)
            logger.info(f"rows={rows} ring position {device_id}: PCC {pcc:.6f}")
            assert passed, f"rows={rows} ring position {device_id} RS FAILED: PCC {pcc}"
            pccs.append(pcc)
        return min(pccs)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("device_params", [H3_DEVICE_PARAMS], indirect=True, ids=["fabric_ring"])
def test_minimal_matmul_strided_reduce_scatter_h3_flat_cache(mesh_device):
    """Warm at 148 tile rows, then serve the other H3 lengths from the same program (no misses,
    alternating semaphore sets), with PCC against torch at every length. A dtype change must miss."""
    if is_wormhole_b0():
        pytest.skip("MiniMax-H3 12x8 matmul grid needs the Blackhole 12x10 compute grid")
    bf16 = _H3FusedFf2(mesh_device, cluster_axis=0, dtype=ttnn.bfloat16)
    bf8 = _H3FusedFf2(mesh_device, cluster_axis=0, dtype=ttnn.bfloat8_b, seed=1)
    pcc_by_rows = {}

    def run(variant):
        layer, tile_rows = variant
        rows = tile_rows * 32
        x, residual, golden = layer.inputs(rows)
        out = layer.run(x, residual)
        allowed_pcc = 0.99 if layer.dtype == ttnn.bfloat16 else 0.98
        pcc_by_rows[(str(layer.dtype), rows)] = layer.check(out, golden, rows, allowed_pcc)

    variants = [(bf16, tile_rows) for tile_rows in H3_TILE_ROWS] + [(bf8, H3_TILE_ROWS[0])]
    entries = assert_program_cache_flat(mesh_device, run, variants, warm_index=0, miss_indices=(len(variants) - 1,))
    logger.info(f"program cache entries after the sweep: {entries}; PCC per (dtype, rows): {pcc_by_rows}")


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("device_params", [H3_DEVICE_PARAMS], indirect=True, ids=["fabric_ring"])
def test_minimal_matmul_strided_reduce_scatter_h3_nan_pad(mesh_device):
    """A capacity-sized persistent RS output and a capacity-sized residual, NaN-poisoned beyond the
    live rows: the live rows must match torch and the rows beyond must never be read or written."""
    import torch

    if is_wormhole_b0():
        pytest.skip("MiniMax-H3 12x8 matmul grid needs the Blackhole 12x10 compute grid")
    layer = _H3FusedFf2(mesh_device, cluster_axis=0)
    cap_rows = H3_CAPACITY_TILE_ROWS * 32
    rs_output = layer._replicate(torch.full([1, 1, cap_rows, layer.slice_n], float("nan"), dtype=torch.float32))
    assert torch.isnan(layer.to_torch(rs_output)).all(), "the NaN poison must survive the upload"

    mesh_device.disable_and_clear_program_cache()
    mesh_device.enable_program_cache()
    previous = None
    for tile_rows in (148, 74, 287):
        rows = tile_rows * 32
        x, residual, golden = layer.inputs(rows, residual_rows=cap_rows)
        out = layer.run(x, residual, rs_output=rs_output)
        torch_out = layer.to_torch(out)
        layer.check(out, golden, rows)
        beyond = torch_out[:, :, rows:, :]
        if previous is None:
            assert torch.isnan(beyond).all(), "rows beyond the live length were written"
        else:
            # Rows beyond this call's length must still hold whatever the earlier calls left there.
            stale = previous[:, :, rows:, :]
            assert torch.equal(
                beyond.nan_to_num(-1.0), stale.nan_to_num(-1.0)
            ), "rows beyond the live length were written"
        assert torch.isnan(torch_out[:, :, cap_rows - 32 :, :]).all(), "capacity rows were written"
        previous = torch_out
    assert mesh_device.num_program_cache_entries() == 1, "the three lengths must share one program"
