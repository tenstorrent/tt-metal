# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""all_gather_minimal_matmul_async on a Blackhole Galaxy (8 x 4) over a 2D fabric.

The activation's K is gathered along one axis (the TP axis of 4 or the SP axis of 8) and multiplied by that axis'
weight shard: as a Ring where the fabric wraps the axis, as a Linear line where it does not. Each case runs the op
back to back on one gathered buffer and one set of semaphores, as a model's layers do, and checks every call on every
device.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import comp_pcc

from models.tt_dit.utils.tensor import prepare_for_fused_swiglu

NUM_CALLS = 3
NUM_LINKS = 2


def create_fabric_router_config(max_payload_size):
    config = ttnn.FabricRouterConfig()
    config.max_packet_payload_size_bytes = max_payload_size
    return config


def _run(
    mesh_device,
    *,
    topology=ttnn.Topology.Ring,
    gather_axis,
    rows_per_device,
    K,
    n_per_device,
    M_block,
    K_block,
    N_block,
    subblock_h,
    subblock_w,
    rows_per_call=None,
    gelu=False,
    use_mcast=True,
    force_transpose=False,
    transpose_core_grid=None,
    default_config=False,
    whole_device_grid=False,
    chunks=1,
    fuse_swiglu=False,
    grid_size=None,
    workers_per_link=None,
    num_buffers=24,
    fp32_acc=True,
    dst_full_sync=False,
    **op_arguments,
):
    """Runs the calls (rows per device of each in rows_per_call) and returns how many programs they added. With
    default_config the op picks the grid and blocks; with whole_device_grid the config's grid is the
    whole device. chunks splits each device's n_per_device outputs; fuse_swiglu gives
    silu(gate) * up, n_per_device wide, from a gate and an up weight. grid_size and workers_per_link override the
    grid and the in0 senders per link."""
    rows_per_call = rows_per_call or [rows_per_device] * NUM_CALLS
    other_axis = 1 - gather_axis
    ring, others = mesh_device.shape[gather_axis], mesh_device.shape[other_axis]
    full_grid = mesh_device.compute_with_storage_grid_size()
    # The in0 muxes take the column right of the grid, or the row below it when transposed (in0 senders along x).
    # The orientation follows the pin, as on Fabric2D: the 1D fabric cases all have M <= N, so none transposes unpinned.
    if force_transpose if transpose_core_grid is None else transpose_core_grid:
        grid, in0_senders = ttnn.CoreCoord(full_grid.x, full_grid.y - 1), full_grid.x
    else:
        grid, in0_senders = ttnn.CoreCoord(full_grid.x - 1, full_grid.y), full_grid.y
    if grid_size is not None:
        grid = ttnn.CoreCoord(*grid_size)
        # The transposed grid's in0 muxes take the device's last core row.
        assert force_transpose and grid.y < full_grid.y, (grid, full_grid)
    else:
        assert in0_senders % NUM_LINKS == 0
        workers_per_link = in0_senders // NUM_LINKS

    torch.manual_seed(0)
    torch_inputs = [torch.randn(others * rows, K) for rows in rows_per_call]
    if fuse_swiglu:
        gate, up = torch.randn(K, ring * n_per_device), torch.randn(K, ring * n_per_device)
        torch_weight = prepare_for_fused_swiglu(torch.cat([gate, up], -1), ring, gate_is_first=True)
    else:
        torch_weight = torch.randn(K, ring * n_per_device)

    def dims(row_dim, gather_dim):
        # (tensor dim split over mesh axis 0, tensor dim split over mesh axis 1)
        d = [None, None]
        d[other_axis], d[gather_axis] = row_dim, gather_dim
        return tuple(d)

    shape = tuple(mesh_device.shape)
    tt_inputs = [
        ttnn.from_torch(
            x,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=shape, dims=dims(0, 1)),
        )
        for x in torch_inputs
    ]
    tt_weight = ttnn.from_torch(
        torch_weight,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=shape, dims=dims(None, 1)),
    )

    matmul_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    gathered = ttnn.allocate_tensor_on_device(
        ttnn.Shape([max(rows_per_call), K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
    )
    counters = [ttnn.create_global_semaphore(mesh_device, matmul_cores, 0) for _ in range(2)]
    barrier = ttnn.create_global_semaphore(mesh_device, matmul_cores, 0)

    compute_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_acc,
        packer_l1_acc=True,
        dst_full_sync_en=dst_full_sync,
    )
    config = ttnn.MinimalMatmulConfig(
        M_block_size=M_block,
        K_block_size=K_block,
        N_block_size=N_block,
        subblock_h=subblock_h,
        subblock_w=subblock_w,
        compute_with_storage_grid_size=full_grid if whole_device_grid else grid,
    )

    # Back to back, no synchronisation in between.
    programs_before = mesh_device.num_program_cache_entries()
    outputs = [
        ttnn.experimental.all_gather_minimal_matmul_async(
            input_tensor=tt_input,
            weight_tensor=tt_weight,
            config=None if default_config else config,
            compute_kernel_config=compute_config,
            multi_device_global_semaphore=counters,
            barrier_semaphore=barrier,
            persistent_output_buffer=gathered,
            topology=topology,
            cluster_axis=gather_axis,
            num_links=NUM_LINKS,
            num_workers_per_link=workers_per_link,
            num_buffers_per_channel=num_buffers,
            force_transpose=force_transpose,
            transpose_core_grid=transpose_core_grid,
            fused_activation=(ttnn.UnaryOpType.GELU, False) if gelu else None,
            use_mcast=use_mcast,
            chunks=chunks,
            fuse_swiglu=fuse_swiglu,
            **op_arguments,
        )
        for tt_input in tt_inputs
    ]
    ttnn.synchronize_device(mesh_device)

    # bfloat8_b weights: compare against the weight as the device holds it (rounded per tile, so the SwiGLU
    # interleave does not change it).
    def as_device(weight):
        return ttnn.to_torch(
            ttnn.from_torch(weight, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT), dtype=torch.float32
        )

    weights = [as_device(gate), as_device(up)] if fuse_swiglu else [as_device(torch_weight)]
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=shape, dims=dims(0, 1))
    assert n_per_device % chunks == 0, (n_per_device, chunks)
    width = n_per_device // chunks
    for call, (rows, torch_input, tt_outputs) in enumerate(zip(rows_per_call, torch_inputs, outputs)):
        x = torch_input.to(torch.bfloat16).float()
        if fuse_swiglu:
            expected = torch.nn.functional.silu(x @ weights[0]) * (x @ weights[1])
        else:
            expected = x @ weights[0]
        if gelu:
            expected = torch.nn.functional.gelu(expected)
        assert len(tt_outputs) == chunks, (call, len(tt_outputs))
        chunk_outputs = [ttnn.to_torch(t, mesh_composer=composer).float() for t in tt_outputs]
        for i in range(others):
            for j in range(ring):
                m = slice(i * rows, (i + 1) * rows)
                actual = torch.cat([c[m, j * width : (j + 1) * width] for c in chunk_outputs], -1)
                passed, pcc = comp_pcc(expected[m, j * n_per_device : (j + 1) * n_per_device], actual, 0.9999)
                assert passed, f"call {call}, rows {i}, ring position {j}: {pcc}"
    return mesh_device.num_program_cache_entries() - programs_before


# Kimi-K3 KDA's input projection geometry on the TP ring (640 rows per device, 11 x 10 matmul grid, 2 x 36 tiles per
# core, 8-tile K blocks, 1 x 4 subblocks) with a shorter K. bfloat8_b weights, as in KDA.
_KDA = dict(
    gather_axis=1,
    rows_per_device=640,
    K=4096,
    n_per_device=11 * 36 * 32,
    M_block=2,
    K_block=8,
    N_block=36,
    subblock_h=1,
    subblock_w=4,
)

_CASES = [
    pytest.param(_KDA, id="kda_input_projection"),
    # 19 tiles over 10 rows of cores: the last rows of the output are past the tensor.
    pytest.param(dict(_KDA, rows_per_device=608), id="partial_m_block"),
    # 4 rows per core in 2-row blocks: two output blocks per core.
    pytest.param(dict(_KDA, rows_per_device=1280), id="two_m_blocks"),
    # 3 rows per core: a 2-row block, then a 1-row block.
    pytest.param(dict(_KDA, rows_per_device=960), id="short_last_m_block"),
    # One K block per device: each fabric core's first forward is also its last.
    pytest.param(dict(_KDA, K=1024), id="one_k_block_per_device"),
    # 2-row subblocks: the last K block goes through the partials and the output epilogue, not straight to the output.
    pytest.param(dict(_KDA, subblock_h=2, subblock_w=2), id="subblock_2x2"),
    # A fused activation also takes the epilogue, with in1 in chunks.
    pytest.param(dict(_KDA, gelu=True), id="fused_gelu"),
    # 24-column N blocks: in1 goes in two chunks of 12 columns.
    pytest.param(dict(_KDA, n_per_device=11 * 24 * 32, N_block=24), id="two_in1_chunks"),
    # The SP ring of 8: K gathered over 8 devices, 2 K blocks per device.
    pytest.param(dict(_KDA, gather_axis=0, rows_per_device=320, n_per_device=11 * 20 * 32, N_block=20), id="sp_ring_8"),
]


def _galaxy(fabric_config, id, max_payload_size=7168):
    params = {
        "fabric_config": fabric_config,
        "fabric_router_config": create_fabric_router_config(max_payload_size),
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }
    return pytest.param((8, 4), params, id=id)


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "SP8xTP4-torus-xy")], indirect=True
)
@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("use_mcast", [True, False], ids=["mcast", "relay"])
def test_all_gather_minimal_matmul_fabric2d(mesh_device, case, use_mcast):
    _run(mesh_device, **case, use_mcast=use_mcast)


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "SP8xTP4-torus-xy")], indirect=True
)
def test_all_gather_minimal_matmul_fabric2d_full_sync_bf16_acc(mesh_device):
    # Two M blocks per core, 2 x 2 subblocks, full-sync DEST and a bfloat16 intermediate: the second M block starts
    # its matmul with SrcA on the intermediate's format (left by the first block's copy to the output), while in1 is
    # bfloat8_b. Its in1 tiles must still be stepped by the bfloat8_b tile size.
    _run(
        mesh_device, **dict(_KDA, rows_per_device=1280, subblock_h=2, subblock_w=2), fp32_acc=False, dst_full_sync=True
    )


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "SP8xTP4-torus-xy")], indirect=True
)
def test_all_gather_minimal_matmul_fabric2d_row_count_cache(mesh_device):
    # Up to 640 rows per device each of the 10 core rows has one 2-row M block and the output buffer holds one row;
    # more rows need a separate program. Across the boundary both ways on one gathered buffer: 2 programs in all.
    mesh_device.clear_program_cache()
    assert _run(mesh_device, **dict(_KDA, K=1024, rows_per_call=[640, 1280, 608, 960, 640])) == 2


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "SP8xTP4-torus-xy")], indirect=True
)
def test_all_gather_minimal_matmul_fabric2d_refusals(mesh_device, expect_error):
    # Torus XY wraps the TP axis: its line's far end is one hop the other way round, so Linear is refused there.
    with expect_error(RuntimeError, "this axis wraps, so use Ring"):
        _run(mesh_device, **dict(_KDA, topology=ttnn.Topology.Linear, K=1024))
    # The transposed grid keeps the relay on Fabric2D: use_mcast on it is refused, however the grid is asked for.
    for pin in (dict(), dict(force_transpose=False, transpose_core_grid=True)):
        with expect_error(RuntimeError, "use_mcast on the transposed grid is not ported to Fabric2D"):
            _run(mesh_device, **dict(_TRANSPOSED, K=1024, use_mcast=True, **pin))
    # A grid as tall as the device, with or without a config, would cover the in0 mux row.
    for whole_device in (dict(default_config=True), dict(whole_device_grid=True)):
        with expect_error(RuntimeError, "must leave the last core row free for the in0 muxes"):
            _run(mesh_device, **dict(_TRANSPOSED, K=1024, **whole_device))
    # A bias is not yet tested on the transposed grid on Fabric2D (refused before its shape is checked).
    bias = ttnn.from_torch(
        torch.zeros(1, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    with expect_error(RuntimeError, "the transposed grid on Fabric2D does not yet take a bias or addcmul"):
        _run(mesh_device, **dict(_TRANSPOSED, K=1024, bias_tensor=bias))


_LINEAR = dict(_KDA, topology=ttnn.Topology.Linear)

# A Linear line: each device sends its blocks to the previous one and the first device to the last, along the line.
_LINEAR_TP_CASES = [
    pytest.param(_LINEAR, id="kda_input_projection"),
    pytest.param(dict(_LINEAR, rows_per_device=1280), id="two_m_blocks"),
    pytest.param(dict(_LINEAR, K=1024), id="one_k_block_per_device"),
    # 36 K tiles per device in 8-tile blocks: a 4-tile tail block per device (Linear only).
    pytest.param(dict(_LINEAR, K=4 * 36 * 32), id="k_tail_block"),
]


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        # The TP axis (1) is not wrapped on Torus Y, nor on a plain 2D mesh.
        _galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_Y, "SP8xTP4-torus-y"),
        _galaxy(ttnn.FabricConfig.FABRIC_2D, "SP8xTP4-mesh"),
    ],
    indirect=True,
)
@pytest.mark.parametrize("case", _LINEAR_TP_CASES)
def test_all_gather_minimal_matmul_fabric2d_linear_tp(mesh_device, case):
    _run(mesh_device, **case)


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_X, "SP8xTP4-torus-x")], indirect=True
)
def test_all_gather_minimal_matmul_fabric2d_linear_sp(mesh_device):
    # The SP axis (0) of 8 as a line: Torus X does not wrap it.
    _run(mesh_device, **dict(_LINEAR, gather_axis=0, rows_per_device=320, n_per_device=11 * 20 * 32, N_block=20))


# A 1D fabric (hop-count routing), also on the transposed grid.
_FABRIC_1D_CASES = [
    pytest.param(_KDA, id="kda_input_projection"),
    pytest.param(dict(_KDA, force_transpose=True), id="transposed"),
    pytest.param(dict(_LINEAR, K=1024), id="linear"),
]


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_1D_RING, "SP8xTP4-1d-ring")], indirect=True
)
@pytest.mark.parametrize("case", _FABRIC_1D_CASES)
@pytest.mark.parametrize("use_mcast", [True, False], ids=["mcast", "relay"])
def test_all_gather_minimal_matmul_fabric1d(mesh_device, case, use_mcast):
    _run(mesh_device, **case, use_mcast=use_mcast)


# The transposed grid (12 x 9: M over the core columns, N over the rows) keeps the core-to-core relay on Fabric2D.
_TRANSPOSED = dict(_KDA, force_transpose=True, use_mcast=False, rows_per_device=12 * 2 * 32, n_per_device=9 * 36 * 32)


def _run_gather_in1(
    mesh_device,
    *,
    gather_axis,
    rows,
    K,
    n,
    M_block,
    K_block,
    N_block,
    subblock_h,
    subblock_w,
    transpose_b,
    in0_dtype=ttnn.bfloat16,
    dst_full_sync=False,
    **op_arguments,
):
    """in0 [rows, K], whole on every device, times in1 [K, n] gathered along K (gather_in1). in1 is held as it is,
    [K / ring, n], or with transpose_b as its transpose, [n, K / ring]. Returns how many programs the calls added."""
    full_grid = mesh_device.compute_with_storage_grid_size()
    grid = ttnn.CoreCoord(full_grid.x - 1, full_grid.y)
    matmul_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    dims = [None, None]
    dims[gather_axis] = 1 if transpose_b else 0

    def to_device(tensor, mapper, dtype=ttnn.bfloat16):
        return ttnn.from_torch(tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=mapper)

    torch.manual_seed(0)
    torch_inputs = [torch.randn(rows, K) for _ in range(NUM_CALLS)]
    torch_in1 = torch.randn(K, n)
    tt_inputs = [to_device(x, ttnn.ReplicateTensorToMesh(mesh_device), in0_dtype) for x in torch_inputs]
    arguments = dict(
        weight_tensor=to_device(
            torch_in1.T.contiguous() if transpose_b else torch_in1,
            ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=tuple(dims)),
        ),
        config=ttnn.MinimalMatmulConfig(
            M_block_size=M_block,
            K_block_size=K_block,
            N_block_size=N_block,
            subblock_h=subblock_h,
            subblock_w=subblock_w,
            compute_with_storage_grid_size=grid,
        ),
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
            dst_full_sync_en=dst_full_sync,
        ),
        multi_device_global_semaphore=[ttnn.create_global_semaphore(mesh_device, matmul_cores, 0) for _ in range(2)],
        barrier_semaphore=ttnn.create_global_semaphore(mesh_device, matmul_cores, 0),
        persistent_output_buffer=ttnn.allocate_tensor_on_device(
            ttnn.Shape([n, K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
        ),
        topology=ttnn.Topology.Ring,
        cluster_axis=gather_axis,
        num_links=NUM_LINKS,
        num_workers_per_link=full_grid.y // NUM_LINKS,
        num_buffers_per_channel=24,
        force_transpose=False,
        gather_in1=True,
        transpose_b=transpose_b,
    )
    arguments.update(op_arguments)
    # Back to back, no synchronisation in between.
    programs_before = mesh_device.num_program_cache_entries()
    outputs = [ttnn.experimental.all_gather_minimal_matmul_async(input_tensor=x, **arguments)[0] for x in tt_inputs]
    ttnn.synchronize_device(mesh_device)

    for call, (torch_input, tt_output) in enumerate(zip(torch_inputs, outputs)):
        # The activation as the device holds it.
        in0 = ttnn.to_torch(ttnn.from_torch(torch_input, dtype=in0_dtype, layout=ttnn.TILE_LAYOUT), dtype=torch.float32)
        expected = in0 @ torch_in1.to(torch.bfloat16).float()
        for index, device_output in enumerate(ttnn.get_device_tensors(tt_output)):
            actual = ttnn.to_torch(device_output).float()
            assert actual.shape == expected.shape, (call, index, actual.shape, expected.shape)
            passed, pcc = comp_pcc(expected, actual, 0.9999)
            assert passed, f"call {call}, device {index}: {pcc}"
    return mesh_device.num_program_cache_entries() - programs_before


# gather_in1 runs the transposed product: the op's M is in1's N, over the 10 rows of the 11 x 10 matmul grid, and its N
# is the activation's rows, over the 11 columns. 2 tile rows and 8 tile columns per core, K over the TP ring.
_GATHER_IN1 = dict(
    gather_axis=1, rows=11 * 8 * 32, K=4096, n=10 * 2 * 32, M_block=2, K_block=8, N_block=8, subblock_h=2, subblock_w=2
)


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "SP8xTP4-torus-xy")], indirect=True
)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_TRANSPOSED, id="ring_tp"),
        pytest.param(dict(_TRANSPOSED, K=1024), id="ring_tp_one_k_block_per_device"),
        # M goes over the 12 core columns here. 23 tiles: the last core column's output rows are past the tensor.
        pytest.param(dict(_TRANSPOSED, rows_per_device=23 * 32), id="ring_tp_partial_m_block"),
        # 4 rows per core: two output blocks per core.
        pytest.param(dict(_TRANSPOSED, rows_per_device=12 * 4 * 32), id="ring_tp_two_m_blocks"),
        # 3 rows per core: a 2-row block, then a 1-row block.
        pytest.param(dict(_TRANSPOSED, rows_per_device=12 * 3 * 32), id="ring_tp_short_last_m_block"),
        pytest.param(dict(_TRANSPOSED, gelu=True), id="ring_tp_fused_gelu"),
        # Outputs in 3 chunks, and the fused SwiGLU, on the Ring.
        pytest.param(dict(_TRANSPOSED, n_per_device=9 * 16 * 32, N_block=8, chunks=3), id="ring_tp_chunks"),
        pytest.param(
            dict(_TRANSPOSED, n_per_device=9 * 16 * 32, N_block=8, fuse_swiglu=True), id="ring_tp_fuse_swiglu"
        ),
        # 24-column N blocks over the 9 core rows: in1 goes in two chunks of 12 columns.
        pytest.param(dict(_TRANSPOSED, n_per_device=9 * 24 * 32, N_block=24), id="ring_tp_two_in1_chunks"),
        pytest.param(dict(_TRANSPOSED, gather_axis=0, n_per_device=9 * 20 * 32, N_block=20), id="ring_sp_8"),
        # Pinned by transpose_core_grid instead of force_transpose.
        pytest.param(
            dict(_TRANSPOSED, force_transpose=False, transpose_core_grid=True), id="ring_tp_explicit_transpose"
        ),
        # transpose_core_grid=False wins over force_transpose: the untransposed grid, with use_mcast (_run's default).
        pytest.param(dict(_KDA, force_transpose=True, transpose_core_grid=False), id="explicit_untransposed_mcast"),
        # M > N, unpinned, with use_mcast: Fabric2D does not pick the transposed grid on its own.
        pytest.param(
            dict(_KDA, K=1024, rows_per_device=1280, n_per_device=11 * 2 * 32, N_block=2, subblock_w=2),
            id="m_gt_n_untransposed_mcast",
        ),
    ],
)
def test_all_gather_minimal_matmul_fabric2d_transposed(mesh_device, case):
    _run(mesh_device, **case)


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "SP8xTP4-torus-xy")], indirect=True
)
def test_all_gather_minimal_matmul_fabric2d_transposed_row_count_cache(mesh_device):
    # As test_all_gather_minimal_matmul_fabric2d_row_count_cache, with M over the 12 core columns: one 2-row M block
    # per core up to 768 rows per device.
    mesh_device.clear_program_cache()
    assert _run(mesh_device, **dict(_TRANSPOSED, K=1024, rows_per_call=[768, 1536, 736, 1152, 768])) == 2


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        _galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_Y, "SP8xTP4-torus-y"),
        _galaxy(ttnn.FabricConfig.FABRIC_2D, "SP8xTP4-mesh"),
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(_TRANSPOSED, topology=ttnn.Topology.Linear), id="linear_tp"),
        pytest.param(dict(_TRANSPOSED, topology=ttnn.Topology.Linear, K=4 * 36 * 32), id="linear_tp_k_tail_block"),
    ],
)
def test_all_gather_minimal_matmul_fabric2d_transposed_linear(mesh_device, case):
    _run(mesh_device, **case)


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_X, "SP8xTP4-torus-x")], indirect=True
)
def test_all_gather_minimal_matmul_fabric2d_transposed_linear_sp(mesh_device):
    # The SP axis (0) of 8 as a line on the transposed grid: Torus X does not wrap it.
    _run(
        mesh_device,
        **dict(_TRANSPOSED, topology=ttnn.Topology.Linear, gather_axis=0, n_per_device=9 * 20 * 32, N_block=20),
    )


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_Y, "SP8xTP4-torus-y")], indirect=True
)
@pytest.mark.parametrize("case", [pytest.param(_KDA, id="grid"), pytest.param(_TRANSPOSED, id="transposed_grid")])
def test_all_gather_minimal_matmul_fabric2d_linear_tp2_submeshes(mesh_device, case):
    # Data parallel over four (4, 2) submeshes, a model on each: K gathered over a Linear line of 2 devices.
    for submesh in mesh_device.create_submeshes(ttnn.MeshShape(4, 2)):
        _run(submesh, **dict(case, topology=ttnn.Topology.Linear, K=3072))


# FLUX 3 Klein's DP4 groups as above, with the op arguments its ColParallelLinear gets on that path (the DP4 exact-shape
# table, 8 KB packets): 1024 rows per device, K 3072 over TP 2. to_qkv, 4608 outputs in 3 chunks, on a 12 x 9 grid;
# proj_mlp, 9216 wide with the fused SwiGLU, on 11 x 9. 6 in0 senders per link.
_KLEIN_DP4 = dict(
    _TRANSPOSED, topology=ttnn.Topology.Linear, K=3072, rows_per_device=1024, n_per_device=4608, workers_per_link=6
)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_Y, "SP8xTP4-torus-y-8k", max_payload_size=8192)],
    indirect=True,
)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(_KLEIN_DP4, chunks=3, grid_size=(12, 9), M_block=3, N_block=8, subblock_w=4, num_buffers=24),
            id="to_qkv_chunks",
        ),
        pytest.param(
            dict(_KLEIN_DP4, fuse_swiglu=True, grid_size=(11, 9), M_block=3, N_block=8, subblock_w=2, num_buffers=16),
            id="proj_mlp_fuse_swiglu",
        ),
    ],
)
def test_all_gather_minimal_matmul_fabric2d_transposed_klein_dp4(mesh_device, case):
    for submesh in mesh_device.create_submeshes(ttnn.MeshShape(4, 2)):
        _run(submesh, **case)


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "SP8xTP4-torus-xy")], indirect=True
)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_GATHER_IN1, id="subblock_2x2"),
        pytest.param(dict(_GATHER_IN1, subblock_h=1, subblock_w=4), id="subblock_1x4"),
        # 19 tiles of in1's N over 10 rows of cores, 87 tile rows of the activation over 11 columns: short blocks.
        pytest.param(dict(_GATHER_IN1, n=19 * 32, rows=87 * 32), id="partial_blocks"),
        pytest.param(dict(_GATHER_IN1, gather_axis=0), id="sp_ring_8"),
    ],
)
@pytest.mark.parametrize("transpose_b", [False, True], ids=["in1", "in1_transposed"])
def test_all_gather_minimal_matmul_fabric2d_gather_in1(mesh_device, case, transpose_b):
    # One program: the second and third calls, on other activations, take it from the cache.
    assert _run_gather_in1(mesh_device, **case, transpose_b=transpose_b) == 1


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "SP8xTP4-torus-xy")], indirect=True
)
@pytest.mark.parametrize(
    "case, transpose_b",
    [
        # Two M blocks of 1 tile row and two N blocks of 4 tile columns per core.
        pytest.param(dict(_GATHER_IN1, M_block=1, N_block=4, subblock_h=1, subblock_w=4), False, id="in1-two_blocks"),
        # 3 tile rows of in1's N per core: M blocks of 2 rows and of 1, each in two N blocks.
        pytest.param(dict(_GATHER_IN1, n=10 * 3 * 32, N_block=4), True, id="in1_transposed-short_last_m_block"),
    ],
)
def test_all_gather_minimal_matmul_fabric2d_gather_in1_blocks(mesh_device, case, transpose_b):
    assert _run_gather_in1(mesh_device, **case, transpose_b=transpose_b) == 1


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "SP8xTP4-torus-xy")], indirect=True
)
def test_all_gather_minimal_matmul_fabric2d_gather_in1_full_sync_bf8_activation(mesh_device):
    # 1 x 4 subblocks stream the activation, not the gathered in1. The gathered operand's column stride must not change
    # the activation's tile step.
    case = dict(_GATHER_IN1, subblock_h=1, subblock_w=4)
    assert _run_gather_in1(mesh_device, **case, transpose_b=False, in0_dtype=ttnn.bfloat8_b, dst_full_sync=True) == 1


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "SP8xTP4-torus-xy")], indirect=True
)
def test_all_gather_minimal_matmul_fabric2d_gather_in1_rejections(mesh_device, expect_error):
    case = dict(_GATHER_IN1, rows=11 * 32, K=1024)
    with expect_error(RuntimeError, "transpose_b needs gather_in1"):
        _run_gather_in1(mesh_device, **case, transpose_b=True, gather_in1=False)
    for unsupported in (dict(use_mcast=True), dict(chunks=2), dict(force_transpose=True)):
        with expect_error(RuntimeError, "gather_in1 does not support"):
            _run_gather_in1(mesh_device, **case, transpose_b=False, **unsupported)
    with expect_error(RuntimeError, "gather_in1 requires subblock_h"):
        _run_gather_in1(mesh_device, **dict(case, subblock_h=2, subblock_w=4), transpose_b=False)
    # 48 of K per device: every shard ends inside a tile.
    for transpose_b in (False, True):
        with expect_error(RuntimeError, "gather_in1 requires K per device"):
            _run_gather_in1(mesh_device, **dict(case, K=4 * 48), transpose_b=transpose_b)
