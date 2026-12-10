# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""FLUX.2's ring SDPA on a Blackhole Galaxy, called both ways `Attention` in
`blocks/attention_opt.py` calls it, at the image sizes the BH Galaxy table
tunes:

  * tuned: the fixed-length call, with the table's chunk sizes and core grid
    for its length. A double block passes the sharded prompt as the joint
    stream and looks up the spatial length; a single block passes the
    spatial and prompt shards concatenated and looks up their sum;
  * dynamic: `_ring_sdpa_dynamic`, with the table's -1 chunk sizes and grid,
    `dynamic_local_n`, and the prompt shard folded in front of each device's
    spatial shard.

Each call is timed on the wall clock after a device sync, the median of
`FLUX2_SDPA_REPEATS` (default 10) calls after one warm call. With the device
profiler on (TT_METAL_DEVICE_PROFILER, TT_METAL_PROFILER_MID_RUN_DUMP and
TT_METAL_PROFILER_CPP_POST_PROCESS), it also gives the median device kernel
time, the slowest chip's per call; the pipeline traces the step, so that is
the time that counts. Every device gets the same local shard, since the
kernel's work does not depend on the values.
"""

from __future__ import annotations

import os
import time

import pytest
import torch
from loguru import logger

import ttnn

from ....blocks.attention_opt import Attention, total_sequence_length_tensor
from ....parallel.manager import CCLManager
from .device_params import line_params_flux2, ring_params_8k_flux2_req_exact

HEAD_DIM = 128
PROMPT = 512


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    ("mesh_device", "device_params", "side", "topology"),
    [
        [(4, 8), ring_params_8k_flux2_req_exact, 1024, ttnn.Topology.Ring],
        [(4, 8), ring_params_8k_flux2_req_exact, 4096, ttnn.Topology.Ring],
        [(8, 4), ring_params_8k_flux2_req_exact, 2048, ttnn.Topology.Ring],
        # A smoke run of the two calls on a T3000, which has only the -1 entry.
        [(2, 4), line_params_flux2, 1024, ttnn.Topology.Linear],
    ],
    ids=["4x8_1024", "4x8_4096", "8x4_2048", "2x4_smoke"],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("heads", [48, 32, 24], ids=["dev48", "klein9b32", "klein4b24"])
@pytest.mark.parametrize("block", ["double", "single"])
# The dynamic call's chunks (None: the table's -1 entry) and the grid rows it leaves free.
@pytest.mark.parametrize(
    ("dyn_chunks", "dyn_free_rows"),
    [(None, 1), ((128, 256), 5), ((128, 256), 1)],
    ids=["dyn_table", "dyn_q128k256_g5", "dyn_q128k256_g1"],
)
def test_flux2_ring_sdpa_bench(
    mesh_device: ttnn.MeshDevice,
    side: int,
    topology: ttnn.Topology,
    heads: int,
    block: str,
    dyn_chunks: tuple[int, int] | None,
    dyn_free_rows: int,
) -> None:
    repeats = int(os.environ.get("FLUX2_SDPA_REPEATS", 10))
    sp_axis, tp_axis = 0, 1
    sp, tp = mesh_device.shape[sp_axis], mesh_device.shape[tp_axis]
    local_heads = heads // tp
    spatial = side * side // 16**2
    spatial_rows, prompt_rows = spatial // sp, PROMPT // sp
    ccl = CCLManager(mesh_device, num_links=2 if topology == ttnn.Topology.Ring else 1, topology=topology)
    full_grid = mesh_device.compute_with_storage_grid_size()

    table = Attention.ring_sdpa_chunk_size_map[(mesh_device.arch() == ttnn.device.Arch.BLACKHOLE, sp, tp)]
    length = spatial if block == "double" else spatial + PROMPT
    tuned_chunks = table.get(length, table[-1])
    # get_ring_sdpa_core_grid: five rows fewer at 1024x1024, one fewer otherwise.
    tuned_grid = (full_grid.x, full_grid.y - 5) if length in (4096, 4608) else (full_grid.x, full_grid.y - 1)
    dynamic_grid = (full_grid.x, full_grid.y - dyn_free_rows)
    dynamic_chunks = dyn_chunks or table[-1]

    def program_config(chunks: tuple[int, int], grid: tuple[int, int]) -> ttnn.SDPAProgramConfig:
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid,
            q_chunk_size=chunks[0],
            k_chunk_size=chunks[1],
            exp_approx_mode=False,
            min_blocked_pack_tiles=2,
        )

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
    )

    def to_mesh(rows: int) -> ttnn.Tensor:
        return ttnn.from_torch(
            torch.randn(1, local_heads, rows, HEAD_DIM) * 0.5,
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    q, k, v = to_mesh(spatial_rows), to_mesh(spatial_rows), to_mesh(spatial_rows)
    pq, pk, pv = to_mesh(prompt_rows), to_mesh(prompt_rows), to_mesh(prompt_rows)
    fq, fk, fv = (ttnn.concat([p, s], dim=2) for p, s in ((pq, q), (pk, k), (pv, v)))
    empty = ttnn.zeros([1, local_heads, 0, HEAD_DIM], device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
    if block == "double":
        tq, tk, tv, jq, jk, jv = q, k, v, pq, pk, pv
    else:
        tq, tk, tv, jq, jk, jv = fq, fk, fv, empty, empty, empty
    logical_n = total_sequence_length_tensor(spatial + PROMPT, mesh_device)
    capacity = (spatial_rows + prompt_rows) * sp

    def tuned() -> None:
        ttnn.transformer.ring_joint_scaled_dot_product_attention(
            tq,
            tk,
            tv,
            jq,
            jk,
            jv,
            persistent_output_buffer_k=ccl.get_ag_ping_pong_buffer(tk.shape, 2, sp_axis),
            persistent_output_buffer_v=ccl.get_ag_ping_pong_buffer(tv.shape, 2, sp_axis),
            joint_strategy="rear",
            logical_n=length,
            logical_l=PROMPT if block == "double" else 0,
            program_config=program_config(tuned_chunks, tuned_grid),
            compute_kernel_config=compute_kernel_config,
            dim=2,
            multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(sp_axis),
            num_links=ccl.num_links,
            cluster_axis=sp_axis,
            mesh_device=mesh_device,
            topology=ccl.topology,
            subdevice_id=ccl.ccl_sub_device_id,
            ccl_core_grid_offset=(0, tuned_grid[1]),
            persistent_output_buffer_joint_k=ccl.get_ag_ping_pong_buffer(pk.shape, 2, sp_axis)
            if block == "double"
            else None,
            persistent_output_buffer_joint_v=ccl.get_ag_ping_pong_buffer(pv.shape, 2, sp_axis)
            if block == "double"
            else None,
        )

    def dynamic() -> None:
        ttnn.transformer.ring_joint_scaled_dot_product_attention(
            fq,
            fk,
            fv,
            None,
            None,
            None,
            persistent_output_buffer_k=ccl.get_ag_ping_pong_buffer(fk.shape, 2, sp_axis, capacity=capacity),
            persistent_output_buffer_v=ccl.get_ag_ping_pong_buffer(fv.shape, 2, sp_axis, capacity=capacity),
            joint_strategy="rear",
            logical_n=logical_n,
            program_config=program_config(dynamic_chunks, dynamic_grid),
            compute_kernel_config=compute_kernel_config,
            dim=2,
            multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(sp_axis),
            num_links=ccl.num_links,
            cluster_axis=sp_axis,
            mesh_device=mesh_device,
            topology=ccl.topology,
            subdevice_id=ccl.ccl_sub_device_id,
            ccl_core_grid_offset=(0, dynamic_grid[1]),
            dynamic_local_n=True,
        )

    t_tuned, d_tuned = median_ms(mesh_device, tuned, repeats)
    t_dynamic, d_dynamic = median_ms(mesh_device, dynamic, repeats)
    device = (
        f"; device tuned {d_tuned:.3f} ms, dynamic {d_dynamic:.3f} ms, dynamic/tuned {d_dynamic / d_tuned:.3f}"
        if d_tuned and d_dynamic
        else ""
    )
    logger.info(
        f"FLUX2_RING_SDPA {sp}x{tp} {side}x{side} {block} heads {heads} ({local_heads}/dev) "
        f"rows/dev {spatial_rows}+{prompt_rows}: tuned q{tuned_chunks[0]} k{tuned_chunks[1]} grid {tuned_grid}, "
        f"dynamic q{dynamic_chunks[0]} k{dynamic_chunks[1]} grid {dynamic_grid}; wall tuned {t_tuned:.2f} ms, "
        f"dynamic {t_dynamic:.2f} ms, dynamic/tuned {t_dynamic / t_tuned:.3f}{device}"
    )


def median_ms(mesh_device: ttnn.MeshDevice, run, repeats: int) -> tuple[float, float | None]:
    """The median wall time per call in ms and, with the device profiler on,
    the median device kernel time per call (the slowest chip's), else None."""
    profiling = os.environ.get("TT_METAL_DEVICE_PROFILER") == "1"
    run()
    ttnn.synchronize_device(mesh_device)
    if profiling:
        ttnn.ReadDeviceProfiler(mesh_device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run()
        ttnn.synchronize_device(mesh_device)
        times.append((time.perf_counter() - t0) * 1e3)
    wall = sorted(times)[len(times) // 2]
    if not profiling:
        return wall, None
    ttnn.ReadDeviceProfiler(mesh_device)
    per_chip = [
        [
            p.program_analyses_results["DEVICE KERNEL DURATION [ns]"].duration
            for p in sorted(programs, key=lambda p: p.program_execution_uid.runtime_id)
        ]
        for programs in ttnn.get_latest_programs_perf_data().values()
    ]
    per_call = len(per_chip[0]) // repeats
    assert per_call >= 1 and all(len(c) == per_call * repeats for c in per_chip), [len(c) for c in per_chip]
    calls = [max(sum(c[i * per_call : (i + 1) * per_call]) for c in per_chip) / 1e6 for i in range(repeats)]
    return wall, sorted(calls)[len(calls) // 2]
