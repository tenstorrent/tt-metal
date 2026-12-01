# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""704-byte random row service with the SDPA eight-TRID gather on both NoCs.

This bounds read service for uniform synthetic rows. It excludes dequant, math,
the producer/consumer handshake and real selected-row locality. It cannot alone
establish that production SDPA saturates DRAM. Kernel zones exclude generation
and checksum; whole-program/host timings include them and must be labeled so.
"""
import os
from pathlib import Path
import pytest
import torch
import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params, moe_fabric_payload
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.utils.glm_profile import HostLedger, write_json

KERNEL = "models/demos/deepseek_v3_d_p/tests/perf/kernels/glm_random_row_reader.cpp"
ROWS = 1_064_960


def expected(seed, rows):
    final = []
    for i in range(8192):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        if i >= 8192-64:
            final.append(seed % rows)
    return sum(final) & 0xFFFFFFFF, seed


@pytest.mark.parametrize("mesh_device,device_params,cores,rows,repeats", [
    pytest.param((1, 1), dict(trace_region_size=16*1024*1024,
        dispatch_core_type=ttnn.DispatchCoreType.WORKER),
        1, 65536, 1, id="smoke-1chip-1core"),
    *[pytest.param((1, 1), dict(trace_region_size=16*1024*1024,
        dispatch_core_type=ttnn.DispatchCoreType.WORKER),
        n, ROWS, 32, id=f"loudbox-1chip-{n}cores") for n in (80, 96, 120)],
    *[pytest.param((8, 4), torus_xy_device_params(
        fabric_payload_size=moe_fabric_payload(GLM53Config), trace_region_size=16*1024*1024),
        n, ROWS, 32, id=f"galaxy-{n}cores",
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4")) for n in (80, 96, 120)],
], indirect=["mesh_device", "device_params"])
def test_glm_random_row_read(mesh_device, device_params, cores, rows, repeats):
    grid = mesh_device.compute_with_storage_grid_size()
    width, height = {1:(1,1), 80:(8,10), 96:(12,8), 120:(12,10)}[cores]
    if width > grid.x or height > grid.y:
        pytest.skip(f"requested {width}x{height} cores exceed {grid}")
    if cores != 1 and not ttnn.device.is_blackhole():
        pytest.skip("production grid probes require Blackhole")
    output_dir = Path(os.environ["GLM_PROFILE_OUT"])
    output_dir.mkdir(parents=True, exist_ok=True)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0,0), ttnn.CoreCoord(width-1,height-1))])
    # Every word in a source row contains its natural row ID. Setup is outside trace timing.
    source = torch.arange(rows, dtype=torch.int64).to(torch.uint32).view(1,1,rows,1).expand(1,1,rows,176).contiguous()
    data = ttnn.from_torch(source, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                           device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
    del source
    # A full 64-byte metadata row has the same physical stride on BH and WH.
    result = ttnn.allocate_tensor_on_device(ttnn.Shape([1,1,cores*2,16]), ttnn.uint32,
                                           ttnn.ROW_MAJOR_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)
    cbs, kernels = [], []
    for half in (0,1):
        for cb, size, page in ((half,64*704,704),(2+half,64,64),(4+half,8192*4,8192*4)):
            cbs.append(ttnn.CBDescriptor(total_size=size, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb, data_format=ttnn.uint32, page_size=page)]))
        args = ttnn.RuntimeArgs()
        for y in range(height):
            for x in range(width):
                out_row = 2*(y*width+x)+half
                args[x][y] = [data.buffer_address(), result.buffer_address(), rows, repeats, out_row, out_row+7]
        kernels.append(ttnn.KernelDescriptor(kernel_source=KERNEL, core_ranges=crs,
            compile_time_args=[half]+ttnn.TensorAccessorArgs(data).get_compile_time_args()+
                              ttnn.TensorAccessorArgs(result).get_compile_time_args(),
            defines=[("GLM_PROFILE_ZONES",os.getenv("GLM_PROFILE_ZONES","0"))], runtime_args=args,
            config=ttnn.ReaderConfigDescriptor() if half == 0 else ttnn.WriterConfigDescriptor()))
    program = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    def run():
        return ttnn.generic_op([data,result], program)
    trace = None
    try:
        run()
        ttnn.synchronize_device(mesh_device)
        trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        run()
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
        with_ledger = HostLedger(output_dir / "host.jsonl", mesh_device=mesh_device)
        try:
            for replay in range(3):
                with_ledger.replay(lambda: ttnn.execute_trace(mesh_device,trace,cq_id=0,blocking=False),
                                  lambda: ttnn.synchronize_device(mesh_device), replay=replay,
                                  workload="synthetic_704B_uniform_read", rows=rows, cores=cores)
        finally:
            with_ledger.close()
        expected_rows = []
        for row in range(cores*2):
            checksum, state = expected(row+7,rows)
            expected_rows.append([704,64,checksum,state,repeats*8192,8,row%2,rows]+[0]*8)
        golden = torch.tensor(expected_rows,dtype=torch.int64)
        for shard in ttnn.get_device_tensors(result):
            actual = ttnn.to_torch(shard).reshape(cores*2,16).to(torch.int64)
            assert torch.equal(actual,golden), "row access/page size/final batch checksum mismatch"
        write_json(output_dir / "read-probe.json", dict(
            status="PASS", rows=rows, row_bytes=704, result_page_bytes=64, cores=cores, grid=[width,height], nocs_per_core=2,
            physical_chip_ids=list(mesh_device.get_device_ids()), mesh=list(mesh_device.shape),
            scope="Galaxy" if len(mesh_device.get_device_ids()) == 32 else "local-chip service only",
            transaction_ids_per_noc=8, distinct_generated_indices_per_noc=8192, repeats=repeats,
            requested_bytes_per_chip_per_replay=cores*2*8192*repeats*704,
            data="uniform LCG indices; row ID repeated in every 32-bit word",
            correctness="accessor page sizes, final 64-row checksum on both NoCs of every active core",
            caveat="read-only synthetic service; no dequant/math/SDPA handoff; requires in-model discrimination",
            kernel_zone="GLM-704B-read-loop excludes index generation and final checksum"))
    finally:
        if trace is not None:
            ttnn.release_trace(mesh_device,trace)
        ttnn.deallocate(result)
        ttnn.deallocate(data)
