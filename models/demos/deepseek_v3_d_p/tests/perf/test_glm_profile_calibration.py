# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""All-chip eligibility, bounded matched projection loops, and tiny-op trace gaps."""
import os
import time
from pathlib import Path
import pytest
import torch
import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.glm_profile import HostLedger, drain_audit, profile_context, write_json

GALAXY = pytest.mark.parametrize("mesh_device,device_params", [pytest.param(
    (8,4),torus_xy_device_params(fabric_payload_size=moe_fabric_payload(GLM53Config),
                                trace_region_size=128*1024*1024),id="galaxy-8x4",
    marks=pytest.mark.requires_mesh_topology(mesh_shape=(8,4),topology="mesh-8x4"))],
    indirect=["mesh_device","device_params"])


def tensor(mesh, shape, dtype=ttnn.bfloat16, memory=ttnn.DRAM_MEMORY_CONFIG):
    data = torch.randn(shape,generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    return ttnn.from_torch(data,dtype=dtype,layout=ttnn.TILE_LAYOUT,device=mesh,
                           memory_config=memory,mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


@GALAXY
def test_glm_s0_all_chip_trace(mesh_device, device_params):
    assert tuple(mesh_device.shape) == (8,4)
    _trace_smoke(mesh_device,32)


@pytest.mark.parametrize("mesh_device,device_params", [pytest.param(
    # N300 defaults to ETH dispatch, which cannot host the RT profiler.
    # Match the pin's RT plumbing workloads and retain this geometry in baseline.
    (1,1),dict(trace_region_size=8*1024*1024,
               dispatch_core_type=ttnn.DispatchCoreType.WORKER),id="ird-1chip")],
    indirect=["mesh_device","device_params"])
def test_glm_ird_trace_smoke(mesh_device, device_params):
    """One-chip plumbing only; does not establish Galaxy coverage or fabric health."""
    assert tuple(mesh_device.shape) == (1,1)
    _trace_smoke(mesh_device,1)


def _trace_smoke(mesh_device,expected_chips):
    ids = list(mesh_device.get_device_ids())
    assert len(ids) == len(set(ids)) == expected_chips
    x = tensor(mesh_device,(1,1,32,32))
    expected = ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float()*2
    y = ttnn.add(x,x)
    ttnn.synchronize_device(mesh_device)
    trace = ttnn.begin_trace_capture(mesh_device,cq_id=0)
    ttnn.add(x,x,output_tensor=y)
    ttnn.end_trace_capture(mesh_device,trace,cq_id=0)
    drain_audit()
    ledger = HostLedger(Path(os.environ["GLM_PROFILE_OUT"])/"host.jsonl", mesh_device=mesh_device)
    try:
        for replay in range(3):
            ledger.replay(lambda: ttnn.execute_trace(mesh_device,trace,cq_id=0,blocking=False),
                          lambda: ttnn.synchronize_device(mesh_device),replay=replay)
        for shard in ttnn.get_device_tensors(y):
            assert torch.equal(ttnn.to_torch(shard).float(),expected)
        write_json(Path(os.environ["GLM_PROFILE_OUT"])/"s0-mesh.json",dict(
            physical_chip_ids=ids,mesh=list(mesh_device.shape),all_chip_numerics="PASS",
            scope="Galaxy" if expected_chips==32 else "IRD one-chip preparation only",
            rt_eligibility="requires strict RT plugin coverage/count result",
            fabric="also requires the separate glm_profile_s0.yaml all-to-all validation"))
    finally:
        ledger.close()
        ttnn.release_trace(mesh_device,trace)
        ttnn.deallocate(y)
        ttnn.deallocate(x)


@GALAXY
@pytest.mark.parametrize("operation",["q_b","o_proj","tiny_add"],ids=["q_b","o_proj","tiny_add"])
@pytest.mark.parametrize("variant",["glm_5_3"],indirect=True,ids=["glm53"])
def test_glm_profile_loops(mesh_device, device_params, variant, config_only, operation):
    # M1 needs sustained raw RT intervals, not a zone CSV for every core/RISC
    # on every repetition. The latter produced 10.7 GB before finalization timed
    # out. Classic attribution is sampled separately in the shallow model cases.
    assert os.getenv("TT_METAL_DEVICE_PROFILER") != "1", "M1 loops require RT-only profiling"
    max_replays = int(os.getenv("GLM_PROFILE_CALIBRATION_REPLAYS", "8" if operation == "tiny_add" else "64"))
    target_seconds = float(os.getenv("GLM_PROFILE_CALIBRATION_SECONDS", "0"))
    assert 1 <= max_replays <= 1024 and 0 <= target_seconds <= 60
    out = Path(os.environ["GLM_PROFILE_OUT"])
    out.mkdir(parents=True,exist_ok=True)
    case = None
    if operation == "tiny_add":
        x = tensor(mesh_device,(1,1,32,32))
        def step():
            return ttnn.add(x,x)
    else:
        from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import build_sparse_perf_case
        case = build_sparse_perf_case(mesh_device,variant,config_only,cache=0,chunk=5120,
                                      topology=per_axis_topology(device_params["fabric_config"]))
        mla = case.mla
        if operation == "q_b":
            # The production q gather returns DRAM; use its actual q_b kwargs and TP weight shard.
            x = tensor(mesh_device,(1,1,640,2048))
            def step():
                return ttnn.linear(x,mla.q_b_proj_weight,**mla._get_mm_kwargs("q_b_proj",640))
        else:
            x = tensor(mesh_device,(1,1,640,4096),ttnn.bfloat8_b,ttnn.L1_MEMORY_CONFIG)
            def step():
                return ttnn.experimental.matmul_reduce_scatter_prefill(
                    x,mla.o_proj_weight,cluster_axis=mla.tp_axis,scatter_dim=-1,
                    topology=mla.tp_ccl_topology,num_links=mla.ccl_num_links,use_column_major_ccl=True)
    warm = step()
    ttnn.synchronize_device(mesh_device)
    reference = [ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(warm)]
    ttnn.deallocate(warm)
    trace = None
    last = None
    ledger = HostLedger(out/"host.jsonl", mesh_device=mesh_device)
    try:
        with profile_context(-1,"calibration_"+operation):
            trace = ttnn.begin_trace_capture(mesh_device,cq_id=0)
            for _ in range(64):
                if last is not None:
                    ttnn.deallocate(last)
                last = step()
            ttnn.end_trace_capture(mesh_device,trace,cq_id=0)
        drain_audit()
        loop_start = time.monotonic()
        replays = 0
        for replay in range(max_replays):
            ledger.replay(lambda: ttnn.execute_trace(mesh_device,trace,cq_id=0,blocking=False),
                          lambda: ttnn.synchronize_device(mesh_device),operation=operation,
                          calls_per_replay=64,replay=replay)
            replays += 1
            if target_seconds and time.monotonic() - loop_start >= target_seconds:
                break
        loop_wall = time.monotonic() - loop_start
        for want,shard in zip(reference,ttnn.get_device_tensors(last)):
            actual = ttnn.to_torch(shard)
            assert torch.isfinite(actual.float()).all()
            assert torch.equal(actual,want), "projection trace differs from eager on matching input"
        write_json(out/"calibration.json",dict(operation=operation,calls_per_trace=64,replays=replays,
            maximum_replays=max_replays,target_loop_seconds=target_seconds,loop_host_wall_seconds=loop_wall,
            duration_target_met=loop_wall >= target_seconds,
            data_volume_bound="at most 65536 timed program executions per chip; warm/capture records additional",
            data="deterministic synthetic activations and weights; production op configuration",
            numerics="trace/eager equality on all 32 chips; not a pretrained accuracy claim",
            clock="use raw cycles and independent handshakes; telemetry is only a slow contextual sample",
            steady_power="UNRESOLVED unless observed telemetry confirms stability for the actual loop duration"))
    finally:
        ledger.close()
        if trace is not None:
            ttnn.release_trace(mesh_device,trace)
        if last is not None:
            ttnn.deallocate(last)
        ttnn.deallocate(x)
