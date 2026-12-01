# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Local BH work at Galaxy shard geometry; no distributed performance claim.

Fixed-capacity, synthetic probes. Real captured routes/rows are separate evidence.
Run one exact node per process with the strict profiling plugin for RT evidence.
"""
import hashlib
import os
from pathlib import Path
import pytest
import torch
import ttnn
from models.demos.deepseek_v3_d_p.utils.glm_profile import HostLedger, drain_audit, profile_context, write_json

CAPACITY = 1_064_960
DEPTHS = (66_560, 512_000, 1_044_480)
LOCAL = pytest.mark.parametrize("mesh_device,device_params", [pytest.param(
    (1, 1), dict(trace_region_size=32*1024*1024, dispatch_core_type=ttnn.DispatchCoreType.WORKER),
    id="bh-local")], indirect=["mesh_device", "device_params"])


def upload(value, mesh, dtype=ttnn.bfloat16):
    return ttnn.from_torch(value, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def grid_for(mesh, cores):
    assert ttnn.device.is_blackhole(), "Blackhole silicon required"
    width, height = {80: (8, 10), 96: (12, 8), 108: (12, 9), 120: (12, 10)}[cores]
    grid = mesh.compute_with_storage_grid_size()
    if width > grid.x or height > grid.y:
        pytest.skip(f"required {width}x{height}; actual fast-dispatch grid {grid}")
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(width-1, height-1))])


def replay(mesh, run, identity, compare=lambda value: value):
    out = Path(os.environ["GLM_PROFILE_OUT"])
    with profile_context(-1, identity["operation"]):
        warm = run()
        ttnn.synchronize_device(mesh)
        warm_reference = compare(ttnn.to_torch(ttnn.get_device_tensors(warm)[0])).clone()
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        result = run()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
    drain_audit()
    try:
        with_ledger = HostLedger(out / "host.jsonl", mesh_device=mesh)
        try:
            for repeat in range(5):
                with_ledger.replay(lambda: ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False),
                    lambda: ttnn.synchronize_device(mesh), repeat=repeat, **identity)
        finally:
            with_ledger.close()
        actual = ttnn.to_torch(ttnn.get_device_tensors(result)[0]).clone()
        assert torch.equal(compare(actual), warm_reference), "traced replay differs from eager warm result"
        return actual
    finally:
        ttnn.release_trace(mesh, tid)
        ttnn.deallocate(warm)
        ttnn.deallocate(result)


@LOCAL
@pytest.mark.parametrize("cores", [80, 96, 120], ids=lambda n: f"cores{n}")
@pytest.mark.parametrize("depth", DEPTHS, ids=lambda n: f"depth{n}")
def test_glm_local_sdpa(mesh_device, device_params, cores, depth):
    grid = grid_for(mesh_device, cores)
    gen = torch.Generator().manual_seed(53)
    # The cache is fully initialized, including its synthetic tail. Indices only
    # address the requested prefix; capacity and packed row stride remain fixed.
    latent = torch.randn((1, 1, CAPACITY, 512), generator=gen, dtype=torch.bfloat16)
    rope = torch.randn((1, 1, CAPACITY, 64), generator=gen, dtype=torch.bfloat16)
    q = torch.randn((1, 64, 160, 576), generator=gen, dtype=torch.bfloat16)
    valid_tokens = depth + 5120
    indices = torch.randint(valid_tokens, (1, 1, 160, 2048), generator=gen, dtype=torch.int64)
    tensors = []
    def own(t):
        tensors.append(t)
        return t
    try:
        tt_latent = own(upload(latent, mesh_device))
        fp8, scales = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(
            tt_latent, round_scale_to_power_of_two=True)
        own(fp8); own(scales)
        tt_rope = own(upload(rope, mesh_device))
        packed = own(ttnn.experimental.deepseek_prefill.pack_scaled_fp8_kv_cache(fp8, scales, tt_rope))
        tt_q = own(upload(q, mesh_device))
        tt_indices = own(upload(indices.to(torch.int32), mesh_device, ttnn.uint32))
        identity = dict(operation="sdpa", capacity=CAPACITY, earlier_tokens=depth, valid_tokens=valid_tokens,
            query_rows=160, heads=64, topk=2048, k_chunk_size=128, cores=cores,
            kv_format="scaled_fp8", data="synthetic noncausal random selection over P+5120; no real-locality claim",
            indices_sha256=hashlib.sha256(indices.numpy().tobytes()).hexdigest())
        result = replay(mesh_device, lambda: ttnn.transformer.sparse_sdpa(
            tt_q, packed, tt_indices, 512, kv_format=ttnn.transformer.SparseKVFormat.SCALED_FP8,
            scale=576**-0.5, k_chunk_size=128, sub_core_grids=grid), identity)
        assert tuple(result.shape) == (1, 64, 160, 512) and torch.isfinite(result).all()
        # Reconstruct the actual quantized cache outside replay. Check two query
        # rows against a small reference, avoiding the full 160-row golden gather.
        reconstructed = own(ttnn.experimental.deepseek_prefill.per_token_cast_back(
            fp8, scales, output_dtype=ttnn.bfloat16))
        host_latent = ttnn.to_torch(ttnn.get_device_tensors(reconstructed)[0]).float()[0, 0]
        scores = []
        for row in (0, 159):
            selected = indices[0, 0, row]
            kv = torch.cat((host_latent[selected], rope[0, 0, selected].float()), dim=-1)
            expected = torch.softmax(q[0, :, row].float() @ kv.T * (576**-0.5), dim=-1) @ kv[:, :512]
            corr = torch.corrcoef(torch.stack((result[0, :, row].float().flatten(), expected.flatten())))[0, 1].item()
            assert corr >= .995, (row, corr)
            scores.append(dict(query_row=row, pcc=corr))
        write_json(Path(os.environ["GLM_PROFILE_OUT"])/"local-workload.json",
            dict(identity, status="PASS", physical_chip_ids=list(mesh_device.get_device_ids()),
                 correctness=dict(sampled_query_rows=scores, full_shape_finite=True,
                                  full_query_numerical_coverage=False)))
    finally:
        for t in reversed(tensors):
            ttnn.deallocate(t)


@LOCAL
@pytest.mark.parametrize("depth", DEPTHS, ids=lambda n: f"depth{n}")
def test_glm_local_topk(mesh_device, device_params, depth):
    grid = grid_for(mesh_device, 108)
    gen = torch.Generator().manual_seed(531)
    scores = torch.randn((1, 1, 160, CAPACITY), generator=gen, dtype=torch.bfloat16)
    tt_scores = upload(scores, mesh_device)
    try:
        valid_tokens = depth + 5120
        identity = dict(operation="topk", capacity=CAPACITY, earlier_tokens=depth, valid_length=valid_tokens,
                        query_rows=160, k=2048, cores=108, data="synthetic scores")
        result = replay(mesh_device, lambda: ttnn.experimental.topk_large_indices(
            tt_scores, k=2048, valid_length=valid_tokens, sub_core_grid=grid), identity).to(torch.int64)
        assert tuple(result.shape) == (1, 1, 160, 2048)
        for row in range(160):
            idx = result[0, 0, row]
            assert torch.all((idx >= 0) & (idx < valid_tokens)) and len(torch.unique(idx)) == 2048
            actual = scores[0, 0, row, idx].float().sort(descending=True).values
            expected = torch.topk(scores[0, 0, row, :valid_tokens].float(), 2048).values
            assert torch.equal(actual, expected), f"selected values mismatch on row {row}"
        write_json(Path(os.environ["GLM_PROFILE_OUT"])/"local-workload.json",
            dict(identity, status="PASS", physical_chip_ids=list(mesh_device.get_device_ids()),
                 correctness="all 160 rows: unique bounded indices and exact top-k selected values; ties permitted"))
    finally:
        ttnn.deallocate(tt_scores)


@LOCAL
@pytest.mark.parametrize("depth", DEPTHS, ids=lambda n: f"depth{n}")
def test_glm_local_indexer_compute(mesh_device, device_params, depth):
    assert ttnn.device.is_blackhole()
    gen = torch.Generator().manual_seed(532)
    values = (torch.randn((1, 32, 160, 128), generator=gen, dtype=torch.bfloat16),
              torch.randn((1, 1, CAPACITY, 128), generator=gen, dtype=torch.bfloat16),
              torch.randn((1, 1, 160, 32), generator=gen, dtype=torch.bfloat16))
    tensors = []
    try:
        for value, dtype in zip(values, (ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.bfloat16)):
            tensors.append(ttnn.from_torch(value, dtype=dtype, layout=ttnn.TILE_LAYOUT,
                device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device)))
        q, k, weights = tensors
        grid = mesh_device.compute_with_storage_grid_size()
        identity = dict(operation="indexer_score_dsa_without_ring", capacity=CAPACITY,
            earlier_tokens=depth, valid_tokens=depth+5120, query_rows=160, heads=32, head_dim=128,
            q_chunk_size=32, k_chunk_size=320, head_group_size=0, grid=[grid.x, grid.y],
            q_dtype="bfloat8_b", k_dtype="bfloat8_b", weights_dtype="bfloat16",
            math_fidelity="LoFi: op default for BFP8 q and k",
            interpretation="local non-ring compute control; factory schedule/grid differs from the fused 32-chip ring; no direct ring-time projection")
        result = replay(mesh_device, lambda: ttnn.experimental.indexer_score_dsa(
            q, k, weights, chunk_start_idx=depth, kv_len=depth+5120,
            program_config=ttnn.IndexerScoreProgramConfig(q_chunk_size=32,k_chunk_size=320,head_group_size=0)),
            identity, compare=lambda value:value[...,:depth+5120])
        assert tuple(result.shape)==(1,1,160,CAPACITY)
        qh, kh, wh = [ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float() for t in tensors]
        sample_keys=torch.linspace(0,depth-1,256).to(torch.int64)
        checks=[]
        for row in (0,159):
            dots=qh[0,:,row] @ kh[0,0,sample_keys].T
            expected=(dots.relu()*wh[0,0,row,:,None]).sum(0)
            actual=result[0,0,row,sample_keys].float()
            corr=torch.corrcoef(torch.stack((actual,expected)))[0,1].item()
            assert corr>=.995,(row,corr)
            checks.append(dict(query_row=row,key_samples=256,pcc=corr))
        write_json(Path(os.environ["GLM_PROFILE_OUT"])/"local-workload.json",
            dict(identity,status="PASS",physical_chip_ids=list(mesh_device.get_device_ids()),
                 correctness=dict(sampled_checks=checks,full_query_numerical_coverage=False)))
    finally:
        for t in reversed(tensors):ttnn.deallocate(t)


@LOCAL
@pytest.mark.parametrize("routing", ["uniform", "zipf", "hot"])
def test_glm_local_experts(mesh_device, device_params, routing):
    assert ttnn.device.is_blackhole()
    from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert.test_flat_routed_expert_checks import FlatCase, _setup
    case=FlatCase("glm53","8x4",5120,routing)
    op,args,(_,spans),_=_setup(case,mesh_device)
    try:
        assert len(spans)==8
        plan=op.plan.as_dict()
        identity=dict(operation="standalone_flat_experts",chunk_tokens=5120,experts_per_chip=8,
                      routing=routing,tokens_per_expert=[count for _,count in spans],
                      data="synthetic weights/activations/routes at Galaxy local load",plan=plan,
                      output="row-major",down_fp32=True)
        # Capacity/padding rows outside the routed expert spans are not outputs.
        active=lambda value:torch.cat([value[offset:offset+count] for offset,count in spans if count],dim=0)
        result=replay(mesh_device,lambda:op(*args,y_row_major=True,down_fp32=True),identity,compare=active)
        assert torch.isfinite(active(result)).all()
        write_json(Path(os.environ["GLM_PROFILE_OUT"])/"local-workload.json",
            dict(identity,status="PASS",physical_chip_ids=list(mesh_device.get_device_ids()),
                 correctness="bitwise trace/eager match and finite output on active expert spans; separate expert PCC nodes required"))
    finally:
        op.close()
        for t in args:ttnn.deallocate(t)
