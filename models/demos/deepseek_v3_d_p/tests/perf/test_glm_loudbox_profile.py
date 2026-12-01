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
from models.demos.deepseek_v3_d_p.utils.glm_profile import HostLedger, drain_audit, write_json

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


def replay(mesh, run, identity):
    out = Path(os.environ["GLM_PROFILE_OUT"])
    warm = run()
    ttnn.synchronize_device(mesh)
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
        return ttnn.to_torch(ttnn.get_device_tensors(result)[0]).clone()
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
    indices = torch.randint(depth, (1, 1, 160, 2048), generator=gen, dtype=torch.int64)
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
        identity = dict(operation="sdpa", capacity=CAPACITY, earlier_tokens=depth,
            query_rows=160, heads=64, topk=2048, k_chunk_size=128, cores=cores,
            kv_format="scaled_fp8", data="synthetic seeded random; no real-locality claim",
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
        identity = dict(operation="topk", capacity=CAPACITY, valid_length=depth,
                        query_rows=160, k=2048, cores=108, data="synthetic scores")
        result = replay(mesh_device, lambda: ttnn.experimental.topk_large_indices(
            tt_scores, k=2048, valid_length=depth, sub_core_grids=grid), identity).to(torch.int64)
        assert tuple(result.shape) == (1, 1, 160, 2048)
        for row in range(160):
            idx = result[0, 0, row]
            assert torch.all((idx >= 0) & (idx < depth)) and len(torch.unique(idx)) == 2048
            actual = scores[0, 0, row, idx].float().sort(descending=True).values
            expected = torch.topk(scores[0, 0, row, :depth].float(), 2048).values
            assert torch.equal(actual, expected), f"selected values mismatch on row {row}"
        write_json(Path(os.environ["GLM_PROFILE_OUT"])/"local-workload.json",
            dict(identity, status="PASS", physical_chip_ids=list(mesh_device.get_device_ids()),
                 correctness="all 160 rows: unique bounded indices and exact top-k selected values; ties permitted"))
    finally:
        ttnn.deallocate(tt_scores)
