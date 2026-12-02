# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Sparse MLA determinism at the perf gate's production shapes and boxes (test_sparse_mla_perf.py): one chunk over a
50k or 500k cache, the scaled-FP8 KVPE cache, each model's fabric packet size, for K3.1 (last DSA layer's
slot of 24), GLM-5.3 (last full indexer layer) and a GLM-5.3 shared layer.

The check stays on device (tests/measure/determinism.py): eager forwards back to back against the first, trace
replays against the first replay, and the first replay against the first eager forward. It compares the output and the
caches the forward writes in place (KVPE, and the indexer's K cache when the layer has one). Nothing syncs inside the
loops, so a fast chip can get ahead of a slow one, which is what exposes a race. Only a failure reads tensors back, to
say which chips differ. ttnn.ne compares values: a NaN never equals itself and -0 equals +0; the scaled-FP8 KVPE cache
is therefore compared as bits (_bits).

Prefixes, checked in this order on one built case per scenario:
  * zero: zero-initialised caches. The indexer then scores the whole prefix equally, so top-k breaks
    many ties.
  * filled: then the prefix written by real chunk forwards of distinct inputs, as in production (warm only: the long
    prefix would take 100 forwards). Not for the GLM-5.3 shared layer: its top-k comes from a full layer's forward at
    the final start, so it cannot run the earlier chunks.

Everything a run needs is built once and reused: the layer, its caches, the RoPE tables and the input chunk. CI runs
this with DS_PREFILL_REUSE_MODEL=1, so the mesh stays open across cases.
"""

import gc

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.determinism import measure_determinism
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, drain
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import (
    BOX,
    GATE_CASES,
    SCENARIO_CACHE_TOKENS,
    build_sparse_perf_case,
    gate_params,
)
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology

PREFIXES = {"warm": ("zero", "filled"), "long": ("zero",)}


def _params():
    """The perf gate's cases x scenarios; each case checks its scenario's PREFIXES on one build."""
    params = []
    for gate in gate_params():
        mesh, dp, variant, case_name = gate.values
        for scenario in PREFIXES:
            params.append(
                pytest.param(
                    mesh,
                    dp,
                    variant,
                    case_name,
                    scenario,
                    marks=gate.marks,
                    id=f"{gate.id or 'unsupported'}-{scenario}",
                )
            )
    return params


def _fill_prefix(mesh_device, case, cache: int, chunk: int, hidden_size: int):
    """Write the prefix [0, cache) with chunk forwards of distinct inputs, like a real prefill before `cache`.

    Each chunk is its own seeded draw (fp32, then bf16: 4x faster than drawing bf16), so no two prefix positions see
    the same hidden row. The forwards run back to back; each input is freed once its forward is enqueued."""
    x, inputs = case.x, []
    try:
        for i, start in enumerate(range(0, cache, chunk)):
            g = torch.Generator().manual_seed(1000 + i)
            inputs.append(
                ttnn.from_torch(
                    torch.randn(1, 1, chunk, hidden_size, generator=g).to(torch.bfloat16),
                    device=mesh_device,
                    dtype=ttnn.bfloat16,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ShardTensor2dMesh(
                        mesh_device, mesh_shape=tuple(mesh_device.shape), dims=case.input_shard_dims
                    ),
                )
            )
            case.x = inputs[-1]
            ttnn.deallocate(case.forward(start))
            # Freeing returns the address on the host now; anything that reuses it is enqueued later on the same CQ,
            # so it runs after this forward has read the input.
            ttnn.deallocate(inputs.pop())
        ttnn.synchronize_device(mesh_device)
    finally:
        case.x = x
        if inputs:
            drain(mesh_device)
            for t in inputs:
                ttnn.deallocate(t)


def _bits(storage):
    """A scaled-FP8 cache as uint16 that ttnn.ne can compare: ne rejects FP8, and the rows pack FP32 scales and BF16 RoPE
    into FP8 bytes, which read as FP8 values include NaNs. Through BF16, -0 and FP8 subnormals read as 0 (measured on
    Blackhole), so a race that only flips those is not seen."""
    interleaved = ttnn.to_memory_config(storage, ttnn.DRAM_MEMORY_CONFIG)  # typecast rejects the sharded RM cache
    as_bf16 = ttnn.typecast(interleaved, ttnn.bfloat16)
    ttnn.deallocate(interleaved)
    bits = ttnn.bitcast(as_bf16, ttnn.uint16)
    ttnn.deallocate(as_bf16)
    return bits


def _check(mesh_device, case, start, label):
    """Eager runs, trace replays and traced vs eager of one chunk forward, compared on device: the output and the
    caches the forward writes in place. The case owns the caches; the helper compares them and never frees them."""
    kvpe = case.kvpe_cache.storage
    fp8 = kvpe.dtype == ttnn.fp8_e4m3
    index = [case.index_kv_cache] if case.index_kv_cache is not None else []

    def step():
        return [case.forward(start), _bits(kvpe) if fp8 else kvpe, *index]

    return measure_determinism(
        mesh_device,
        step,
        name=label,
        outputs=["output", "KVPE cache bits" if fp8 else "KVPE cache", "index K cache"][: 2 + len(index)],
        traced=lambda: TracedStep(
            mesh_device,
            step,
            attach=case.mla.set_trace_controller,
            detach=lambda: case.mla.set_trace_controller(None),
        ),
    )


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name, scenario",
    _params(),
    indirect=["mesh_device", "device_params", "variant"],
)
def test_sparse_mla_determinism(mesh_device, device_params, variant, case_name, config_only, scenario):
    shared_layer = GATE_CASES[case_name][1]
    prefixes = [p for p in PREFIXES[scenario] if not (p == "filled" and shared_layer)]
    chunk = BOX.chunk
    cache = BOX.cache_tokens(SCENARIO_CACHE_TOKENS[scenario])
    case = build_sparse_perf_case(
        mesh_device,
        variant,
        config_only,
        cache=cache,
        chunk=chunk,
        topology=per_axis_topology(device_params["fabric_config"]),
        shared_layer=shared_layer,
        sp_axis=BOX.sp_axis,
    )
    try:
        failures = _run_prefixes(
            mesh_device, case, case_name, scenario, prefixes, cache, chunk, config_only.hidden_size
        )
    finally:
        # ttMLA holds reference cycles: collect now so its buffers are gone before the next case on a reused mesh.
        # (If a check raised, its traceback still holds the case; a failed test closes the reused mesh anyway.)
        drain(mesh_device)
        del case
        gc.collect()
    # Assert after the cleanup, so a determinism failure does not keep the case alive through its traceback.
    assert not failures, "sparse MLA is not deterministic:\n" + "\n".join(failures)


def _run_prefixes(mesh_device, case, case_name, scenario, prefixes, cache, chunk, hidden_size):
    ttnn.deallocate(case.forward(cache))  # compile
    ttnn.synchronize_device(mesh_device)

    failures = []
    for prefix in prefixes:
        label = f"{case_name} sparse MLA {BOX.name} {scenario} {prefix} prefix"
        if prefix == "filled":
            _fill_prefix(mesh_device, case, cache, chunk, hidden_size)
        result = _check(mesh_device, case, cache, label)
        failures.extend(result.failures)  # each line starts with the label
        if result.ok:
            logger.info(f"{label}: eager runs, trace replays and traced vs eager are identical")
    return failures
