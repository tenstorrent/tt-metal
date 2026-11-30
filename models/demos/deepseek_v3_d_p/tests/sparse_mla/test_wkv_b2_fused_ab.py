# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A/B of the second fusion on the sparse MLA path: after sparse_sdpa, the all-to-all back to heads
(all_to_all_async_generic in_dim=2, out_dim=1) + the wkv_b2 linear (the chain) vs ONE ttnn.all_to_all_matmul call in
its converse direction (in_dim=2, out_dim=1; the fused path, mla.MLA_A2AMM_WKV_B2).

Same methodology as test_early_q_fused_ab.py (whose tests are unchanged): same built layer, same inputs, same process,
the switch read at call time, interleaved rounds, fastest sample per (path, mode):
  * test_wkv_b2_fused_ab    one whole layer, untraced (fastest of 10 after 10 warm-up) and traced (one timed replay);
                            the fused layer output must match the chain's (per-device PCC). Galaxy 8x4 only (the
                            layer's KVPE read-back needs both mesh dims > 1).
  * test_wkv_b2_block_ab    only the block (sparse_sdpa-shaped input -> wkv_b2 output), untraced and traced; runs on a
                            LoudBox 1x4 ring (MLA_PERF_RING4=1) as well.
  * test_wkv_b2_host_ops    host time per op (device synchronized before and after each call).
The fused path needs wkv_b2 for ALL heads replicated (ttMLA.wkv_b2_full_weight, gathered once before timing). Cases the
op does not take fall back to the chain in the layer and are skipped here (the contract is generic since GLM-5.3 support).

Results: one JSON line per case under generated/early_q_fused_ab/results.jsonl (kind wkv_b2_*).
"""

import json
import os
import statistics
import time
from pathlib import Path

import pytest
import torch

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
from models.demos.deepseek_v3_d_p.tests.measure.timing import time_untraced
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, time_traced
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import (
    BOX,
    GATE_CASES,
    SCENARIO_CACHE_TOKENS,
    build_sparse_perf_case,
    gate_params,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.test_sparse_mla_perf import (
    _device_tensors,
    _time_traced,
    _time_untraced,
)
from models.demos.deepseek_v3_d_p.tt.mla import mla as mla_module
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology

PATHS = ("chain", "fused")
ROUNDS = int(os.environ.get("EARLY_Q_AB_ROUNDS", 2))
MODES = [m for m in os.environ.get("EARLY_Q_AB_MODES", "untraced,traced").split(",") if m]
OUT_PCC = 0.999
OUT_DIR = Path(os.environ.get("TT_METAL_HOME", ".")) / "generated" / "early_q_fused_ab"
HOST_N = int(os.environ.get("EARLY_Q_HOST_N", 50))
HOST_WARM = 5

_PARAMS = [p for p in gate_params() if not GATE_CASES.get(p.values[3], (None, True))[1]]


def _set_path(path):
    mla_module.MLA_A2AMM_WKV_B2 = path == "fused"


def _build(mesh_device, device_params, variant, config_only, scenario):
    chunk = BOX.chunk
    cache = BOX.cache_tokens(SCENARIO_CACHE_TOKENS[scenario])
    case = build_sparse_perf_case(
        mesh_device,
        variant,
        config_only,
        cache=cache,
        chunk=chunk,
        topology=per_axis_topology(device_params["fabric_config"]),
        sp_axis=BOX.sp_axis,
    )
    mla = case.mla
    reason = mla._wkv_b2_fusion_layer_refusal()
    if reason is not None:
        pytest.skip(f"MLA_A2AMM_WKV_B2 falls back to the chain on this layer: {reason}")
    mla.wkv_b2_full_weight()  # gathered once, outside every timed region and trace
    return case, chunk, cache


class _FusedCalls:
    """Counts the fused converse calls (a silent fallback to the chain must not pass as the fused path)."""

    def __init__(self, mla):
        self.mla, self.n = mla, 0
        self._orig = mla._a2amm_wkv_b2

    def __enter__(self):
        def counted(*a, **k):
            self.n += 1
            return self._orig(*a, **k)

        self.mla._a2amm_wkv_b2 = counted
        return self

    def __exit__(self, *exc):
        del self.mla._a2amm_wkv_b2


def _ab(run):
    """Interleaved rounds of run(path, mode) -> (samples, per-device outputs)."""
    samples = {(p, m): [] for p in PATHS for m in MODES}
    outputs, errors = {}, {}
    try:
        for r in range(ROUNDS):
            for path in PATHS:
                _set_path(path)
                for mode in MODES:
                    if (path, mode) in errors:
                        continue
                    try:
                        s, out = run(path, mode)
                        samples[(path, mode)] += list(s)
                        outputs.setdefault((path, mode), out)
                    except Exception as e:  # noqa: BLE001 - report which path/mode failed, keep the rest
                        errors[(path, mode)] = f"{type(e).__name__}: {e}"[:600]
                        print(f"WKV_B2_AB {path} {mode} round {r} FAILED: {errors[(path, mode)]}")
    finally:
        _set_path("chain")
    pcc = {}
    for mode in MODES:
        a, b = outputs.get(("chain", mode)), outputs.get(("fused", mode))
        if a is not None and b is not None:
            pcc[mode] = min(comp_pcc(x, y, OUT_PCC)[1] for x, y in zip(a, b))
    return samples, pcc, errors


def _record(kind, case_name, device_params, variant, samples, pcc, errors, extra):
    result = {
        "kind": kind,
        "case": case_name,
        "box": BOX.name,
        "mesh": f"{BOX.mesh[0]}x{BOX.mesh[1]}",
        "chunk_tokens": BOX.chunk,
        "fabric": device_params["fabric_config"].name,
        "fabric_payload_bytes": model_fabric_payload(variant.name),
        "visible_devices": os.environ.get("TT_VISIBLE_DEVICES"),
        "early_q_fused": mla_module.MLA_EARLY_Q_FUSED_A2AMM,
        "qstem": mla_module.MLA_A2AMM_QSTEM,
        "rounds": ROUNDS,
        "best_ms": {f"{p}/{m}": min(v) for (p, m), v in samples.items() if v},
        "samples_ms": {f"{p}/{m}": v for (p, m), v in samples.items()},
        "output_pcc_fused_vs_chain": pcc,
        "errors": {f"{p}/{m}": e for (p, m), e in errors.items()},
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **extra,
    }
    for mode in MODES:
        c, f = result["best_ms"].get(f"chain/{mode}"), result["best_ms"].get(f"fused/{mode}")
        if c and f:
            result[f"delta_us_{mode}"] = 1000.0 * (f - c)
            result[f"delta_pct_{mode}"] = 100.0 * (f - c) / c
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "results.jsonl", "a") as fh:
        fh.write(json.dumps(result) + "\n")
    print(f"{kind.upper()}_RESULT " + json.dumps({k: result[k] for k in result if k != "samples_ms"}))
    assert not errors, f"paths failed: {errors}"
    for mode, value in pcc.items():
        assert value >= OUT_PCC, f"{mode}: fused output differs from the chain's (min per-device PCC {value:.6f})"


# ============================================================================
# Whole layer (Galaxy)
# ============================================================================


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name", _PARAMS, indirect=["mesh_device", "device_params", "variant"]
)
@pytest.mark.parametrize("scenario", ["warm"])
def test_wkv_b2_fused_ab(request, mesh_device, device_params, variant, case_name, config_only, scenario):
    case, chunk, cache = _build(mesh_device, device_params, variant, config_only, scenario)
    mla = case.mla
    with _FusedCalls(mla) as fused_calls:

        def run(path, mode):
            before = fused_calls.n
            timer = _time_untraced if mode == "untraced" else _time_traced
            s, out = timer(mesh_device, case, cache)
            took = fused_calls.n > before
            assert took == (path == "fused"), f"{path}/{mode}: the fused converse ran: {took}"
            return s, out

        samples, pcc, errors = _ab(run)
    _record(
        "wkv_b2_layer",
        case_name,
        device_params,
        variant,
        samples,
        pcc,
        errors,
        {"scenario": scenario, "cache_tokens": cache, "fused_calls": fused_calls.n},
    )


# ============================================================================
# Block: sparse_sdpa's output -> wkv_b2's output (any box with a TP ring, incl. a LoudBox 1x4 ring)
# ============================================================================


def _attn_input(mla, mesh_device, rows):
    """sparse_sdpa's output per chip: [1, H, rows, kv_lora_rank] bf16 ROW_MAJOR DRAM, a distinct sequence slice per
    chip (dim 2 over the TP ring, dim 0 over SP)."""
    torch.manual_seed(0)
    shape = tuple(mesh_device.shape)
    sp, tp = shape[mla.sp_axis], shape[mla.tp_axis]
    x = torch.randn(sp, mla.num_heads, rows * tp, mla.kv_lora_rank, dtype=torch.float32).to(torch.bfloat16)
    dims = [None, None]
    dims[mla.sp_axis] = 0
    dims[mla.tp_axis] = 2
    return ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=shape, dims=tuple(dims)),
    )


def _chain_ops(mla, seq_len_local):
    a2a_kw = dict(
        in_dim=2,
        out_dim=1,
        num_links=mla.ccl_num_links,
        memory_config=mla._get_act_mem_config("wkv_b2", seq_len_local),
        cluster_axis=mla.tp_axis,
    )

    def a2a(x):
        return ttnn.experimental.all_to_all_async_generic(x, **a2a_kw)

    def chain(x):  # _sparse_mla's tail + _finish_sparse_chunked_attn's wkv_b2, the input kept
        head_sharded = a2a(x)
        v = mla._apply_wkv_b2(head_sharded, seq_len_local)
        ttnn.deallocate(head_sharded)
        return v

    return a2a, chain


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name", _PARAMS, indirect=["mesh_device", "device_params", "variant"]
)
@pytest.mark.parametrize("scenario", ["warm"])
def test_wkv_b2_block_ab(request, mesh_device, device_params, variant, case_name, config_only, scenario):
    case, chunk, cache = _build(mesh_device, device_params, variant, config_only, scenario)
    mla = case.mla
    sp = tuple(mesh_device.shape)[BOX.sp_axis]
    seq_len_local = chunk // sp
    rows = seq_len_local // mla.tp_factor
    x = _attn_input(mla, mesh_device, rows)
    # The layer's own decision for this shape (a row-major q of these rows stands in for the early-Q stem's output).
    probe_q = ttnn.from_torch(
        torch.zeros(1, 1, rows, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    reason = mla._wkv_b2_fusion_refusal(probe_q, seq_len_local)
    ttnn.deallocate(probe_q)
    if reason is not None:
        pytest.skip(f"MLA_A2AMM_WKV_B2 falls back to the chain at seq_len_local {seq_len_local}: {reason}")
    _, chain = _chain_ops(mla, seq_len_local)

    def step():
        return mla._a2amm_wkv_b2(x) if mla_module.MLA_A2AMM_WKV_B2 else chain(x)

    def run(path, mode):
        if mode == "untraced":
            s, out = time_untraced(step, lambda: ttnn.synchronize_device(mesh_device))
            got = _device_tensors(out)
            ttnn.deallocate(out)
            return s, got
        with TracedStep(mesh_device, step) as traced:
            traced.capture()
            s = time_traced(traced)
            return s, _device_tensors(traced.output)

    samples, pcc, errors = _ab(run)
    _record(
        "wkv_b2_block",
        case_name,
        device_params,
        variant,
        samples,
        pcc,
        errors,
        {"seq_len_local": seq_len_local, "rows_per_chip": rows},
    )


# ============================================================================
# Host time per op (untraced, program-cache hits)
# ============================================================================


def _host_us(mesh_device, fn, n=HOST_N):
    ts = []
    for i in range(HOST_WARM + n):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        out = fn()
        t1 = time.perf_counter()
        ttnn.synchronize_device(mesh_device)
        if i >= HOST_WARM:
            ts.append((t1 - t0) * 1e6)
        ttnn.deallocate(out)
    return {"median_us": statistics.median(ts), "min_us": min(ts)}


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name", _PARAMS, indirect=["mesh_device", "device_params", "variant"]
)
@pytest.mark.parametrize("scenario", ["warm"])
def test_wkv_b2_host_ops(request, mesh_device, device_params, variant, case_name, config_only, scenario):
    case, chunk, cache = _build(mesh_device, device_params, variant, config_only, scenario)
    mla = case.mla
    sp = tuple(mesh_device.shape)[BOX.sp_axis]
    seq_len_local = chunk // sp
    rows = seq_len_local // mla.tp_factor
    x = _attn_input(mla, mesh_device, rows)
    a2a, chain = _chain_ops(mla, seq_len_local)
    head_sharded = a2a(x)  # persistent intermediate for the linear's own timing
    rows_us = {
        "chain/all_to_all_async_generic(in 2 -> out 1)": _host_us(mesh_device, lambda: a2a(x)),
        "chain/linear(wkv_b2)": _host_us(mesh_device, lambda: mla._apply_wkv_b2(head_sharded, seq_len_local)),
        "fused/all_to_all_matmul(in_dim=2, out_dim=1)": _host_us(mesh_device, lambda: mla._a2amm_wkv_b2(x)),
        "block/chain": _host_us(mesh_device, lambda: chain(x)),
    }
    ttnn.deallocate(head_sharded)
    result = {
        "kind": "wkv_b2_host_ops",
        "case": case_name,
        "box": BOX.name,
        "mesh": f"{BOX.mesh[0]}x{BOX.mesh[1]}",
        "n": HOST_N,
        "host_us": rows_us,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "results.jsonl", "a") as fh:
        fh.write(json.dumps(result) + "\n")
    print(f"WKV_B2_HOST {case_name} {BOX.name}")
    for k, v in rows_us.items():
        print(f"WKV_B2_HOST   {k:48s} median {v['median_us']:9.1f} us   min {v['min_us']:9.1f} us")
