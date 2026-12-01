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
# The whole-layer A/B also runs the GLM-5.3 shared layer (no indexer: it reuses a full layer's top-k).
_LAYER_PARAMS = list(gate_params())


def _set_path(path):
    mla_module.MLA_A2AMM_WKV_B2 = path == "fused"


def _build(mesh_device, device_params, variant, config_only, scenario, shared_layer=False):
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
        shared_layer=shared_layer,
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


# ============================================================================
# Untraced layer timeline: does the host dispatch the fused ops while the device is still busy (hidden), or does the
# device wait for them? One untraced forward per path after warm-up, every program's on-device start / end from the
# realtime profiler (each chip's own clock), and the idle gap before each program on that chip. "chain" = neither call
# site fused; "fused" = both (MLA_EARLY_Q_FUSED_A2AMM q-stem + MLA_A2AMM_WKV_B2 converse). EARLY_Q_CPU_CLOCK=1 holds
# the host CPU at full clock (tt_py_test_utils_common.perf.cpu_clock) for the run.
# ============================================================================
TIMELINE_MARKS = {
    "indexer_score": "INDEXER",
    "all_to_all_matmul/device/kernels/all_to_all_matmul_": "A2AMM(q-stem)",
    "all_to_all_matmul/device/kernels/converse_": "A2AMM(converse)",
}


def _short_name(sources):
    names = sorted({s.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0] for s in sources})
    return ",".join(names)[:70]


def _mark(sources):
    for key, label in TIMELINE_MARKS.items():
        if any(key in s.replace("\\", "/") for s in sources):
            return label
    return ""


def _timeline(mesh_device, step):
    records = []

    def collect(batch):
        for r in batch.records:
            f = float(r.frequency)
            if f <= 0 or int(r.end_timestamp) <= int(r.start_timestamp):
                continue
            records.append(
                {
                    "chip": int(r.chip_id),
                    "runtime_id": int(r.runtime_id),
                    "start": int(r.start_timestamp) / f,  # ns on the chip's clock
                    "end": int(r.end_timestamp) / f,
                    "sources": tuple(str(s) for s in r.kernel_sources),
                }
            )

    handle = ttnn.device.RegisterProgramRealtimeProfilerCallback(collect)
    try:
        out = step()
        ttnn.synchronize_device(mesh_device)
        last, t_end = -1, time.monotonic() + 3.0
        while time.monotonic() < t_end:
            if len(records) == last:
                break
            last = len(records)
            time.sleep(0.2)
    finally:
        ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
    ttnn.deallocate(out)
    per_chip = {}
    for r in records:
        per_chip.setdefault(r["chip"], []).append(r)
    rows = {}
    for chip, rs in per_chip.items():
        rs.sort(key=lambda r: r["start"])
        prev_end = None
        out_rows = []
        for r in rs:
            gap = None if prev_end is None else (r["start"] - prev_end) / 1e3
            out_rows.append(
                {
                    "name": _short_name(r["sources"]),
                    "mark": _mark(r["sources"]),
                    "dur_us": (r["end"] - r["start"]) / 1e3,
                    "gap_before_us": gap,
                }
            )
            prev_end = r["end"] if prev_end is None else max(prev_end, r["end"])
        rows[chip] = out_rows
    return rows


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name", _PARAMS, indirect=["mesh_device", "device_params", "variant"]
)
@pytest.mark.parametrize("scenario", ["warm"])
def test_layer_dispatch_timeline(request, mesh_device, device_params, variant, case_name, config_only, scenario):
    from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

    if not ttnn.device.IsProgramRealtimeProfilerActive():
        pytest.skip("the realtime profiler is not active")
    case, chunk, cache = _build(mesh_device, device_params, variant, config_only, scenario)
    clamp = os.environ.get("EARLY_Q_CPU_CLOCK", "1") == "1"
    clock = hold_full_cpu_clock() if clamp else None
    if clock is not None:
        request.addfinalizer(clock.restore)
    host = clock.status if clock is not None else "unclamped"
    saved = (mla_module.MLA_EARLY_Q_FUSED_A2AMM, mla_module.MLA_A2AMM_WKV_B2)
    result = {"kind": "layer_timeline", "case": case_name, "box": BOX.name, "host": host, "paths": {}}
    try:
        for path in ("chain", "fused"):
            mla_module.MLA_EARLY_Q_FUSED_A2AMM = path == "fused"
            mla_module.MLA_A2AMM_WKV_B2 = path == "fused"
            step = lambda: case.forward(cache)  # noqa: E731
            for _ in range(10):  # warm: compile, program cache, allocator
                ttnn.deallocate(step())
                ttnn.synchronize_device(mesh_device)
            rows = _timeline(mesh_device, step)
            result["paths"][path] = rows
            chip = min(rows)
            print(f"TIMELINE {case_name} {path} ({host}) chip {chip}: {len(rows[chip])} programs")
            for i, r in enumerate(rows[chip]):
                gap = "" if r["gap_before_us"] is None else f"{r['gap_before_us']:8.1f}"
                print(f"TIMELINE   {i:3d} {r['mark']:16s} gap {gap:>8s} us  dur {r['dur_us']:8.1f} us  {r['name']}")
            for label in sorted(set(TIMELINE_MARKS.values())):
                gaps = [
                    r["gap_before_us"]
                    for rs in rows.values()
                    for r in rs
                    if r["mark"] == label and r["gap_before_us"] is not None
                ]
                if gaps:
                    print(
                        f"TIMELINE   {label}: idle gap before it over {len(gaps)} chip-calls: "
                        f"min {min(gaps):.1f}  median {statistics.median(gaps):.1f}  max {max(gaps):.1f} us"
                    )
    finally:
        mla_module.MLA_EARLY_Q_FUSED_A2AMM, mla_module.MLA_A2AMM_WKV_B2 = saved
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "results.jsonl", "a") as fh:
        fh.write(json.dumps(result) + "\n")


# ============================================================================
# Whole layer, both call sites at once, host CPU held at full clock
# ============================================================================
# "neither" = the chain at both sites; "both" = q-stem (MLA_EARLY_Q_FUSED_A2AMM) + converse (MLA_A2AMM_WKV_B2) fused.
# Same process, same built layer, interleaved rounds. Untraced: 10 timed forwards (each synced) after 10 warm-up;
# traced: one capture per round, then BOTH_TRACED_REPLAYS timed replays (each synced). The question this answers: is the
# fused layer's untraced gain smaller than its traced gain once the host clock is fixed? untraced - traced per path is the
# host time the device sees (dispatch not hidden behind device work).
BOTH_PATHS = ("neither", "both")
BOTH_TRACED_REPLAYS = int(os.environ.get("EARLY_Q_TRACED_REPLAYS", 10))


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name",
    _LAYER_PARAMS,
    indirect=["mesh_device", "device_params", "variant"],
)
@pytest.mark.parametrize("scenario", ["warm"])
def test_layer_both_sites_ab(request, mesh_device, device_params, variant, case_name, config_only, scenario):
    from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

    case, chunk, cache = _build(
        mesh_device, device_params, variant, config_only, scenario, shared_layer=GATE_CASES[case_name][1]
    )
    mla = case.mla
    clamp = os.environ.get("EARLY_Q_CPU_CLOCK", "1") == "1"
    clock = hold_full_cpu_clock() if clamp else None
    if clock is not None:
        request.addfinalizer(clock.restore)
    host = clock.status if clock is not None else "unclamped"
    saved = (mla_module.MLA_EARLY_Q_FUSED_A2AMM, mla_module.MLA_A2AMM_WKV_B2)
    samples = {(p, m): [] for p in BOTH_PATHS for m in ("untraced", "traced")}
    outputs = {}

    def set_path(path):
        mla_module.MLA_EARLY_Q_FUSED_A2AMM = path == "both"
        mla_module.MLA_A2AMM_WKV_B2 = path == "both"

    def traced_samples():
        with TracedStep(
            mesh_device,
            lambda: case.forward(cache),
            attach=mla.set_trace_controller,
            detach=lambda: mla.set_trace_controller(None),
        ) as traced:
            traced.capture()
            traced.replay()  # first-replay jitter
            ttnn.synchronize_device(mesh_device)
            s = []
            for _ in range(BOTH_TRACED_REPLAYS):
                t0 = time.perf_counter()
                traced.replay()
                ttnn.synchronize_device(mesh_device)
                s.append((time.perf_counter() - t0) * 1e3)
            return s, _device_tensors(traced.output)

    try:
        with _FusedCalls(mla) as fused_calls:
            for r in range(ROUNDS):
                for path in BOTH_PATHS:
                    set_path(path)
                    before = fused_calls.n
                    s, out = _time_untraced(mesh_device, case, cache)
                    assert (fused_calls.n > before) == (
                        path == "both"
                    ), f"{path}: converse fused calls {fused_calls.n - before}"
                    samples[(path, "untraced")] += s
                    outputs.setdefault((path, "untraced"), out)
                    s, out = traced_samples()
                    samples[(path, "traced")] += s
                    outputs.setdefault((path, "traced"), out)
    finally:
        mla_module.MLA_EARLY_Q_FUSED_A2AMM, mla_module.MLA_A2AMM_WKV_B2 = saved

    def stats(v):
        return {"min_ms": min(v), "median_ms": statistics.median(v), "max_ms": max(v), "n": len(v)}

    st = {f"{p}/{m}": stats(v) for (p, m), v in samples.items()}
    result = {
        "kind": "layer_both_sites",
        "case": case_name,
        "box": BOX.name,
        "host": host,
        "rounds": ROUNDS,
        "stats": st,
        "samples_ms": {f"{p}/{m}": v for (p, m), v in samples.items()},
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    pcc = {}
    for m in ("untraced", "traced"):
        a, b = outputs[("neither", m)], outputs[("both", m)]
        pcc[m] = min(comp_pcc(x, y, OUT_PCC)[1] for x, y in zip(a, b))
    result["output_pcc_both_vs_neither"] = pcc
    print(f"BOTH_SITES {case_name} ({host})")
    for key in ("min_ms", "median_ms"):
        n_u, b_u = st["neither/untraced"][key], st["both/untraced"][key]
        n_t, b_t = st["neither/traced"][key], st["both/traced"][key]
        result[f"gain_us_{key}"] = {"untraced": 1e3 * (n_u - b_u), "traced": 1e3 * (n_t - b_t)}
        result[f"exposed_host_us_{key}"] = {"neither": 1e3 * (n_u - n_t), "both": 1e3 * (b_u - b_t)}
        print(
            f"BOTH_SITES   {key:9s} neither untraced {n_u * 1e3:8.1f} traced {n_t * 1e3:8.1f} | "
            f"both untraced {b_u * 1e3:8.1f} traced {b_t * 1e3:8.1f} us | gain untraced {1e3 * (n_u - b_u):6.1f} "
            f"traced {1e3 * (n_t - b_t):6.1f} us | untraced-traced: neither {1e3 * (n_u - n_t):6.1f} both {1e3 * (b_u - b_t):6.1f} us"
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "results.jsonl", "a") as fh:
        fh.write(json.dumps(result) + "\n")
    for m, value in pcc.items():
        assert (
            value >= 0.9995
        ), f"{m}: both-sites layer output differs from the chain's (min per-device PCC {value:.6f})"
