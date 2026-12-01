# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A/B of one sparse MLA layer: the early-Q reshard as the TTNN chain (all_to_all_async_generic -> head split ->
wkv_b1 linear) vs the fused all_to_all_matmul (local head split -> all_to_all_matmul on nope + all-to-all on rope).

Same built layer, same inputs, same process: the switch is mla.MLA_EARLY_Q_FUSED_A2AMM, read at call time. Each path
is timed as test_sparse_mla_perf times it (untraced: fastest of 10 after 10 warm-up; traced: one timed replay), in
two interleaved rounds (chain, fused, chain, fused); the fastest sample per (path, mode) is reported. The fused
layer output must match the chain's (per-device PCC).

Boxes: perf_cases.BOX (Galaxy 8x4; with MLA_PERF_RING4=1 and one 2x2 half visible, a LoudBox 1x4 ring).
Results: one JSON line per case under generated/early_q_fused_ab/.
"""

import json
import os
import time
from pathlib import Path

import pytest

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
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


def _set_path(path):
    mla_module.MLA_EARLY_Q_FUSED_A2AMM = path == "fused"


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name",
    [p for p in gate_params() if not GATE_CASES.get(p.values[3], (None, True))[1]],
    indirect=["mesh_device", "device_params", "variant"],
)
@pytest.mark.parametrize("scenario", ["warm"])
def test_early_q_fused_ab(request, mesh_device, device_params, variant, case_name, config_only, scenario):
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
    assert case.mla._early_q_reshard, f"{case_name}: this layer does not take the early-Q reshard path"
    start = cache
    samples = {(p, m): [] for p in PATHS for m in MODES}
    outputs = {}
    errors = {}
    try:
        for r in range(ROUNDS):
            for path in PATHS:
                _set_path(path)
                for mode in MODES:
                    if (path, mode) in errors:
                        continue
                    try:
                        timer = _time_untraced if mode == "untraced" else _time_traced
                        s, out = timer(mesh_device, case, start)
                        samples[(path, mode)] += list(s)
                        outputs.setdefault((path, mode), out)
                    except Exception as e:  # noqa: BLE001 - report which path/mode failed, keep the rest
                        errors[(path, mode)] = f"{type(e).__name__}: {e}"[:600]
                        print(f"EARLY_Q_AB {case_name} {path} {mode} round {r} FAILED: {errors[(path, mode)]}")
    finally:
        _set_path("chain")

    pcc = {}
    for mode in MODES:
        a, b = outputs.get(("chain", mode)), outputs.get(("fused", mode))
        if a is not None and b is not None:
            pcc[mode] = min(comp_pcc(x, y, OUT_PCC)[1] for x, y in zip(a, b))

    result = {
        "case": case_name,
        "box": BOX.name,
        "mesh": f"{BOX.mesh[0]}x{BOX.mesh[1]}",
        "scenario": scenario,
        "chunk_tokens": chunk,
        "cache_tokens": cache,
        "fabric": device_params["fabric_config"].name,
        "fabric_payload_bytes": model_fabric_payload(variant.name),
        "visible_devices": os.environ.get("TT_VISIBLE_DEVICES"),
        "fused_impl": mla_module.MLA_A2AMM_IMPL,
        "rounds": ROUNDS,
        "best_ms": {f"{p}/{m}": min(v) for (p, m), v in samples.items() if v},
        "samples_ms": {f"{p}/{m}": v for (p, m), v in samples.items()},
        "output_pcc_fused_vs_chain": pcc,
        "errors": {f"{p}/{m}": e for (p, m), e in errors.items()},
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    for mode in MODES:
        c, f = result["best_ms"].get(f"chain/{mode}"), result["best_ms"].get(f"fused/{mode}")
        if c and f:
            result[f"delta_ms_{mode}"] = f - c
            result[f"delta_pct_{mode}"] = 100.0 * (f - c) / c
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "results.jsonl", "a") as fh:
        fh.write(json.dumps(result) + "\n")
    print("EARLY_Q_AB_RESULT " + json.dumps({k: result[k] for k in result if k != "samples_ms"}))
    assert not errors, f"paths failed: {errors}"
    for mode, value in pcc.items():
        assert value >= OUT_PCC, f"{mode}: fused layer output differs from the chain's (min per-device PCC {value:.6f})"


# ============================================================================
# Block A/B: only the early-Q reshard (q_b_proj output -> all-to-all -> head split -> wkv_b1 -> RoPE + concat), for
# meshes where the whole layer cannot run with a TP ring, e.g. one 2x2 half of a LoudBox opened as a 1x4 ring (the
# sparse layer's KVPE read-back is a full-mesh snake that needs both mesh dims > 1). Same built layer and weights.
# ============================================================================
from models.demos.deepseek_v3_d_p.tests.measure.timing import time_untraced  # noqa: E402
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, time_traced  # noqa: E402


def _block_input(case, mesh_device, chunk):
    """A q_b_proj-shaped input: [1, 1, chunk, H*qk] sharded sequence over SP and head columns over TP."""
    import torch

    mla = case.mla
    qk = mla.qk_nope_head_dim + mla.qk_rope_head_dim
    torch.manual_seed(0)
    q = torch.randn(1, 1, chunk, mla.num_heads * qk, dtype=torch.float32).to(torch.bfloat16)
    dims = (2, 3) if BOX.sp_axis == 0 else (3, 2)
    return ttnn.from_torch(
        q,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
    )


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name",
    [p for p in gate_params() if not GATE_CASES.get(p.values[3], (None, True))[1]],
    indirect=["mesh_device", "device_params", "variant"],
)
@pytest.mark.parametrize("scenario", ["warm"])
def test_early_q_block_ab(request, mesh_device, device_params, variant, case_name, config_only, scenario):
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
    assert mla._early_q_reshard, f"{case_name}: this layer does not take the early-Q reshard path"
    sp = tuple(mesh_device.shape)[BOX.sp_axis]
    seq_len_local = chunk // sp
    q_in = _block_input(case, mesh_device, chunk)
    start = cache

    def step():
        # The stem consumes its input: both paths pay the same clone.
        return mla._q_stem_seq_sharded(ttnn.clone(q_in), case.rope, start, seq_len_local, None)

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
                        if mode == "untraced":
                            s, out = time_untraced(step, lambda: ttnn.synchronize_device(mesh_device))
                            outputs.setdefault((path, mode), _device_tensors(out))
                            ttnn.deallocate(out)
                        else:
                            with TracedStep(mesh_device, step) as traced:
                                traced.capture()
                                s = time_traced(traced)
                                outputs.setdefault((path, mode), _device_tensors(traced.output))
                        samples[(path, mode)] += list(s)
                    except Exception as e:  # noqa: BLE001
                        errors[(path, mode)] = f"{type(e).__name__}: {e}"[:600]
                        print(f"EARLY_Q_BLOCK {case_name} {path} {mode} round {r} FAILED: {errors[(path, mode)]}")
    finally:
        _set_path("chain")

    pcc = {}
    for mode in MODES:
        a, b = outputs.get(("chain", mode)), outputs.get(("fused", mode))
        if a is not None and b is not None:
            pcc[mode] = min(comp_pcc(x, y, OUT_PCC)[1] for x, y in zip(a, b))
    result = {
        "kind": "block",
        "case": case_name,
        "box": BOX.name,
        "mesh": f"{BOX.mesh[0]}x{BOX.mesh[1]}",
        "scenario": scenario,
        "chunk_tokens": chunk,
        "fabric": device_params["fabric_config"].name,
        "fabric_payload_bytes": model_fabric_payload(variant.name),
        "visible_devices": os.environ.get("TT_VISIBLE_DEVICES"),
        "fused_impl": mla_module.MLA_A2AMM_IMPL,
        "qstem": mla_module.MLA_A2AMM_QSTEM,
        "rounds": ROUNDS,
        "best_ms": {f"{p}/{m}": min(v) for (p, m), v in samples.items() if v},
        "samples_ms": {f"{p}/{m}": v for (p, m), v in samples.items()},
        "output_pcc_fused_vs_chain": pcc,
        "errors": {f"{p}/{m}": e for (p, m), e in errors.items()},
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    for mode in MODES:
        c, f = result["best_ms"].get(f"chain/{mode}"), result["best_ms"].get(f"fused/{mode}")
        if c and f:
            result[f"delta_us_{mode}"] = 1000.0 * (f - c)
            result[f"delta_pct_{mode}"] = 100.0 * (f - c) / c
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "results.jsonl", "a") as fh:
        fh.write(json.dumps(result) + "\n")
    print("EARLY_Q_BLOCK_RESULT " + json.dumps({k: result[k] for k in result if k != "samples_ms"}))
    assert not errors, f"paths failed: {errors}"
    for mode, value in pcc.items():
        assert value >= OUT_PCC, f"{mode}: fused block output differs from the chain's (min per-device PCC {value:.6f})"


# ============================================================================
# Host time per op (untraced): how long each call of the chain and of the fused path takes to return on the host,
# device synchronized before and after every call so no queue back-pressure is counted. Median and min over N calls
# after warm-up (program cache hits).
# ============================================================================
HOST_N = int(os.environ.get("EARLY_Q_HOST_N", 50))
HOST_WARM = 5


def _host_us(mesh_device, fn, setup=lambda: (), n=HOST_N):
    import statistics

    ts = []
    for i in range(HOST_WARM + n):
        args = setup()
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        out = fn(*args)
        t1 = time.perf_counter()
        ttnn.synchronize_device(mesh_device)
        if i >= HOST_WARM:
            ts.append((t1 - t0) * 1e6)
        for t in out if isinstance(out, (tuple, list)) else (out,):
            ttnn.deallocate(t)
        for t in args:
            ttnn.deallocate(t)
    return {"median_us": statistics.median(ts), "min_us": min(ts)}


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name",
    [p for p in gate_params() if not GATE_CASES.get(p.values[3], (None, True))[1]],
    indirect=["mesh_device", "device_params", "variant"],
)
@pytest.mark.parametrize("scenario", ["warm"])
def test_early_q_host_ops(request, mesh_device, device_params, variant, case_name, config_only, scenario):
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
    assert mla._early_q_reshard
    sp = tuple(mesh_device.shape)[BOX.sp_axis]
    seq_len_local = chunk // sp
    q_in = _block_input(case, mesh_device, chunk)
    a2a_kw = dict(num_links=mla.ccl_num_links, memory_config=ttnn.DRAM_MEMORY_CONFIG, cluster_axis=mla.tp_axis)
    lin_kw = mla._early_q_wkv_b1_kwargs(seq_len_local)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi2
    cfg.fp32_dest_acc_en = False
    cfg.math_approx_mode = False
    a2amm_kw = dict(
        cluster_axis=mla.tp_axis,
        topology=ttnn.Topology.Ring,
        num_links=mla.ccl_num_links,
        memory_config=lin_kw["memory_config"],
        compute_kernel_config=cfg,
    )
    split_kw = dict(split_head_dim=mla.qk_nope_head_dim, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    clone_q = lambda: (ttnn.clone(q_in),)

    # Persistent intermediates for the per-op timings.
    q_seq = ttnn.experimental.all_to_all_async_generic(ttnn.clone(q_in), in_dim=3, out_dim=2, **a2a_kw)
    nope_seq, rope_seq_c = ttnn.experimental.nlp_create_q_heads_split(q_seq, num_heads=mla.num_heads, **split_kw)
    nope_l, rope_l = ttnn.experimental.nlp_create_q_heads_split(
        q_in, num_heads=mla.num_heads // mla.tp_factor, **split_kw
    )
    scratch = ttnn.experimental.all_to_all_matmul_scratch_tensor(nope_l, mla.wkv_b1_weight, **a2amm_kw)
    qstem_kw = dict(a2amm_kw, qk_rope_head_dim=mla.qk_rope_head_dim)
    scratch_qstem = ttnn.experimental.all_to_all_matmul_scratch_tensor(q_in, mla.wkv_b1_weight, **qstem_kw)

    def stem(path, qstem=None):
        def fn(q):
            _set_path(path)
            saved = mla_module.MLA_A2AMM_QSTEM
            if qstem is not None:
                mla_module.MLA_A2AMM_QSTEM = qstem
            try:
                return mla._q_stem_seq_sharded(q, case.rope, cache, seq_len_local, None)
            finally:
                _set_path("chain")
                mla_module.MLA_A2AMM_QSTEM = saved

        return fn

    rows = {
        "chain/all_to_all_async_generic(q)": _host_us(
            mesh_device, lambda: ttnn.experimental.all_to_all_async_generic(q_in, in_dim=3, out_dim=2, **a2a_kw)
        ),
        "chain/nlp_create_q_heads_split(H)": _host_us(
            mesh_device, lambda: ttnn.experimental.nlp_create_q_heads_split(q_seq, num_heads=mla.num_heads, **split_kw)
        ),
        "chain/linear(wkv_b1)": _host_us(mesh_device, lambda: ttnn.linear(nope_seq, mla.wkv_b1_weight, **lin_kw)),
        "fused/nlp_create_q_heads_split(H/tp)": _host_us(
            mesh_device,
            lambda: ttnn.experimental.nlp_create_q_heads_split(
                q_in, num_heads=mla.num_heads // mla.tp_factor, **split_kw
            ),
        ),
        "fused/all_to_all_matmul": _host_us(
            mesh_device, lambda: ttnn.experimental.all_to_all_matmul(nope_l, mla.wkv_b1_weight, **a2amm_kw)
        ),
        "fused/all_to_all_matmul(scratch given)": _host_us(
            mesh_device,
            lambda: ttnn.experimental.all_to_all_matmul(nope_l, mla.wkv_b1_weight, scratch_tensor=scratch, **a2amm_kw),
        ),
        "fused/all_to_all_matmul_scratch_tensor only": _host_us(
            mesh_device, lambda: ttnn.experimental.all_to_all_matmul_scratch_tensor(nope_l, mla.wkv_b1_weight, **a2amm_kw)
        ),
        "fused/all_to_all_async_generic(rope)": _host_us(
            mesh_device, lambda: ttnn.experimental.all_to_all_async_generic(rope_l, in_dim=1, out_dim=2, **a2a_kw)
        ),
        "qstem/all_to_all_matmul(q-stem, scratch given)": _host_us(
            mesh_device,
            lambda: ttnn.experimental.all_to_all_matmul(
                q_in,
                mla.wkv_b1_weight,
                scratch_tensor=scratch_qstem,
                rope_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                **qstem_kw,
            ),
        ),
        "ref/clone(q)": _host_us(mesh_device, lambda: ttnn.clone(q_in)),
        "stem/chain": _host_us(mesh_device, stem("chain"), setup=clone_q),
        "stem/fused(3 ops)": _host_us(mesh_device, stem("fused", qstem=False), setup=clone_q),
        "stem/fused(q-stem, 1 op)": _host_us(mesh_device, stem("fused", qstem=True), setup=clone_q),
    }
    result = {
        "kind": "host_ops",
        "case": case_name,
        "box": BOX.name,
        "mesh": f"{BOX.mesh[0]}x{BOX.mesh[1]}",
        "fused_impl": "native",
        "qstem": mla_module.MLA_A2AMM_QSTEM,
        "n": HOST_N,
        "host_us": rows,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "results.jsonl", "a") as fh:
        fh.write(json.dumps(result) + "\n")
    print(f"EARLY_Q_HOST {case_name} {BOX.name}")
    for k, v in rows.items():
        print(f"EARLY_Q_HOST   {k:48s} median {v['median_us']:9.1f} us   min {v['min_us']:9.1f} us")


# ============================================================================
# Host AND device time per op of the early-Q stem.
# Host (TT_METAL_DEVICE_PROFILER unset): _host_us, enqueue only, device idle before and after.
# Device (TT_METAL_DEVICE_PROFILER=1, TT_METAL_PROFILER_MID_RUN_DUMP=1, TT_METAL_PROFILER_CPP_POST_PROCESS=1): the row
# captured in a trace, replayed DEV_N times; after each replay ttnn.ReadDeviceProfiler and, per chip, every program's
# DEVICE KERNEL DURATION (on-device timestamps: no host, dispatch-launch or sync time) and the row's span (first
# kernel start to last kernel end on the chip, the same clock). Max over the chips, median over the replays.
# ============================================================================
DEV_N = int(os.environ.get("EARLY_Q_DEV_N", 10))
KERNEL_DURATION = "DEVICE KERNEL DURATION [ns]"


def _profiler_on():
    return os.environ.get("TT_METAL_DEVICE_PROFILER") == "1"


def _device_us(mesh_device, fn, n=DEV_N):
    from models.demos.deepseek_v3_d_p.tests.measure.timing import free

    free(fn())  # compile + program cache
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    try:
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        ttnn.ReadDeviceProfiler(mesh_device)  # drop the warm-up replay
        spans, per = [], []
        for _ in range(n):
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            ttnn.ReadDeviceProfiler(mesh_device)
            progs, span, counts = {}, 0.0, set()
            for _dev, ps in (ttnn.get_latest_programs_perf_data() or {}).items():
                ps = sorted(ps, key=lambda p: p.program_execution_uid.runtime_id)
                counts.add(len(ps))
                rs = [p.program_analyses_results[KERNEL_DURATION] for p in ps]
                if not rs:
                    continue
                span = max(span, (max(r.end_timestamp for r in rs) - min(r.start_timestamp for r in rs)) / 1000.0)
                for k, r in enumerate(rs):
                    progs[k] = max(progs.get(k, 0.0), r.duration / 1000.0)
            spans.append(span)
            per.append([progs[k] for k in sorted(progs)])
    finally:
        ttnn.release_trace(mesh_device, tid)
        free(out)
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    n_progs = min(len(p) for p in per)
    return {
        "span_us": med(spans),
        "programs_us": [med([p[k] for p in per]) for k in range(n_progs)],
        "programs_per_chip": sorted(counts),
    }


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name",
    [p for p in gate_params() if not GATE_CASES.get(p.values[3], (None, True))[1]],
    indirect=["mesh_device", "device_params", "variant"],
)
@pytest.mark.parametrize("scenario", ["warm"])
def test_early_q_op_times(request, mesh_device, device_params, variant, case_name, config_only, scenario):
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
    assert mla._early_q_reshard
    sp = tuple(mesh_device.shape)[BOX.sp_axis]
    seq_len_local = chunk // sp
    q_in = _block_input(case, mesh_device, chunk)
    a2a_kw = dict(num_links=mla.ccl_num_links, memory_config=ttnn.DRAM_MEMORY_CONFIG, cluster_axis=mla.tp_axis)
    lin_kw = mla._early_q_wkv_b1_kwargs(seq_len_local)
    split_kw = dict(split_head_dim=mla.qk_nope_head_dim, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    qstem_kw = dict(mla._a2amm_kwargs(seq_len_local), qk_rope_head_dim=mla.qk_rope_head_dim)
    scratch_qstem = ttnn.experimental.all_to_all_matmul_scratch_tensor(q_in, mla.wkv_b1_weight, **qstem_kw)
    tiny = ttnn.from_torch(
        __import__("torch").zeros(1, 1, 32, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )

    # Persistent intermediates: the chain's, and the q-stem call's (prefix, rope_seq) for the RoPE rows.
    q_seq = ttnn.experimental.all_to_all_async_generic(q_in, in_dim=3, out_dim=2, **a2a_kw)
    nope_seq, rope_seq_c = ttnn.experimental.nlp_create_q_heads_split(q_seq, num_heads=mla.num_heads, **split_kw)
    prefix_c = ttnn.linear(nope_seq, mla.wkv_b1_weight, **lin_kw)
    prefix_q, rope_seq_q = ttnn.experimental.all_to_all_matmul(
        q_in, mla.wkv_b1_weight, scratch_tensor=scratch_qstem, rope_memory_config=ttnn.DRAM_MEMORY_CONFIG, **qstem_kw
    )

    def rope(prefix, rope_seq):
        # _q_stem_seq_sharded_rope without its deallocates (it consumes its inputs)
        if mla._use_nope:
            rope_kwargs = dict(
                rope_tensors=mla._identity_rope_tensors,
                kv_actual_isl=0,
                metadata=None,
                compute_kernel_config=mla.default_compute_kernel_config,
            )
        else:
            rope_kwargs = dict(rope_tensors=case.rope, kv_actual_isl=cache, metadata=None)
        q_bytes = rope_seq.shape[1] * rope_seq.shape[2] * (prefix.shape[-1] + rope_seq.shape[-1]) * 2
        q_memory_config = ttnn.L1_MEMORY_CONFIG if q_bytes <= 18 << 20 else ttnn.DRAM_MEMORY_CONFIG
        return mla._apply_rope_padded(
            rope_seq,
            concat_prefix=prefix,
            seq_subshard_axis=mla.tp_axis,
            row_major_output=True,
            memory_config=q_memory_config,
            **rope_kwargs,
        )

    def with_path(path, qstem, fn):
        def run(*args):
            _set_path(path)
            saved = mla_module.MLA_A2AMM_QSTEM
            mla_module.MLA_A2AMM_QSTEM = qstem
            try:
                return fn(*args)
            finally:
                _set_path("chain")
                mla_module.MLA_A2AMM_QSTEM = saved

        return run

    # Consuming rows (the stem and the fused wrapper deallocate their input) clone q inside the timed call; the
    # "ref/clone(q)" row is that clone's own cost.
    stem_chain = with_path(
        "chain", 0, lambda: mla._q_stem_seq_sharded(ttnn.clone(q_in), case.rope, cache, seq_len_local, None)
    )
    stem_qstem = with_path(
        "fused", 1, lambda: mla._q_stem_seq_sharded(ttnn.clone(q_in), case.rope, cache, seq_len_local, None)
    )
    qstem_glue = with_path("fused", 1, lambda: mla._q_stem_seq_sharded_fused(ttnn.clone(q_in), seq_len_local))

    fns = {
        "ref/tiny op (1 tile clone)": lambda: ttnn.clone(tiny),
        "ref/clone(q)": lambda: ttnn.clone(q_in),
        "qstem/all_to_all_matmul (q-stem call, scratch given)": lambda: ttnn.experimental.all_to_all_matmul(
            q_in,
            mla.wkv_b1_weight,
            scratch_tensor=scratch_qstem,
            rope_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **qstem_kw,
        ),
        "qstem/model wrapper (clone + q-stem call + glue)": qstem_glue,
        "chain/all_to_all_async_generic(q)": lambda: ttnn.experimental.all_to_all_async_generic(
            q_in, in_dim=3, out_dim=2, **a2a_kw
        ),
        "chain/nlp_create_q_heads_split(H)": lambda: ttnn.experimental.nlp_create_q_heads_split(
            q_seq, num_heads=mla.num_heads, **split_kw
        ),
        "chain/linear(wkv_b1)": lambda: ttnn.linear(nope_seq, mla.wkv_b1_weight, **lin_kw),
        "rope/rotary_embedding_indexed on the chain's outputs": lambda: rope(prefix_c, rope_seq_c),
        "rope/rotary_embedding_indexed on the q-stem call's outputs": lambda: rope(prefix_q, rope_seq_q),
        "stem/chain (clone + 3 ops + rope)": stem_chain,
        "stem/q-stem (clone + q-stem call + glue + rope)": stem_qstem,
    }
    profiler = _profiler_on()
    host_clock = "unclamped"
    if not profiler and os.environ.get("EARLY_Q_CPU_CLOCK", "0") == "1":
        from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

        clock = hold_full_cpu_clock()
        request.addfinalizer(clock.restore)
        host_clock = clock.status
    rows = {}
    for name, fn in fns.items():
        try:
            rows[name] = {"device": _device_us(mesh_device, fn)} if profiler else {"host": _host_us(mesh_device, fn)}
        except Exception as e:  # noqa: BLE001
            rows[name] = {"error": f"{type(e).__name__}: {e}"[:400]}
    result = {
        "kind": "op_times_device" if profiler else "op_times_host",
        "host_clock": host_clock,
        "case": case_name,
        "box": BOX.name,
        "mesh": f"{BOX.mesh[0]}x{BOX.mesh[1]}",
        "host_n": HOST_N,
        "device_n": DEV_N,
        "rows": rows,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "results.jsonl", "a") as fh:
        fh.write(json.dumps(result) + "\n")
    print(f"EARLY_Q_OPS {case_name} {BOX.name} {'device (profiler)' if profiler else 'host'} [{host_clock}]")
    for k, v in rows.items():
        if "error" in v:
            print(f"EARLY_Q_OPS   {k:58s} ERROR {v['error'][:150]}")
        elif profiler:
            d = v["device"]
            progs = " ".join(f"{x:.1f}" for x in d["programs_us"])
            print(
                f"EARLY_Q_OPS   {k:58s} span {d['span_us']:8.1f} us   programs [{progs}] (per chip {d['programs_per_chip']})"
            )
        else:
            print(
                f"EARLY_Q_OPS   {k:58s} host median {v['host']['median_us']:8.1f} us  min {v['host']['min_us']:8.1f} us"
            )
