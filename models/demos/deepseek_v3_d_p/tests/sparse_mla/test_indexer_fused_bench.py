# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""indexer_fused against the unfused indexer stem it replaces, inside main's sparse MLA layer.

Meshes by box (only the shapes that use every chip are collected): QuietBox as a 1x4 ring (SP=1, TP=4,
FABRIC_2D_TORUS_X) and as 2x2 (SP=2, TP=2, Fabric2D); Galaxy as 8x4 (SP=8, TP=4, FABRIC_2D_TORUS_XY, production). One
chunk per SP chip after a warm cache (perf_cases' scaling, rounded up to whole chunks). The layer is main's ttMLA built
by perf_cases.build_sparse_perf_case. Main's full-mesh KVPE gather
(ring_attention_all_gather_async) needs both mesh dimensions > 1, so test_indexer_layer runs 2x2 and 8x4 only.

test_indexer_stem, at every ROWS size per SP chip (640 is production): TtIndexerBase._chain_stem (write_k + q stem + head weights, main's ops and program configs) and
_fused_stem (indexer_fused) on the same layer and inputs. Checks q, weights and the written index-cache rows agree,
then times each the same way: a trace of [spin, 5 calls] replayed back to back; per call and chip the window from the
first program's start to the last program's end (dispatch gaps between the chain's programs included). Report medians:
a few near-zero profiler records per run pull the means down.

test_indexer_layer, at 640 rows per SP chip: the whole MLA layer forward on the chain stem and on indexer_fused (the
layer's choice, overridden on its indexer): host ms, untraced (fastest of 10) and traced (median of 20 replays), and the
output PCC between the two.

Every test holds the host CPU at full clock (hold_full_cpu_clock, after the mesh opens) and records the hold in its
JSON as "host_clock".

test_indexer_stem also times each stem untraced (every program dispatched by the host): host us per call of calls
issued back to back, host us of one call plus its sync, and with the profiler the device window of each untraced call.

Device times need the device profiler (set before the mesh opens):
  TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1
  TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=1
Without it test_indexer_stem records only the untraced host times (stem_<mesh>_<model>_<rows>_host.json).
"""

import json
import os
import statistics as st
import time
from pathlib import Path

import pytest
import torch

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    model_fabric_payload,
    torus_x_device_params,
    torus_xy_device_params,
)
from models.demos.deepseek_v3_d_p.tests.measure.timing import time_untraced
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import WARM_CACHE_TOKENS, build_sparse_perf_case
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_mesh import detect_num_devices
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

# (mesh, fabric profile): the QuietBox as a 1x4 ring and as main's 2x2 sparse-MLA box (SP=2, TP=2); Galaxy as the
# production 8x4. Chunk and cache scale with SP as in perf_cases._scaled_box, so each chip does Galaxy 8x4's work.
MESHES = {
    "1x4": ((1, 4), torus_x_device_params),
    "2x2": ((2, 2), fabric2d_device_params),
    "8x4": ((8, 4), torus_xy_device_params),
}
OUT = Path(os.environ.get("INDEXER_BENCH_OUT", "generated/indexer_fused_bench"))
EXPERIMENTS = int(os.environ.get("INDEXER_BENCH_EXPERIMENTS", "20"))
ITERS = 5
PROFILER_PROGRAMS = 1000
DURATION_KEY = "DEVICE KERNEL DURATION [ns]"
SPIN_KERNEL = Path(__file__).with_name("indexer_bench_spin.cpp")
SPIN_CYCLES = 1_350_000
ROWS = (128, 256, 640, 1280, 2560)


def _position_tensors(mesh_device, values):
    """Positions as the traced runtime passes them: uint32 tensors replicated on the mesh, read on device."""
    return [
        ttnn.to_device(
            ttnn.from_torch(
                torch.tensor([[[[int(v)]]]], dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            ),
            mesh_device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        for v in values
    ]


def _params(meshes, sweep):
    return [
        pytest.param(
            MESHES[m][0],
            MESHES[m][1](
                fabric_payload_size=model_fabric_payload(v),
                worker_l1_size=ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE,
                trace_region_size=64 * 1024 * 1024,
            ),
            v,
            rows,
            id=f"{m}-{v}-{rows}" if sweep else f"{m}-{v}",
        )
        for m in meshes
        if MESHES[m][0][0] * MESHES[m][0][1] == detect_num_devices()
        for v in ("kimi_k3_1", "glm_5_3")
        for rows in (ROWS if sweep else (640,))
    ]


def _sizes(mesh_device, rows):
    sp = tuple(mesh_device.shape)[0]
    chunk = rows * sp
    return chunk, -(-WARM_CACHE_TOKENS * sp // 8 // chunk) * chunk


def _case(mesh_device, device_params, variant, config_only, rows):
    chunk, cache = _sizes(mesh_device, rows)
    return build_sparse_perf_case(
        mesh_device,
        variant,
        config_only,
        cache=cache,
        chunk=chunk,
        topology=per_axis_topology(device_params["fabric_config"]),
        kv_cache_format=MlaKvCacheFormat.SCALED_FP8,
        sp_axis=0,
    )


def _hold_clock(request, variant):
    """Full host CPU clock until the test ends (after the mesh opens, so the runtime's threads get the clamp)."""
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"\n{variant.name} host: {clock.status}")
    return clock


def _per_device(t):
    return [ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(ttnn.from_device(t))]


def _min_pcc(a, b):
    return min(comp_pcc(x, y)[1] for x, y in zip(a, b))


def _spin(mesh):
    core = ttnn.CoreCoord(0, 0)
    program = ttnn.ProgramDescriptor()
    program.kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(SPIN_KERNEL),
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
            compile_time_args=[SPIN_CYCLES],
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
        )
    ]
    rows, cols = tuple(mesh.shape)
    desc = ttnn.MeshProgramDescriptor()
    desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(rows - 1, cols - 1))] = program
    # generic_op takes an input and an output tensor; the spin kernel touches neither.
    io = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in range(2)
    ]
    return lambda: ttnn.generic_op(io, desc)


def _read(mesh):
    ttnn.ReadDeviceProfiler(mesh)
    out = {}
    for dev, programs in (ttnn.get_latest_programs_perf_data() or {}).items():
        rs = [
            p.program_analyses_results[DURATION_KEY]
            for p in programs
            if DURATION_KEY in (p.program_analyses_results or {})
        ]
        out[int(dev)] = sorted((r.start_timestamp, r.end_timestamp, float(r.duration)) for r in rs)
    return out


def _windows(mesh, call, experiments):
    """[call][chip] window ns, programs per call, [call][chip] summed program ns."""
    spin = _spin(mesh)
    spin()
    call()
    ttnn.synchronize_device(mesh)
    _read(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    spin()
    for _ in range(ITERS):
        call()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    try:
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        probe = _read(mesh)
        n = len(next(iter(probe.values())))
        k = (n - 1) // ITERS
        assert n == 1 + ITERS * k, f"{n} programs per pattern"
        patterns = max(1, PROFILER_PROGRAMS // n)
        windows, busy = [], []
        for _ in range(experiments):
            for _ in range(patterns):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            per = _read(mesh)
            chips = sorted(per)
            assert all(len(per[c]) == patterns * n for c in chips), {c: len(per[c]) for c in chips}
            ns_per_cycle = {c: st.median(d / (e - s) for s, e, d in per[c] if e > s) for c in chips}
            for p in range(patterns):
                for i in range(ITERS):
                    row, brow = [], []
                    for c in chips:
                        progs = per[c][p * n + 1 + i * k : p * n + 1 + (i + 1) * k]
                        row.append((progs[-1][1] - progs[0][0]) * ns_per_cycle[c])
                        brow.append(sum(d for _, _, d in progs))
                    windows.append(row)
                    busy.append(brow)
    finally:
        ttnn.release_trace(mesh, tid)
    return windows, k, busy


UNTRACED_CALLS = 20
UNTRACED_BATCHES = 5
PROFILER = os.environ.get("TT_METAL_DEVICE_PROFILER") == "1"


def _untraced(mesh, call, k):
    """Eager (untraced) calls, every program dispatched by the host. Batches of calls issued back to back, one sync
    per batch: host us per call (median over batches) and, with the profiler, the device window of each call (slowest
    chip, median). Then single calls each followed by a sync: host us."""
    for _ in range(3):
        call()
    ttnn.synchronize_device(mesh)
    if PROFILER:
        _read(mesh)
    pipelined, windows = [], []
    for _ in range(UNTRACED_BATCHES):
        t0 = time.perf_counter()
        for _ in range(UNTRACED_CALLS):
            call()
        ttnn.synchronize_device(mesh)
        pipelined.append((time.perf_counter() - t0) * 1e6 / UNTRACED_CALLS)
        if PROFILER:
            per = _read(mesh)
            chips = sorted(per)
            assert all(len(per[c]) == UNTRACED_CALLS * k for c in chips), {c: len(per[c]) for c in chips}
            ns_per_cycle = {c: st.median(d / (e - s) for s, e, d in per[c] if e > s) for c in chips}
            windows += [
                max((per[c][(i + 1) * k - 1][1] - per[c][i * k][0]) * ns_per_cycle[c] for c in chips)
                for i in range(UNTRACED_CALLS)
            ]
    single = []
    for _ in range(UNTRACED_CALLS):
        t0 = time.perf_counter()
        call()
        ttnn.synchronize_device(mesh)
        single.append((time.perf_counter() - t0) * 1e6)
    if PROFILER:
        _read(mesh)
    out = {
        "untraced_host_pipelined_us_per_call": st.median(pipelined),
        "untraced_host_pipelined_batches_us": pipelined,
        "untraced_host_single_call_synced_median_us": st.median(single),
        "untraced_host_single_call_synced_min_us": min(single),
    }
    if PROFILER:
        out["untraced_device_window_slowest_median_us"] = st.median(windows) / 1e3
    return out


def _q(v, f):
    v = sorted(v)
    return v[min(len(v) - 1, int(f * len(v)))]


def _stats(windows, busy):
    fastest = [min(r) for r in windows]
    slowest = [max(r) for r in windows]
    return {
        "fastest_median_us": st.median(fastest) / 1e3,
        "fastest_p10_p90_us": [_q(fastest, 0.1) / 1e3, _q(fastest, 0.9) / 1e3],
        "slowest_median_us": st.median(slowest) / 1e3,
        "slowest_p10_p90_us": [_q(slowest, 0.1) / 1e3, _q(slowest, 0.9) / 1e3],
        "fastest_by_position_us": [st.mean(fastest[i::ITERS]) / 1e3 for i in range(ITERS)],
        "slowest_by_position_us": [st.mean(slowest[i::ITERS]) / 1e3 for i in range(ITERS)],
        "fastest_us": st.mean(fastest) / 1e3,
        "fastest_stdev_us": st.pstdev(fastest) / 1e3,
        "slowest_us": st.mean(slowest) / 1e3,
        "slowest_stdev_us": st.pstdev(slowest) / 1e3,
        "per_chip_us": [st.mean(c) / 1e3 for c in zip(*windows)],
        "program_sum_us": st.mean(max(r) for r in busy) / 1e3,
        "calls": len(windows),
    }


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, rows",
    _params(("1x4", "2x2", "8x4"), sweep=True),
    indirect=["mesh_device", "device_params", "variant"],
)
def test_indexer_stem(request, mesh_device, device_params, variant, rows, config_only):
    case = _case(mesh_device, device_params, variant, config_only, rows)
    clock = _hold_clock(request, variant)
    mla, idx = case.mla, case.mla._indexer
    qr = mla._q_a_norm_rows(mla._q_a_latent_tp_rows(case.x))
    chunk, cache = _sizes(mesh_device, rows)
    start, end = cache, cache + chunk
    assert case.x.shape[2] == rows
    meta = _position_tensors(mesh_device, (0, start, end))
    fused_cache = ttnn.zeros_like(case.index_kv_cache)

    def stem_args(cache):
        return (case.x, qr, True, rows, start, case.rope, 0, case.cache_layer_idx, cache, end, meta)

    args = stem_args(case.index_kv_cache)
    stems = {"chain": idx._chain_stem, "fused": idx._fused_stem}
    try:
        q_c, w_c = idx._chain_stem(*args)
    except RuntimeError as e:
        chain_refused = str(e).split("\n")[0]
        print(f"\n{variant.name} chain refused at {rows} rows: {chain_refused}")
        del stems["chain"]
        check = None
        ttnn.deallocate(fused_cache)
    else:
        chain_refused = None
        cache_c = _per_device(case.index_kv_cache)
        q_f, w_f = idx._fused_stem(*stem_args(fused_cache))
        cache_f = _per_device(fused_cache)
        ttnn.deallocate(fused_cache)
        check = {
            "q_pcc": _min_pcc(_per_device(q_c), _per_device(q_f)),
            "weights_pcc": _min_pcc(_per_device(w_c), _per_device(w_f)),
            "index_cache_pcc": _min_pcc(cache_c, cache_f),
            "index_cache_same_nonzero_rows": all(
                torch.equal((a != 0).any(-1), (b != 0).any(-1)) for a, b in zip(cache_c, cache_f)
            ),
        }
        for t in (q_c, w_c, q_f, w_f):
            ttnn.deallocate(t)
        print(f"\n{variant.name} stem check: {check}")
        assert check["q_pcc"] > 0.99 and check["weights_pcc"] > 0.99 and check["index_cache_pcc"] > 0.99
        assert check["index_cache_same_nonzero_rows"]

    mesh = "x".join(map(str, mesh_device.shape))
    result = {
        "variant": variant.name,
        "mesh": mesh,
        "rows_per_sp_chip": rows,
        "chunk": chunk,
        "cache": cache,
        "host_clock": clock.status,
        "check": check,
        "chain_refused": chain_refused,
    }
    for name, stem in stems.items():

        def call(stem=stem):
            q, w = stem(*args)
            ttnn.deallocate(q)
            ttnn.deallocate(w)

        if PROFILER:
            windows, k, busy = _windows(mesh_device, call, EXPERIMENTS)
            result[name] = {"programs_per_call": k, **_stats(windows, busy), **_untraced(mesh_device, call, k)}
        else:
            result[name] = _untraced(mesh_device, call, None)
        print(f"{variant.name} {name}: {json.dumps(result[name])}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"stem_{mesh}_{variant.name}_{rows}{'' if PROFILER else '_host'}.json").write_text(
        json.dumps(result, indent=1)
    )


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, rows",
    _params(("2x2", "8x4"), sweep=False),
    indirect=["mesh_device", "device_params", "variant"],
)
def test_indexer_layer(request, mesh_device, device_params, variant, rows, config_only):
    case = _case(mesh_device, device_params, variant, config_only, rows)
    clock = _hold_clock(request, variant)
    chunk, cache = _sizes(mesh_device, rows)
    mesh = "x".join(map(str, mesh_device.shape))
    result = {"variant": variant.name, "mesh": mesh, "chunk": chunk, "cache": cache, "host_clock": clock.status}
    outs = {}
    indexer = case.mla._indexer
    assert indexer._use_fused_stem, "the layer does not run indexer_fused"
    for mode in ("chain", "fused"):
        indexer._use_fused_stem = mode == "fused"
        untraced, out = time_untraced(lambda: case.forward(cache), lambda: ttnn.synchronize_device(mesh_device))
        outs[mode] = _per_device(out)
        ttnn.deallocate(out)
        with TracedStep(
            mesh_device,
            lambda: case.forward(cache),
            attach=case.mla.set_trace_controller,
            detach=lambda: case.mla.set_trace_controller(None),
        ) as traced:
            traced.capture()
            samples = []
            for _ in range(20):
                ttnn.synchronize_device(mesh_device)
                t0 = time.perf_counter()
                traced.replay()
                samples.append((time.perf_counter() - t0) * 1e3)
            traced_pcc = _min_pcc(outs[mode], _per_device(traced.output))
        result[mode] = {
            "untraced_ms_min": min(untraced),
            "traced_ms_median": st.median(samples),
            "traced_ms_min": min(samples),
            "traced_vs_untraced_pcc": traced_pcc,
        }
        print(f"\n{variant.name} layer {mode}: {result[mode]}")
    indexer._use_fused_stem = True
    result["output_pcc_fused_vs_chain"] = _min_pcc(outs["chain"], outs["fused"])
    print(f"{variant.name} layer output PCC fused vs chain: {result['output_pcc_fused_vs_chain']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"layer_{mesh}_{variant.name}.json").write_text(json.dumps(result, indent=1))
