# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Sparse MLA (DSA) chunked-prefill perf: host-observed time, untraced and traced. No device-side profiling:
sparse MLA overlaps the indexer top-k and the KV gather on separate sub-devices, which per-program device times
don't capture.

Scenarios (Galaxy sizes; LoudBox and QuietBox scale the chunk and cache by SP/8 so each chip does Galaxy's work):
  * warm: one chunk over a 50k cache.
  * cold: every chunk from an empty cache up to the warm step, with real forwards that fill the caches.
  * long: one chunk over a 500k cache.

Boxes and gate cases: perf_cases.py.

test_sparse_mla_perf: the CI gate. Warm and long with the production scaled-FP8 KVPE cache (SPxTP-sharded), for
GATE_CASES, each at its model's fabric packet size: K3.1 (last DSA layer's slot of 24), GLM-5.3 (last full indexer
layer) and a GLM-5.3 shared layer (no indexer; reuses that layer's top-k). On LoudBox the cache is filled with
distinct seeded synthetic chunks before timing so that the indexer scores the historical prefix. Untraced: fastest of
10 after 10 warm-up (tests/measure). Traced: one timed replay of the captured trace. Each (case, box, scenario, mode)
is gated two-sided against PERF_TARGETS_MS ± MARGIN[mode] (a case without targets only reports). Traced and untraced
outputs must match (one extra untimed run of each, for triage). GLM-5.3 layers run inside a stage, as in the model, with the
sparse KV plan and the next layer's prefix dispatch where the mesh supports the dispatch; one layer is timed.

test_sparse_mla_real_data_perf: GLM-5.3 full and shared layers and Kimi-K3.1 DSA layers on a captured prompt. Galaxy
8x4 gates 64K and 512K and reports 128K and 256K; its 4x4 subtorus reports all four. LoudBox reports 64K and 128K when
the capture and checkpoint are available. All use the same absolute prompt positions and pretrained indexer layers (the
median and maximum distinct KV rows on Galaxy at long context). A full layer runs the model's path: from its model's
cutoff, top-k then the dispatch instead of top-k beside the gather, decided on device and checked against the
host-decided path.

test_mla_chunked_perf: the exploration matrix (QuietBox, LoudBox, Galaxy; skipped on CI), reports only.
GLM-5.3 (last full indexer layer, as a stage) and K3.1 x warm/cold/long x sparse with a BF16 or
scaled-FP8 cache / dense ring-MLA baseline. Narrow with -k, e.g. -k "glm_5_3 and cold and kv_scaled_fp8".
"""

import os
import time

import pytest
import torch

import ttnn
from models.common.utility_functions import comp_pcc, skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, band_failure, gate
from models.demos.deepseek_v3_d_p.tests.measure.timing import time_untraced
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, time_traced
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import (
    BOX,
    GATE_CASES,
    LONG_CACHE_TOKENS,
    REAL_DATA_CASES,
    SCENARIO_CACHE_TOKENS,
    WARM_CACHE_TOKENS,
    build_sparse_perf_case,
    detect_box,
    gate_params,
    real_data_for,
    real_data_params,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_mesh import detect_num_devices
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat
from models.demos.deepseek_v3_d_p.utils.prefill_summary_utils import emit_perf_metrics
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

MODES = ("untraced", "traced")
# Host time of one chunk forward through device synchronization, in ms, per case: (warm untraced, warm traced, long
# untraced, long traced), run as the CI jobs run them (LOGURU_LEVEL=ERROR, TT_METAL_SHM_TRACKING_DISABLED=1, one pytest
# process per model). Each value is the mean over runs of that run's measurement: the fastest untraced sample, the
# traced replay. Galaxy 4x4: the tray-half stage on the Galaxy CI hosts; K3.1 runs there in CI, GLM-5.3 has no CI leg.
# Galaxy 4x4 subtorus: GLM-5.3 on the GLM chunked perf leg's 14 kW CI hosts; K3.1 has no CI leg, measured on a
# subtorus-cabled Galaxy. GLM-5.3 Galaxy and Galaxy 4x4 subtorus, and K3.1 Galaxy and Galaxy 4x4: mean of CI runs on
# the SC1 high-power legs. GLM-5.3 Galaxy 4x4, K3.1 Galaxy 4x4 subtorus and LoudBox: estimates scaled from one Galaxy;
# LoudBox by the Galaxy 8x4 ratios. Galaxy long full layers dispatch from their model's cutoff: those entries scaled by
# the gather -> dispatch ratio measured on a Galaxy 8x4. Galaxy 4x4 and 4x4 subtorus run SP on mesh axis 0, where full
# layers dispatch from the cutoff: scaled by the measured ratio of SP on axis 0 to SP on axis 1. To re-centre on CI.
_TARGETS_MS = {
    "Galaxy": {
        "kimi_k3_1": (2.19, 1.82, 4.45, 4.15),
        "glm_5_3": (2.37, 1.79, 4.66, 4.19),
        "glm_5_3-no_indexer": (1.52, 1.16, 1.52, 1.16),
    },
    "Galaxy 4x4": {
        "kimi_k3_1": (1.99, 1.77, 4.19, 3.93),
        "glm_5_3": (2.24, 1.89, 4.49, 4.11),
        "glm_5_3-no_indexer": (1.73, 1.24, 1.46, 1.16),
    },
    "Galaxy 4x4 subtorus": {
        "kimi_k3_1": (2.40, 2.24, 4.50, 4.34),
        "glm_5_3": (2.12, 1.80, 4.65, 4.31),
        "glm_5_3-no_indexer": (1.27, 1.10, 1.23, 0.98),
    },
    "LoudBox": {
        # Mean across three runs with a populated, seeded synthetic prefix.
        "kimi_k3_1": (1.89, 1.69, 3.17, 3.01),
        "glm_5_3": (2.00, 1.52, 3.00, 2.68),
        "glm_5_3-no_indexer": (1.30, 1.22, 1.90, 1.62),
    },
}
# Cases whose run-to-run spread on CI exceeds MARGIN[mode]: (case, box, scenario, mode) -> margin. GLM-5.3 shared layer,
# subtorus long, untraced: the fastest of 10 measured 1.901 and 2.138 ms in two runs of the same commit's chunked perf leg.
# GLM-5.3 full layer, subtorus: CI hosts differ by more than MARGIN (up to ~13% apart); its targets are the mean across
# hosts.
MARGIN_OVERRIDES = {("glm_5_3-no_indexer", "Galaxy 4x4 subtorus", "long", "untraced"): 0.10} | {
    ("glm_5_3", "Galaxy 4x4 subtorus", scenario, mode): 0.08 for scenario in ("warm", "long") for mode in MODES
}
# Real-data cases, gated on Galaxy 8x4 (the subtorus only reports), per case and layer: (untraced, traced) at 64k and
# 512k; 128k and 256k only report. Mean of CI runs, as for the Galaxy entries of _TARGETS_MS; full layers' 512k scaled
# by the gather -> dispatch ratio measured on a Galaxy 8x4.
REAL_GATED = ("64k", "512k")
_REAL_TARGETS_MS = {
    "glm_5_3": {
        "L58-median": (2.51, 2.01, 5.19, 4.78),
        "L42-max": (2.51, 2.02, 6.35, 5.87),
    },
    "glm_5_3-no_indexer": {
        "L58-median": (1.58, 1.19, 1.69, 1.23),
        "L42-max": (1.65, 1.23, 2.34, 1.95),
    },
    "kimi_k3_1": {
        "L31-median": (2.30, 2.00, 6.05, 5.70),
        "L11-max": (2.42, 2.11, 6.10, 5.81),
    },
}
PERF_TARGETS_MS = {
    (case, box, scenario, mode): ms
    for box, rows in _TARGETS_MS.items()
    for case, row in rows.items()
    for (scenario, mode), ms in zip([(s, m) for s in SCENARIO_CACHE_TOKENS for m in MODES], row)
} | {
    (case, "Galaxy", f"real_{layer}_{data}", mode): ms
    for case, layers in _REAL_TARGETS_MS.items()
    for layer, row in layers.items()
    for (data, mode), ms in zip([(d, m) for d in REAL_GATED for m in MODES], row)
}
# Traced output must match the untraced output of the same forward.
TRACE_PCC = 0.9999
CI_RUN = os.environ.get("CI") == "true"


def _device_tensors(tensor):
    return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]


def _metadata_scalar(mesh_device, value):
    """A replicated 1-element uint32 DRAM tensor, as the runtime's per-chunk metadata."""
    return ttnn.from_torch(
        torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _time_untraced(mesh_device, case, start, repeat=None):
    """Untraced samples (ms) and the last timed forward's per-device output; appends one more, untimed forward's
    output to `repeat`, if given."""
    samples, out = time_untraced(lambda: case.forward(start), lambda: ttnn.synchronize_device(mesh_device))
    reference = _device_tensors(out)
    ttnn.deallocate(out)
    if repeat is not None:
        out = case.forward(start)
        repeat.append(_device_tensors(out))
        ttnn.deallocate(out)
    return samples, reference


def _time_traced(mesh_device, case, start, repeat=None):
    """One timed replay (ms) and the trace's per-device output; replays once more, untimed, into `repeat`, if given."""
    with TracedStep(
        mesh_device,
        lambda: case.forward(start),
        attach=case.mla.set_trace_controller,
        detach=lambda: case.mla.set_trace_controller(None),
    ) as traced:
        traced.capture()
        samples = time_traced(traced)
        out = _device_tensors(traced.output)
        if repeat is not None:
            traced.replay()
            repeat.append(_device_tensors(traced.output))
        return samples, out


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name",
    gate_params(),
    indirect=["mesh_device", "device_params", "variant"],
)
@pytest.mark.parametrize("scenario", list(SCENARIO_CACHE_TOKENS))
def test_sparse_mla_perf(request, mesh_device, device_params, variant, case_name, config_only, scenario):
    box = BOX.name
    shared_layer = GATE_CASES[case_name][1]
    label = f"{case_name} sparse MLA {box} {scenario}"
    if box.startswith("Galaxy"):
        require_high_power(f"{label} perf")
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
        fill_synthetic_prefix=box == "LoudBox",
    )
    _measure_and_gate(
        request,
        mesh_device,
        device_params,
        variant,
        case,
        case_name=case_name,
        label=label,
        scenario=scenario,
        cache=cache,
        weights="random",
    )


def _measure_and_gate(
    request, mesh_device, device_params, variant, case, *, case_name, label, scenario, cache, weights
):
    """Times the chunk after `cache` untraced and traced, reports both, and gates them against PERF_TARGETS_MS (a
    (case, box, scenario, mode) without a target only reports) and the traced output against the untraced one."""
    box, chunk = BOX.name, BOX.chunk
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"{label} host: {clock.status}")
    samples = {}
    eager_repeat, traced_repeat = [], []
    samples["untraced"], eager_out = _time_untraced(mesh_device, case, cache, eager_repeat)
    samples["traced"], traced_out = _time_traced(mesh_device, case, cache, traced_repeat)

    def min_pcc(xs, ys):
        return min(comp_pcc(a, b, TRACE_PCC)[1] for a, b in zip(xs, ys))

    trace_pcc = min_pcc(eager_out, traced_out)
    results = {}
    for mode in MODES:
        measured, target = min(samples[mode]), PERF_TARGETS_MS.get((case_name, box, scenario, mode))
        margin = MARGIN_OVERRIDES.get((case_name, box, scenario, mode), MARGIN[mode])
        results[mode] = (samples[mode], measured, target, margin)
        emit_perf_metrics(
            f"{case_name.replace('-', '_')}_sparse_mla_{box.lower().replace(' ', '_')}_{scenario}_{mode}",
            f"{label} ({mode})",
            {
                "box": box,
                "mesh": f"{BOX.mesh[0]}x{BOX.mesh[1]}",
                "sp_axis": BOX.sp_axis,
                "scenario": scenario,
                "mode": mode,
                "chunk_tokens": chunk,
                "cache_tokens": cache,
                "fabric": device_params["fabric_config"].name,
                "fabric_payload_bytes": model_fabric_payload(variant.name),
                "kv_cache_format": "scaled_fp8",
                "weights": weights,
                **(
                    {"distinct_historical_rows_chip0": case.distinct_historical_rows_chip0}
                    if case.distinct_historical_rows_chip0 is not None
                    else {}
                ),
                "samples_ms": samples[mode],
                "measured_ms": measured,
                "target_ms": target,
                "margin_pct": margin * 100.0,
                "within_band": target is not None and band_failure(mode, measured, target, margin) is None,
            },
        )
    correctness = []
    if trace_pcc < TRACE_PCC:
        # Within-mode repeatability, for triage: if both pairs match, that suggests a consistent eager/trace
        # discrepancy; a pair that does not match means that mode failed this repeatability check.
        correctness.append(
            f"traced output differs from untraced: min per-device PCC {trace_pcc:.6f} (eager vs eager "
            f"{min_pcc(eager_repeat[0], eager_out):.6f}, replay vs replay {min_pcc(traced_repeat[0], traced_out):.6f})"
        )
    gate(label, results, correctness=correctness)


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.timeout(3600)  # 512k fills its caches with 100 untraced chunk forwards first
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name, layer, data",
    real_data_params(),
    indirect=["mesh_device", "device_params", "variant"],
)
def test_sparse_mla_real_data_perf(request, mesh_device, device_params, variant, case_name, layer, data, config_only):
    real_data = real_data_for(variant.name, layer)
    if reason := real_data.missing():
        # Galaxy CI gates the real prompt. LoudBox always gates the filled synthetic prefix.
        (pytest.fail if CI_RUN and BOX.name == "Galaxy" else pytest.skip)(reason)
    cache, shared_layer = REAL_DATA_CASES[data], GATE_CASES[case_name][1]
    label = f"{case_name} sparse MLA {BOX.name} real {layer} {data}"
    if BOX.name == "Galaxy":
        require_high_power(f"{label} perf")
    case = build_sparse_perf_case(
        mesh_device,
        variant,
        config_only,
        cache=cache,
        chunk=BOX.chunk,
        topology=per_axis_topology(device_params["fabric_config"]),
        shared_layer=shared_layer,
        sp_axis=BOX.sp_axis,
        real_data=real_data,
    )
    planner = case.mla._dispatch
    if planner is not None and case.mla._early_out_from is not None:
        # The model's path: a forward with a chunk at or past the cutoff runs the gated path, whose gather, plan and
        # dispatch read the chunk start on device (metadata); it must match the host-decided path.
        planner.full_layers_dispatch = False
        reference = case.forward(cache)  # (no metadata: gather before the cutoff, top-k then dispatch from it)
        reference_out = _device_tensors(reference)
        ttnn.deallocate(reference)
        planner.full_layers_dispatch = cache >= planner.full_layers_from
        case.metadata = tuple(_metadata_scalar(mesh_device, v) for v in (0, cache, cache + BOX.chunk))
        out = case.forward(cache)
        pcc = min(comp_pcc(a, b, TRACE_PCC)[1] for a, b in zip(reference_out, _device_tensors(out)))
        ttnn.deallocate(out)
        assert pcc >= TRACE_PCC, f"{label}: on-device path differs from the host-decided one: min PCC {pcc:.6f}"
    _measure_and_gate(
        request,
        mesh_device,
        device_params,
        variant,
        case,
        case_name=case_name,
        label=label,
        scenario=f"real_{layer}_{data}",
        cache=cache,
        weights="random, reusing a pretrained full layer's top-k" if shared_layer else "pretrained",
    )


# ============================================================================
# Exploration matrix: every variant x scenario x cache/attention case, host time only, no gate.
# ============================================================================
# cold: forward every chunk start=0,chunk,...,cache from empty caches (the last is the warm step); the region
# spans all chunks, so it is the whole cold-start prefill cost.
COLD_CACHE_TOKENS = WARM_CACHE_TOKENS
MATRIX_SCENARIOS = {"warm": WARM_CACHE_TOKENS, "cold": COLD_CACHE_TOKENS, "long": LONG_CACHE_TOKENS}
MATRIX_VARIANTS = ("glm_5_3", "kimi_k3_1")
# (id, attn_mode, kv_cache_format, tp_shard_kv). Dense ring MLA keeps its tiled BFP8 cache and has no dedup.
MATRIX_CASES = (
    ("sparse-kv_bf16", "sparse", MlaKvCacheFormat.BF16_RM, True),
    ("sparse-kv_scaled_fp8", "sparse", MlaKvCacheFormat.SCALED_FP8, True),
    ("dense", "dense", MlaKvCacheFormat.BF16_RM, False),
)
_MATRIX_BOX = detect_box(detect_num_devices(), matrix=True)


def _matrix_case_runs(variant: str, scenario: str, case_id: str) -> bool:
    """Kimi-K3.1 runs its production cache (scaled FP8) everywhere; its comparison points only in long."""
    return variant != "kimi_k3_1" or case_id == "sparse-kv_scaled_fp8" or scenario == "long"


def _matrix_params():
    if _MATRIX_BOX is None:
        return [
            pytest.param(
                (8, 4),
                {},
                "glm_5_3",
                "warm",
                "sparse",
                MlaKvCacheFormat.SCALED_FP8,
                True,
                marks=pytest.mark.skip(reason="sparse MLA perf runs on Blackhole QuietBox, LoudBox and Galaxy only"),
            )
        ]
    params = []
    for variant in MATRIX_VARIANTS:
        dp = _MATRIX_BOX.device_params(
            fabric_payload_size=model_fabric_payload(variant),
            worker_l1_size=ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE,
            trace_region_size=16 * 1024 * 1024,
        )
        for scenario in MATRIX_SCENARIOS:
            for case_id, attn_mode, kv_cache_format, tp_shard_kv in MATRIX_CASES:
                if _matrix_case_runs(variant, scenario, case_id):
                    params.append(
                        pytest.param(
                            _MATRIX_BOX.mesh,
                            dp,
                            variant,
                            scenario,
                            attn_mode,
                            kv_cache_format,
                            tp_shard_kv,
                            id=f"{_MATRIX_BOX.id}-{variant}-{scenario}-{case_id}",
                        )
                    )
    return params


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(CI_RUN, reason="exploration matrix; CI runs test_sparse_mla_perf")
@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, scenario, attn_mode, kv_cache_format, tp_shard_kv",
    _matrix_params(),
    indirect=["mesh_device", "device_params", "variant"],
)
def test_mla_chunked_perf(
    mesh_device, device_params, variant, config_only, scenario, attn_mode, kv_cache_format, tp_shard_kv
):
    """Host time of one chunk (warm, long) or of the whole cold fill, untraced and traced. Reports only."""
    chunk = _MATRIX_BOX.chunk
    cache = _MATRIX_BOX.cache_tokens(MATRIX_SCENARIOS[scenario])
    case = build_sparse_perf_case(
        mesh_device,
        variant,
        config_only,
        cache=cache,
        chunk=chunk,
        topology=per_axis_topology(device_params["fabric_config"]),
        attn_mode=attn_mode,
        kv_cache_format=kv_cache_format,
        tp_shard_kv=tp_shard_kv,
        sp_axis=_MATRIX_BOX.sp_axis,
    )
    label = f"{_MATRIX_BOX.name} {variant.name} {scenario} {attn_mode}"
    if attn_mode == "sparse":
        label += f" {kv_cache_format.name} {'tp-sharded' if tp_shard_kv else 'tp-replicated'} KV"

    if scenario != "cold":
        untraced, _ = _time_untraced(mesh_device, case, cache)
        traced, _ = _time_traced(mesh_device, case, cache)
        print(f"\n{label}: untraced {min(untraced):.3f} ms (fastest of {len(untraced)}), traced {traced[0]:.3f} ms")
        return

    # cold: one untimed fill compiles every start; then one timed untraced fill, then each chunk traced.
    starts = list(range(0, cache + chunk, chunk))
    for start in starts:
        ttnn.deallocate(case.forward(start))
    ttnn.synchronize_device(mesh_device)
    untraced_rows = []
    for start in starts:
        t0 = time.perf_counter()
        out = case.forward(start)
        ttnn.synchronize_device(mesh_device)
        untraced_rows.append((time.perf_counter() - t0) * 1e3)
        ttnn.deallocate(out)
    traced_rows = [_time_traced(mesh_device, case, start)[0][0] for start in starts]
    rows = list(zip(starts, untraced_rows, traced_rows))
    print(
        f"\n{label}: {len(starts)} chunks, untraced {sum(r[1] for r in rows):.3f} ms, "
        f"traced {sum(r[2] for r in rows):.3f} ms"
    )
    for start, untraced_ms, traced_ms in rows:
        print(f"  cache depth {start:>7}: untraced {untraced_ms:.3f} ms, traced {traced_ms:.3f} ms")
