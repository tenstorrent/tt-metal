# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 two-bank MLA perf (the two-bank attention, the loop's second pass): one layer forward over one 5,120-token chunk on the 8x4
torus-xy mesh, with the production scaled-FP8 window, one user slot, at several prior-KV sizes (the whole chunks of bank
A before the timed chunk), beside the GLM-5.3 layer it extends.

The two-bank pass adds no kernels (tt/mla/two_bank.py): two ``update_padded_kv_cache`` ring writes, elementwise / gather
/ slice_write for the index list, ``sparse_kv_dispatch`` and ``sparse_sdpa``. The layer roles are timed separately
(``TtGlm54LoopMLA.pass2_attention``, the production name of the two-bank attention):

* ``first_full``: the first layer of the loop, the full layer of the first top-k group. It starts the chunk
  (``start_chunk``), builds the group's joint index list, dispatches all of its rows and pre-sends the next layer's bank-A
  rows.
* ``shared``: the next layer of the same group. It reuses the joint list, receives the pre-send and dispatches only the
  rest. As GLM-5.3 times its shared layer, the first layer runs once at setup and its pre-send record is restored on the
  host before every timed call (``TwoBankSparseSdpaPerfCase.role_steps``), not re-run.
* ``full``: the full layer of a later top-k group (``test_glm54_two_bank_mla_full_perf``): its own joint list and plan,
  no ``start_chunk``.

In the same process the GLM-5.3 full (indexer) layer and its shared layer (``tests/sparse_mla/perf_cases.py``'s
``glm_5_3`` and ``glm_5_3-no_indexer``) run at the same prior-KV sizes, and the two-bank / GLM-5.3 ratios are logged:
the first pass in GLM-5.4 is this same ttMLA. (The GLM-5.3 layer runs at 5.3's own top-k statistics; the two-bank layers
run on the synthetic top-k below.)

Setup per case (``TwoBankSparseSdpaPerfCase``): bank A is the slot's rows [0, prior + chunk), the window ring holds the previous
chunk's two-bank rows (none at prior 0) and the slot's cache length is ``pass2_kv_cache_seq_len(prior + chunk, chunk)``.
The real-data cases (``real_<layer>_<depth>``) are set up as GLM-5.3's real-data case (``perf_cases.py``): the full
layer's pass 1 (full forwards, with the indexer and its index key cache) runs over the captured prompt's chunks before the
timed one, filling its bank A, then once at the timed chunk, which writes the chunk's own rows and returns the top-k the
group's two-bank layers take; the shared layer's bank A is left as the cache was allocated, as GLM-5.3 leaves its shared
layer's cache on real data. The synthetic depths (warm,
long, prior<N>) and the 1M staged real top-k keep seeded synthetic scaled-FP8 rows in bank A (as
``fill_synthetic_prefix`` does for GLM-5.3, without the forwards): about 200 forwards per layer per case is not affordable
at 1M, and the captured prompt has no input past 517k. Their top-k is a seeded synthetic set (``synthetic_topk``) or the
staged 1M one.

Conventions of tests/sparse_mla/test_sparse_mla_perf.py (that docstring says why host time and not the device
profiler), through the shared tests/measure helpers: ``measure_host`` (untraced = fastest of 10 after 10 synced
warm-ups, traced = one replay of the captured trace, traced output against the untraced one by per-device PCC >=
0.9999, the shared gate's trace_pcc), ``gate`` (two-sided band per mode, ``MARGIN``), a reference table keyed (case, box, scenario, mode)
(``PERF_TARGETS_MS``, ``MARGIN_OVERRIDES``), 5.3's scenario names and its ``emit_perf_metrics`` keys. Scenarios: ``warm``
(51,200 prior KV), ``long`` (512,000), ``real_<layer>_<depth>`` on the captured prompt (64k and 512k gate; L58 median, L42
max), ``prior<N>`` for the other depths (report only). ``GATED_SCENARIOS`` is the gated set. References come from two runs on a 14 kW host (PERF_TARGETS_MS),
so a gated scenario gates; the others only report.

The case (``TwoBankSparseSdpaPerfCase``), the synthetic top-k and the scenario constants are in
two_bank_sparse_sdpa_perf_case.py, shared with the index, decoder-layer and dispatch tests.

Kept differences from GLM-5.3's test:
* The ring-write times are device time (real-time profiler), reported not gated. The index build's host time is
  in test_glm54_two_bank_index_perf.py, report only.
* Galaxy 8x4 torus-xy only: the two-bank pass is the GLM-5.4 loop's, which runs on the 8x4 stage.
* Its own case builder (``build_two_bank_sparse_sdpa_perf_case``, not ``build_sparse_perf_case``): the two-bank layers
  need bank A plus the ring in one cache slot, the joint index list and the pre-send, which that builder does not lay
  out.
"""

import gc
import statistics

import numpy as np
import pytest

import ttnn
from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.common.prefill.runners.runner_utils import SP_AXIS
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import (
    GATED_SCENARIOS,
    KV_FORMAT,
    PRIOR_KV,
    PRIOR_SCENARIO,
    ROLES,
    TwoBankSparseSdpaPerfCase,
    _mesh_params,
    build_two_bank_sparse_sdpa_perf_case,
)
from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, band_failure, gate
from models.demos.deepseek_v3_d_p.tests.measure.timing import free
from models.demos.deepseek_v3_d_p.tests.measure.trace import measure_host
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import GLM_1M_START
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import (
    BOX,
    CHUNK_TOKENS,
    REAL_DATA_CASES,
    REAL_DATA_LAYERS,
    SCENARIO_CACHE_TOKENS,
    build_sparse_perf_case,
    real_data_for,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.test_sparse_mla_perf import CI_RUN, MODES, REAL_GATED
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import ring_rows
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.prefill_summary_utils import emit_perf_metrics
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program_merged, require_realtime_profiler

CASE = {role: f"glm_5_4-two_bank_mla_{role}" for role in ("first_full", "shared", "full")}
# Fastest untraced sample / traced replay (ms) of one layer forward, as test_sparse_mla_perf.py's: per case,
# (warm untraced, warm traced, long untraced, long traced) and, real data, per layer (64k u, 64k t, 512k u, 512k t).
# Mean of two 14 kW host runs (2026-12-13), only GATED_SCENARIOS; None: left out (shared L42 512k untraced, runs 10.7% apart).
_TARGETS_MS = {
    "Galaxy": {
        CASE["first_full"]: (5.237, 1.871, 5.266, 1.961),
        CASE["shared"]: (2.209, 1.14, 2.193, 1.074),
    },
}
_REAL_TARGETS_MS = {
    CASE["first_full"]: {"L58-median": (5.28, 1.944, 5.652, 2.316), "L42-max": (5.455, 2.072, 7.006, 3.636)},
    CASE["shared"]: {"L58-median": (2.157, 1.079, 2.194, 1.081), "L42-max": (2.188, 1.094, None, 1.172)},
    CASE["full"]: {"L58-median": (2.933, 1.586, 3.265, 1.97), "L42-max": (3.038, 1.716, 4.584, 3.277)},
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
    if ms is not None
}
# (case, box, scenario, mode) -> margin, for the cases whose run-to-run spread exceeds MARGIN[mode].
MARGIN_OVERRIDES: dict = {}


def _ring_write_us(mesh_device, stage: TwoBankSparseSdpaPerfCase, iters: int = 5):
    """Device time (us) of the two ring writes (``update_padded_kv_cache``) of the first layer's two-bank attention: the
    median of the first and of the second write over ``iters`` forwards. Report only."""
    first, second = [], []

    def run():
        for _ in range(iters):
            free(stage.forward(stage.ids[0]))

    _, per_program = profile_realtime_program_merged(mesh_device, run)
    writes = [
        e["duration_ns"]
        for e in per_program.values()
        if any("update_padded_kv_cache" in s.replace("\\", "/") for s in e["kernel_sources"])
    ]
    if len(writes) != 2 * iters:
        return None
    first, second = writes[0::2], writes[1::2]
    return statistics.median(first) / 1e3, statistics.median(second) / 1e3


def _glm53_layers(mesh_device, device_params, variant, config_only, prior, request, real_data=None):
    """Fastest untraced / traced ms of the GLM-5.3 full and shared layers at the same prior KV (perf_cases.py's glm_5_3
    and glm_5_3-no_indexer, host-time methodology of tests/sparse_mla/test_sparse_mla_perf.py): on a seeded synthetic
    prefix, or with ``real_data`` on the real prompt (the full layer pretrained, its real top-k reused by the shared
    one), as that file's real-data gate."""
    result = {}
    for name, shared in (("glm_5_3", False), ("glm_5_3-no_indexer", True)):
        case = build_sparse_perf_case(
            mesh_device,
            variant,
            config_only,
            cache=prior,
            chunk=CHUNK_TOKENS,
            topology=per_axis_topology(device_params["fabric_config"]),
            shared_layer=shared,
            sp_axis=SP_AXIS,
            fill_synthetic_prefix=real_data is None and prior > 0,  # no history to select from at prior 0
            real_data=real_data,
        )
        step = lambda: case.forward(prior)  # noqa: E731
        untraced, traced, _ = measure_host(
            mesh_device,
            step,
            attach=case.mla.set_trace_controller,
            detach=lambda: case.mla.set_trace_controller(None),
        )
        result[name] = {"untraced": min(untraced), "traced": min(traced)}
        free([case.x, case.indexer_indices])
        ttnn.deallocate(case.kvpe_cache.storage)
        if case.index_kv_cache is not None:
            ttnn.deallocate(case.index_kv_cache)
        del case, step
        gc.collect()
    return result


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params, variant", _mesh_params(), indirect=True)
@pytest.mark.parametrize("prior", PRIOR_KV, ids=[f"prior{p}" for p in PRIOR_KV])
def test_glm54_two_bank_mla_perf(request, mesh_device, device_params, variant, config_only, prior):
    require_high_power(f"GLM-5.4 two-bank perf at prior KV {prior}")
    require_realtime_profiler("the ring-write device times")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"two-bank perf host: {clock.status}")

    stage = build_two_bank_sparse_sdpa_perf_case(mesh_device, prior)
    _measure_and_report(
        request,
        mesh_device,
        device_params,
        variant,
        config_only,
        stage,
        prior=prior,
        scenario=PRIOR_SCENARIO[prior],
        weights=dict.fromkeys(ROLES, "random"),
    )


def _measure_and_report(
    request,
    mesh_device,
    device_params,
    variant,
    config_only,
    stage,
    *,
    prior,
    scenario,
    weights,
    real_data=None,
    roles=ROLES,
    free_stage=True,
):
    """Time the two-bank layer ``roles`` of ``stage`` untraced and traced (``measure_host``), the GLM-5.3 full and shared
    layers at the same prior KV (real prompt when ``real_data``), report the two-bank / GLM-5.3 ratios and the ring-write
    device times, and gate each role (``gate``: against PERF_TARGETS_MS, reporting where it has no entry; the
    traced output against the untraced one by PCC). ``weights``: per role, as test_sparse_mla_perf.py's ``weights``.
    ``free_stage=False`` leaves the stage (and so its setup) to the caller, who frees it."""
    gated = scenario in GATED_SCENARIOS
    storage = stage.cache.storage
    distinct = stage.distinct_rows_chip0()
    print(
        f"{scenario}: cache slot {stage.capacity} positions ({stage.capacity - ring_rows(CHUNK_TOKENS)} + ring "
        f"{ring_rows(CHUNK_TOKENS)}), {stage.cache_layers} layers, storage per chip "
        f"{int(np.prod(ttnn.get_device_tensors(storage)[0].shape)) / 2**20:.1f} MiB per chip (fp8 bytes, all layers), "
        f"top-k {stage.topk_rows}, profile {stage.profile}, distinct rows on chip 0: {distinct}"
    )
    measured, pcc = {}, {}
    for role in roles:
        step = stage.role_steps(role)
        untraced, traced, pcc[role] = measure_host(mesh_device, step, attach=stage.attach, detach=stage.detach)
        measured[role] = {"untraced": untraced, "traced": traced}
    ring = _ring_write_us(mesh_device, stage)
    profile = stage.profile
    if free_stage:
        stage.free()

    p1 = _glm53_layers(mesh_device, device_params, variant, config_only, prior, request, real_data)
    pair = {"first_full": "glm_5_3", "full": "glm_5_3", "shared": "glm_5_3-no_indexer"}
    failures = []
    for role in roles:
        case = CASE[role]
        label = f"{case} two-bank {BOX.name} {scenario}"
        results = {}
        for mode in MODES:
            samples = measured[role][mode]
            measured_ms, target = min(samples), PERF_TARGETS_MS.get((case, BOX.name, scenario, mode))
            margin = MARGIN_OVERRIDES.get((case, BOX.name, scenario, mode), MARGIN[mode])
            results[mode] = (samples, measured_ms, target, margin)
            p1_ms = p1[pair[role]][mode]
            print(
                f"{label} {mode}: {measured_ms:.3f} ms; {pair[role]} pass 1 {p1_ms:.3f} ms; "
                f"two-bank/pass 1 {measured_ms / p1_ms:.2f}"
            )
            emit_perf_metrics(
                f"{case.replace('-', '_')}_{BOX.name.lower()}_{scenario}_{mode}",
                f"{label} ({mode})",
                {
                    "box": BOX.name,
                    "mesh": "8x4",
                    "sp_axis": SP_AXIS,
                    "scenario": scenario,
                    "mode": mode,
                    "role": role,
                    "chunk_tokens": CHUNK_TOKENS,
                    "cache_tokens": prior,
                    "fabric": device_params["fabric_config"].name,
                    "fabric_payload_bytes": model_fabric_payload(variant.name),
                    "kv_cache_format": KV_FORMAT,
                    "weights": weights[role],
                    "topk_profile": profile,
                    "distinct_historical_rows_chip0": distinct,
                    "samples_ms": samples,
                    "measured_ms": measured_ms,
                    "target_ms": target,
                    "margin_pct": margin * 100.0,
                    "within_band": target is not None and band_failure(mode, measured_ms, target, margin) is None,
                    "gated": gated,
                    "trace_pcc": pcc[role],
                    "pass1_layer": pair[role],
                    "pass1_ms": p1_ms,
                    "two_bank_over_pass1": measured_ms / p1_ms,
                },
            )
        try:
            gate(label, results, trace_pcc=pcc[role])
        except Exception as e:  # noqa: BLE001 - PerfGateFailure or an AssertionError: report both roles first
            failures.append(str(e))
    if ring is not None:
        print(f"ring writes, {scenario}, device us: first {ring[0]:.1f}, second {ring[1]:.1f}")
    assert not failures, failures


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(3600)  # 512k fills its caches with 100 real first-pass forwards (and the GLM-5.3 layers' 100 more)
@pytest.mark.parametrize("mesh_device, device_params, variant", _mesh_params(), indirect=True)
@pytest.mark.parametrize("data", list(REAL_DATA_CASES))
@pytest.mark.parametrize("layer", list(REAL_DATA_LAYERS))
def test_glm54_two_bank_mla_real_data_perf(request, mesh_device, device_params, variant, config_only, layer, data):
    """The two-bank layers on the real prompt: the model's top-k, as tests/sparse_mla/test_sparse_mla_perf.py's
    ``test_sparse_mla_real_data_perf`` runs the GLM-5.3 layers (same captured prompt, same layers, same depths, same
    host-time methodology), next to those layers on the same data. ``TwoBankSparseSdpaPerfCase`` says what is real."""
    real_data = real_data_for(variant.name, layer)
    if reason := real_data.missing():
        pytest.fail(reason) if CI_RUN else pytest.skip(reason)
    require_high_power(f"GLM-5.4 two-bank real-data perf, {layer} {data}")
    require_realtime_profiler("the ring-write device times")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"two-bank real-data perf host: {clock.status}")

    prior = REAL_DATA_CASES[data]
    stage = build_two_bank_sparse_sdpa_perf_case(mesh_device, prior, real_data=real_data)
    _measure_and_report(
        request,
        mesh_device,
        device_params,
        variant,
        config_only,
        stage,
        prior=prior,
        scenario=f"real_{layer}_{data}",
        weights={"first_full": "pretrained", "shared": "random, reusing a pretrained full layer's top-k"},
        real_data=real_data,
    )


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params, variant", _mesh_params(), indirect=True)
@pytest.mark.parametrize("data", list(REAL_DATA_CASES))
@pytest.mark.parametrize("layer", list(REAL_DATA_LAYERS))
def test_glm54_two_bank_mla_full_perf(request, mesh_device, device_params, variant, config_only, layer, data):
    """The ``full`` role (MLA only) on the real prompt: a full layer that is NOT the first of the loop, the full layer of
    the second top-k group (L3 of the case; the layer ``layer`` of the prompt: its pretrained weights, its real top-k,
    the captured input), after the first group's two layers (the L58 top-k). It builds its own joint list and plan,
    pre-sends to the group's shared layer, and runs no ``start_chunk``. Its decoder-layer counterpart on the same setup
    is tests/glm54/test_glm54_two_bank_layer_perf.py::test_glm54_two_bank_layer_full_perf, which runs both
    measurements from one setup."""
    real_data = real_data_for(variant.name, layer)
    if reason := real_data.missing():
        pytest.fail(reason) if CI_RUN else pytest.skip(reason)
    require_high_power(f"GLM-5.4 two-bank full layer perf, {layer} {data}")
    require_realtime_profiler("the ring-write device times")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"two-bank full layer perf host: {clock.status}")

    prior = REAL_DATA_CASES[data]
    stage = build_two_bank_sparse_sdpa_perf_case(
        mesh_device,
        prior,
        real_data=real_data_for(variant.name, "L58-median"),
        second_real_data=real_data,
        layer_ids=(1, 2, real_data.layer, real_data.layer + 1),
    )
    _measure_and_report(
        request,
        mesh_device,
        device_params,
        variant,
        config_only,
        stage,
        prior=prior,
        scenario=f"real_{layer}_{data}",
        weights={"full": "pretrained"},
        real_data=real_data,
        roles=("full",),
    )


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params, variant", _mesh_params(), indirect=True)
@pytest.mark.parametrize("layer", [14, 62], ids=["L14", "L62"])
def test_glm54_two_bank_mla_real_topk_1m_perf(request, mesh_device, device_params, variant, config_only, layer):
    """The two-bank layers at the 1M request (the last 5,120-token chunk, 1,039,360 tokens of bank A) on the real top-k
    of GLM-5.3 layer 14 (median distinct rows) or 62 (max), the data tests/sparse_mla/test_sparse_kv_dispatch_glm.py
    gates the dispatch on. The captured prompt stops at 517k, so bank A, the input and the weights are seeded
    synthetic here (``TwoBankSparseSdpaPerfCase``). The GLM-5.3 layers beside it run on that file's synthetic prefix, not on this
    top-k."""
    require_high_power(f"GLM-5.4 two-bank 1M real top-k perf, L{layer}")
    require_realtime_profiler("the ring-write device times")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"two-bank 1M real top-k perf host: {clock.status}")

    stage = build_two_bank_sparse_sdpa_perf_case(mesh_device, GLM_1M_START, staged_topk_layer=layer)
    _measure_and_report(
        request,
        mesh_device,
        device_params,
        variant,
        config_only,
        stage,
        prior=GLM_1M_START,
        scenario=f"real_topk_L{layer}_1M",
        weights=dict.fromkeys(ROLES, "random, staged real GLM-5.3 top-k"),
    )
