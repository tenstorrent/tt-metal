# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time one GLM-5.4 pass-2 attention layer on a 5,120-token chunk (8x4 Galaxy, scaled FP8).

Compare each role with its GLM-5.3 counterpart at the same cache depth. Each full layer
builds a joint list. Only the first starts the chunk. Shared layers reuse the list
and the rows sent ahead by the full layer.

Host timing uses the fastest of 10 calls after 10 warm-ups and one traced replay.
Traced and eager outputs must agree at PCC >= 0.9999 per device. Timing targets cover
warm and long synthetic cases and GLM-5.3 captures at 64k and 512k. Ring writes are
profiled separately on device for information only.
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
# Mean ms over two 14 kW runs (2026-12-13). Each row lists (untraced, traced) for warm/long or 64k/512k.
_TARGETS_MS = {
    "Galaxy": {
        CASE["first_full"]: (5.237, 1.871, 5.266, 1.961),
        CASE["shared"]: (2.209, 1.14, 2.193, 1.074),
    },
}
# Skip the untraced L42 shared target at 512k because the runs differed by 10.7%.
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
MARGIN_OVERRIDES: dict = {}


def _ring_write_us(mesh_device, stage: TwoBankSparseSdpaPerfCase, iters: int = 5):
    """Return the median device time in microseconds for each of the first layer's two ring writes."""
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
    """Time the GLM-5.3 full and shared MLA baselines at the same cache depth."""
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
    """Measure each role and report its ratio to GLM-5.3 and the ring write times.

    With ``free_stage=False``, the caller retains the stage for decoder timing and frees it afterward.
    """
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
        except Exception as e:  # noqa: BLE001 - report every role first
            failures.append(str(e))
    if ring is not None:
        print(f"ring writes, {scenario}, device us: first {ring[0]:.1f}, second {ring[1]:.1f}")
    assert not failures, failures


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(3600)  # At 512k each model needs 100 prefix forwards.
@pytest.mark.parametrize("mesh_device, device_params, variant", _mesh_params(), indirect=True)
@pytest.mark.parametrize("data", list(REAL_DATA_CASES))
@pytest.mark.parametrize("layer", list(REAL_DATA_LAYERS))
def test_glm54_two_bank_mla_real_data_perf(request, mesh_device, device_params, variant, config_only, layer, data):
    """Time the first full and shared roles using the same GLM-5.3 capture as the baseline."""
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
    """Run the L58 group during setup, then time a full layer that builds its own list without starting the chunk."""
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
    """Use GLM-5.3 top-k from the final 1M chunk (L14 median or L62 max).

    The prompt capture ends at 517k, so inputs, weights and cache contents are synthetic.
    The GLM-5.3 baseline computes its own top-k on a synthetic prefix.
    """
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
