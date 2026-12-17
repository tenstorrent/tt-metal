# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time one GLM-5.4 pass-2 MLA Block on a 5,120-token chunk (8x4 Galaxy, scaled FP8).

Each full MLA Block builds a joint list. Only the first starts the chunk.
Both shared roles reuse the list and incoming prefix. Only shared_presend
overlaps attention with sending the next shared MLA Block its prefix.
The shared_presend timings are informational until calibrated.

Host timing uses the fastest of 10 calls after 10 warm-ups and one traced replay.
Traced and eager outputs must agree at PCC >= 0.9999 per device. Timing targets cover
warm and long synthetic cases and GLM-5.3 captures at 64k and 512k. Ring writes are
profiled separately on device for information only.
"""

import statistics

import numpy as np
import pytest

import ttnn
from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_roles import measure_roles, report_roles
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import (
    CAPTURE_MODEL,
    LOOP_GROUPS,
    PRIOR_KV,
    PRIOR_SCENARIO,
    ROLES,
    SHARED_ROLES,
    TwoBankSparseSdpaPerfCase,
    two_bank_mesh_params,
)
from models.demos.deepseek_v3_d_p.tests.measure.gate import MODES
from models.demos.deepseek_v3_d_p.tests.measure.timing import free
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import GLM_1M_START
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import (
    BOX,
    CI_RUN,
    REAL_DATA_CASES,
    REAL_DATA_LAYERS,
    REAL_GATED,
    SCENARIO_CACHE_TOKENS,
    real_data_for,
)
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program_merged, require_realtime_profiler

CASE = {role: f"glm_5_4-two_bank_mla_{role}" for role in (*ROLES, "full")}
# Midpoints between the two-run local baseline and CI run 49600765254 on a 14 kW Galaxy.
# Traced shared_last for warm and L42-max 512k uses the readings from CI run 49773298944.
# Each row lists (untraced, traced) ms for warm/long or 64k/512k.
_TARGETS_MS = {
    "Galaxy": {
        CASE["first_full"]: (5.606, 1.858, 5.673, 1.942),
        CASE["shared_last"]: (2.172, 1.169, 2.183, 1.103),
    },
}
# Skip the untraced L42 shared_last target at 512k because earlier runs differed by 10.7%.
_REAL_TARGETS_MS = {
    CASE["first_full"]: {"L58-median": (5.654, 1.913, 6.031, 2.291), "L42-max": (5.87, 2.051, 7.341, 3.601)},
    CASE["shared_last"]: {"L58-median": (2.15, 1.072, 2.164, 1.066), "L42-max": (2.165, 1.082, None, 1.139)},
    CASE["full"]: {"L58-median": (3.104, 1.551, 3.486, 1.932), "L42-max": (3.248, 1.696, 4.777, 3.237)},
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


def _window_program_us(mesh_device, case: TwoBankSparseSdpaPerfCase, iters: int = 5):
    """Median device times in microseconds for the two ring writes or restore, write and save."""
    first, second = [], []

    def run():
        for _ in range(iters):
            free(case.forward(case.ids[0]))

    _, per_program = profile_realtime_program_merged(mesh_device, run)
    writes = [
        e["duration_ns"]
        for e in per_program.values()
        if any("update_padded_kv_cache" in s.replace("\\", "/") for s in e["kernel_sources"])
    ]
    if case.window:
        transfers = [
            e["duration_ns"]
            for e in per_program.values()
            if any("window_history_transfer" in s for s in e["kernel_sources"])
        ]
        if case.window.direct:
            assert len(writes) == len(transfers) == iters
            return 0.0, statistics.median(writes) / 1e3, statistics.median(transfers) / 1e3
        assert len(writes) == iters and len(transfers) == 2 * iters
        return tuple(statistics.median(x) / 1e3 for x in (transfers[::2], writes, transfers[1::2]))
    if len(writes) != 2 * iters:
        return None
    first, second = writes[0::2], writes[1::2]
    return statistics.median(first) / 1e3, statistics.median(second) / 1e3


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.parametrize("prior", PRIOR_KV, ids=[f"prior{p}" for p in PRIOR_KV])
def test_glm54_two_bank_mla_perf(request, mesh_device, device_params, make_two_bank_case, prior):
    require_high_power(f"GLM-5.4 two-bank perf at prior KV {prior}")
    require_realtime_profiler("the ring-write device times")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"two-bank perf host: {clock.status}")

    if prior == GLM_1M_START:
        return _measure_1m(make_two_bank_case, mesh_device, device_params)

    case = make_two_bank_case(prior)
    _measure_and_report(
        mesh_device,
        device_params,
        case,
        scenario=PRIOR_SCENARIO[prior],
        weights=dict.fromkeys(ROLES, "random"),
    )


def _measure_and_report(
    mesh_device,
    device_params,
    case,
    *,
    scenario,
    weights,
    roles=ROLES,
):
    """Measure each attention role and report ring write times."""
    storage = case.cache.storage
    groups = {role: case.timed_group if role == "full" else 0 for role in roles}
    distinct = {group: case.distinct_rows_chip0(group) for group in set(groups.values())}
    print(
        f"{scenario}: cache slot {case.capacity} positions ({case.max_positions} + ring "
        f"{case.capacity - case.max_positions}), {case.cache_layers} layers, storage per chip "
        f"{int(np.prod(ttnn.get_device_tensors(storage)[0].shape)) / 2**20:.1f} MiB per chip (fp8 bytes, all layers), "
        f"top-k {case.topk_rows}, profile {case.profile}, distinct rows on chip 0 by group: {distinct}"
    )
    measured = measure_roles(case, roles)
    ring = _window_program_us(mesh_device, case)
    if case.window:
        print(f"Window device us, {scenario}, restore {ring[0]:.1f}, writer {ring[1]:.1f}, save {ring[2]:.1f}")
    elif ring is not None:
        print(f"ring writes, {scenario}, device us: first {ring[0]:.1f}, second {ring[1]:.1f}")
    report_roles(
        measured,
        names=CASE,
        box=BOX.name,
        scenario=scenario,
        targets=PERF_TARGETS_MS,
        margins=MARGIN_OVERRIDES,
        metadata=case.timing_metadata(device_params),
        weights=weights,
        distinct_rows={role: distinct[group] for role, group in groups.items()},
    )


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(3600)  # At 512k the prefix takes 100 forwards.
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.parametrize("data", list(REAL_DATA_CASES))
@pytest.mark.parametrize("layer", list(REAL_DATA_LAYERS))
def test_glm54_two_bank_mla_real_data_perf(request, mesh_device, device_params, make_two_bank_case, layer, data):
    """Time the first full and both shared roles on captured inputs."""
    real_data = real_data_for(CAPTURE_MODEL, layer)
    if reason := real_data.missing():
        pytest.fail(reason) if CI_RUN else pytest.skip(reason)
    require_high_power(f"GLM-5.4 two-bank real-data perf, {layer} {data}")
    require_realtime_profiler("the ring-write device times")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"two-bank real-data perf host: {clock.status}")

    prior = REAL_DATA_CASES[data]
    case = make_two_bank_case(prior, real_data=real_data)
    _measure_and_report(
        mesh_device,
        device_params,
        case,
        scenario=f"real_{layer}_{data}",
        weights={
            "first_full": "pretrained",
            **dict.fromkeys(SHARED_ROLES, "random, reusing a pretrained full MLA Block's top-k"),
        },
    )


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.parametrize("data", list(REAL_DATA_CASES))
@pytest.mark.parametrize("layer", list(REAL_DATA_LAYERS))
def test_glm54_two_bank_mla_full_perf(request, mesh_device, device_params, make_two_bank_case, layer, data):
    """Run the L58 group during setup, then time a full MLA Block that builds its own list without starting the chunk."""
    real_data = real_data_for(CAPTURE_MODEL, layer)
    if reason := real_data.missing():
        pytest.fail(reason) if CI_RUN else pytest.skip(reason)
    require_high_power(f"GLM-5.4 two-bank full MLA perf, {layer} {data}")
    require_realtime_profiler("the ring-write device times")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"two-bank full MLA perf host: {clock.status}")

    prior = REAL_DATA_CASES[data]
    case = make_two_bank_case(
        prior,
        real_data=real_data_for(CAPTURE_MODEL, "L58-median"),
        second_real_data=real_data,
        groups=((1, 2), (real_data.layer, real_data.layer + 1)),
    )
    _measure_and_report(
        mesh_device,
        device_params,
        case,
        scenario=f"real_{layer}_{data}",
        weights={"full": "pretrained"},
        roles=("full",),
    )


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.parametrize("layer", [14, 62], ids=["L14", "L62"])
def test_glm54_two_bank_mla_real_topk_1m_perf(request, mesh_device, device_params, make_two_bank_case, layer):
    """Use GLM-5.3 top-k from the final 1M chunk (L14 median or L62 max).

    The prompt capture ends at 517k, so inputs, weights and cache contents are synthetic.
    """
    require_high_power(f"GLM-5.4 two-bank 1M real top-k perf, L{layer}")
    require_realtime_profiler("the ring-write device times")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"two-bank 1M real top-k perf host: {clock.status}")

    _measure_1m(make_two_bank_case, mesh_device, device_params, layer)


def _measure_1m(make_two_bank_case, mesh_device, device_params, layer=None):
    """Time L26, L27 with and without a pre-send to L28, and L30 in the next group."""
    case = make_two_bank_case(GLM_1M_START, staged_topk_layer=layer, groups=LOOP_GROUPS)
    roles = (*ROLES, "full")
    weights = "random" if layer is None else "random, staged real GLM-5.3 top-k"
    _measure_and_report(
        mesh_device,
        device_params,
        case,
        scenario=PRIOR_SCENARIO[GLM_1M_START] if layer is None else f"real_topk_L{layer}_1M",
        weights=dict.fromkeys(roles, weights),
        roles=roles,
    )
