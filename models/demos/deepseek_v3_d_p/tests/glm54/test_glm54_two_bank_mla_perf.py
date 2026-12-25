# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time one GLM-5.4 pass-2 MLA Block on a 5,120-token chunk (8x4 Galaxy, scaled FP8).

Every pass-2 layer skips the indexer. The first layer of each group (first_full or full)
combines its pass-1 top-k set with the window. Only first_full starts the chunk.
Shared roles reuse the list and incoming prefix. Group leaders and shared_presend
overlap attention with sending the next layer its prefix.
The boundary role prepares the next window without sending a prefix. The last role only saves.
The shared_presend and boundary timings are informational until calibrated.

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
# Scheduled roles on a 14 kW Blackhole Galaxy (8x4), with saved KV reset outside timing.
# Each row lists (untraced, traced) in ms for 64k and 512k.
# Synthetic rows use warm and long instead.
# Traced first_full and full targets use local medians of three batches with Q/KV overlap.
_TARGETS_MS = {
    "Galaxy": {
        CASE["first_full"]: (1.831, 1.392, 1.910, 1.454),
        CASE["shared_last"]: (1.441, 1.086, 1.453, 1.048),
    },
}
# Shared layers use the base branch targets, including Blaze 51620258669 for traced shared_last at 512k.
# L42 at 512k has historically varied by 10.7% for untraced shared_last.
_REAL_TARGETS_MS = {
    CASE["first_full"]: {"L58-median": (1.922, 1.466, 2.302, 1.857), "L42-max": (2.073, 1.625, 3.586, 3.159)},
    CASE["shared_last"]: {"L58-median": (1.413, 1.061, 1.439, 1.005), "L42-max": (1.433, 1.071, None, 1.082)},
    CASE["full"]: {"L58-median": (1.871, 1.415, 2.249, 1.827), "L42-max": (1.995, 1.570, 3.558, 3.105)},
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
    """Median device times in microseconds for restore, active KV write and paired save/restore."""

    prepare, step = case.role_steps("first_full")

    def run():
        for _ in range(iters):
            prepare()
            free(step())

    _, per_program = profile_realtime_program_merged(mesh_device, run)
    writes = [
        e["duration_ns"]
        for e in per_program.values()
        if any("update_padded_kv_cache" in s.replace("\\", "/") for s in e["kernel_sources"])
    ]
    transfers = [
        e["duration_ns"]
        for e in per_program.values()
        if any("transfer_sliding_window_kv_cache" in s for s in e["kernel_sources"])
    ]
    # At nonzero starts the untimed saved KV reset is also a padded write.
    if case.prior:
        assert len(writes) == 2 * iters
        writes = writes[1::2]
    assert len(writes) == iters and len(transfers) == 2 * iters
    return tuple(statistics.median(x) / 1e3 for x in (transfers[::2], writes, transfers[1::2]))


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.parametrize("prior", PRIOR_KV, ids=[f"prior{p}" for p in PRIOR_KV])
def test_glm54_two_bank_mla_perf(request, mesh_device, device_params, make_two_bank_case, prior):
    require_high_power(f"GLM-5.4 two-bank perf at prior KV {prior}")
    require_realtime_profiler("the window update device times")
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
    """Measure each attention role and report window update times."""
    storage = case.cache.storage
    groups = {role: case.timed_group if role == "full" else 0 for role in roles}
    distinct = {group: case.distinct_rows_chip0(group) for group in set(groups.values())}
    print(
        f"{scenario}: cache slot {case.capacity} positions, {case.cache_layers} layers, storage per chip "
        f"{int(np.prod(ttnn.get_device_tensors(storage)[0].shape)) / 2**20:.1f} MiB per chip (fp8 bytes, all layers), "
        f"top-k {case.topk_rows}, profile {case.profile}, distinct rows on chip 0 by group: {distinct}"
    )
    measured = measure_roles(case, roles)
    restore, writer, save = _window_program_us(mesh_device, case)
    print(f"Window device us, {scenario}, restore {restore:.1f}, writer {writer:.1f}, save_restore {save:.1f}")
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
    """Time the first full and all shared roles on captured inputs."""
    real_data = real_data_for(CAPTURE_MODEL, layer)
    if reason := real_data.missing():
        pytest.fail(reason) if CI_RUN else pytest.skip(reason)
    require_high_power(f"GLM-5.4 two-bank real-data perf, {layer} {data}")
    require_realtime_profiler("the window update device times")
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
    require_realtime_profiler("the window update device times")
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
    require_realtime_profiler("the window update device times")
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
