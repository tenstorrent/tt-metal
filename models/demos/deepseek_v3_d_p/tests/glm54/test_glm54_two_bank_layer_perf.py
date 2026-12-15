# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time one GLM-5.4 pass-2 decoder block on a 5,120-token chunk.

Full layers use GLM-5.3 weights, captured inputs and pass-1 top-k. The shared layer
reuses the full layer's input and indices. Its random weights can change MoE routing,
so its timing may differ from a trained model.

Run locally on a high-power 8x4 Galaxy with the GLM-5.3 checkpoint, prefill
weight cache and prompt captures mounted. For example, from the repo root

    MESH_DEVICE=TG python3 -m pytest models/demos/deepseek_v3_d_p/tests/glm54/test_glm54_two_bank_layer_perf.py -s

Both L58 (median) and L42 (max) have timing targets at 64k and 512k for
first_full, shared_last and full. Report shared_presend until calibrated.
"""

import os
from pathlib import Path

import pytest

from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_two_bank_mla_perf import _measure_and_report
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import (
    CACHE_LAYERS,
    CAPTURE_MODEL,
    KV_FORMAT,
    ROLES,
    SHARED_ROLES,
    SP_AXIS,
    TP_AXIS,
    _mesh_params,
    build_two_bank_sparse_sdpa_perf_case,
)
from models.demos.deepseek_v3_d_p.tests.glm54_weights import glm54_moe_impl
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_layer_state_dict, glm_random_moe_weights
from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, band_failure, gate
from models.demos.deepseek_v3_d_p.tests.measure.trace import measure_host
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import (
    BOX,
    CHUNK_TOKENS,
    REAL_DATA_CASES,
    REAL_DATA_LAYERS,
    real_data_for,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.test_sparse_mla_perf import CI_RUN, MODES, REAL_GATED
from models.demos.deepseek_v3_d_p.tt.glm54.mla import TtGlm54LoopMLA
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import WINDOW_FORMATS
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker
from models.demos.deepseek_v3_d_p.utils.prefill_summary_utils import emit_perf_metrics
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

NUM_LINKS = 2
LAYER_CASE = {role: f"glm_5_4-two_bank_layer_{role}" for role in (*ROLES, "full")}
# Mean ms over two 14 kW runs, except three for shared_last L58 512k untraced.
# Order: 64k untraced, 64k traced, 512k untraced, 512k traced.
# Only some targets were measured after switching bank A to captured data.
_REAL_TARGETS_MS = {
    LAYER_CASE["first_full"]: {"L58-median": (6.773, 3.485, 7.341, 3.928), "L42-max": (6.992, 3.441, 8.787, 5.365)},
    LAYER_CASE["shared_last"]: {"L58-median": (3.861, 2.755, 5.115, 3.83), "L42-max": (3.982, 2.851, 4.408, 3.268)},
    LAYER_CASE["full"]: {"L58-median": (4.37, 3.083, 4.946, 3.577), "L42-max": (4.505, 3.04, 6.37, 5.071)},
}
PERF_TARGETS_MS = {
    (case, "Galaxy", f"real_{layer}_{data}", mode): ms
    for case, layers in _REAL_TARGETS_MS.items()
    for layer, row in layers.items()
    for (data, mode), ms in zip([(d, m) for d in REAL_GATED for m in MODES], row)
}
MARGIN_OVERRIDES: dict = {}

_RANDOM_EXPERTS: dict = {}  # Reuse ~19 GB of expert weights per process.


def weight_cache_path() -> Path:
    root = Path(os.environ.get(GLM54Adapter.ttnn_cache_env) or GLM54Adapter.ttnn_cache_default)
    return root / f"{GLM54Adapter.weight_cache_model}_bh_32dev" / "8x4"


def _random_experts():
    if "experts" not in _RANDOM_EXPERTS:
        _, routed, shared = glm_random_moe_weights(
            GLM54Config.EMB_SIZE, GLM54Config.MOE_INTERMEDIATE_SIZE, GLM54Config.NUM_ROUTED_EXPERTS, 4243
        )
        _RANDOM_EXPERTS["experts"] = (routed, shared)
    return _RANDOM_EXPERTS["experts"]


def _block(stage, layer, kind):
    """Load a pretrained block by layer ID or reuse one random expert set across synthetic blocks."""
    if kind == "pretrained":
        cache = weight_cache_path()
        init_checker(cache)
        state_dict = {}
    else:
        cache = None
        state_dict = glm_random_layer_state_dict(
            stage.p2, GLM54Config, layer, GLM54_SYNTHETIC_SEED, experts=_random_experts()
        )
    return TtPrefillBlock(
        mesh_device=stage.mesh,
        config=stage.p2,
        model_cfg=GLM54Config,
        state_dict=state_dict,
        layer_idx=layer,
        seq_len=CHUNK_TOKENS,
        dispatch_buffer_capacity_factor=8,
        num_links=NUM_LINKS,
        topology=stage.common["topology"],
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        is_balanced=False,
        gate_fallback_mode=GateComputeMode.DEVICE_FP32,
        weight_cache_path=cache,
        is_chunked=True,
        slot_num=1,
        layer_num=CACHE_LAYERS,
        max_seq_len=stage.capacity,
        routing_use_l1_small_for_semaphores=GLM54Adapter.routing_use_l1_small_for_semaphores,
        sparse_kv_cache_format=WINDOW_FORMATS[KV_FORMAT],
        moe_impl=glm54_moe_impl(),
        first_layer_idx=stage.ids[0],
        mla_cls=TtGlm54LoopMLA,
    )


def two_bank_block_factory(kinds: dict):
    """Build decoder blocks for the layers in ``kinds`` and bare attention modules for the rest."""

    def factory(layer, weights, stage):
        if layer not in kinds:
            return TtGlm54LoopMLA(stage.p2, weights, stage.mesh, layer_idx=layer, **stage.common), None
        block = _block(stage, layer, kinds[layer])
        return block.mla, block

    return factory


def _report_layer_roles(mesh_device, device_params, stage, *, roles, scenario, prior, weights, distinct):
    """Time each decoder role and check its targets."""
    failures = []
    for role in roles:
        step = stage.role_steps(role, "layer")
        untraced, traced, pcc = measure_host(mesh_device, step, attach=stage.attach, detach=stage.detach)
        case = LAYER_CASE[role]
        label = f"{case} two-bank {BOX.name} {scenario}"
        results = {}
        for mode, samples in zip(MODES, (untraced, traced)):
            measured_ms, target = min(samples), PERF_TARGETS_MS.get((case, BOX.name, scenario, mode))
            margin = MARGIN_OVERRIDES.get((case, BOX.name, scenario, mode), MARGIN[mode])
            results[mode] = (samples, measured_ms, target, margin)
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
                    "fabric_payload_bytes": model_fabric_payload("glm_5_4"),
                    "kv_cache_format": KV_FORMAT,
                    "weights": weights[role],
                    "topk_profile": stage.profile,
                    "distinct_historical_rows_chip0": distinct,
                    "samples_ms": samples,
                    "measured_ms": measured_ms,
                    "target_ms": target,
                    "margin_pct": margin * 100.0,
                    "within_band": target is not None and band_failure(mode, measured_ms, target, margin) is None,
                    "gated": target is not None,
                    "trace_pcc": pcc,
                },
            )
        try:
            gate(label, results, trace_pcc=pcc)
        except Exception as e:  # noqa: BLE001 - report every role first
            failures.append(str(e))
    assert not failures, failures


def _setup(request, mesh_device, layer, data):
    real_data = real_data_for(CAPTURE_MODEL, layer)
    if reason := real_data.missing():
        pytest.fail(reason) if CI_RUN else pytest.skip(reason)
    if not weight_cache_path().exists():
        reason = f"GLM-5.3 TTNN cache {weight_cache_path()} not found"
        pytest.fail(reason) if CI_RUN else pytest.skip(reason)
    require_high_power(f"GLM-5.4 two-bank layer perf, {layer} {data}")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"two-bank layer perf host: {clock.status}")
    return real_data


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(5400)
@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.parametrize("data", list(REAL_DATA_CASES))
@pytest.mark.parametrize("layer", list(REAL_DATA_LAYERS))
def test_glm54_two_bank_layer_first_full_and_shared_perf(request, mesh_device, device_params, layer, data):
    """Time the first full block and its shared successor with and without a pre-send."""
    real_data = _setup(request, mesh_device, layer, data)
    prior = REAL_DATA_CASES[data]
    stage = build_two_bank_sparse_sdpa_perf_case(
        mesh_device,
        prior,
        real_data=real_data,
        groups=((real_data.layer, real_data.layer + 1, real_data.layer + 2),),
        layer_factory=two_bank_block_factory({real_data.layer: "pretrained", real_data.layer + 1: "random"}),
        raw_input=True,
    )
    distinct = stage.distinct_rows_chip0()
    print(f"real_{layer}_{data}: top-k {stage.topk_rows}, distinct rows on chip 0: {distinct}")
    _report_layer_roles(
        mesh_device,
        device_params,
        stage,
        roles=ROLES,
        scenario=f"real_{layer}_{data}",
        prior=prior,
        weights={
            "first_full": "pretrained",
            **dict.fromkeys(SHARED_ROLES, "random (MoE routes unlike the trained router)"),
        },
        distinct=distinct,
    )
    stage.free()


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(5400)
@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.parametrize("data", list(REAL_DATA_CASES))
@pytest.mark.parametrize("layer", list(REAL_DATA_LAYERS))
def test_glm54_two_bank_layer_full_perf(request, mesh_device, device_params, layer, data):
    """Run the L58 group during setup, then time the next full block and its MLA separately."""
    real_data = _setup(request, mesh_device, layer, data)
    first_data = real_data_for(CAPTURE_MODEL, "L58-median")
    prior = REAL_DATA_CASES[data]
    stage = build_two_bank_sparse_sdpa_perf_case(
        mesh_device,
        prior,
        real_data=first_data,
        second_real_data=real_data,
        groups=((1, 2), (real_data.layer, real_data.layer + 1)),
        layer_factory=two_bank_block_factory({real_data.layer: "pretrained"}),
        raw_input=True,
    )
    scenario = f"real_{layer}_{data}"
    _measure_and_report(
        mesh_device,
        device_params,
        stage,
        prior=prior,
        scenario=scenario,
        weights={"full": "pretrained"},
        roles=("full",),
        free_stage=False,
    )
    distinct = stage.distinct_rows_chip0()
    _report_layer_roles(
        mesh_device,
        device_params,
        stage,
        roles=("full",),
        scenario=scenario,
        prior=prior,
        weights={"full": "pretrained"},
        distinct=distinct,
    )
    stage.free()
