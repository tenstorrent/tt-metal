# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time one GLM-5.4 pass-2 TransformerBlock on a 5,120-token chunk.

Full TransformerBlocks use GLM-5.3 weights, captured inputs and pass-1 top-k.
The shared and boundary roles use the same synthetic block for a given capture.
Boundary attention consumes the other group's indices and sends bank A to the measured
leader. Its attention output can still change MoE routing, so compare MLA timings to
isolate dispatch costs.

Run locally on a high-power 8x4 Galaxy with the GLM-5.3 checkpoint, prefill
weight cache and prompt captures mounted. For example, from the repo root

    MESH_DEVICE=TG python3 -m pytest models/demos/deepseek_v3_d_p/tests/glm54/test_glm54_two_bank_transformer_block_perf.py -s

All five roles have timing targets at 64k and 512k for L58 (median) and L42 (max).
Use the median of three batches per mode at those depths to limit the effect of host jitter.
Other depths run once.
"""

import functools
import os
from pathlib import Path

import pytest

from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_roles import measure_roles, report_roles
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import (
    BOUNDARY_ROLES,
    CAPTURE_MODEL,
    FIRST_ROLES,
    KV_FORMAT,
    ROLES,
    SHARED_ROLES,
    SP_AXIS,
    TP_AXIS,
    boundary_groups,
    two_bank_mesh_params,
)
from models.demos.deepseek_v3_d_p.tests.glm54_weights import glm54_moe_impl
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_layer_state_dict, glm_random_moe_weights
from models.demos.deepseek_v3_d_p.tests.measure.gate import MODES
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import (
    BOX,
    CHUNK_TOKENS,
    CI_RUN,
    REAL_DATA_CASES,
    REAL_DATA_LAYERS,
    REAL_GATED,
    real_data_for,
)
from models.demos.deepseek_v3_d_p.tt.glm54.mla import TtGlm54LoopMLA
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import WINDOW_FORMATS
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

NUM_LINKS = 2
CASE = {role: f"glm_5_4-two_bank_transformer_block_{role}" for role in ROLES}
# Local medians of three timing batches on a 14 kW Blackhole Galaxy (8x4).
# Each row lists (untraced, traced) in ms at 64k and 512k. For boundary, the label names the receiving group.
# L58 traced at 512k has two repeatable timings for each leader. Center on the observed
# three-batch median ranges (first_full 2.671–2.802 ms, full 2.597–2.740 ms).
# L42 first_full untraced uses the median of five batches, including one slow batch at 4.697 ms.
_REAL_TARGETS_MS = {
    CASE["first_full"]: {"L58-median": (3.286, 2.530, 3.428, 2.737), "L42-max": (3.177, 2.393, 4.344, 3.587)},
    CASE["shared_presend"]: {"L58-median": (3.209, 2.552, 4.378, 3.686), "L42-max": (3.374, 2.639, 4.365, 3.675)},
    CASE["shared_last"]: {"L58-median": (3.095, 2.488, 4.048, 3.463), "L42-max": (3.129, 2.535, 3.513, 2.922)},
    CASE["boundary"]: {"L58-median": (3.091, 2.421, 4.475, 3.765), "L42-max": (3.363, 2.680, 4.341, 3.635)},
    CASE["full"]: {"L58-median": (3.159, 2.454, 3.351, 2.669), "L42-max": (3.053, 2.333, 4.190, 3.518)},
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


def _transformer_block(case, layer, kind):
    """Load a pretrained TransformerBlock by layer ID or reuse synthetic experts."""
    if kind == "pretrained":
        cache = weight_cache_path()
        init_checker(cache)
        state_dict = {}
    else:
        cache = None
        # Give the boundary and same-group senders identical router and attention weights.
        follower = case.groups[case.timed_group][1]
        state_dict = glm_random_layer_state_dict(
            case.p2, GLM54Config, follower, GLM54_SYNTHETIC_SEED, experts=_random_experts()
        )
    return TtPrefillBlock(
        mesh_device=case.mesh,
        config=case.p2,
        # The pretrained router and shared experts must match the GLM-5.3 expert cache.
        model_cfg=GLM53Config if kind == "pretrained" else GLM54Config,
        state_dict=state_dict,
        layer_idx=layer,
        seq_len=CHUNK_TOKENS,
        dispatch_buffer_capacity_factor=8,
        num_links=NUM_LINKS,
        topology=case.common["topology"],
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        is_balanced=False,
        gate_fallback_mode=GateComputeMode.DEVICE_FP32,
        weight_cache_path=cache,
        is_chunked=True,
        slot_num=1,
        layer_num=case.cache_layers,
        max_seq_len=case.capacity,
        routing_use_l1_small_for_semaphores=GLM54Adapter.routing_use_l1_small_for_semaphores,
        sparse_kv_cache_format=WINDOW_FORMATS[KV_FORMAT],
        moe_impl=glm54_moe_impl(),
        first_layer_idx=case.ids[0],
        mla_cls=functools.partial(TtGlm54LoopMLA, get_sliding_window_cache=case.get_sliding_window_cache),
    )


def transformer_block_factory(kinds: dict):
    """Build TransformerBlocks for the layers in ``kinds`` and bare attention modules for the rest."""

    def factory(layer, weights, case):
        if layer not in kinds:
            return (
                TtGlm54LoopMLA(
                    case.p2,
                    weights,
                    case.mesh,
                    layer_idx=layer,
                    get_sliding_window_cache=case.get_sliding_window_cache,
                    **case.common,
                ),
                None,
            )
        transformer_block = _transformer_block(case, layer, kinds[layer])
        return transformer_block.mla, transformer_block

    return factory


def _report_transformer_block_roles(device_params, case, *, roles, layer, data, weights):
    """Time each decoder role and check its targets."""
    scenario = f"real_{layer}_{data}"
    distinct = case.distinct_rows_chip0(roles)
    print(f"{scenario}: top-k {case.topk_rows}, distinct rows on chip 0: {distinct}")
    batches = 3 if data in REAL_GATED else 1
    measured = measure_roles(case, roles, transformer_block=True, batches=batches)
    report_roles(
        measured,
        names=CASE,
        box=BOX.name,
        scenario=scenario,
        targets=PERF_TARGETS_MS,
        margins=MARGIN_OVERRIDES,
        metadata={**case.timing_metadata(device_params), "timing_batches": batches},
        weights=weights,
        distinct_rows=distinct,
    )


def _setup(request, layer, data):
    real_data = real_data_for(CAPTURE_MODEL, layer)
    if reason := real_data.missing():
        pytest.fail(reason) if CI_RUN else pytest.skip(reason)
    if not weight_cache_path().exists():
        reason = f"GLM-5.3 TTNN cache {weight_cache_path()} not found"
        pytest.fail(reason) if CI_RUN else pytest.skip(reason)
    require_high_power(f"GLM-5.4 two-bank TransformerBlock perf, {layer} {data}")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"two-bank TransformerBlock perf host: {clock.status}")
    return real_data


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(5400)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.parametrize("data", list(REAL_DATA_CASES))
@pytest.mark.parametrize("layer", list(REAL_DATA_LAYERS))
def test_glm54_two_bank_transformer_block_first_full_and_shared_perf(
    request, mesh_device, device_params, make_two_bank_case, layer, data
):
    """Time the first full TransformerBlock and its shared successor with and without a pre-send."""
    real_data = _setup(request, layer, data)
    prior = REAL_DATA_CASES[data]
    case = make_two_bank_case(
        prior,
        real_data=real_data,
        groups=((real_data.layer, real_data.layer + 1, real_data.layer + 2),),
        module_factory=transformer_block_factory({real_data.layer: "pretrained", real_data.layer + 1: "random"}),
        raw_input=True,
    )
    _report_transformer_block_roles(
        device_params,
        case,
        roles=FIRST_ROLES,
        layer=layer,
        data=data,
        weights={
            "first_full": "pretrained",
            **dict.fromkeys(SHARED_ROLES, "random (MoE routes unlike the trained router)"),
        },
    )


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(5400)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.parametrize("data", list(REAL_DATA_CASES))
@pytest.mark.parametrize("layer", list(REAL_DATA_LAYERS))
def test_glm54_two_bank_transformer_block_full_perf(
    request, mesh_device, device_params, make_two_bank_case, layer, data
):
    """Time the cross-group sender and the next group leader."""
    real_data = _setup(request, layer, data)
    case = make_two_bank_case(
        REAL_DATA_CASES[data],
        **boundary_groups(real_data),
        module_factory=transformer_block_factory({real_data.layer - 1: "random", real_data.layer: "pretrained"}),
        raw_input=True,
    )
    _report_transformer_block_roles(
        device_params,
        case,
        roles=BOUNDARY_ROLES,
        layer=layer,
        data=data,
        weights={"boundary": "random with previous group top-k", "full": "pretrained"},
    )
