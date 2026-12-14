# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 two-bank DECODER-LAYER perf: the whole layer (attn norm, two-bank attention, FFN norm, MoE, residuals) through
``TtPrefillBlock`` with ``TtGlm54LoopMLA`` as its MLA, on one 5,120-token chunk at several prior-KV depths of the GLM-5.3
real prompt, beside the GLM-5.3 block of the same layer (pass 1) measured in the same process.

Layer tests, the two-bank counterparts of tests/glm54/test_glm54_two_bank_mla_perf.py's MLA tests (same conventions: shared
``measure_host``, ``gate``, 5.3 metric keys, ``PERF_TARGETS_MS`` keyed (case, box, scenario, mode), scenarios
``real_<layer>_<depth>``, gated at 64k and 512k, L58 median and L42 max, the others report only):

* ``test_glm54_two_bank_layer_first_full_and_shared_perf`` (case = one top-k group, layers L and L+1 of the prompt):
  - (7) ``glm_5_4-two_bank_layer_first_full``: the FIRST two-bank layer, pretrained weights of layer L (TTNN cache), the
    captured input of L (decoder_output_layer_{L-1}), the real top-k of L (its pass 1 at setup, ``TwoBankSparseSdpaPerfCase``). Adds
    ``start_chunk`` to the joint list.
  - (5) ``glm_5_4-two_bank_layer_shared``: a two-bank SHARED layer after it, RANDOM weights (GLM-5.3's shared MLA is random
    too), input = the captured input of the full layer before it (no shared layer's input is captured), the same top-k.
* ``test_glm54_two_bank_layer_full_perf`` (case = two groups, layers 1, 2, then L and L+1):
  - (6) ``glm_5_4-two_bank_layer_full``: the full layer L (pretrained, captured input, its pass-1 top-k) as the
    first layer of the SECOND group: no ``start_chunk``, its own joint list, after the first group's two layers.
  - and, from the same setup (one run serves both), the MLA-only measurement of that layer
    (``glm_5_4-two_bank_mla_full``, the item the MLA perf file also runs alone).

Random weights route the MoE differently from the real ones (the router sees a random projection, so tokens spread over the
experts unlike the trained router's), so the shared-layer layer time (5) may not match real MoE time; the pretrained
layers (6, 7) carry the real routing. The MoE is the production one (the MoE block, ``glm54_moe_impl``).

Baseline in the same process: the GLM-5.3 block pass 1 at the same depth (``glm_5_3-block``: the pretrained full layer on the
real prompt, one block forward per earlier chunk filling its caches; ``glm_5_3-no_indexer-block``: a shared block with
the same random weights as (5), reusing the full block's top-k). The two-bank / pass-1 ratios are logged.
"""

import copy
import gc
import os
from pathlib import Path

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_two_bank_mla_perf import _measure_and_report
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import (
    CACHE_LAYERS,
    GATED_SCENARIOS,
    KV_FORMAT,
    SP_AXIS,
    TP_AXIS,
    _flat_chip_order,
    _mesh_params,
    build_two_bank_sparse_sdpa_perf_case,
)
from models.demos.deepseek_v3_d_p.tests.glm54_weights import glm54_moe_impl
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_layer_state_dict, glm_random_moe_weights
from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, band_failure, gate
from models.demos.deepseek_v3_d_p.tests.measure.timing import free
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
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import WINDOW_FORMATS
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache, init_mla_kv_cache
from models.demos.deepseek_v3_d_p.utils.prefill_summary_utils import emit_perf_metrics
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from models.demos.deepseek_v3_d_p.utils.test_utils import read_sharded_rows
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

NUM_LINKS = 2
LAYER_CASE = {role: f"glm_5_4-two_bank_layer_{role}" for role in ("first_full", "shared", "full")}
BASELINE_CASE = {"full": "glm_5_3-block", "shared": "glm_5_3-no_indexer-block"}
# Fastest untraced sample / traced replay (ms), as test_sparse_mla_perf.py's _REAL_TARGETS_MS: per case and layer
# (64k untraced, 64k traced, 512k untraced, 512k traced); mean of two 14 kW host runs (some after bank A went real).
_REAL_TARGETS_MS = {
    LAYER_CASE["first_full"]: {"L58-median": (6.773, 3.485, 7.341, 3.928), "L42-max": (6.992, 3.441, 8.787, 5.365)},
    LAYER_CASE["shared"]: {"L58-median": (3.861, 2.755, 4.912, 3.83), "L42-max": (3.982, 2.851, 4.408, 3.268)},
    LAYER_CASE["full"]: {"L58-median": (4.37, 3.083, 4.946, 3.577), "L42-max": (4.505, 3.04, 6.37, 5.071)},
}
PERF_TARGETS_MS = {
    (case, "Galaxy", f"real_{layer}_{data}", mode): ms
    for case, layers in _REAL_TARGETS_MS.items()
    for layer, row in layers.items()
    for (data, mode), ms in zip([(d, m) for d in REAL_GATED for m in MODES], row)
}
MARGIN_OVERRIDES: dict = {}

_RANDOM_EXPERTS: dict = {}  # one random routed / shared expert set per process (about 19 GB of host RAM)


def weight_cache_path() -> Path:
    root = Path(os.environ.get(GLM53Adapter.ttnn_cache_env) or GLM53Adapter.ttnn_cache_default)
    return root / "glm_5_3_bh_32dev" / "8x4"


def _random_experts():
    if "experts" not in _RANDOM_EXPERTS:
        _, routed, shared = glm_random_moe_weights(
            GLM53Config.EMB_SIZE, GLM53Config.MOE_INTERMEDIATE_SIZE, GLM53Config.NUM_ROUTED_EXPERTS, 4243
        )
        _RANDOM_EXPERTS["experts"] = (routed, shared)
    return _RANDOM_EXPERTS["experts"]


def _block(mesh_device, config, model_cfg, layer, *, kind, capacity, first_layer, layer_num, mla_cls, topology):
    """A decoder block of layer ``layer``: ``pretrained`` (TTNN cache and checkpoint, by the layer's number) or ``random``
    (host weights of the MoE block's synthetic path, one expert set shared by every random layer)."""
    if kind == "pretrained":
        cache = weight_cache_path()
        init_checker(cache)
        state_dict = {}
    else:
        cache = None
        state_dict = glm_random_layer_state_dict(
            config, model_cfg, layer, GLM54_SYNTHETIC_SEED, experts=_random_experts()
        )
    return TtPrefillBlock(
        mesh_device=mesh_device,
        config=config,
        model_cfg=model_cfg,
        state_dict=state_dict,
        layer_idx=layer,
        seq_len=CHUNK_TOKENS,
        dispatch_buffer_capacity_factor=8,
        num_links=NUM_LINKS,
        topology=topology,
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        is_balanced=False,
        gate_fallback_mode=GateComputeMode.DEVICE_FP32,
        weight_cache_path=cache,
        is_chunked=True,
        slot_num=1,
        layer_num=layer_num,
        max_seq_len=capacity,
        routing_use_l1_small_for_semaphores=GLM53Adapter.routing_use_l1_small_for_semaphores,
        sparse_kv_cache_format=WINDOW_FORMATS[KV_FORMAT],
        moe_impl=glm54_moe_impl(),
        first_layer_idx=first_layer,
        mla_cls=mla_cls,
    )


def two_bank_block_factory(kinds: dict):
    """``build_two_bank_sparse_sdpa_perf_case(layer_factory=...)``: the layers in ``kinds`` ({layer: "pretrained" | "random"}) are decoder blocks
    around ``TtGlm54LoopMLA``, the others bare MLAs."""

    def factory(layer, weights, stage):
        if layer not in kinds:
            return TtGlm54LoopMLA(stage.p2, weights, stage.mesh, layer_idx=layer, **stage.common), None
        block = _block(
            stage.mesh,
            stage.p2,
            GLM54Config,
            layer,
            kind=kinds[layer],
            capacity=stage.capacity,
            first_layer=stage.ids[0],
            layer_num=CACHE_LAYERS,
            mla_cls=TtGlm54LoopMLA,
            topology=stage.common["topology"],
        )
        return block.mla, block

    return factory


def _glm53_blocks(mesh_device, device_params, config_only, real_data, prior, depth_x, shared_random: bool):
    """Fastest untraced / traced ms of the GLM-5.3 block pass 1 at ``prior`` on the real prompt: the pretrained full layer
    (``full``; one block forward per earlier chunk fills its KV and index-key caches) and, ``shared_random``, a shared block
    after it with random weights reusing the full block's real top-k (``shared``). A stage of the layer's predecessor full
    layer to its successor, as tests/sparse_mla/perf_cases.py lays the GLM-5.3 layers out."""
    layer = real_data.layer
    config = copy.deepcopy(config_only)
    config.max_seq_len = prior + CHUNK_TOKENS
    first = layer - 4  # the previous full layer
    slot = layer - first
    topology = per_axis_topology(device_params["fabric_config"])
    full = _block(
        mesh_device,
        config,
        GLM53Config,
        layer,
        kind="pretrained",
        capacity=prior + CHUNK_TOKENS,
        first_layer=first,
        layer_num=slot + 2,
        mla_cls=None,
        topology=topology,
    )
    cache = init_mla_kv_cache(
        cache_format=WINDOW_FORMATS[KV_FORMAT],
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=prior + CHUNK_TOKENS,
        mesh_shape=list(mesh_device.shape),
        sp_axis=SP_AXIS,
        num_kvpe_cache_layers=slot + 2,
        num_users=1,
        tp_axis=TP_AXIS,
    )
    index_cache = init_kvpe_cache(
        kvpe_cache_head_dim=config.index_head_dim,
        mesh_device=mesh_device,
        seq_len=prior + CHUNK_TOKENS,
        mesh_shape=list(mesh_device.shape),
        sp_axis=SP_AXIS,
        num_kvpe_cache_layers=2,
        num_users=1,
        dtype=ttnn.bfloat8_b,
        tp_axis=TP_AXIS,
    )
    rope = RotarySetup(config, mesh_device, sp_axis=SP_AXIS, is_balanced=False).get_rope_tensors_indexed(
        prior + CHUNK_TOKENS, CHUNK_TOKENS
    )
    shard_dims = [None, None]
    shard_dims[TP_AXIS], shard_dims[SP_AXIS] = -1, -2
    sp = mesh_device.shape[SP_AXIS]

    def chunk(start):
        h = read_sharded_rows(real_data.captured, real_data.captured.name, start, start + CHUNK_TOKENS)
        h = h.reshape(1, 1, CHUNK_TOKENS, -1)[:, :, _flat_chip_order(sp, start)]
        return ttnn.from_torch(
            h.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
        )

    def run_full(x, start, **kw):
        return full.forward(
            x,
            rope,
            cache,
            cache_layer_idx=slot,
            cache_user_id=0,
            actual_start=start,
            actual_end=start + CHUNK_TOKENS,
            index_kv_cache=index_cache,
            **kw,
        )

    for start in range(0, prior, CHUNK_TOKENS):
        x = chunk(start)
        free(run_full(x, start)[0])
        free(x)
    x = chunk(prior)
    result = {}
    untraced, traced, _ = measure_host(
        mesh_device,
        lambda: run_full(x, prior)[0],
        attach=full.mla.set_trace_controller,
        detach=lambda: full.mla.set_trace_controller(None),
    )
    result["full"] = {"untraced": min(untraced), "traced": min(traced)}
    if shared_random:
        out, _, indices = run_full(x, prior, return_indexer_indices=True)
        free(out)
        shared = _block(
            mesh_device,
            config,
            GLM53Config,
            layer + 1,
            kind="random",
            capacity=prior + CHUNK_TOKENS,
            first_layer=first,
            layer_num=slot + 2,
            mla_cls=None,
            topology=topology,
        )

        def run_shared():
            return shared.forward(
                x,
                rope,
                cache,
                cache_layer_idx=slot + 1,
                cache_user_id=0,
                actual_start=prior,
                actual_end=prior + CHUNK_TOKENS,
                indexer_indices=indices,
            )[0]

        untraced, traced, _ = measure_host(
            mesh_device,
            run_shared,
            attach=shared.mla.set_trace_controller,
            detach=lambda: shared.mla.set_trace_controller(None),
        )
        result["shared"] = {"untraced": min(untraced), "traced": min(traced)}
        free(indices)
        del shared
    free([x, cache.storage, index_cache])
    del full
    gc.collect()
    return result


def _report_layer_roles(
    request, mesh_device, device_params, variant, stage, *, roles, scenario, prior, baseline, weights, distinct
):
    """Time each role's decoder layer (``role_steps(role, "layer")``) untraced and traced, gate (report only) and emit the
    metrics; the baseline pair says which GLM-5.3 block each role is compared with."""
    gated = scenario in GATED_SCENARIOS
    pair = {"first_full": "full", "full": "full", "shared": "shared"}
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
            p1_ms = baseline[pair[role]][mode]
            print(
                f"{label} {mode}: {measured_ms:.3f} ms; {BASELINE_CASE[pair[role]]} pass 1 {p1_ms:.3f} ms; "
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
                    "topk_profile": stage.profile,
                    "distinct_historical_rows_chip0": distinct,
                    "samples_ms": samples,
                    "measured_ms": measured_ms,
                    "target_ms": target,
                    "margin_pct": margin * 100.0,
                    "within_band": target is not None and band_failure(mode, measured_ms, target, margin) is None,
                    "gated": gated,
                    "trace_pcc": pcc,
                    "pass1_layer": BASELINE_CASE[pair[role]],
                    "pass1_ms": p1_ms,
                    "two_bank_over_pass1": measured_ms / p1_ms,
                },
            )
        try:
            gate(label, results, trace_pcc=pcc)
        except Exception as e:  # noqa: BLE001 - report every role first
            failures.append(str(e))
    assert not failures, failures


def _setup(request, mesh_device, layer, data):
    real_data = real_data_for("glm_5_3", layer)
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
@pytest.mark.parametrize("mesh_device, device_params, variant", _mesh_params(), indirect=True)
@pytest.mark.parametrize("data", list(REAL_DATA_CASES))
@pytest.mark.parametrize("layer", list(REAL_DATA_LAYERS))
def test_glm54_two_bank_layer_first_full_and_shared_perf(
    request, mesh_device, device_params, variant, config_only, layer, data
):
    """(7) the first two-bank layer (pretrained) and (5) a two-bank shared layer (random weights) after it, as decoder
    layers; module docstring."""
    real_data = _setup(request, mesh_device, layer, data)
    prior = REAL_DATA_CASES[data]
    stage = build_two_bank_sparse_sdpa_perf_case(
        mesh_device,
        prior,
        real_data=real_data,
        layer_ids=(real_data.layer, real_data.layer + 1),
        layer_factory=two_bank_block_factory({real_data.layer: "pretrained", real_data.layer + 1: "random"}),
        raw_input=True,
    )
    distinct = stage.distinct_rows_chip0()
    print(f"real_{layer}_{data}: top-k {stage.topk_rows}, distinct rows on chip 0: {distinct}")
    baseline = _glm53_blocks(mesh_device, device_params, config_only, real_data, prior, data, shared_random=True)
    _report_layer_roles(
        request,
        mesh_device,
        device_params,
        variant,
        stage,
        roles=("first_full", "shared"),
        scenario=f"real_{layer}_{data}",
        prior=prior,
        baseline=baseline,
        weights={"first_full": "pretrained", "shared": "random (MoE routes unlike the trained router)"},
        distinct=distinct,
    )
    stage.free()


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(5400)
@pytest.mark.parametrize("mesh_device, device_params, variant", _mesh_params(), indirect=True)
@pytest.mark.parametrize("data", list(REAL_DATA_CASES))
@pytest.mark.parametrize("layer", list(REAL_DATA_LAYERS))
def test_glm54_two_bank_layer_full_perf(request, mesh_device, device_params, variant, config_only, layer, data):
    """(6) the full layer that is not the first of the loop, as a decoder layer (pretrained), and from the same setup its MLA
    alone; module docstring. The first group runs the L58 top-k, the second group's full layer is ``layer``."""
    real_data = _setup(request, mesh_device, layer, data)
    first_data = real_data_for("glm_5_3", "L58-median")
    prior = REAL_DATA_CASES[data]
    stage = build_two_bank_sparse_sdpa_perf_case(
        mesh_device,
        prior,
        real_data=first_data,
        second_real_data=real_data,
        layer_ids=(1, 2, real_data.layer, real_data.layer + 1),
        layer_factory=two_bank_block_factory({real_data.layer: "pretrained"}),
        raw_input=True,
    )
    scenario = f"real_{layer}_{data}"
    _measure_and_report(
        request,
        mesh_device,
        device_params,
        variant,
        config_only,
        stage,
        prior=prior,
        scenario=scenario,
        weights={"full": "pretrained"},
        real_data=real_data,
        roles=("full",),
        free_stage=False,
    )
    distinct = stage.distinct_rows_chip0()
    baseline = _glm53_blocks(mesh_device, device_params, config_only, real_data, prior, data, shared_random=False)
    _report_layer_roles(
        request,
        mesh_device,
        device_params,
        variant,
        stage,
        roles=("full",),
        scenario=scenario,
        prior=prior,
        baseline=baseline,
        weights={"full": "pretrained"},
        distinct=distinct,
    )
    stage.free()
