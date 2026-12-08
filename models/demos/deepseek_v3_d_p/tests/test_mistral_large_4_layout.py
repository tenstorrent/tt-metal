# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of Mistral Large 4's stage layout (no device, no weights): 4x4 tray-half stages, [LINE, RING], SP on
the line (axis 0) and TP on the ring, two a Galaxy. One manifest (mistral_large_4_4x4.json) serves both layouts; the
mesh-graph descriptor the run is launched on sets the stage count, and compute_layer_split the layers:

* SC4 (ci/sc4_4x4_sp1_mgd.textproto): 8 stages of 9 layers;
* one Galaxy (pipeline_prefill_intragalaxy_2x4x4_sp1_mgd.textproto): 2 stages of 36 layers.

Each stage must bind (MistralLarge4Adapter.check_binding), DRAM capacity included (mistral_large_4_capacity.py). The
expected splits, stage roles and user counts are written out by hand.
"""

import json
import re
from pathlib import Path

import pytest

from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.common.prefill.runners.runner_utils import compute_layer_split
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.mla import kv_sharing
from models.demos.deepseek_v3_d_p.tt.runners.adapters import mistral_large_4
from models.demos.deepseek_v3_d_p.tt.runners.mistral_large_4_capacity import (
    KV_A_PROJ_BF16_EXTRA_BYTES_PER_CHIP,
    DramBanks,
    layer_kind,
    stage_dram,
)
from models.demos.deepseek_v3_d_p.utils.assemble_pipeline_binding import mgd_mesh_count
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

MANIFEST = Path(mistral_large_4.__file__).parents[1] / "manifests" / "mistral_large_4_4x4.json"
TOPOLOGY = Path(__file__).parents[2] / "common" / "prefill" / "runners" / "topology_configuration"
SC4_MGD = TOPOLOGY / "ci" / "sc4_4x4_sp1_mgd.textproto"
ONE_GALAXY_MGD = TOPOLOGY / "pipeline_prefill_intragalaxy_2x4x4_sp1_mgd.textproto"

NUM_LAYERS = 72
WINDOW_1M = 1_064_960  # the manifest's window
# A Blackhole chip's DRAM as the runner's mesh (256 MiB trace region) reports it (I4, capacity-moe-forward-*.json).
BLACKHOLE_DRAM = DramBanks(8, 4_238_786_944)
ML4 = mistral_large_4_hf_config()
CONSUMERS = [39, 43, 47, 51, 55, 59, 63, 67, 71]


def _manifest_env() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["env"]


def _params(first: int, count: int, **overrides) -> PrefillRunParams:
    """A stage as the runner builds it from the manifest (runner defaults for the rest)."""
    env = _manifest_env()
    sp_axis = int(env["PREFILL_SP_AXIS"])
    fields = dict(
        mesh_shape=(int(env["PREFILL_SP"]), int(env["PREFILL_TP"])),
        num_layers=count,
        first_layer_idx=first,
        is_first_rank=first == 0,
        is_last_rank=first + count == NUM_LAYERS,
        max_seq_len=int(env["PREFILL_MAX_SEQ_LEN"]),
        chunk_size=int(env["PREFILL_CHUNK_SIZE"]),
        num_users=int(env["PREFILL_NUM_USERS"]),
        capacity_factor=8,
        num_links=2,
        gate_mode_name="GPT_DEVICE",
        kv_only_last_layer=first + count == NUM_LAYERS,
        weight_cache_path=None,
        sp_axis=sp_axis,
        tp_axis=1 - sp_axis,
        tp_shard_kv=env["PREFILL_TP_SHARD_KV"] == "1",
        use_trace=env["PREFILL_USE_TRACE"] == "1",
    )
    fields.update(overrides)
    return PrefillRunParams(**fields)


def _device_topologies(mgd: Path) -> list:
    """(dims, dim_types) of every mesh descriptor of a mesh-graph descriptor."""
    found = re.findall(
        r"device_topology\s*\{\s*dims:\s*\[([^\]]*)\]\s*dim_types:\s*\[([^\]]*)\]", mgd.read_text(encoding="utf-8")
    )
    return [
        (tuple(int(d) for d in dims.split(",")), tuple(t.strip() for t in types.split(","))) for dims, types in found
    ]


def _split(num_stages: int, monkeypatch) -> list:
    monkeypatch.delenv("PREFILL_PP_LAYER_COUNTS", raising=False)
    return compute_layer_split(
        NUM_LAYERS, num_stages, get_adapter("mistral_large_4").layer_split_boundaries(NUM_LAYERS)
    )


# ---------------------------------------------------------------------------------------------------------------------
# Placement: descriptor -> stages -> layers
# ---------------------------------------------------------------------------------------------------------------------
def test_the_manifest_names_the_one_stage_layout_the_adapter_runs():
    env = _manifest_env()
    assert type(get_adapter(env["PREFILL_MODEL"])) is mistral_large_4.MistralLarge4Adapter
    sp_axis = int(env["PREFILL_SP_AXIS"])
    assert sp_axis == mistral_large_4.STAGE_SP_AXIS == 0
    assert (int(env["PREFILL_SP"]), int(env["PREFILL_TP"])) == mistral_large_4.STAGE_MESH_SHAPE == (4, 4)


LAYOUTS = [
    pytest.param(
        SC4_MGD,
        [(0, 9), (9, 9), (18, 9), (27, 9), (36, 9), (45, 9), (54, 9), (63, 9)],
        # Stages starting on a shared-indexer layer take the previous stage's top-k indices.
        [18, 45, 54],
        # (takes the layer-35 KV record, hands it on): 27-35 ends on the source; 36-44 .. 63-71 hold consumers.
        [(False, False)] * 3 + [(False, True), (True, True), (True, True), (True, True), (True, False)],
        id="sc4-8x9",
    ),
    pytest.param(
        ONE_GALAXY_MGD,
        [(0, 36), (36, 36)],
        [],
        [(False, True), (True, False)],
        id="one-galaxy-2x36",
    ),
]


@pytest.mark.parametrize("mgd, split, index_takers, kv_roles", LAYOUTS)
def test_a_descriptor_places_its_stages_and_each_binds(monkeypatch, mgd, split, index_takers, kv_roles):
    env = _manifest_env()
    tp_axis = 1 - int(env["PREFILL_SP_AXIS"])
    # Every stage is a 4x4 tray half whose ring carries TP.
    topologies = _device_topologies(mgd)
    assert topologies and all(dims == (4, 4) and types == ("LINE", "RING") for dims, types in topologies)
    assert topologies[0][1][tp_axis] == "RING"
    num_stages = mgd_mesh_count(mgd)

    assert _split(num_stages, monkeypatch) == split
    assert [l for first, count in split for l in range(first, first + count)] == list(range(NUM_LAYERS))
    adapter = get_adapter("mistral_large_4")
    for first, count in split:
        adapter.check_binding(_params(first, count), BLACKHOLE_DRAM)

    indexer_types = MistralLarge4Config.indexer_types()
    assert [first for first, _ in split if indexer_types[first] == "shared"] == index_takers
    assert adapter.passes_indexer_indices
    roles = [
        (kv_sharing.receives_kv_record(ML4, first), kv_sharing.forwards_kv_record(ML4, first, count))
        for first, count in split
    ]
    assert roles == kv_roles


def test_every_stage_of_every_split_gets_the_kv_record_its_consumers_need():
    """Stage roles depend only on a stage's own range, so checking every possible stage checks every split: a stage
    holding a consumer whose source lies on an earlier stage takes the record, a stage the record must cross takes and
    hands it on, and a stage hands it on exactly when the stage after it takes it."""
    sources = ML4.kv_source_layers
    for first in range(NUM_LAYERS):
        for count in range(1, NUM_LAYERS - first + 1):
            end = first + count
            takes = kv_sharing.receives_kv_record(ML4, first)
            hands_on = kv_sharing.forwards_kv_record(ML4, first, count)
            needs = any(sources[l] < first for l in range(first, end))
            later_needs = any(sources[l] < end for l in range(end, NUM_LAYERS) if sources[l] != l)
            assert takes == (first > 35 and first <= CONSUMERS[-1]), (first, count)
            assert not needs or takes, (first, count)
            assert hands_on == (end < NUM_LAYERS and later_needs), (first, count)
            assert hands_on == (end < NUM_LAYERS and kv_sharing.receives_kv_record(ML4, end)), (first, count)


# ---------------------------------------------------------------------------------------------------------------------
# Capacity
# ---------------------------------------------------------------------------------------------------------------------
def test_every_layer_has_a_measured_weight_kind():
    kinds = [layer_kind(ML4, l) for l in range(NUM_LAYERS)]
    assert kinds[0] == "dense"
    assert [l for l, k in enumerate(kinds) if k == "moe_kv_consumer"] == CONSUMERS
    assert [l for l, k in enumerate(kinds) if k == "moe_nope"] == list(range(3, 36, 4))
    assert len([k for k in kinds if k == "moe_shared_indexer"]) == 28
    assert len([k for k in kinds if k == "moe"]) == 25


@pytest.mark.parametrize(
    "first, window, weights, kv",
    [
        # (I4 capacity-rank{0,1}-*-1u.json: stand-in weights per bank, KV caches per bank for one user)
        pytest.param(0, WINDOW_1M, 2_659_530_240, 240_285_696, id="layers0-35-1m"),
        pytest.param(36, WINDOW_1M, 2_624_962_176, 231_233_536, id="layers36-71-1m"),
        pytest.param(0, 8192, 2_659_530_240, 1_852_416, id="layers0-35-8k"),
        pytest.param(36, 8192, 2_624_962_176, 1_782_784, id="layers36-71-8k"),
    ],
)
def test_the_capacity_model_reproduces_the_measured_36_layer_stages(first, window, weights, kv):
    need = stage_dram(ML4, _params(first, 36, max_seq_len=window), MlaKvCacheFormat.SCALED_FP8, 8)
    # Weights: the cache's per-kind host count spread over 8 banks; the device rounds each tensor to its pages. I4 ran
    # with kv_a_proj_with_mqa at bfloat8_b; each KV-owning layer's bfloat16 kv_a adds its derived increment.
    owning = sum(kv_sharing.owns_kv(ML4, layer) for layer in range(first, first + 36))
    assert abs(need.weights - (weights + owning * KV_A_PROJ_BF16_EXTRA_BYTES_PER_CHIP // 8)) <= 64 * 1024
    # KV: the allocator adds 2 KiB to each of the two caches.
    assert 0 <= kv - need.kv_per_user <= 4096


def test_the_kv_of_more_users_is_the_kv_of_one_times_the_users():
    # I4 capacity-rank0-1064960-4u.json: 3,620,660,736 - 2,659,530,240 B per bank of KV for 4 users.
    need = stage_dram(ML4, _params(0, 36), MlaKvCacheFormat.SCALED_FP8, 8)
    assert 0 <= 961_130_496 - 4 * need.kv_per_user <= 4096


def test_runtime_buffers_are_the_traced_probe_plus_a_measured_increment_per_layer():
    # I4 capacity-moe-forward-traced-{8192,1064960}.json, two layers: the residual after this module's charges; one
    # layer more or less moves it by the eager 1-layer / 2-layer difference at 1M (559,168 B per bank).
    def runtime(window, count):
        return stage_dram(ML4, _params(1, count, max_seq_len=window), MlaKvCacheFormat.SCALED_FP8, 8).runtime

    assert runtime(WINDOW_1M, 2) == 146_526_208
    assert runtime(8192, 2) == 19_578_048
    assert runtime(WINDOW_1M, 1) == 146_526_208 - 559_168
    assert runtime(WINDOW_1M, 36) == 146_526_208 + 34 * 559_168


@pytest.mark.parametrize(
    "split, max_users",
    [
        # Stage 0 carries the embedding, so no stage of its layout fits fewer users.
        pytest.param([(0, 36), (36, 36)], [5, 5], id="one-galaxy-2x36"),
        pytest.param(
            [(0, 9), (9, 9), (18, 9), (27, 9), (36, 9), (45, 9), (54, 9), (63, 9)],
            [53, 54, 58, 57, 57, 58, 58, 57],
            id="sc4-8x9",
        ),
    ],
)
def test_users_that_fit_each_stage_at_the_1m_window(split, max_users):
    got = [
        stage_dram(ML4, _params(first, count), MlaKvCacheFormat.SCALED_FP8, 8).max_users(BLACKHOLE_DRAM.bytes_per_bank)
        for first, count in split
    ]
    assert got == max_users
    assert min(got) >= int(_manifest_env()["PREFILL_NUM_USERS"])


@pytest.mark.parametrize(
    "first, count, overrides, message",
    [
        pytest.param(0, 72, {}, "predicted to fit 0 user slot\\(s\\)", id="whole-model-on-one-stage"),
        pytest.param(
            0, 36, dict(num_users=6), "for 6 user slot\\(s\\) .* predicted to fit 5 user slot", id="2x36-6-users"
        ),
        pytest.param(36, 36, dict(num_users=6), "predicted to fit 5 user slot", id="2x36-stage1-6-users"),
        pytest.param(
            0, 9, dict(chunk_size=5120), "measured at chunks up to 2560 tokens", id="chunk-larger-than-measured"
        ),
    ],
)
def test_binding_refuses_a_stage_that_does_not_fit(first, count, overrides, message, expect_error):
    with expect_error(ValueError, message):
        get_adapter("mistral_large_4").check_binding(_params(first, count, **overrides), BLACKHOLE_DRAM)
