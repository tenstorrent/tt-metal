# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of Mistral Large 4's stage layout (no device, no weights): 4x4 tray-half stages, [LINE, RING], SP on
the line (axis 0) and TP on the ring, two a Galaxy. The model runs one layout: the manifest (mistral_large_4_4x4.json)
on one Galaxy (pipeline_prefill_intragalaxy_2x4x4_sp1_mgd.textproto), 2 stages split by compute_layer_split at the
manifest's PREFILL_PP_LAYER_COUNTS (cut 35), or at any cut an exported PREFILL_PP_LAYER_COUNTS sets (cuts 34 and 36 are
checked).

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


def _split(num_stages: int, layer_counts, monkeypatch) -> list:
    """The runner's split: ``layer_counts`` exported as PREFILL_PP_LAYER_COUNTS, or None for the manifest's (the runner
    applies the manifest's env under any exported value)."""
    monkeypatch.setenv("PREFILL_PP_LAYER_COUNTS", layer_counts or _manifest_env()["PREFILL_PP_LAYER_COUNTS"])
    return compute_layer_split(
        NUM_LAYERS, num_stages, get_adapter("mistral_large_4").layer_split_boundaries(NUM_LAYERS)
    )


# ---------------------------------------------------------------------------------------------------------------------
# Placement: descriptor -> stages -> layers
# ---------------------------------------------------------------------------------------------------------------------
# Per cut, what crosses it besides the activation: the top-k when the second stage starts on a shared-indexer layer
# (index_takers), and layer 35's KV record when consumers 39..71 lie past a cut above it (kv_roles: per stage, whether
# it takes the record, whether it hands it on).
LAYOUTS = [
    # The default: layer 35 (the KV source) runs a full indexer and sits on stage 1 with all its consumers, so the
    # activation alone crosses.
    pytest.param(ONE_GALAXY_MGD, None, [(0, 35), (35, 37)], [], [(False, False), (False, False)], id="cut-35-default"),
    # Layer 36 runs a full indexer; the record of source 35 crosses to consumers 39..71.
    pytest.param(ONE_GALAXY_MGD, "36,36", [(0, 36), (36, 36)], [], [(False, True), (True, False)], id="cut-36"),
    # Layer 34 reuses the top-k in flight after layer 33, which crosses; the record does not.
    pytest.param(ONE_GALAXY_MGD, "34,38", [(0, 34), (34, 38)], [34], [(False, False), (False, False)], id="cut-34"),
]


@pytest.mark.parametrize("mgd, layer_counts, split, index_takers, kv_roles", LAYOUTS)
def test_a_descriptor_places_its_stages_and_each_binds(monkeypatch, mgd, layer_counts, split, index_takers, kv_roles):
    env = _manifest_env()
    tp_axis = 1 - int(env["PREFILL_SP_AXIS"])
    # Every stage is a 4x4 tray half whose ring carries TP.
    topologies = _device_topologies(mgd)
    assert topologies and all(dims == (4, 4) and types == ("LINE", "RING") for dims, types in topologies)
    assert topologies[0][1][tp_axis] == "RING"
    num_stages = mgd_mesh_count(mgd)

    assert _split(num_stages, layer_counts, monkeypatch) == split
    assert [l for first, count in split for l in range(first, first + count)] == list(range(NUM_LAYERS))
    adapter = get_adapter("mistral_large_4")
    for first, count in split:
        adapter.check_binding(_params(first, count), BLACKHOLE_DRAM)

    indexer_types = MistralLarge4Config.indexer_types()
    assert [first for first, _ in split if indexer_types[first] == "shared"] == index_takers
    roles = [
        (kv_sharing.kv_record_crosses(ML4, first), kv_sharing.kv_record_crosses(ML4, first + count))
        for first, count in split
    ]
    assert roles == kv_roles


@pytest.mark.parametrize(
    "first, count",
    [
        pytest.param(0, 72, id="whole-model"),
        pytest.param(24, 24, id="middle-of-three-stages"),
        pytest.param(36, 40, id="past-the-last-layer"),
        pytest.param(0, 0, id="no-layers"),
    ],
)
def test_binding_refuses_any_stage_but_the_two_of_one_galaxy(first, count, expect_error):
    """The model runs only as the one-Galaxy layout: layers [0, c) and [c, 72) for a cut 0 < c < 72 (cuts 34, 35, 36
    bind, see above); any other stage is refused, with the contract in the message."""
    with expect_error(
        ValueError,
        "one a tray half, layers \\[0, c\\) and \\[c, 72\\) for a cut 0 < c < 72",
    ):
        get_adapter("mistral_large_4").check_binding(_params(first, count), BLACKHOLE_DRAM)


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


@pytest.mark.parametrize(
    "split, max_users",
    [
        # The KVPE cache's bf16 export copy (decode's rows, tt_metal_tracker-5nmd.2.14) binds every cut at two users:
        # without it cut 35 fits [6, 5], cut 36 [5, 5].
        pytest.param([(0, 36), (36, 36)], [2, 2], id="cut-36"),
        pytest.param([(0, 35), (35, 37)], [2, 2], id="cut-35-default"),
        pytest.param([(0, 34), (34, 38)], [2, 2], id="cut-34"),
    ],
)
def test_users_that_fit_each_stage_at_the_1m_window(split, max_users):
    got = [
        stage_dram(
            ML4, _params(first, count), MlaKvCacheFormat.SCALED_FP8, 8, export_format=MlaKvCacheFormat.BF16_RM
        ).max_users(BLACKHOLE_DRAM.bytes_per_bank)
        for first, count in split
    ]
    assert got == max_users
    assert min(got) >= int(_manifest_env()["PREFILL_NUM_USERS"])


@pytest.mark.parametrize(
    "first, count, overrides, message",
    [
        # The default cut 35: with the bf16 export copy each stage fits two.
        pytest.param(
            0,
            35,
            dict(num_users=3),
            "for 3 user slot\\(s\\) .* predicted to fit 2 user slot",
            id="cut-35-stage0-3-users",
        ),
        pytest.param(35, 37, dict(num_users=3), "predicted to fit 2 user slot", id="cut-35-stage1-3-users"),
        # Other cuts: stage 0 of cut 36 and stage 1 of cut 34 (38 layers) fit two.
        pytest.param(0, 36, dict(num_users=3), "predicted to fit 2 user slot", id="cut-36-stage0-3-users"),
        pytest.param(34, 38, dict(num_users=3), "predicted to fit 2 user slot", id="cut-34-stage1-3-users"),
        pytest.param(
            0, 35, dict(chunk_size=5120), "measured at chunks up to 2560 tokens", id="chunk-larger-than-measured"
        ),
    ],
)
def test_binding_refuses_a_stage_that_does_not_fit(first, count, overrides, message, expect_error):
    with expect_error(ValueError, message):
        get_adapter("mistral_large_4").check_binding(_params(first, count, **overrides), BLACKHOLE_DRAM)
