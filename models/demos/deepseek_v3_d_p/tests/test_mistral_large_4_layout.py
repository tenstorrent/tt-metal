# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of Mistral Large 4's stage layout (no device, no weights): 4x4 tray-half stages, [LINE, RING], SP on
the line (axis 0) and TP on the ring, two a Galaxy. The model runs one layout: the manifest (mistral_large_4_4x4.json)
on one Galaxy (pipeline_prefill_intragalaxy_2x4x4_sp1_mgd.textproto), 2 stages split by compute_layer_split at the
manifest's PREFILL_PP_LAYER_COUNTS (cut 35). Any other split is refused.

Each stage must bind (MistralLarge4Adapter.check_binding), within the measured KV and chunk sizes. The expected splits
and stage roles are written out by hand.
"""

import json
import re
from pathlib import Path

import pytest

from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS, compute_layer_split
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.mla import kv_sharing
from models.demos.deepseek_v3_d_p.tt.runners.adapters import mistral_large_4
from models.demos.deepseek_v3_d_p.utils.assemble_pipeline_binding import mgd_mesh_count

MANIFEST = Path(mistral_large_4.__file__).parents[1] / "manifests" / "mistral_large_4_4x4.json"
TOPOLOGY = Path(__file__).parents[2] / "common" / "prefill" / "runners" / "topology_configuration"
ONE_GALAXY_MGD = TOPOLOGY / "pipeline_prefill_intragalaxy_2x4x4_sp1_mgd.textproto"

NUM_LAYERS = 72
ML4 = mistral_large_4_hf_config()


def _manifest_env() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["env"]


def _params(first: int, count: int, **overrides) -> PrefillRunParams:
    """A stage as the runner builds it from the manifest (runner defaults for the rest)."""
    env = _manifest_env()
    sp_axis = SP_AXIS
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
    """The runner's split at the manifest's PREFILL_PP_LAYER_COUNTS."""
    monkeypatch.setenv("PREFILL_PP_LAYER_COUNTS", _manifest_env()["PREFILL_PP_LAYER_COUNTS"])
    return compute_layer_split(
        NUM_LAYERS, num_stages, get_adapter("mistral_large_4").layer_split_boundaries(NUM_LAYERS)
    )


# ---------------------------------------------------------------------------------------------------------------------
# Placement: descriptor -> stages -> layers
# ---------------------------------------------------------------------------------------------------------------------
def test_the_descriptor_places_its_stages_and_each_binds(monkeypatch):
    """The one layout: layer 35 (the KV source) runs a full indexer and sits on stage 1 with all its consumers, so the
    activation alone crosses the cut: no top-k (stage 1 does not start on a shared-indexer layer), no KV record."""
    mgd, split = ONE_GALAXY_MGD, [(0, 35), (35, 37)]
    tp_axis = TP_AXIS
    # Every stage is a 4x4 tray half whose ring carries TP.
    topologies = _device_topologies(mgd)
    assert topologies and all(dims == (4, 4) and types == ("LINE", "RING") for dims, types in topologies)
    assert topologies[0][1][tp_axis] == "RING"
    num_stages = mgd_mesh_count(mgd)

    assert _split(num_stages, monkeypatch) == split
    assert [l for first, count in split for l in range(first, first + count)] == list(range(NUM_LAYERS))
    adapter = get_adapter("mistral_large_4")
    for first, count in split:
        adapter.check_binding(_params(first, count))

    indexer_types = MistralLarge4Config.indexer_types()
    assert [first for first, _ in split if indexer_types[first] == "shared"] == []
    # Stage 1 holds the KV source (35) and every layer that attends to its KV.
    consumers = [layer for layer in range(NUM_LAYERS) if not kv_sharing.owns_kv(ML4, layer)]
    assert consumers and all(kv_sharing.kv_source(ML4, layer) == 35 for layer in consumers)
    assert split[1][0] <= 35 and min(consumers) >= split[1][0]


@pytest.mark.parametrize(
    "first, count",
    [
        pytest.param(0, 72, id="whole-model"),
        pytest.param(0, 36, id="cut-36-stage0"),
        pytest.param(36, 36, id="cut-36-stage1"),
        pytest.param(0, 34, id="cut-34-stage0"),
        pytest.param(34, 38, id="cut-34-stage1"),
        pytest.param(24, 24, id="middle-of-three-stages"),
        pytest.param(36, 40, id="past-the-last-layer"),
        pytest.param(0, 0, id="no-layers"),
    ],
)
def test_binding_refuses_any_stage_but_the_two_of_one_galaxy(first, count, expect_error):
    """The model runs only as the one-Galaxy layout, layers [0, 35) and [35, 72) (see above); any other stage, another
    cut's included, is refused, with the contract in the message."""
    with expect_error(ValueError, "one a tray half, layers \\[0, 35\\) and \\[35, 72\\)"):
        get_adapter("mistral_large_4").check_binding(_params(first, count))


@pytest.mark.parametrize(
    "first, count, overrides",
    [
        pytest.param(35, 37, dict(num_users=2), id="two-users-at-the-1m-window"),
        pytest.param(0, 35, dict(chunk_size=5120), id="chunk-larger-than-measured"),
    ],
)
def test_binding_refuses_more_than_was_measured(first, count, overrides, expect_error):
    with expect_error(ValueError, "this model is measured up to 1064960 KV tokens a stage at chunks up to 2560 tokens"):
        get_adapter("mistral_large_4").check_binding(_params(first, count, **overrides))
