# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: GLM-5.4's four-stage placement, without a device.

* The runner splits the 106 layer passes, and four ranks land on the approved stages G0 L1-26, G1 L27-54 pass 1,
  G2 L27-54 pass 2, G3 L55-78 (with and without the MTP tail); a split cutting a loop pass is rejected. The
  schedule's generic contracts (rank slices, ack ids, the ack layout, KV table admission) are
  common/prefill/tests/test_pass_schedule.py's.
* G2 builds its loop layers 'shared' (no indexer, no index cache) and injects pass-1 layer L's own top-k set (A5).
* The adapter resolves each checkpoint's cache, both released loop gates, and the released MTP cache.
* TtGlm54Transformer runs exactly its stage's steps, gates and ack ids.
"""

import pytest

from models.demos.common.prefill.runners.pass_schedule import PassSchedule, RankSlice
from models.demos.common.prefill.runners.runner_utils import compute_layer_split
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import LoopStep
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import (
    loop_count,
    loop_schedule,
    pass_schedule,
    runs_later_loop_pass,
    runs_only_later_loop_passes,
    stage_config,
    stage_indexer_types,
)
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import pass1_index_set
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter

G0, G1, G2, G3 = (0, 26), (26, 28), (54, 28), (82, 24)
STAGES = [G0, G1, G2, G3]


@pytest.fixture
def schedule(monkeypatch) -> PassSchedule:
    # Stage placement tests run on hosts without the release mounted.
    monkeypatch.setattr(GLM54Adapter, "config_builder", staticmethod(glm_5_4_hf_config))
    return pass_schedule(glm_5_4_hf_config())


def test_pass_schedule_projects_the_loop_schedule(schedule):
    """The runner's positions are the reference loop_schedule's layer steps (its owner, reference/glm_5_4/tests,
    pins the 106 passes); the projection adds the layer count and the pass tags."""
    config = glm_5_4_hf_config()
    steps = loop_schedule(config.num_hidden_layers, config.loop_first_layer, config.loop_last_layer, 2)
    assert schedule.num_layers == 78
    assert schedule.passes == tuple((s.layer, s.loop_pass) for s in steps if s.kind == "layer")


@pytest.mark.parametrize("mtp_levels", [0, 1], ids=["trunk", "mtp1"])
def test_four_ranks_land_on_the_approved_stages(schedule, mtp_levels):
    adapter = GLM54Adapter()
    split = compute_layer_split(106, 4, adapter.layer_split_boundaries(106), mtp_levels)
    assert split == STAGES
    assert [schedule.rank_slice(f, n) for f, n in split] == [
        RankSlice(0, 26, ()),
        RankSlice(26, 28, (1,)),
        RankSlice(26, 28, (2,)),
        RankSlice(54, 24, ()),
    ]


def test_one_rank_runs_the_whole_trunk(schedule):
    assert compute_layer_split(106, 1, GLM54Adapter().layer_split_boundaries(106)) == [(0, 106)]
    assert schedule.rank_slice(0, 106) == RankSlice(0, 78, (1, 2))


def test_a_cut_inside_a_loop_pass_is_rejected_by_the_split(schedule, monkeypatch, expect_error):
    monkeypatch.setenv("PREFILL_PP_LAYER_COUNTS", "30,24,28,24")
    with expect_error(ValueError, "not a valid boundary"):
        compute_layer_split(106, 4, GLM54Adapter().layer_split_boundaries(106))


def test_g2_runs_no_indexer_and_injects_layer_ls_own_set():
    config = glm_5_4_hf_config()
    g2 = stage_indexer_types(config, (2,))
    assert all(t == "shared" for t in g2[26:54])
    assert g2[:26] == config.indexer_types[:26] and g2[54:] == config.indexer_types[54:]
    assert stage_indexer_types(config, (1,)) == config.indexer_types
    assert stage_indexer_types(config, (1, 2)) == config.indexer_types
    # Pass 1 makes 7 top-k sets, reuse groups of 4 from layer 26: layer L takes the set of its group's full layer.
    assert pass1_index_set(config, 53) + 1 == 7
    assert [pass1_index_set(config, layer) for layer in range(26, 54)] == [g for g in range(7) for _ in range(4)]


def test_adapter_defaults_to_bf16_and_shared_cache(monkeypatch):
    for key in ("GLM54_HF_MODEL", "PREFILL_HF_MODEL", "GLM53_HF_MODEL", "TT_GLM54_PREFILL_TTNN_CACHE"):
        monkeypatch.delenv(key, raising=False)
    adapter = GLM54Adapter()
    assert adapter.hf_model_path == "/mnt/weka/model-weights/llm/zai-org/GLM-5.4-BF16"
    assert (
        adapter.ttnn_cache_default
        == "/mnt/weka/model-cache/scratch/zai-org/GLM-5.4-BF16-Cache/GLM-5.4-BF16-Cache-prefill"
    )


def test_adapter_reads_glm53_cache_dir_and_creates_none(tmp_path, monkeypatch):
    import models.demos.deepseek_v3_d_p.tt.runners.adapters.mla as mla_adapter

    monkeypatch.delenv("GLM54_HF_MODEL", raising=False)
    monkeypatch.delenv("PREFILL_HF_MODEL", raising=False)
    monkeypatch.setenv("GLM53_HF_MODEL", str(tmp_path))
    glm53_dir = tmp_path / "glm_5_3_bh_32dev" / "8x4"
    glm53_dir.mkdir(parents=True)
    monkeypatch.setenv("PREFILL_TTNN_CACHE", str(tmp_path))
    monkeypatch.setattr("models.common.utility_functions.is_blackhole", lambda: True)
    monkeypatch.setattr(mla_adapter.ttnn, "get_num_devices", lambda: 32)
    adapter = GLM54Adapter()
    assert adapter.name == "glm_5_4"
    assert adapter.weight_cache_path((8, 4)) == glm53_dir
    assert sorted(p.name for p in tmp_path.iterdir()) == ["glm_5_3_bh_32dev"]
    assert not adapter.builds_missing_weight_cache  # an incomplete cache never rebuilds into GLM-5.3's
    assert adapter.ttnn_cache_default.startswith("/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache")


@pytest.mark.parametrize("env,model", [("GLM54_HF_MODEL", "GLM-5.4"), ("PREFILL_HF_MODEL", "GLM-5.4-BF16")])
def test_release_checkpoint_loads_its_gates_and_cache(tmp_path, monkeypatch, expect_error, env, model):
    import json
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file

    import models.demos.deepseek_v3_d_p.tt.runners.adapters.mla as mla_adapter
    from models.demos.common.prefill.runners.runner_utils import resolve_trace_dir
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint
    from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime

    monkeypatch.delenv("GLM54_HF_MODEL", raising=False)
    monkeypatch.delenv("PREFILL_HF_MODEL", raising=False)
    monkeypatch.delenv("TT_GLM54_PREFILL_TTNN_CACHE", raising=False)
    monkeypatch.setenv(env, str(tmp_path))
    monkeypatch.setenv("PREFILL_TTNN_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr("models.common.utility_functions.is_blackhole", lambda: True)
    monkeypatch.setattr(mla_adapter.ttnn, "get_num_devices", lambda: 32)
    text = {
        "model_type": "glm_loop_text",
        "dtype": "bfloat16",
        **{k: v for k, v in vars(glm_5_4_hf_config()).items() if isinstance(v, (float, int, list))},
        "indexer_rope_interleave": True,
        "rope_interleave": True,
        "rope_parameters": {"rope_type": "default", "rope_theta": 8000000},
        "n_group": 1,
        "topk_group": 1,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "num_experts_per_tok": 8,
        "indexer_types": glm_5_4_hf_config().indexer_types,
        "loop_prelude_layers": 26,
        "loop_layers": 28,
        "loop_cycles": 2,
        "loop_swa_window": 128,
    }
    release = {"model_type": "glm_loop", "text_config": text}
    if model == "GLM-5.4":
        release["quantization_config"] = {"quant_method": "mxfp8", "scale_fmt": "ue8m0", "weight_block_size": [1, 32]}
    (tmp_path / "config.json").write_text(json.dumps(release))
    tensors = {}
    for i in range(2):
        tensors[f"loop_region_gate_1_{i}.weight"] = torch.full((1, 6144), i + 1, dtype=torch.bfloat16)
        tensors[f"loop_region_gate_1_{i}.bias"] = torch.tensor([i - 3], dtype=torch.bfloat16)
    save_file(tensors, str(tmp_path / "gates.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "gates.safetensors")})
    )

    adapter = GLM54Adapter()
    config = adapter.load_hf_config()
    assert adapter.hf_model_path == str(tmp_path)
    assert adapter.hf_repo_id == f"zai-org/{model}"
    assert adapter.ttnn_cache_default == f"/mnt/weka/model-cache/scratch/zai-org/{model}-Cache/{model}-Cache-prefill"
    assert config.quantization_config == release.get("quantization_config")
    assert config.loop_gate_eps == torch.finfo(torch.float32).eps
    for name, invalid in (
        ("num_nextn_predict_layers", 2),
        ("index_share_for_mtp_iteration", False),
        ("index_topk", 128),
    ):
        original = adapter._checkpoint.config[name]
        adapter._checkpoint.config[name] = invalid
        with expect_error(ValueError, name):
            adapter.load_hf_config()
        adapter._checkpoint.config[name] = original
    gates = adapter.loop_gate_weights(config)
    assert len(gates) == 2
    for i, gate in enumerate(gates):
        assert torch.all(gate["norm_weight"] == 1)
        assert torch.equal(gate["proj_weight"], tensors[f"loop_region_gate_1_{i}.weight"])
        assert torch.equal(gate["proj_bias"], tensors[f"loop_region_gate_1_{i}.bias"])
    assert adapter.test_prefill_trace_default is None
    with expect_error(ValueError, "PREFILL_TRACE_DIR"):
        resolve_trace_dir(adapter.prefill_trace_default)
    leaf = tmp_path / "cache" / "glm_5_4_bh_32dev" / "8x4"
    with expect_error(FileNotFoundError, "No published GLM-5.4 cache"):
        adapter.weight_cache_path((8, 4))
    assert not leaf.exists()
    leaf.mkdir(parents=True)
    (leaf / "source.json").write_text(json.dumps(GLM54Checkpoint(tmp_path).generation()))
    assert adapter.weight_cache_path((8, 4)) == leaf
    tensors["loop_region_gate_1_0.bias"] += 1
    save_file(tensors, str(tmp_path / "gates.safetensors"))
    with expect_error(ValueError, "checkpoint"):
        adapter.weight_cache_path((8, 4))
    runtime = TtGlm54Runtime.__new__(TtGlm54Runtime)
    runtime.hf_config = config
    runtime.config = SimpleNamespace(weight_cache_path=leaf)
    mtp_config, mtp_cache = runtime._mtp_config_and_cache(2)
    assert (mtp_config.mtp_layer_idx, mtp_config.num_levels, mtp_cache) == (78, 2, leaf / "mtp")


# GLM-5.4 runs its MoE layers on GLM-5.3's MoE block, inherited from GLM53Adapter.
def test_glm54_runs_the_moe_block_as_glm53(monkeypatch):
    from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
    from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
    from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_impl_of

    monkeypatch.delenv("MOE_IMPL", raising=False)
    assert moe_impl_of(GLM54Config) == "block"
    assert moe_impl_of(GLM53Config) == "block"


# The device tests' reduced config is a class no adapter declares, so its models name GLM-5.4's MoE (glm54_moe_impl)
# and open at the runner's payload for it: the MoE block at GLM-5.3's split row, half a 6144-wide bf16 row plus the
# combine's 32 B trailer, 64-B aligned (6144 + 32 -> 6208 B).
def test_glm54_reduced_config_runs_the_production_moe(monkeypatch):
    from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
    from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
    from models.demos.deepseek_v3_d_p.tests.glm54_weights import GLM54ReducedConfig, glm54_moe_impl
    from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_enabled, moe_block_fabric_payload_size, moe_impl_of

    monkeypatch.delenv("MOE_IMPL", raising=False)
    monkeypatch.delenv("MOE_BLOCK_SPLIT_ROWS", raising=False)
    moe_impl = glm54_moe_impl()
    assert moe_impl == moe_impl_of(GLM54Config) == "block"
    assert moe_block_enabled(GLM54ReducedConfig, moe_impl)
    # the runner's payload (prefill_runner._FABRIC_PAYLOAD_SIZE), the tests' meshes' and the reduced models' agree
    runner = moe_block_fabric_payload_size(GLM54Adapter.model_config, GLM54Adapter().fabric_payload_size())
    reduced = moe_block_fabric_payload_size(GLM54ReducedConfig, 0, moe_impl)
    assert model_fabric_payload("glm_5_4") == runner == reduced == 6208


def test_explicit_glm53_checkpoint_uses_synthetic_seed_gates(monkeypatch, tmp_path):
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED, synthetic_gates

    config = glm_5_4_hf_config()
    monkeypatch.delenv("GLM54_HF_MODEL", raising=False)
    (tmp_path / "config.json").write_text('{"model_type": "glm_moe_dsa"}')
    monkeypatch.setenv("PREFILL_HF_MODEL", str(tmp_path))
    gates = GLM54Adapter().loop_gate_weights(config)
    expected = synthetic_gates(config.hidden_size, 2, seed=GLM54_SYNTHETIC_SEED)
    assert len(gates) == 2
    for got, want in zip(gates, expected):
        assert all((got[k] == want[k]).all() for k in want)


# --- TtGlm54Transformer at each stage (host: the gates are stand-ins, no blocks are built) ---


class _Gate:
    width = 1

    def __init__(self, mesh_device, weights, **_):
        self.weights = weights


def _stage(monkeypatch, first, n, loop_passes, **kw):
    import models.demos.deepseek_v3_d_p.tt.glm54.transformer as tpt

    monkeypatch.setattr(tpt, "TtDampGate", _Gate)
    t = tpt.TtGlm54Transformer.__new__(tpt.TtGlm54Transformer)
    t.first_layer_idx, t.num_layers, t.kv_only_last_layer = first, n, kw.get("kv_only_last_layer", False)
    t._loop_passes = loop_passes
    t.mesh_device = None
    steps, gates = t._build_schedule(glm_5_4_hf_config(), {"loop_gates": ["gate1", "gate2"]}, 1, None, 1)
    return steps, {k: g.weights for k, g in gates.items()}


def test_transformer_runs_each_stage_and_its_gate(monkeypatch):
    steps, gates = _stage(monkeypatch, 26, 28, (1,))
    assert steps == [LoopStep("layer", 1, i) for i in range(26, 54)] + [LoopStep("gate", 1)]
    assert gates == {1: "gate1"}
    steps, gates = _stage(monkeypatch, 26, 28, (2,))
    assert steps == [LoopStep("layer", 2, i) for i in range(26, 54)] + [LoopStep("gate", 2)]
    assert gates == {2: "gate2"}
    steps, gates = _stage(monkeypatch, 0, 78, None)
    assert len(steps) == 108 and gates == {1: "gate1", 2: "gate2"}  # 106 passes + 2 gates
    steps, gates = _stage(monkeypatch, 26, 36, (2,))
    assert [s for s in steps if s.kind == "layer" and s.loop_pass == 0] == [
        LoopStep("layer", 0, i) for i in range(54, 62)
    ]


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("last_pos", [105, 101], ids=["full", "shortened"])
def test_mtp_completion_follows_all_passes(schedule, traced, last_pos):
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt.glm54.transformer import TtGlm54Transformer

    model = TtGlm54Transformer.__new__(TtGlm54Transformer)
    # The final stage starts at pass 82. Ending at 101 skips four coda layers but keeps MTP at 106.
    stage = schedule.rank_slice(82, last_pos - 82 + 1)
    model.first_layer_idx, model.num_layers = stage.first_layer, stage.num_layers
    model._ack_positions = {step: i for i, step in enumerate(schedule.passes)}
    model.mtp_predictor = SimpleNamespace(first_cache_slot=stage.num_layers)
    model.num_mtp_levels = 1
    model.is_first_rank, model.is_last_rank = False, True
    model.is_chunked, model.indexed_rope = True, object()
    model.padding_side, model.norm = "right", None
    model._run_layers = lambda *args, **kwargs: (object(), None)
    acks = []

    def predict(*args, layer_ack_base, on_layer_complete, **kwargs):
        on_layer_complete(layer_ack_base)
        return None, None

    if traced:
        model.run_mtp_traced = predict
    else:
        model.run_mtp = predict
    model.forward(
        object(),
        None,
        actual_isl=32,
        actual_start=0,
        mtp_union=SimpleNamespace(num_levels=1),
        mtp_geometry=object() if traced else None,
        on_layer_complete=acks.append,
    )
    assert acks == [106]


def test_sliding_window_cache_transfer_and_prefix_presend_boundaries(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.glm54.transformer import TtGlm54Transformer

    model = TtGlm54Transformer.__new__(TtGlm54Transformer)
    model._model_config = glm_5_4_hf_config()
    model.steps, _ = _stage(monkeypatch, 26, 28, (2,))
    transfers = {k for k in range(len(model.steps)) if model._consecutive_pass2(k)}
    sends = {k for k in range(len(model.steps)) if model._pass2_presends_next(k)}
    assert transfers == set(range(27))
    assert transfers - sends == {3, 7, 11, 15, 19, 23}
    assert len(sends) == 21
    for successor in (LoopStep("gate", 2), LoopStep("layer", 1, 27), LoopStep("layer", 2, 28)):
        model.steps = [LoopStep("layer", 2, 26), successor]
        assert not model._consecutive_pass2(0)
        assert not model._pass2_presends_next(0)


def test_transformer_handoff_roles():
    import models.demos.deepseek_v3_d_p.tt.glm54.transformer as tpt

    def roles(loop_passes, gates):
        t = tpt.TtGlm54Transformer.__new__(tpt.TtGlm54Transformer)
        t._loop_passes, t.loop_gates, t._loop_count = loop_passes, gates, 2
        return t.sends_loop_handoff, t.receives_loop_handoff

    assert roles((1,), {1: None}) == (True, False)  # G1
    assert roles((2,), {2: None}) == (False, True)  # G2
    assert roles(None, {1: None, 2: None}) == (False, False)  # whole loop on one rank
    assert roles((), {}) == (False, False)  # G0, G3


@pytest.mark.parametrize(
    "stage, loop_passes, pass2",
    [(G0, (), False), (G1, (1,), False), (G2, (2,), True), (G3, (), False), ((0, 106), (1, 2), True)],
    ids=["G0", "G1", "G2", "G3", "whole_trunk"],
)
def test_allocated_slot_rows_per_stage(schedule, stage, loop_passes, pass2):
    """Every stage uses max_seq_len. Pass-2 stages check alignment separately at export."""
    from types import SimpleNamespace

    max_seq, chunk = 1064960, 5120
    rank = schedule.rank_slice(*stage)
    assert rank.loop_passes == loop_passes
    params = SimpleNamespace(
        first_layer_idx=rank.first_layer,
        num_layers=rank.num_layers,
        loop_passes=rank.loop_passes,
        max_seq_len=max_seq,
        chunk_size=chunk,
    )
    expected = (max_seq, not pass2)
    assert GLM54Adapter().kv_cache_slot_rows(glm_5_4_hf_config(), params) == expected


def test_glm53_stage_slot_length_is_max_seq_len():
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config

    for first, n in [(0, 78), (54, 24)]:
        params = SimpleNamespace(
            first_layer_idx=first, num_layers=n, loop_passes=None, max_seq_len=1064960, chunk_size=5120
        )
        assert GLM54Adapter().kv_cache_slot_rows(glm_5_3_hf_config(), params) == (1064960, True)


def test_stage_loop_predicates():
    """One decision per fact, shared by the model and the cache allocator (None: every pass, the whole loop)."""
    assert [runs_later_loop_pass(p) for p in (None, (1, 2), (1,), (2,), ())] == [True, True, False, True, False]
    assert [runs_only_later_loop_passes(p) for p in (None, (1, 2), (1,), (2,), ())] == [
        False,
        False,
        False,
        True,
        False,
    ]


def test_loop_count_and_stage_config():
    """One reading of the loop count (0 without a loop) and one stage config: the model's own except on G2, which
    gets a copy with its stage map and leaves the model's config untouched."""
    from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config

    config = glm_5_4_hf_config()
    assert loop_count(config) == 2 and loop_count(glm_5_3_hf_config()) == 0
    model_map = list(config.indexer_types)
    for passes in (None, (), (1,), (1, 2)):
        assert stage_config(config, passes) is config
    g2 = stage_config(config, (2,))
    assert g2 is not config and g2.indexer_types == stage_indexer_types(config, (2,))
    assert config.indexer_types == model_map


def test_glm54_legacy_moe_is_reserved_for_explicit_test_and_cache_builds(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
    from models.demos.deepseek_v3_d_p.tt.moe_impl import TTMOE, moe_impl_of

    monkeypatch.setenv("MOE_IMPL", TTMOE)
    with expect_error(ValueError, "runs on the MoE block only"):
        moe_impl_of(GLM54Config)
    assert moe_impl_of(GLM54Config, TTMOE) == TTMOE
