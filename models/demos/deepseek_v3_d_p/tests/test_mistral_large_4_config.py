# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of Mistral Large 4's config, adapter and 4x4 manifest (no device, no weights).

The expected values are the checkpoint's own (``config.json`` text_config / ``params.json`` of
mistralai/Mistral-Large-4-1T-A52B), written out here by hand rather than recomputed with the
config's rules.
"""

import json
import os
import re
import types
from pathlib import Path

import pytest

from models.demos.common.prefill.adapter import (
    PrefillModelAdapter,
    PrefillRunParams,
    adapter_of_model_config,
    get_adapter,
)
from models.demos.common.prefill.runners.runner_utils import compute_layer_split
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import kimi_k3_1_hf_config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import kimi_k3_hf_config
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload_size, moe_impl_of
from models.demos.deepseek_v3_d_p.tt.runners.adapters import mistral_large_4
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter
from models.demos.deepseek_v3_d_p.tt.runners.mistral_large_4_capacity import DramBanks
from models.demos.deepseek_v3_d_p.utils import kv_cache_utils
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

MANIFEST = Path(mistral_large_4.__file__).parents[1] / "manifests" / "mistral_large_4_4x4.json"
NUM_STAGES = 8  # SC4: four Galaxies, two 4x4 stages each
BLACKHOLE_DRAM_BANKS = 8
MESH_WITH_8_DRAM_BANKS = types.SimpleNamespace(dram_grid_size=lambda: types.SimpleNamespace(x=BLACKHOLE_DRAM_BANKS))
# A Blackhole chip's DRAM as the runner's mesh (256 MiB trace region) reports it (I4, capacity-moe-forward-*.json).
BLACKHOLE_DRAM = DramBanks(BLACKHOLE_DRAM_BANKS, 4_238_786_944)

KV_CONSUMER_LAYERS = [39, 43, 47, 51, 55, 59, 63, 67, 71]
# Layers that reuse the previous full layer's top-k; every other layer runs its own indexer.
SHARED_INDEXER_LAYERS = [
    *(17, 18, 21, 22, 25, 26, 29, 30, 33, 34, 37, 38, 41, 42),
    *(45, 46, 49, 50, 53, 54, 57, 58, 61, 62, 65, 66, 69, 70),
]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_dimensions_are_the_checkpoints():
    C = MistralLarge4Config
    assert (C.NUM_LAYERS, C.EMB_SIZE, C.VOCAB_SIZE, C.MAX_POSITION_EMBEDDINGS) == (72, 6144, 204800, 1048576)
    assert (C.NUM_ATTENTION_HEADS, C.NUM_KEY_VALUE_HEADS, C.Q_LORA_RANK, C.KV_LORA_RANK) == (64, 64, None, 512)
    assert (C.QK_NOPE_HEAD_DIM, C.QK_ROPE_HEAD_DIM, C.QK_HEAD_DIM, C.V_HEAD_DIM) == (64, 64, 128, 128)
    assert (C.NUM_DENSE_LAYERS, C.INTERMEDIATE_SIZE, C.MOE_INTERMEDIATE_SIZE) == (1, 24576, 6144)
    assert (C.NUM_ROUTED_EXPERTS, C.NUM_EXPERTS_PER_TOKEN, C.NUM_SHARED_EXPERTS) == (128, 4, 1)
    assert (C.NUM_EXPERT_GROUPS, C.NUM_LIMITED_GROUPS, C.ROUTE_SCALE, C.SCORE_FUNC) == (1, 1, 1.0, "softmax")
    assert (C.INDEX_TOPK, C.INDEX_N_HEADS, C.INDEX_HEAD_DIM, C.INDEX_K_NORM_EPS) == (2048, 32, 128, 1e-6)
    assert (C.RMS_NORM_EPS, C.ROPE_THETA, C.FINAL_LOGIT_SOFTCAPPING) == (1e-5, 10000.0, 30.0)
    assert (C.ROPE_SCALING_FACTOR, C.ROPE_SCALING_ORIGINAL_MAX_POSITION_EMBEDDINGS) == (2048.0, 512)


def test_indexer_schedule():
    types_ = MistralLarge4Config.indexer_types()
    assert len(types_) == 72
    assert set(types_) == {"full", "shared"}
    assert len(SHARED_INDEXER_LAYERS) == 28
    assert [i for i, mode in enumerate(types_) if mode == "shared"] == SHARED_INDEXER_LAYERS


def test_no_rope_schedule():
    uses_rope = MistralLarge4Config.no_rope_layers()
    assert len(uses_rope) == 72
    assert uses_rope[:8] == [1, 1, 1, 0, 1, 1, 1, 0]
    nope_layers = [i for i, flag in enumerate(uses_rope) if not flag]
    assert len(nope_layers) == 18
    assert (nope_layers[0], nope_layers[1], nope_layers[-1]) == (3, 7, 71)


def test_kv_sharing_schedule():
    sources = MistralLarge4Config.kv_source_layers()
    assert len(sources) == 72
    consumers = [i for i, source in enumerate(sources) if source != i]
    assert consumers == KV_CONSUMER_LAYERS
    assert {sources[i] for i in consumers} == {35}
    assert sources[35] == 35  # the source owns its KV
    uses_rope = MistralLarge4Config.no_rope_layers()
    assert not uses_rope[35] and not any(uses_rope[i] for i in consumers)  # sharing is among NoPE layers only


def test_hf_config_carries_the_fields_the_device_reads():
    cfg = mistral_large_4_hf_config(max_seq=4096)
    assert cfg.max_seq_len == 4096
    assert cfg.q_lora_rank is None
    assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size) == (6144, 72, 204800)
    assert (cfg.intermediate_size, cfg.moe_intermediate_size, cfg.first_k_dense_replace) == (24576, 6144, 1)
    assert (cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.n_shared_experts) == (128, 4, 1)
    assert (cfg.max_position_embeddings, cfg.rope_theta, cfg.final_logit_softcapping) == (1048576, 10000.0, 30.0)
    assert (cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk, cfg.index_rope_interleave) == (32, 128, 2048, True)
    # The softmax scale is a plain qk_head_dim ** -0.5 although the YaRN factor is 2048.
    assert cfg.mla_disable_yarn_mscale is True
    assert cfg.rope_scaling == {
        "type": "yarn",
        "factor": 2048.0,
        "original_max_position_embeddings": 512,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    }
    assert (cfg.ssmax_scaling, cfg.lerope) == (True, True)
    assert cfg.quantization_config["quant_method"] == "fp8"
    assert cfg.quantization_config["weight_block_size"] == [128, 128]
    assert {"kv_b_proj", "indexer.wk", "indexer.weights_proj", "kv_a_proj_with_mqa", "lm_head"} <= set(
        cfg.quantization_config["modules_to_not_convert"]
    )
    # One source: the schedules on the HF config are the config class's.
    assert cfg.indexer_types == MistralLarge4Config.indexer_types()
    assert cfg.no_rope_layers == MistralLarge4Config.no_rope_layers()
    assert cfg.kv_source_layers == MistralLarge4Config.kv_source_layers()


def test_hf_config_equals_the_checkpoint_config_on_disk():
    """Every field the builder shares with the checkpoint's text_config, on a host that holds the checkpoint."""
    adapter = get_adapter("mistral_large_4")
    path = Path(os.environ.get(adapter.env_var) or adapter.hf_model_default) / "config.json"
    if not path.is_file():
        pytest.skip(f"no checkpoint config at {path}")
    with path.open(encoding="utf-8") as f:
        checkpoint = json.load(f)
    text = checkpoint["text_config"]
    cfg = vars(mistral_large_4_hf_config())
    shared = sorted(set(cfg) & set(text))
    assert len(shared) >= 30, shared
    assert {k: cfg[k] for k in shared} == {k: text[k] for k in shared}
    rope = text["rope_parameters"]
    assert cfg["rope_theta"] == rope["rope_theta"]
    for key in ("factor", "original_max_position_embeddings", "beta_fast", "beta_slow"):
        assert cfg["rope_scaling"][key] == rope[key], key
    assert rope["attention_factor"] == 1.0  # what mla_disable_yarn_mscale states
    for key, value in cfg["quantization_config"].items():
        assert checkpoint["quantization_config"][key] == value, key


# ---------------------------------------------------------------------------
# Adapter: selection and the defaults it must not take from another model
# ---------------------------------------------------------------------------
def test_adapter_is_selected_by_name_and_by_config():
    adapter = get_adapter("mistral_large_4")
    assert type(adapter) is MistralLarge4Adapter
    assert adapter.model_config is MistralLarge4Config
    assert adapter_of_model_config(MistralLarge4Config) is adapter
    assert adapter.config_builder is mistral_large_4_hf_config
    assert adapter.load_hf_config().num_hidden_layers == 72


def test_adapter_resolves_the_moe_block_at_the_split_row_payload(monkeypatch):
    monkeypatch.delenv("MOE_IMPL", raising=False)
    monkeypatch.delenv("MOE_BLOCK_SPLIT_ROWS", raising=False)
    adapter = get_adapter("mistral_large_4")
    assert moe_impl_of(MistralLarge4Config) == "block"
    # Half a 6144-wide bf16 row (6144 B) + the 32 B trailer, 64 B aligned.
    assert moe_block_fabric_payload_size(MistralLarge4Config, adapter.fabric_payload_size()) == 6208


def test_adapter_defaults_are_its_own(monkeypatch):
    adapter = get_adapter("mistral_large_4")
    assert adapter.hf_model_default == "/mnt/models/mistralai/Mistral-Large-4-1T-A52B"
    assert adapter.hf_repo_id == "mistralai/Mistral-Large-4-1T-A52B"
    # Tests read the vLLM debug trace; serving reads the golden derived from it (token_ids over every KV row).
    assert adapter.prefill_trace_default.endswith("/Mistral-Large-4-Cache/golden_traces/vllm-97854ebb-8192tok-serving")
    assert adapter.test_prefill_trace_default.endswith("/debug_traces/mistral_large_4/vllm-97854ebb-8193tok")
    assert adapter.prefill_trace_layout == "chunked_group_a_v1"
    # No weight cache directory is named, so none is created under another model's cache root.
    monkeypatch.delenv("PREFILL_TTNN_CACHE", raising=False)
    assert adapter.ttnn_cache_default == "" and adapter.weight_cache_path((4, 4)) is None
    assert adapter.builds_missing_weight_cache is False
    assert adapter.supports_pretrained is False and adapter.pretrained_mla_layer is None
    assert adapter.default_gate_mode == "GPT_DEVICE"
    assert adapter.default_sparse_kv_cache_format is MlaKvCacheFormat.SCALED_FP8
    assert adapter.l1_small_size == 5696 and adapter.routing_use_l1_small_for_semaphores
    assert adapter.passes_indexer_indices and adapter.supports_tp_shard_kv and adapter.tp_shard_kv_default
    # Not taken from GLM-5.3: MTP, packed forwards, the D2D relay, and its accuracy bars.
    assert not (adapter.supports_mtp or adapter.supports_packed_forward or adapter.d2d_relay_default)
    assert adapter.mla_pcc_threshold == PrefillModelAdapter.mla_pcc_threshold
    assert adapter.moe_pcc_threshold == PrefillModelAdapter.moe_pcc_threshold
    # No string default names another model.
    strings = {k: v for k in dir(adapter) if isinstance(v := getattr(type(adapter), k, None), str)}
    for key, value in strings.items():
        assert not any(other in value for other in ("GLM", "zai-org", "Small-4", "MISTRAL4", "Kimi")), (key, value)


# ---------------------------------------------------------------------------
# Manifest and binding
# ---------------------------------------------------------------------------
def _manifest_env() -> dict:
    with MANIFEST.open(encoding="utf-8") as f:
        return json.load(f)["env"]


def _params(first_layer_idx=0, num_layers=9, **overrides) -> PrefillRunParams:
    env = _manifest_env()
    fields = dict(
        mesh_shape=(int(env["PREFILL_SP"]), int(env["PREFILL_TP"])),
        num_layers=num_layers,
        first_layer_idx=first_layer_idx,
        is_first_rank=first_layer_idx == 0,
        is_last_rank=first_layer_idx + num_layers == MistralLarge4Config.NUM_LAYERS,
        max_seq_len=int(env["PREFILL_MAX_SEQ_LEN"]),
        chunk_size=int(env["PREFILL_CHUNK_SIZE"]),
        num_users=int(env["PREFILL_NUM_USERS"]),
        capacity_factor=8,
        num_links=1,
        gate_mode_name="GPT_DEVICE",
        kv_only_last_layer=False,
        weight_cache_path=None,
        sp_axis=int(env["PREFILL_SP_AXIS"]),
        tp_axis=1 - int(env["PREFILL_SP_AXIS"]),
        tp_shard_kv=env["PREFILL_TP_SHARD_KV"] == "1",
    )
    fields.update(overrides)
    return PrefillRunParams(**fields)


def test_manifest_selects_the_adapter_on_4x4_stages():
    env = _manifest_env()
    assert type(get_adapter(env["PREFILL_MODEL"])) is MistralLarge4Adapter
    assert (env["PREFILL_SP"], env["PREFILL_TP"], env["PREFILL_SP_AXIS"]) == ("4", "4", "0")
    assert env["PREFILL_SCALED_FP8_KV_CACHE"] == "1"
    assert all(isinstance(value, str) for value in env.values())


def test_manifest_window_is_the_smallest_that_holds_the_model_limit():
    """The window is a multiple of the 2560-token chunk and of the 4x4 deduped cache's bank quantum
    (16 chips x 32 tokens x 8 banks = 4096), so of 20480; one step less no longer holds 1,048,576 positions."""
    env = _manifest_env()
    window, chunk = int(env["PREFILL_MAX_SEQ_LEN"]), int(env["PREFILL_CHUNK_SIZE"])
    assert chunk == 2560
    assert window % 20480 == 0
    assert window - 20480 < MistralLarge4Config.MAX_POSITION_EMBEDDINGS <= window


@pytest.mark.parametrize(
    "overrides, message",
    [
        # Only the 4x4 tray half with SP on the line (axis 0) and TP on the ring.
        pytest.param(dict(mesh_shape=(8, 4)), "runs on 4x4 tray-half stages", id="8x4"),
        pytest.param(dict(mesh_shape=(2, 8)), "runs on 4x4 tray-half stages", id="2x8"),
        pytest.param(dict(mesh_shape=(6, 4)), "runs on 4x4 tray-half stages", id="6x4"),
        pytest.param(
            dict(sp_axis=1, tp_axis=0), "with SP on mesh axis 0 and TP on the ring \\(axis 1\\)", id="sp-on-ring"
        ),
        pytest.param(dict(chunk_size=2500), "chunk_size 2500 is not a multiple of sp \\* tp \\* 32 = 512", id="chunk"),
        pytest.param(
            dict(max_seq_len=1048576), "max_seq_len 1048576 is not a multiple of chunk_size 2560", id="window-chunks"
        ),
        # 410 chunks: 65600 KV rows a chip, not whole runs of 8 banks x 32 tokens.
        pytest.param(dict(max_seq_len=1049600), "use a multiple of 4096", id="window-bank-quantum"),
        pytest.param(dict(tp_axis=0), "runs on 4x4 tray-half stages", id="same-axis"),
        pytest.param(dict(tp_shard_kv=False), "tp_shard_kv=False is not available", id="kv-not-deduped"),
        pytest.param(dict(first_layer_idx=70, num_layers=9), "layers \\[70, 79\\) are not inside", id="layers"),
        pytest.param(dict(num_layers=0), "layers \\[0, 0\\) are not inside", id="no-layers"),
    ],
)
def test_binding_rejects_what_it_does_not_run(overrides, message, expect_error):
    adapter = get_adapter("mistral_large_4")
    with expect_error(ValueError, message):
        adapter.check_binding(_params(**overrides), BLACKHOLE_DRAM)


def test_binding_rejects_ttmoe(monkeypatch, expect_error):
    monkeypatch.setenv("MOE_IMPL", "ttmoe")
    with expect_error(ValueError, "runs on the MoE block only"):
        get_adapter("mistral_large_4").check_binding(_params(), BLACKHOLE_DRAM)


def _schedule(edit):
    config = mistral_large_4_hf_config()
    sources = list(config.kv_source_layers)
    edit(sources)
    config.kv_source_layers = sources
    return config


@pytest.mark.parametrize(
    "edit, message",
    [
        pytest.param(
            lambda s: s.__setitem__(39, 43), "layer 39 attends to layer 43's KV, which is not an earlier", id="later"
        ),
        pytest.param(lambda s: s.__setitem__(39, 39 + 33), "layer 39 attends to layer 72's KV", id="past-the-model"),
        pytest.param(
            lambda s: s.__setitem__(43, 39), "layer 39 owns none \\(it attends to layer 35's\\)", id="chained"
        ),
        pytest.param(
            lambda s: s.__setitem__(39, 34), "layer 39 \\(NoPE\\) attends to layer 34's \\(RoPE\\)", id="rope-mismatch"
        ),
        pytest.param(lambda s: s.pop(), "kv_source_layers has 71 entries for 72 layers", id="length"),
        pytest.param(
            # Layer 41 (a RoPE layer, as is 40) attends to layer 40: a second source next to layer 35.
            lambda s: s.__setitem__(41, 40),
            "layers \\[35, 40\\] are each attended to; prefill relays one KV source",
            id="two-sources",
        ),
    ],
)
def test_binding_rejects_a_kv_schedule_prefill_cannot_relay(edit, message, expect_error):
    with expect_error(ValueError, message):
        get_adapter("mistral_large_4").check_binding(_params(), BLACKHOLE_DRAM, _schedule(edit))


def test_binding_accepts_any_layer_split_of_the_kv_schedule(monkeypatch):
    # Uneven and same-stage splits bind; the stage roles themselves are test_kv_sharing.py's, and a split whose stage
    # does not fit its DRAM is test_mistral_large_4_layout.py's.
    adapter = get_adapter("mistral_large_4")
    for counts in ([10, 10, 10, 6, 9, 9, 9, 9], [12, 12, 16, 32], [36, 4, 32]):
        monkeypatch.setenv("PREFILL_PP_LAYER_COUNTS", ",".join(map(str, counts)))
        for first, count in compute_layer_split(MistralLarge4Config.NUM_LAYERS, len(counts)):
            adapter.check_binding(_params(first, count), BLACKHOLE_DRAM)


def test_build_runtime_checks_the_binding_and_nothing_is_pending(monkeypatch, expect_error):
    # KV sharing (.2.7) was the last pending feature; build_runtime's start-up is test_mistral_large_4_startup.py's.
    monkeypatch.setattr(DramBanks, "of", classmethod(lambda cls, mesh_device: BLACKHOLE_DRAM))
    adapter = get_adapter("mistral_large_4")
    hf_config = adapter.load_hf_config()
    with expect_error(ValueError, "runs on 4x4 tray-half stages"):
        adapter.build_runtime(
            mesh_device=MESH_WITH_8_DRAM_BANKS, hf_config=hf_config, params=_params(mesh_shape=(6, 4))
        )
    assert mistral_large_4.PENDING_FEATURES == ()


def test_each_stage_allocates_a_kvpe_slot_per_layer_and_an_index_slot_per_full_layer(monkeypatch):
    """The shared DSA allocation (allocate_dsa_kv_caches), in this model's own format: over the eight 9-layer stages,
    one KVPE slot per layer (72, the nine layers that read layer 35's KV included: each writes the record into its own
    slot) and one indexer-key slot per full-indexer layer (44: the consumers own an indexer)."""
    seen = []
    monkeypatch.setattr(kv_cache_utils, "init_mla_kv_cache", lambda **kw: seen.append(("kvpe", kw)) or "kvpe")
    monkeypatch.setattr(kv_cache_utils, "init_kvpe_cache", lambda **kw: seen.append(("index", kw)) or "index")
    adapter = get_adapter("mistral_large_4")
    hf_config = adapter.load_hf_config()
    kvpe_layers, index_layers = [], []
    for stage in range(NUM_STAGES):
        params = _params(9 * stage, 9)
        seen.clear()
        caches = adapter.allocate_kv_cache(mesh_device=MESH_WITH_8_DRAM_BANKS, hf_config=hf_config, params=params)
        assert (caches.kvpe, caches.index) == ("kvpe", "index")
        (_, kvpe), (_, index) = seen
        assert kvpe["cache_format"] == MlaKvCacheFormat.SCALED_FP8
        assert index["kvpe_cache_head_dim"] == MistralLarge4Config.INDEX_HEAD_DIM
        for kw in (kvpe, index):
            assert (kw["tp_axis"], kw["sp_axis"], kw["num_users"]) == (params.tp_axis, params.sp_axis, params.num_users)
        kvpe_layers.append(kvpe["num_kvpe_cache_layers"])
        index_layers.append(index["num_kvpe_cache_layers"])
    assert kvpe_layers == [9] * NUM_STAGES
    stage_full = [sum(l not in SHARED_INDEXER_LAYERS for l in range(9 * s, 9 * s + 9)) for s in range(NUM_STAGES)]
    assert index_layers == stage_full and sum(index_layers) == 72 - len(SHARED_INDEXER_LAYERS)


def test_the_table_publishes_every_consumer_on_its_own_rows():
    """The migration table keeps the model's layer axis: a KV-sharing consumer owns its KVPE slot like any layer
    (TtPrefillRuntime.kv_table_layer_rows maps nothing), and the index-key config lists every full-indexer layer,
    consumers included, in the count the caches are sized to."""
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank, indexer_layer_is_reused
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    hf_config = get_adapter("mistral_large_4").load_hf_config()
    assert TtPrefillRuntime.kv_table_layer_rows(None, None) is None
    # build_kv_chunk_table's index_layer_ids over the model's layers
    index_layer_ids = [l for l in range(72) if not indexer_layer_is_reused(hf_config, l)]
    assert set(KV_CONSUMER_LAYERS) <= set(index_layer_ids)
    assert len(index_layer_ids) == full_indexer_rank(hf_config, 72) == 72 - len(SHARED_INDEXER_LAYERS)


# ---------------------------------------------------------------------------------------------------
# ttMLA itself refuses what it does not compute, so a layer built straight from the config (not through
# adapter.build_runtime) cannot run as a different layer.
# ---------------------------------------------------------------------------------------------------
def _direct_q_only_config():
    """The model's config with SSMax and LeRoPE switched off: what is left is direct Q with the per-layer schedules."""
    config = mistral_large_4_hf_config()
    config.ssmax_scaling = False
    config.lerope = False
    return config


def test_tt_mla_builds_a_kv_sharing_layer_and_refuses_what_it_cannot_share(expect_error):
    """Layer 39 attends to layer 35's KV (tt/mla/kv_sharing.py): accepted as a dense direct-Q NoPE layer; refused
    when the config also merges q_a with a kv_a it does not have."""
    config = _direct_q_only_config()
    assert config.kv_source_layers[39] == 35
    ttMLA.check_supported(config, 39, has_indexer=False, tp_factor=4)
    config.mla_merge_qkv_a = True
    with expect_error(ValueError, "attends to layer 35's KV, so it has no kv_a to merge"):
        ttMLA.check_supported(config, 39, has_indexer=False, tp_factor=4)


def test_tt_mla_refuses_a_per_layer_nope_layer_with_a_q_latent(expect_error):
    # pad_nope_layer_weights pads the direct-Q q_proj only: a q latent's q_b_proj would stay 128 wide per head.
    config = _direct_q_only_config()
    config.q_lora_rank = 2048
    with expect_error(ValueError, "a per-layer NoPE layer \\(no_rope_layers\\) needs direct Q"):
        ttMLA.check_supported(config, 3, has_indexer=False, tp_factor=4)
    ttMLA.check_supported(config, 2, has_indexer=True, tp_factor=4)  # a RoPE layer of the same config


# ---------------------------------------------------------------------------------------------------
# Per-layer NoPE: ttMLA picks each layer's layout from no_rope_layers when the layer is built.
# ---------------------------------------------------------------------------------------------------
def test_tt_mla_layer_config_follows_the_no_rope_schedule():
    config = mistral_large_4_hf_config()
    nope_layers = []
    for layer_idx in range(MistralLarge4Config.NUM_LAYERS):
        layer = ttMLA.layer_config(config, layer_idx)
        if layer is config:  # a RoPE layer is built from the model's config itself
            assert not ttMLA.is_nope_layer(config, layer_idx)
            continue
        nope_layers.append(layer_idx)
        assert ttMLA.is_nope_layer(config, layer_idx)
        # Kimi K3's NoPE layout: q is nope only (64 + 64), the 64 rope columns stay in the record, unrotated;
        # the layer's indexer has no RoPE.
        assert (layer.mla_use_nope, layer.qk_nope_head_dim, layer.qk_rope_head_dim) == (True, 128, 64)
        assert layer.index_rope_dim == 0
        assert (layer.kv_lora_rank, layer.num_attention_heads, layer.q_lora_rank) == (512, 64, None)
        assert ttMLA.layer_config(layer, layer_idx) is layer  # already this layer's config
    assert nope_layers == list(range(3, 72, 4))
    # The model's config is not edited.
    assert (config.qk_nope_head_dim, config.index_rope_dim, len(config.no_rope_layers)) == (64, 64, 72)
    assert not hasattr(config, "mla_use_nope")


def test_tt_mla_layer_config_leaves_models_without_a_schedule_alone():
    """Kimi K3 / K3.1 (model-wide mla_use_nope) and GLM-5.3 have no no_rope_layers: every layer is built from the
    model's config object itself."""
    for config in (kimi_k3_hf_config(), kimi_k3_1_hf_config(), glm_5_3_hf_config()):
        for layer_idx in (0, 3, 7):
            assert not ttMLA.is_nope_layer(config, layer_idx)
            assert ttMLA.layer_config(config, layer_idx) is config


def test_tt_mla_accepts_a_nope_layer_with_and_without_its_indexer():
    config = _direct_q_only_config()
    for has_indexer in (False, True):
        ttMLA.check_supported(config, 3, has_indexer=has_indexer, tp_factor=4)


def test_tt_mla_refuses_both_nope_layouts_at_once(expect_error):
    config = _direct_q_only_config()
    config.mla_use_nope = True
    with expect_error(ValueError, "different layouts"):
        ttMLA.check_supported(config, 3, has_indexer=False, tp_factor=4)


def test_tt_mla_accepts_a_direct_q_layer_and_refuses_what_direct_q_cannot_do(expect_error):
    config = _direct_q_only_config()
    for has_indexer in (False, True):  # a direct-Q layer's indexer takes its queries from the hidden state
        ttMLA.check_supported(config, 0, has_indexer=has_indexer, tp_factor=4)
    with expect_error(ValueError, "tp_factor > 1"):
        ttMLA.check_supported(config, 0, has_indexer=False, tp_factor=1)
    config.mla_merge_qkv_a = True
    with expect_error(ValueError, "mla_merge_qkv_a"):
        ttMLA.check_supported(config, 0, has_indexer=False, tp_factor=4)


def test_tt_mla_constructor_refuses_a_layer_of_the_model_config_it_cannot_build(expect_error):
    """The check is in the constructor and the cache build, before either touches a device: layer 39 reads layer 35's
    KV, so a config that merges q_a with kv_a cannot build it."""
    mesh = types.SimpleNamespace(shape=(4, 4), arch=lambda: None)
    config = mistral_large_4_hf_config()
    config.mla_merge_qkv_a = True
    with expect_error(ValueError, "attends to layer 35's KV, so it has no kv_a to merge"):
        ttMLA(config, {}, mesh, layer_idx=39, has_indexer=True)
    with expect_error(ValueError, "attends to layer 35's KV, so it has no kv_a to merge"):
        ttMLA.build_ttnn_cache({}, Path("unused"), mesh, config, 39, 2560, has_indexer=True)


def test_tt_mla_accepts_the_model_config_dense_layers_and_keeps_ssmax_on_direct_q(expect_error):
    """With SSMax and LeRoPE on (the model's own config), a dense RoPE layer and a dense NoPE layer pass; SSMax
    on a model with a q latent is refused, since it is applied to the rows of a direct Q."""
    config = mistral_large_4_hf_config()
    assert (config.ssmax_scaling, config.lerope) == (True, True)
    for layer_idx in (0, 3):
        ttMLA.check_supported(config, layer_idx, has_indexer=False, tp_factor=4)
    config.q_lora_rank = 2048
    with expect_error(ValueError, "ssmax_scaling"):
        ttMLA.check_supported(config, 0, has_indexer=False, tp_factor=4)


def test_tt_mla_check_leaves_q_lora_models_alone():
    """GLM-5.3 (q_lora_rank set, none of the Mistral-only fields) passes dense and sparse, at any TP."""
    config = glm_5_3_hf_config()
    for has_indexer in (False, True):
        for tp_factor in (1, 4):
            ttMLA.check_supported(config, 0, has_indexer=has_indexer, tp_factor=tp_factor)


def test_ssmax_weight_name():
    assert ttMLA.weight_names(ssmax=False) == ttMLA.MLA_WEIGHT_NAMES
    assert ttMLA.weight_names(direct_q=True, ssmax=True) == ttMLA.weight_names(direct_q=True) + ["ssmax"]


def test_direct_q_weight_names():
    assert ttMLA.weight_names() == ttMLA.MLA_WEIGHT_NAMES
    direct = ttMLA.weight_names(direct_q=True)
    assert "q_proj" in direct and not set(direct) & set(ttMLA.Q_LORA_WEIGHT_NAMES)
    assert set(direct) - {"q_proj"} == set(ttMLA.MLA_WEIGHT_NAMES) - set(ttMLA.Q_LORA_WEIGHT_NAMES)


def test_golden_kvpe_layer_maps_kv_sharing_consumers_to_their_source():
    """The KV gate's golden for a layer's slot: a KV-sharing consumer's slot holds its source's record, so its golden is
    the source's; every other layer, and every layer of a model without a KV-sharing schedule, is its own."""
    from models.demos.deepseek_v3_d_p.tt.runners.prefill_kv_validation import golden_kvpe_layer

    consumers = [39, 43, 47, 51, 55, 59, 63, 67, 71]
    mapped = {layer: golden_kvpe_layer(MistralLarge4Config, layer) for layer in range(72)}
    assert mapped == {layer: 35 if layer in consumers else layer for layer in range(72)}
    assert golden_kvpe_layer(types.SimpleNamespace(), 39) == 39


def test_serving_golden_covers_every_kv_slot(expect_error):
    """The serving golden names exactly the tokens whose KV it holds (the producer replays its token_ids, the KV gate
    reads its rows over the span load_trace_golden_span gives), and every layer's KV slot has a golden: a KV-sharing
    consumer's is its source's, since its slot holds that record and the trace writes no stream for it."""
    import torch
    from safetensors import safe_open

    from models.demos.common.prefill.runners.runner_utils import load_trace_golden_span, load_trace_token_ids
    from models.demos.deepseek_v3_d_p.tt.runners.prefill_kv_validation import (
        _load_golden_kv_post,
        golden_kvpe_layer,
        kvpe_golden_present,
    )

    adapter = get_adapter("mistral_large_4")
    golden = Path(adapter.prefill_trace_default)
    if not (golden / "metadata.json").is_file():
        pytest.skip(f"no serving golden at {golden}")
    token_ids = load_trace_token_ids(golden)
    rows = 8192  # 60 prompt tokens + 8132 of the 8133 completion tokens: the last one is never fed back
    assert len(token_ids) == rows and load_trace_golden_span(golden) == (0, rows)
    assert _load_golden_kv_post(golden, 0, rows).shape == (rows, 576)
    with expect_error(FileNotFoundError, re.escape(f"shards cover only {rows} of rows [0,{rows + 1})")):
        _load_golden_kv_post(golden, 0, rows + 1)
    consumers = [39, 43, 47, 51, 55, 59, 63, 67, 71]
    assert [layer for layer in range(72) if not kvpe_golden_present(golden, layer)] == consumers
    assert all(kvpe_golden_present(golden, golden_kvpe_layer(MistralLarge4Config, layer)) for layer in range(72))

    # The token_ids are the tokens of the KV rows: the checkpoint's embedding of token_ids[r] is the trace's layer-0
    # input row r, bit for bit, on the prompt/completion seam (59|60), the trace's shard seam (4095|4096) and the end.
    checkpoint = Path(adapter.hf_model_default)
    index = checkpoint / "consolidated.safetensors.index.json"
    if not index.is_file():
        pytest.skip(f"no checkpoint index at {index}")
    shard = json.loads(index.read_text())["weight_map"]["tok_embeddings.weight"]
    with safe_open(checkpoint / shard, "pt") as f:
        table = f.get_slice("tok_embeddings.weight")
        embedded = {
            r: table[token_ids[r] : token_ids[r] + 1][0] for r in (0, 58, 59, 60, 61, 62, 4095, 4096, 8190, 8191)
        }
    for start in (0, 4096):
        stream = golden / "decoder_io" / "decoder_input_layer_0" / f"rows_{start:08d}_{start + 4096:08d}.safetensors"
        with safe_open(stream, "pt") as f:
            (key,) = f.keys()
            trace_rows = f.get_slice(key)
            for r in [r for r in embedded if start <= r < start + 4096]:
                assert torch.equal(trace_rows[r - start : r - start + 1][0], embedded[r]), f"row {r}"
