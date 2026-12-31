# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks for the MLA (DFlash2) drafter's prefill path: no device needed.

    pytest models/demos/deepseek_v3_d_p/tests/dflash_prefill/test_dflash_mla_host.py -svv

* config parsing: MLA detection and fail-closed ``num_target_layers``;
* the device rope table (``mla/rope.get_cos_sin_matrix`` on the drafter's hf config) equals TorchSpec's YaRN
  as blaze's golden computes it -- the device and decode must rotate k_pe identically;
* checkpoint loading keeps only the MLA prefill subset and normalizes ``context_norm`` to ``hidden_norm``.
"""

from types import SimpleNamespace

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.dflash_prefill.mla_latent import (
    context_latents,
    rope_interleaved,
    rope_tables,
    synthetic_prefill_state_dict,
)
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import (
    DFlashDrafterConfig,
    kimi_k3_dflash2_mla_config,
)
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.utils import build_drafter_rope_hf_config, load_drafter_state_dict


def _hf_dflash2(**overrides):
    """A config.json shaped as TorchSpec writes DFlash2 (MLA). Unverified against the real checkpoint."""
    c = dict(
        architectures=["DFlash2DraftModel"],
        attention_mode="mla",
        hidden_size=7168,
        layer_types=["sliding_attention"] * 4 + ["full_attention"],
        sliding_window=4096,
        num_attention_heads=64,
        num_key_value_heads=64,
        num_hidden_layers=5,
        num_target_layers=93,
        rms_norm_eps=1e-5,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        v_head_dim=128,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 32.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 32768,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        rope_theta=50000.0,
        dflash_config={"target_layer_ids": [19, 37, 66, 78, 90], "block_size": 8, "mask_token_id": 163592},
    )
    c.update(overrides)
    return SimpleNamespace(**c)


def test_mla_config_parses_dflash2():
    cfg = DFlashDrafterConfig.from_hf_config(_hf_dflash2())
    assert cfg.is_mla and cfg.latent_dim == 576 and cfg.rope_dim == 64
    assert cfg.target_layer_ids == (19, 37, 66, 78, 90)
    assert cfg.num_target_layers == 93 and cfg.num_hidden_layers == 5
    assert (cfg.rope_theta, cfg.rope_factor, cfg.rope_orig_max_pos) == (50000.0, 32.0, 32768)
    assert cfg.rope_yarn_amplitude == 1.0
    assert cfg == kimi_k3_dflash2_mla_config(), "the preset and a TorchSpec-shaped config.json must agree"


@pytest.mark.parametrize(
    "drop, arch",
    [("attention_mode", ["DFlash2DraftModel"]), ("attention_mode", ["SomethingElse"])],
    ids=["by-architecture", "by-kv_lora_rank"],
)
def test_mla_mode_detection_fallbacks(drop, arch):
    c = _hf_dflash2(architectures=arch)
    delattr(c, drop)
    assert DFlashDrafterConfig.hf_attention_mode(c) == "mla"


def test_mla_num_target_layers_is_fail_closed():
    c = _hf_dflash2()
    delattr(c, "num_target_layers")
    assert DFlashDrafterConfig.from_hf_config(c).num_target_layers is None


def test_mla_target_layer_ids_is_fail_closed(expect_error):
    """Missing or empty target_layer_ids must raise rather than silently substituting K3's preset taps."""
    c = _hf_dflash2(dflash_config={"block_size": 5})
    with expect_error(ValueError, "target_layer_ids"):
        DFlashDrafterConfig.from_hf_config(c)
    c_empty = _hf_dflash2(dflash_config={"target_layer_ids": []})
    with expect_error(ValueError, "target_layer_ids"):
        DFlashDrafterConfig.from_hf_config(c_empty)


@pytest.mark.parametrize("taps", [[83, 83], [7, 93], [-1, 91], [7.5, 91], [True, 91]])
def test_invalid_fc_taps_rejected_before_partitioning(taps, expect_error):
    with expect_error(ValueError, "target_layer_ids"):
        DFlashDrafterConfig.from_hf_config(_hf_dflash2(dflash_config={"target_layer_ids": taps}))


def test_k3_tap_ownership_uses_next_attention_input(expect_error):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime

    rt = TtKimiK3Runtime.__new__(TtKimiK3Runtime)
    rt.hf_config = SimpleNamespace(num_hidden_layers=93)
    rt.config = SimpleNamespace(first_layer_idx=84, num_layers=9, is_last_rank=True, kv_only_last_layer=True)
    cfg = kimi_k3_dflash2_mla_config(target_layer_ids=(7, 91, 83))
    assert rt._dflash_owned_targets(cfg) == (91, 83)
    # Target 92 is a valid verifier index, but its K3 tap would require a nonexistent layer 93.
    rt.config.kv_only_last_layer = False
    with expect_error(ValueError, "unavailable verifier layer 93"):
        rt._dflash_owned_targets(kimi_k3_dflash2_mla_config(target_layer_ids=(7, 92)))


@pytest.mark.parametrize("has_indexer", [False, True])
def test_k3_drafter_declared_parent(tmp_path, has_indexer, expect_error):
    import json

    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime

    rt = TtKimiK3Runtime.__new__(TtKimiK3Runtime)
    rt.hf_config = SimpleNamespace(has_indexer=has_indexer, num_hidden_layers=93, hidden_size=7168)
    rt.config = SimpleNamespace(first_layer_idx=12, num_layers=12, is_last_rank=False, kv_only_last_layer=False)
    for parent, k31 in (("moonshotai/Kimi-K3-2.8T", False), ("moonshotai/Kimi-K3.1-Pro", True)):
        (tmp_path / "config.json").write_text(json.dumps(vars(_hf_dflash2(base_model=parent))))
        cfg = DFlashDrafterConfig.from_pretrained(str(tmp_path))
        if k31 == has_indexer:
            assert rt._dflash_owned_targets(cfg) == (19,)
        else:
            with expect_error(ValueError, "base_model"):
                rt._dflash_owned_targets(cfg)


def test_k3_pp8_first_stage_forwards_zero_partial(monkeypatch):
    import ttnn
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_drafter import TtDFlashDrafter
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime

    rt = TtKimiK3Runtime.__new__(TtKimiK3Runtime)
    rt.hf_config = SimpleNamespace(num_hidden_layers=93)
    rt.config = SimpleNamespace(
        first_layer_idx=0,
        num_layers=12,
        is_first_rank=True,
        is_last_rank=False,
        kv_only_last_layer=False,
        dflash_enabled=True,
        mtp_levels=0,
        forward_chunks=1,
        chunk_size=2560,
        max_seq_len=5120,
        num_users=1,
        use_trace=False,
    )
    rt.drafter = TtDFlashDrafter.__new__(TtDFlashDrafter)
    rt.drafter.owned_target_layer_ids = rt._dflash_owned_targets(kimi_k3_dflash2_mla_config())
    assert rt.drafter.owned_target_layer_ids == ()
    rt.drafter._running_sharded = rt.drafter._reduced_accum = None
    hidden = object()
    rt.model_built = True
    rt.model = SimpleNamespace(receives_indexer_indices=False, forward=lambda *args, **kwargs: hidden)
    rt._ssmax_table = None
    rt.mtp_predictor = rt._on_layer_complete = rt._on_layer_hidden = rt._layer_completion_sink = None
    rt._trace_d2h_service = (
        rt._trace_metadata_msg
    ) = rt._trace_metadata = rt._trace_indices_in = rt._trace_mtp_geometry = None
    rt.make_chunk_input = lambda tokens: tokens
    rt._make_partial_placeholder = lambda: torch.zeros(1, 1, 32, 32)
    freed = []
    monkeypatch.setattr(ttnn, "deallocate", freed.append)
    caches = SimpleNamespace(kvpe=None, index=None)

    out, partial = rt.prefill_chunk(object(), caches, slot_id=0, actual_start=0, actual_end=2560)
    assert out is hidden and partial.count_nonzero() == 0

    rt.config.use_trace = True
    rt._prepare_trace_inputs()
    zero = rt._trace_partial_in
    assert zero.count_nonzero() == 0
    for _ in range(2):  # warm compile and capture
        assert rt._forward_traced(caches) is hidden
        assert rt._trace_partial_out is zero
    assert all(t is not zero for t in freed)


def test_output_tap_requires_a_full_final_layer(expect_error):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    rt = TtPrefillRuntime.__new__(TtPrefillRuntime)
    rt.hf_config = SimpleNamespace(num_hidden_layers=61)
    rt.config = SimpleNamespace(first_layer_idx=48, num_layers=13, is_last_rank=True, kv_only_last_layer=True)
    cfg = kimi_k3_dflash2_mla_config(num_target_layers=61, target_layer_ids=(1, 60))
    with expect_error(ValueError, "KV-only last layer"):
        rt._dflash_owned_targets(cfg)
    rt.config.kv_only_last_layer = False
    assert rt._dflash_owned_targets(cfg) == (60,)


@pytest.mark.parametrize("shape", [(64, 64), (64, 192), (128, 64), (1, 64, 128)])
def test_fc_shape_checked_before_loading_rank_local_slice(shape, expect_error):
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_mla_drafter import TtDFlashMlaDrafter

    drafter = TtDFlashMlaDrafter.__new__(TtDFlashMlaDrafter)
    drafter.config = kimi_k3_dflash2_mla_config(hidden_size=64, target_layer_ids=(7, 91))
    drafter.owned_target_layer_ids = (7,)
    drafter.build_kv_tail = False
    with expect_error(ValueError, "fc.weight shape"):
        drafter._load_weights({"fc.weight": torch.empty(shape)})


def test_warm_cache_checks_checkpoint_fc_shape(tmp_path, monkeypatch, expect_error):
    from safetensors.torch import save_file

    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    monkeypatch.setenv("PREFILL_DFLASH_TTNN_CACHE", str(tmp_path / "cache"))
    rt = TtPrefillRuntime.__new__(TtPrefillRuntime)
    rt.config = SimpleNamespace(mesh_shape=(4, 4), tp_axis=1, tp_factor=4, is_last_rank=False)
    cfg = kimi_k3_dflash2_mla_config(hidden_size=64, target_layer_ids=(7, 91))
    cached = SimpleNamespace(check_cache_complete=lambda *args, **kwargs: True)

    def resolve(width):
        save_file({"fc.weight": torch.zeros(64, width)}, tmp_path / "model.safetensors")
        return rt._resolve_dflash_weight_cache(str(tmp_path), cfg, cached, owned_target_layer_ids=(7,))

    assert resolve(128)[1]
    with expect_error(ValueError, "fc.weight shape"):
        resolve(192)


def test_dflash_tp_shard_kv_follows_verifier_mla_and_indexer():
    """With config.tp_shard_kv=None on a DSA model (K3.1), _dflash_tp_shard_kv must resolve True to match
    MLA.set_tp_shard_kv(None) instead of falling back to bool(None) == False."""
    from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import kimi_k3_1_hf_config
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    rt = TtPrefillRuntime.__new__(TtPrefillRuntime)
    rt.config = SimpleNamespace(tp_shard_kv=None, mesh_shape=(4, 4), tp_axis=1)
    rt.hf_config = kimi_k3_1_hf_config()
    rt.model = SimpleNamespace(layers=[])
    assert rt._dflash_tp_shard_kv() is True

    # A built MLA layer's resolved tp_shard_kv takes precedence.
    rt.model = SimpleNamespace(
        layers=[SimpleNamespace(attention=SimpleNamespace(mla=SimpleNamespace(tp_shard_kv=False)))]
    )
    assert rt._dflash_tp_shard_kv() is False

    # Non-DSA model with tp_shard_kv=None stays replicated.
    rt.model = SimpleNamespace(layers=[])
    rt.hf_config = SimpleNamespace()
    assert rt._dflash_tp_shard_kv() is False


def test_resolve_mla_kv_lora_rank_reads_checkpoint_config(tmp_path, monkeypatch):
    import json

    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_kv_validation import _resolve_mla_kv_lora_rank

    assert _resolve_mla_kv_lora_rank(608, kv_lora_rank=512) == 512
    (tmp_path / "config.json").write_text(json.dumps({"kv_lora_rank": 384, "qk_rope_head_dim": 96}))
    monkeypatch.setenv("DFLASH_HF_MODEL", str(tmp_path))
    assert _resolve_mla_kv_lora_rank(480) == 384


def test_context_feature_uses_high_bw_all_gather_with_persistent_scratch(monkeypatch):
    """_context_feature uses high_bw_all_gather into persistent DRAM scratch when topology covers tp_axis
    (without deallocating scratch on release), and falls back to ttnn.all_gather on 1D-distributed inputs."""
    import ttnn
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_drafter import TtDFlashDrafter

    def _fake_tensor(shape, rank_dims):
        topo = SimpleNamespace(distribution_shape=lambda: [4] * rank_dims, placements=lambda: [0] * rank_dims)
        return SimpleNamespace(shape=shape, dtype="bf16", layout="tile", tensor_topology=lambda: topo)

    allocated, deallocated, calls = [], [], []
    monkeypatch.setattr(
        ttnn,
        "empty",
        lambda shape, **kw: allocated.append(tuple(shape))
        or SimpleNamespace(shape=shape, dtype=kw["dtype"], layout=kw["layout"]),
    )
    monkeypatch.setattr(ttnn, "deallocate", lambda t: deallocated.append(t))
    monkeypatch.setattr(
        ttnn.experimental,
        "high_bw_all_gather",
        lambda x, **kw: calls.append(("high_bw", kw)) or SimpleNamespace(wrapper_of=kw["output_tensor"]),
    )
    monkeypatch.setattr(
        ttnn,
        "all_gather",
        lambda x, **kw: calls.append(("fallback", kw)) or SimpleNamespace(transient=True),
    )

    d = TtDFlashDrafter.__new__(TtDFlashDrafter)
    d.mesh_device = SimpleNamespace(shape=(4, 4))
    d.sp_factor, d.tp_factor, d.tp_axis, d.num_links, d.topology = 4, 4, 1, 2, "ring"
    d.cache_seq, d.chunk_size = 5120, 2560
    d._target_hidden_gathered = None
    d._target_hidden_from_scratch = False

    # 2D topology -> high_bw_all_gather allocates once across two chunks and release does NOT free scratch.
    d._finalize_sharded_partial = lambda *, in_place=False: (_fake_tensor((1, 1, 640, 1792), 2), not in_place)
    d.hidden_norm = lambda r: _fake_tensor((1, 1, 640, 1792), 2)
    out1 = d._context_feature(0, actual_end=2560, metadata=None)
    d._release_context_feature(out1)
    out2 = d._context_feature(2560, actual_end=5120, metadata=None)
    d._release_context_feature(out2)
    assert allocated == [(1, 1, 640, 7168)]
    assert [c[0] for c in calls] == ["high_bw", "high_bw"]
    assert out1 not in deallocated and out2 not in deallocated

    # 1D topology -> falls back to ttnn.all_gather and release deallocates the transient output.
    d.hidden_norm = lambda r: _fake_tensor((1, 1, 640, 1792), 1)
    out3 = d._context_feature(0, actual_end=2560, metadata=None)
    d._release_context_feature(out3)
    assert calls[-1][0] == "fallback"
    assert out3 in deallocated

    # The sliding-window MLA path gathers BF8 latent rows across SP into a separate persistent buffer.
    row = _fake_tensor((1, 1, 640, 576), 2)
    row.dtype = ttnn.bfloat8_b
    scratch = None
    for _ in range(5):
        gathered, scratch = d._gather_with_scratch(row, dim=2, axis=0, scratch=scratch)
        assert gathered.wrapper_of is scratch
        assert calls[-1] == ("high_bw", dict(dim=2, cluster_axis=0, output_tensor=scratch, num_links=2))
    assert allocated[1:] == [(1, 1, 2560, 576)]
    assert scratch not in deallocated


def test_gqa_config_unchanged():
    c = SimpleNamespace(
        architectures=["DFlashDraftModel"],
        hidden_size=7168,
        head_dim=128,
        num_attention_heads=64,
        num_key_value_heads=8,
        num_hidden_layers=6,
        num_target_layers=61,
        rms_norm_eps=1e-5,
        rope_scaling={"factor": 64.0, "original_max_position_embeddings": 4096},
        rope_theta=50000.0,
        dflash_config={"target_layer_ids": [1, 12, 24, 35, 47, 58]},
    )
    cfg = DFlashDrafterConfig.from_hf_config(c)
    assert not cfg.is_mla and cfg.rope_dim == 128 and cfg.num_key_value_heads == 8


def test_device_rope_table_matches_torchspec_yarn():
    """``rotary_embedding_indexed`` consumes ``get_cos_sin_matrix(interleave=True)``; it must equal the decode
    golden's interleaved-pair YaRN table (same frequencies, unit amplitude) at every position."""
    from models.demos.deepseek_v3_d_p.tt.mla.rope import get_cos_sin_matrix

    cfg = kimi_k3_dflash2_mla_config()
    n = 70_000  # past original_max_position_embeddings, where YaRN's ramp matters
    hf = build_drafter_rope_hf_config(cfg, max_seq_len=n)
    cos_dev, sin_dev = get_cos_sin_matrix(hf, interleave=True, num_positions=n)
    cos_ref, sin_ref = rope_tables(torch.arange(n), cfg)
    torch.testing.assert_close(cos_dev[0, 0, :n].float(), cos_ref, atol=2e-5, rtol=0)
    torch.testing.assert_close(sin_dev[0, 0, :n].float(), sin_ref, atol=2e-5, rtol=0)


def test_rope_is_linear_so_amplitude_folds_into_kv_a():
    """``TtDFlashMlaDrafter`` folds a non-unit YaRN amplitude into kv_a's k_pe rows; that is exact only because
    rope(s * x) == s * rope(x). Pin it, since a future rope with a bias/clamp would silently break the fold."""
    cfg = kimi_k3_dflash2_mla_config(rope_mscale=0.707)
    cos, sin = rope_tables(torch.arange(64), cfg)
    x = torch.randn(64, 64)
    unit = kimi_k3_dflash2_mla_config()
    cos1, sin1 = rope_tables(torch.arange(64), unit)
    torch.testing.assert_close(
        rope_interleaved(x, cos, sin), rope_interleaved(x * cfg.rope_yarn_amplitude, cos1, sin1), atol=1e-5, rtol=0
    )


def test_reference_latent_shapes_and_position_offset():
    """A chunk at offset ``start`` matches the same rows of a from-zero build (latent is token-parallel)."""
    cfg = kimi_k3_dflash2_mla_config(hidden_size=256, num_hidden_layers=2, target_layer_ids=(19, 37))
    sd = synthetic_prefill_state_dict(cfg)
    taps = [torch.randn(96, cfg.hidden_size) for _ in cfg.target_layer_ids]
    full = context_latents(sd, taps, cfg)
    assert full.shape == (2, 96, 576)
    tail = context_latents(sd, [t[64:] for t in taps], cfg, start=64)
    torch.testing.assert_close(tail, full[:, 64:], atol=1e-4, rtol=0)


def test_load_state_dict_keeps_mla_subset_and_renames_context_norm(tmp_path):
    from safetensors.torch import save_file

    cfg = kimi_k3_dflash2_mla_config(hidden_size=64, num_hidden_layers=2, target_layer_ids=(19, 37))
    sd = synthetic_prefill_state_dict(cfg)
    sd["context_norm.weight"] = sd.pop("hidden_norm.weight")
    sd["layers.0.self_attn.q_a_proj.weight"] = torch.zeros(8, 64)  # decode-only: must not be loaded
    sd["layers.0.attention_conv.base_kernel"] = torch.zeros(2, 2, 64)
    save_file({k: v.contiguous() for k, v in sd.items()}, str(tmp_path / "model.safetensors"))

    tail = load_drafter_state_dict(str(tmp_path), build_kv_tail=True, attention_mode="mla")
    assert set(tail) == {
        "fc.weight",
        "hidden_norm.weight",
        *(f"layers.{i}.self_attn.{n}.weight" for i in range(2) for n in ("kv_a_proj_with_mqa", "kv_a_layernorm")),
    }
    assert set(load_drafter_state_dict(str(tmp_path), build_kv_tail=False, attention_mode="mla")) == {"fc.weight"}


def test_dflash_non_first_rank_claims_persistent_packed_input(monkeypatch):
    """Non-first traced DFlash ranks must expose a persistent packed input buffer so row-block D2D
    boundaries (sc4_rr) drain into a single whole-mesh buffer and _stage_trace_inputs preserves it."""
    import models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime as rt_mod
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    class _FakeTensor:
        def __init__(self, addr):
            self._addr = addr

        def is_allocated(self):
            return True

        def buffer_address(self):
            return self._addr

    copied, deallocated = [], []
    monkeypatch.setattr(rt_mod.ttnn, "copy", lambda src, dst: copied.append((src, dst)))
    monkeypatch.setattr(rt_mod.ttnn, "deallocate", lambda t: deallocated.append(t))

    packed_buf = _FakeTensor(1001)
    hidden_buf = _FakeTensor(1002)
    partial_buf = _FakeTensor(1003)
    sliced_hidden, sliced_partial = _FakeTensor(2001), _FakeTensor(2002)

    rt = TtPrefillRuntime.__new__(TtPrefillRuntime)
    rt.config = SimpleNamespace(dflash_enabled=True, is_first_rank=False, mtp_levels=0)
    rt._trace_packed_input = packed_buf
    rt._trace_input = hidden_buf
    rt._trace_partial_in = partial_buf
    rt._input_is_caller_filled = False
    rt._packed_input_is_caller_filled = False
    rt._metadata_staged = True
    rt._unpack_activation = lambda t: (sliced_hidden, sliced_partial)

    claimed = rt.claim_persistent_input()
    assert claimed is packed_buf
    assert rt._packed_input_is_caller_filled is True
    assert rt._input_is_caller_filled is False

    # Replaying with the claimed buffer preserves it while still unpacking + staging both halves.
    rt._stage_trace_inputs(packed_buf, metadata_msg=None)
    assert packed_buf not in deallocated
    assert (sliced_partial, partial_buf) in copied
    assert (sliced_hidden, hidden_buf) in copied
    assert sliced_partial in deallocated and sliced_hidden in deallocated

    # Passing a non-persistent packed tensor still deallocates it after unpacking.
    deallocated.clear()
    rt._metadata_staged = True
    transient = _FakeTensor(9999)
    rt._stage_trace_inputs(transient, metadata_msg=None)
    assert transient in deallocated


def test_kv_a_uses_bfloat8_b_and_tuned_640_program_config():
    """kv_a_proj_with_mqa matches the verifier: bfloat8_b weights and the (11,10) ibw=14 program config at seq=640."""
    import ttnn
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import kimi_k3_1_dflash2_mla_config
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_mla_drafter import (
        KV_A_WEIGHT_DTYPE,
        TtDFlashMlaDrafter,
    )

    assert KV_A_WEIGHT_DTYPE == ttnn.bfloat8_b

    d = TtDFlashMlaDrafter.__new__(TtDFlashMlaDrafter)
    d.config = kimi_k3_1_dflash2_mla_config()
    cfg640 = d._kv_a_program_config(640)
    assert cfg640 is not None
    assert (cfg640.compute_with_storage_grid_size.x, cfg640.compute_with_storage_grid_size.y) == (11, 10)
    assert (cfg640.in0_block_w, cfg640.per_core_M, cfg640.per_core_N) == (14, 2, 2)
    assert (cfg640.out_subblock_h, cfg640.out_subblock_w) == (2, 2)
    # Larger chunks or non-divisible synthetic hidden dims fall back to default blocking.
    assert d._kv_a_program_config(1280) is None
    d.config = kimi_k3_1_dflash2_mla_config(hidden_size=256)
    assert d._kv_a_program_config(640) is None


def test_mla_config_parses_sliding_windows_and_fails_closed(expect_error):
    """MLA config parsing reads per-layer attention windows from layer_types + sliding_window and fails closed."""
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import kimi_k3_1_dflash2_mla_config

    base = dict(
        architectures=["DFlash2DraftModel"],
        hidden_size=7168,
        v_head_dim=128,
        num_attention_heads=96,
        num_hidden_layers=5,
        num_target_layers=93,
        rms_norm_eps=1e-5,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        rope_theta=50000.0,
        rope_scaling={
            "factor": 32.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 32768,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        dflash_config={"target_layer_ids": [7, 23, 51, 67, 83, 91], "block_size": 5, "mask_token_id": 163824},
    )
    k31 = DFlashDrafterConfig.from_hf_config(
        SimpleNamespace(**base, layer_types=["sliding_attention"] * 5, sliding_window=1024)
    )
    assert k31.layer_sliding_windows == (1024,) * 5
    assert k31.context_len == 1024
    assert k31 == kimi_k3_1_dflash2_mla_config()

    mixed = DFlashDrafterConfig.from_hf_config(
        SimpleNamespace(**base, layer_types=["sliding_attention"] * 4 + ["full_attention"], sliding_window=4096)
    )
    assert mixed.layer_sliding_windows == (4096, 4096, 4096, 4096, None)
    assert mixed.context_len == 4096

    with expect_error(ValueError, "layer_types or sliding_window"):
        DFlashDrafterConfig.from_hf_config(SimpleNamespace(**base))
    assert DFlashDrafterConfig.from_hf_config(SimpleNamespace(**base, sliding_window=1024)) == k31

    with expect_error(ValueError, "layer_types length"):
        DFlashDrafterConfig.from_hf_config(
            SimpleNamespace(**base, layer_types=["sliding_attention"] * 3, sliding_window=1024)
        )
    with expect_error(ValueError, "sliding_window"):
        DFlashDrafterConfig.from_hf_config(
            SimpleNamespace(**base, layer_types=["sliding_attention"] * 5, sliding_window=None)
        )
    with expect_error(ValueError, "unknown layer_type"):
        DFlashDrafterConfig.from_hf_config(SimpleNamespace(**base, layer_types=["bogus"] * 5, sliding_window=1024))


def test_missing_checkpoint_window_policy(tmp_path, expect_error):
    import json

    config = vars(_hf_dflash2(model_type="llama"))
    del config["layer_types"], config["sliding_window"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    with expect_error(ValueError, "layer_types or sliding_window"):
        DFlashDrafterConfig.from_pretrained(str(tmp_path))


def test_checkpoint_key_uses_staged_checksum(tmp_path, monkeypatch):
    import hashlib
    import os
    from pathlib import Path

    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    key = TtPrefillRuntime._dflash_checkpoint_key
    config = tmp_path / "config.json"
    config.write_text("{}")
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    original = key(tmp_path)
    manifest = tmp_path / "SHA256SUMS"
    manifest.write_text(f"{hashlib.sha256(b'weights').hexdigest()}  model.safetensors\n")
    path_open = Path.open

    def no_weight_reads(path, *args, **kwargs):
        assert path != weights
        return path_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", no_weight_reads)
        assert key(tmp_path) == original
        config.write_text('{"revision": 2}')
        assert key(tmp_path) != original

    config.write_text("{}")
    weights.write_bytes(b"changed")
    os.utime(manifest, (1, 1))
    assert key(tmp_path) != original


def test_drafter_weight_cache_complete_and_resolver(tmp_path, expect_error):
    """TtDFlashMlaDrafter.check_cache_complete checks fc slices, hidden_norm, and per-layer MLA tail files."""
    import ttnn
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import kimi_k3_1_dflash2_mla_config
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_drafter import WEIGHT_DTYPE
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_mla_drafter import (
        KV_A_WEIGHT_DTYPE,
        TtDFlashMlaDrafter,
    )
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    cfg = kimi_k3_1_dflash2_mla_config(num_hidden_layers=2)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    owned = (83, 91)
    assert not TtDFlashMlaDrafter.check_cache_complete(
        cache_dir, cfg, owned_target_layer_ids=owned, build_kv_tail=True, tp_factor=4, tp_axis=1
    )

    # Populate fc slices -> non-tail rank becomes complete, tail rank still incomplete.
    for tid in owned:
        TtDFlashMlaDrafter._cache_file(
            cache_dir, TtDFlashMlaDrafter._fc_cache_key(tid, 4, 1), WEIGHT_DTYPE, ttnn.TILE_LAYOUT
        ).write_bytes(b"ok")
    assert TtDFlashMlaDrafter.check_cache_complete(
        cache_dir, cfg, owned_target_layer_ids=owned, build_kv_tail=False, tp_factor=4, tp_axis=1
    )
    assert not TtDFlashMlaDrafter.check_cache_complete(
        cache_dir, cfg, owned_target_layer_ids=owned, build_kv_tail=True, tp_factor=4, tp_axis=1
    )

    # Populate hidden_norm + MLA tail files -> tail rank becomes complete.
    (cache_dir / "dflash.hidden_norm_weight_dtype_BFLOAT16_layout_ROW_MAJOR.tensorbin").write_bytes(b"ok")
    for p in TtDFlashMlaDrafter._tail_cache_files(cache_dir, cfg):
        assert KV_A_WEIGHT_DTYPE.name in p.name or "BFLOAT16" in p.name
        p.write_bytes(b"ok")
    assert TtDFlashMlaDrafter.check_cache_complete(
        cache_dir, cfg, owned_target_layer_ids=owned, build_kv_tail=True, tp_factor=4, tp_axis=1
    )

    # Resolver returns a writable cache dir beside the verifier's weight_cache_path.
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"hidden_size": 7168}')
    weights = ckpt / "model.safetensors"
    weights.write_bytes(b"first")
    first_key = TtPrefillRuntime._dflash_checkpoint_key(ckpt)
    weights.write_bytes(b"other")
    assert TtPrefillRuntime._dflash_checkpoint_key(ckpt) != first_key
    verifier_cache = tmp_path / "model_cache" / "hash123" / "mesh4x4.tpaxis1"
    verifier_cache.mkdir(parents=True)
    rt = TtPrefillRuntime.__new__(TtPrefillRuntime)
    rt.mesh_device = SimpleNamespace(get_device_ids=lambda: list(range(16)))
    rt.config = SimpleNamespace(
        weight_cache_path=verifier_cache, mesh_shape=(4, 4), tp_axis=1, tp_factor=4, is_last_rank=True
    )
    resolved, complete = rt._resolve_dflash_weight_cache(
        str(ckpt), cfg, TtDFlashMlaDrafter, owned_target_layer_ids=owned
    )
    assert resolved is not None and resolved.is_dir() and complete is False
    assert resolved.name == "mesh4x4.tpaxis1"

    # Multi-host seam stage (8/16 local chips) never writes an incomplete shard set on cache miss.
    rt.mesh_device = SimpleNamespace(get_device_ids=lambda: list(range(8)))
    seam_resolved, seam_complete = rt._resolve_dflash_weight_cache(
        str(ckpt), cfg, TtDFlashMlaDrafter, owned_target_layer_ids=owned
    )
    assert seam_resolved is None and seam_complete is False

    # Missing weights with weight_cache_path=None fail closed instead of uploading uninitialized tensors.
    d = TtDFlashMlaDrafter.__new__(TtDFlashMlaDrafter)
    d.config = kimi_k3_1_dflash2_mla_config(hidden_size=64, num_hidden_layers=2)
    d.weight_cache_path = None
    d.owned_target_layer_ids = owned
    d.build_kv_tail = True
    d.tp_axis, d.sp_axis = 1, 0
    d._mesh_mappers = lambda: (None, None)
    with expect_error(KeyError, "fc.weight"):
        d._load_weights({})

    # A cold writable cache must never stand in for a missing checkpoint tensor.
    d.weight_cache_path = resolved
    for key in ("kv_a_proj_with_mqa", "kv_a_layernorm"):
        sd = synthetic_prefill_state_dict(d.config)
        del sd[f"layers.1.self_attn.{key}.weight"]
        with expect_error(KeyError, key):
            d._load_weights(sd)
    assert not list(resolved.iterdir())


def test_separate_segment_zero_copy_d2d_handoff_and_in_place_finalize(monkeypatch):
    """Multi-plane models (Kimi-K3/K3.1) pass the DFlash partial as its own D2D segment with zero copies
    and finalize partials in place into _reduced_accum (or zero-op pass-through on 0-tap ranks)."""
    import models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_drafter as d_mod
    import models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime as rt_mod
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_drafter import TtDFlashDrafter
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime

    class _FakeTensor:
        def __init__(self, addr, spec="S"):
            self._addr = addr
            self.spec = spec

        def is_allocated(self):
            return True

        def buffer_address(self):
            return self._addr

    copied, deallocated, added = [], [], []
    monkeypatch.setattr(rt_mod.ttnn, "copy", lambda src, dst: copied.append((src, dst)))
    monkeypatch.setattr(rt_mod.ttnn, "deallocate", lambda t: deallocated.append(t))
    monkeypatch.setattr(d_mod.ttnn, "deallocate", lambda t: deallocated.append(t))
    monkeypatch.setattr(
        d_mod.ttnn,
        "add",
        lambda a, b, output_tensor=None: (added.append((a, b, output_tensor)), output_tensor or _FakeTensor(999))[1],
    )

    hidden_buf = _FakeTensor(101, spec="H")
    partial_in = _FakeTensor(102, spec="P")
    hidden_out = _FakeTensor(103, spec="H")
    partial_out = _FakeTensor(104, spec="P")

    rt = TtKimiK3Runtime.__new__(TtKimiK3Runtime)
    rt.config = SimpleNamespace(dflash_enabled=True, is_first_rank=False, mtp_levels=0)
    rt._trace_input = hidden_buf
    rt._trace_packed_input = None
    rt._trace_partial_in = partial_in
    rt._trace_output = hidden_out
    rt._trace_partial_out = partial_out
    rt._trace_indices_in = None
    rt._input_is_caller_filled = False
    rt._packed_input_is_caller_filled = False
    rt._extras_are_caller_filled = False
    rt._metadata_staged = True
    rt.model = SimpleNamespace(receives_indexer_indices=False)

    assert rt.dflash_partial_separate_segment is True
    assert rt.claim_persistent_input() is hidden_buf
    assert rt._input_is_caller_filled is True
    assert rt.claim_persistent_extras([_FakeTensor(500, spec="P")]) == [partial_in]
    assert rt._extras_are_caller_filled is True
    assert rt.trace_send_segments == [hidden_out, partial_out]

    # Staging when both input and extra partial are caller-filled performs ZERO copies and ZERO deallocates.
    rt._stage_chunk(
        hidden_buf,
        metadata_msg=None,
        mtp_tokens=None,
        mtp_id_segments=(),
        indexer_indices=None,
        dflash_partial=partial_in,
    )
    assert copied == []
    assert deallocated == []

    # Replay a short chunk with an empty tail. Socket drains can return fresh handles to claimed buffers.
    rt.config.num_users, rt.config.chunk_size, rt.config.sp_axis = 92, 2560, 0
    rt.hf_config, rt.mesh_device = object(), object()
    rt._packed_metadata = [object(), object()]
    rt._packed_mtp_geometries = None
    rt._write_packed_padding = lambda chunks: None
    writes = []
    monkeypatch.setattr(rt_mod, "write_chunk_metadata", lambda meta, bounds, **kw: writes.append(bounds))
    rt._stage_packed(
        _FakeTensor(101, spec="H"),
        [rt_mod.PrefillChunk(5, 2560, 2625), rt_mod.PrefillChunk(0, 0, 0)],
        dflash_partial=_FakeTensor(102, spec="P"),
    )
    assert writes == [(5, 2560, 2625), (92, 0, 2560)]
    assert copied == []
    assert deallocated == []

    # In-place finalize: (1) 0-tap rank passes through _running_sharded directly; (2) tap rank writes into _reduced_accum.
    drafter = TtDFlashDrafter.__new__(TtDFlashDrafter)
    drafter._reduced_accum = None
    drafter._running_sharded = partial_in
    drafter._running_owned = False
    assert drafter.export_partial(in_place=True) is partial_in
    assert added == []

    accum = _FakeTensor(201, spec="P")
    drafter._reduced_accum = accum
    drafter._running_sharded = partial_in
    drafter._running_owned = False
    assert drafter.export_partial(in_place=True) is accum
    assert added == [(accum, partial_in, accum)]
    assert partial_in not in deallocated


def test_uniform_sliding_window_and_snapshot_spec(monkeypatch):
    """DFlashDrafterConfig.uniform_sliding_window returns 1024 only when every layer shares the same
    positive window, and dflash_mla_spec carries sliding_window for Snapshot table export."""
    from dataclasses import replace

    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import kimi_k3_1_dflash2_mla_config
    from models.demos.deepseek_v3_d_p.tt.runners.kv_chunk_table import dflash_mla_spec
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    cfg = kimi_k3_1_dflash2_mla_config()
    assert cfg.uniform_sliding_window == 1024
    assert kimi_k3_1_dflash2_mla_config(target_layer_ids=(7,)).target_layer_ids == (7,)
    assert TtPrefillRuntime._dflash_sliding_window(cfg) == 1024

    mixed = replace(cfg, layer_sliding_windows=(1024, 1024, 1024, 1024, None))
    assert mixed.uniform_sliding_window is None

    monkeypatch.setenv("PREFILL_DFLASH_LINEAR_CACHE", "1")
    assert TtPrefillRuntime._dflash_sliding_window(cfg) is None
    monkeypatch.delenv("PREFILL_DFLASH_LINEAR_CACHE")

    spec = dflash_mla_spec(
        num_layers=cfg.num_hidden_layers,
        latent_dim=cfg.latent_dim,
        stage_layout=[],
        tp_deduped=True,
        sliding_window=cfg.uniform_sliding_window,
    )
    assert spec["sliding_window"] == 1024
    assert spec["kind"] == "mla"


@pytest.mark.parametrize("chunks", [2, 4])
@pytest.mark.parametrize("first_layer", [0, 48], ids=["tap-free-first", "downstream"])
def test_kimi_packed_trace_partial_shape(monkeypatch, chunks, first_layer):
    from unittest.mock import Mock

    import ttnn
    from models.demos.deepseek_v3_d_p.tt import tt_prefill_runtime as runtime
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime

    rt = TtKimiK3Runtime.__new__(TtKimiK3Runtime)
    rt.config = SimpleNamespace(
        first_layer_idx=first_layer,
        is_first_rank=first_layer == 0,
        chunk_size=2560,
        forward_chunks=chunks,
        sp_factor=4,
        tp_factor=4,
        dflash_enabled=True,
        mtp_levels=0,
        num_users=2,
        use_trace=True,
    )
    rt.hf_config = SimpleNamespace(hidden_size=7168)
    rt.mesh_device = object()
    rt.model = SimpleNamespace(set_trace_controller=Mock())
    rt.drafter = SimpleNamespace(owned_target_layer_ids=())
    rt.mtp_predictor = None
    rt._packed_ack_records = None
    rt._trace_partial_in = None
    rt.make_forward_input = Mock()
    rt._meta_words_dev = rt._meta1_dev = Mock()
    rt._stage_packed = Mock()
    rt._warm_dispatching = rt._write_packed_ack_records = rt._forward_traced = Mock()
    monkeypatch.setattr(runtime, "SubDeviceTraceController", Mock())
    monkeypatch.setattr(ttnn, "create_mesh_mapper", Mock())
    monkeypatch.setattr(ttnn, "from_torch", lambda t, **kw: t)
    monkeypatch.setattr(ttnn, "slice", lambda t, start, end: t[:, : end[1], : end[2], : end[3]])
    monkeypatch.setattr(ttnn, "deallocate", Mock())
    monkeypatch.setattr(ttnn, "synchronize_device", Mock())

    with torch.device("meta"):
        rt._prepare_trace_packed(kv_caches=None)

    expected = (1, 1, chunks * 640, 1792)
    assert rt._trace_partial_in.shape == expected
    warm_partial = rt._stage_packed.call_args.kwargs["dflash_partial"]
    if first_layer == 0:
        assert warm_partial is None
    else:
        assert rt._trace_input.shape[1] > 1
        assert warm_partial.shape == expected


@pytest.mark.parametrize("active", [None, 1, 2])
def test_packed_mla_uses_one_fc_sum_and_independent_window_bounds(monkeypatch, active):
    from models.demos.deepseek_v3_d_p.tt.dflash_prefill import tt_dflash_mla_drafter as mla

    drafter = object.__new__(mla.TtDFlashMlaDrafter)
    drafter.chunk_size, drafter.sp_factor = 2560, 4
    packed = torch.arange(3 * 640).reshape(1, 1, 3 * 640, 1)
    calls = []
    exports = []
    drafter.export_partial = lambda *, in_place: exports.append(in_place) or packed
    drafter.forward = lambda cache, **kwargs: calls.append((cache, kwargs))
    monkeypatch.setattr(mla.ttnn, "slice", lambda tensor, lo, hi: tensor[:, :, lo[2] : hi[2], :])
    records = [object() for _ in range(3)]
    metadata = [(3, 0, 2560), (3, 2560, 2625), (4, 1024, 1511)]
    drafter.forward_packed("cache", metadata, active_chunks=active, d2h_service="ack", ack_records=records)
    assert exports == [True]
    assert len(calls) == (active or 3)
    for i, (cache, args) in enumerate(calls):
        assert cache == "cache"
        assert args["metadata"] == metadata[i]
        assert args["metadata_msg"] is records[i]
        assert args["d2h_service"] == "ack"
        assert torch.equal(args["partial"], packed[:, :, i * 640 : (i + 1) * 640])


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("active", [None, 1])
def test_packed_pipeline_forwards_partial_or_finalizes_on_tail(last, active):
    from unittest.mock import Mock

    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    runtime = object.__new__(TtPrefillRuntime)
    runtime.config = SimpleNamespace(mtp_levels=0, dflash_enabled=True, is_last_rank=last)
    runtime.model = Mock()
    runtime.drafter = Mock()
    runtime._trace_partial_in = object()
    runtime._trace_input = object()
    runtime._trace_indices_in = None
    runtime._packed_padding = object()
    runtime._packed_metadata = [object(), object()]
    runtime._packed_ack_records = [object(), object()]
    runtime._on_layer_hidden = object()
    runtime._trace_d2h_service = object()
    runtime._dflash_latent_cache = object() if last else None
    caches = SimpleNamespace(kvpe=object(), index=object())

    out = runtime._forward_traced_packed(caches, active_chunks=active)
    runtime.drafter.reset.assert_called_once_with()
    runtime.drafter.import_partial.assert_called_once_with(runtime._trace_partial_in, owned=False)
    args = runtime.model.forward_packed.call_args.kwargs
    assert args["on_layer_hidden"] is runtime._on_layer_hidden
    assert args.get("active_chunks") == active
    if last:
        assert out is None
        runtime.drafter.export_partial.assert_not_called()
        runtime.drafter.forward_packed.assert_called_once_with(
            runtime._dflash_latent_cache,
            runtime._packed_metadata,
            active_chunks=active,
            d2h_service=runtime._trace_d2h_service,
            ack_records=runtime._packed_ack_records,
        )
    else:
        runtime.drafter.forward_packed.assert_not_called()
        runtime.drafter.export_partial.assert_called_once_with(in_place=True)
        assert runtime._trace_partial_out is runtime.drafter.export_partial.return_value
        assert out is runtime.model.forward_packed.return_value


def test_packed_drafter_rejects_malformed_input_before_writing(expect_error):
    from unittest.mock import Mock

    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_mla_drafter import TtDFlashMlaDrafter

    drafter = object.__new__(TtDFlashMlaDrafter)
    drafter.chunk_size, drafter.sp_factor = 2560, 4
    drafter.export_partial = Mock(return_value=torch.empty(1, 1, 640, 1))
    drafter.forward = Mock()
    metadata = [object(), object()]
    with expect_error(ValueError, "acknowledgement"):
        drafter.forward_packed(None, metadata, d2h_service=object(), ack_records=[object()])
    drafter.export_partial.assert_not_called()
    with expect_error(ValueError, "1280 packed FC rows"):
        drafter.forward_packed(None, metadata)
    drafter.forward.assert_not_called()
