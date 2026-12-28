# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The weight-cache completeness check has to know Kimi-K3 has an output gate. Host only.

`ttMLA.weight_names` appends `g_proj` only when `has_output_gate` is set, and
`TtPrefillBlock.check_cache_complete` did not pass it. So a K3 MLA cache missing its output gate
reported COMPLETE, and the layer then loaded the `torch.empty` placeholder that
`_convert_and_cache_weights` hands `as_tensor` on a cache hit. The model runs. It is wrong. Nothing
raises.

That is the shape of every hazard in this path — a plausible model rather than an error — which is
why the check is worth a test even though the fix is one argument. The gate is read off `model_cfg`,
so every non-gated model's existing cache stays valid: only K3 sets `USE_OUTPUT_GATE`.
"""

import inspect

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import KimiK31Config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config
from models.demos.deepseek_v3_d_p.tt.kda.config import KIMI_K3_PROJECTION_DTYPE
from models.demos.deepseek_v3_d_p.tt.kimi_k3 import weights as kimi_k3_weights
from models.demos.deepseek_v3_d_p.tt.kimi_k3.transformer import TtKimiK3Transformer
from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import (
    INDEXER_KEYS,
    layer_is_cached,
    layer_is_stale,
    load_layer_state_dict_cached,
    mark_layer_cached,
)
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer
from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer


@pytest.mark.parametrize(
    "model_cfg, expected",
    [(KimiK3Config, True), (KimiK31Config, True), (type("Ungated", (), {}), False), (None, False)],
    ids=["kimi_k3_gated", "kimi_k3_1_gated", "ungated", "no_model_cfg"],
)
def test_block_cache_check_forwards_the_output_gate(monkeypatch, tmp_path, model_cfg, expected):
    """K3 and K3.1 (K3's Gated DSA keeps the output gate) ask for `g_proj`; nothing else does, including a
    caller that passes no config at all."""
    seen = {}

    def _spy(cache_path, prefix, has_indexer=False, has_output_gate=False, kv_only=False, **kwargs):
        seen["has_output_gate"] = has_output_gate
        return False  # short-circuit: this test is about the argument, not the files

    monkeypatch.setattr(ttMLA, "check_cache_complete", staticmethod(_spy))
    monkeypatch.setattr(
        "models.demos.deepseek_v3_d_p.tt.tt_prefill_block.TtDistributedRmsNorm.check_cache_complete",
        staticmethod(lambda *a, **k: True),
    )

    TtPrefillBlock.check_cache_complete(tmp_path, layer_idx=3, is_dense=True, model_cfg=model_cfg)
    assert seen["has_output_gate"] is expected


def test_g_proj_is_only_in_the_gated_name_list():
    """The other half of the contract: the name list is what makes the flag load-bearing."""
    assert "g_proj" not in ttMLA.weight_names(has_output_gate=False)
    assert "g_proj" in ttMLA.weight_names(has_output_gate=True)


# --- KDA cache format ------------------------------------------------------------------------
#
# A layer marker written before a KDA cache format change vouches for tensorbins that the layer no longer loads.
# Trusting it fails at the first KDA layer with FileNotFoundError; so does an interrupted rebuild that wrote only some
# of them.

_KDA_LAYER = 0
_MLA_LAYER = KimiK3Config.mla_layer_ids()[0]
_PROJECTIONS = ("input_projection_head_major", "decay_output_projection", "output_projection")
_DECAY_TERMS = ("decay_scale_flat", "decay_bias_flat")
_KDA_ARTIFACTS = _PROJECTIONS + _DECAY_TERMS + ("norm", "conv_tap_0", "conv_tap_1", "conv_tap_2", "conv_tap_3")


def _artifact_file(layer_idx, name, version, dtype):
    return f"layer_{layer_idx}.kda.{name}.v{version}.0123456789abcdef.mesh8x4.tpaxis1_dtype_{dtype.name}_layout_TILE.tensorbin"


def _write_kda_cache(root, layer_idx, *, version, projection_dtype, decay_dtype, names=_KDA_ARTIFACTS):
    for name in names:
        if name in _PROJECTIONS:
            dtype = projection_dtype
        elif name in _DECAY_TERMS:
            dtype = decay_dtype
        else:
            dtype = ttnn.bfloat16
        (root / _artifact_file(layer_idx, name, version, dtype)).touch()


_LEGACY_BF16 = dict(version=2, projection_dtype=ttnn.bfloat16, decay_dtype=ttnn.bfloat16)
_BF16_DECAY = dict(version=2, projection_dtype=KIMI_K3_PROJECTION_DTYPE, decay_dtype=ttnn.bfloat16)
_FP32_DECAY = dict(version=3, projection_dtype=KIMI_K3_PROJECTION_DTYPE, decay_dtype=ttnn.float32)
_CURRENT = dict(version=4, projection_dtype=KIMI_K3_PROJECTION_DTYPE, decay_dtype=ttnn.float32)


@pytest.mark.parametrize(
    "formats, cached",
    [
        ((_LEGACY_BF16,), False),
        ((_BF16_DECAY,), False),
        ((_FP32_DECAY,), False),
        ((_CURRENT,), True),
        ((_LEGACY_BF16, _BF16_DECAY, _FP32_DECAY, _CURRENT), True),
    ],
    ids=["legacy_bf16", "bf16_decay_terms", "fp32_decay_terms", "current", "current_with_legacy_leftovers"],
)
def test_kda_layer_cache_requires_the_current_format(tmp_path, formats, cached):
    mark_layer_cached(tmp_path, _KDA_LAYER)
    for cache_format in formats:
        _write_kda_cache(tmp_path, _KDA_LAYER, **cache_format)
    assert layer_is_cached(tmp_path, _KDA_LAYER) is cached
    assert layer_is_stale(tmp_path, _KDA_LAYER) is not cached


@pytest.mark.parametrize("missing", _KDA_ARTIFACTS)
def test_partially_migrated_kda_layer_is_stale(tmp_path, missing):
    mark_layer_cached(tmp_path, _KDA_LAYER)
    _write_kda_cache(tmp_path, _KDA_LAYER, **_CURRENT, names=[n for n in _KDA_ARTIFACTS if n != missing])
    assert not layer_is_cached(tmp_path, _KDA_LAYER)
    assert layer_is_stale(tmp_path, _KDA_LAYER)


def test_unmarked_layer_is_neither_cached_nor_stale(tmp_path):
    _write_kda_cache(tmp_path, _KDA_LAYER, **_CURRENT)
    assert not layer_is_cached(tmp_path, _KDA_LAYER)
    assert not layer_is_stale(tmp_path, _KDA_LAYER)


def test_mla_layer_needs_no_kda_projections(tmp_path):
    mark_layer_cached(tmp_path, _MLA_LAYER)
    assert layer_is_cached(tmp_path, _MLA_LAYER)
    assert not layer_is_stale(tmp_path, _MLA_LAYER)


def test_runtime_preflight_rejects_a_legacy_kda_cache(tmp_path):
    """Production passes state_dict={}, so preflight is the only place a stale layer can be caught."""
    for idx in (_KDA_LAYER, _KDA_LAYER + 1):
        mark_layer_cached(tmp_path, idx)
        _write_kda_cache(tmp_path, idx, **_CURRENT)
    assert TtKimiK3Transformer.check_cache_complete(tmp_path, num_layers=2, model_cfg=KimiK3Config)
    for path in tmp_path.glob(f"layer_{_KDA_LAYER + 1}.kda.output_projection.*"):
        path.unlink()
    assert not TtKimiK3Transformer.check_cache_complete(tmp_path, num_layers=2, model_cfg=KimiK3Config)


def test_preflight_takes_every_argument_the_runtime_passes():
    """TtPrefillRuntime._build_model calls MODEL_CLS.check_cache_complete with one argument list for every model."""
    shared = inspect.signature(TtPrefillTransformer.check_cache_complete).parameters
    own = inspect.signature(TtKimiK3Transformer.check_cache_complete).parameters
    assert not set(shared) - set(own)


def test_stale_layer_loads_only_its_kda_weights(monkeypatch, tmp_path):
    """Rebuild the KDA weights from the attention weights, not the layer's ~59 GB of experts."""
    mark_layer_cached(tmp_path, _KDA_LAYER)
    _write_kda_cache(tmp_path, _KDA_LAYER, **_BF16_DECAY)
    sentinel = {"q_proj": object()}
    monkeypatch.setattr(kimi_k3_weights, "load_kda_layer_state_dict", lambda *a, **k: sentinel)
    monkeypatch.setattr(
        kimi_k3_weights, "load_layer_state_dict", lambda *a, **k: pytest.fail("opened the full layer checkpoint")
    )
    assert load_layer_state_dict_cached(tmp_path, _KDA_LAYER, tmp_path) == {"kda_weights": sentinel}
    _write_kda_cache(tmp_path, _KDA_LAYER, **_CURRENT)
    assert load_layer_state_dict_cached(tmp_path, _KDA_LAYER, tmp_path) == {}


# --- K3.1 indexer ----------------------------------------------------------------------------
#
# A K3.1 attention layer marked without its indexer tensorbins (built before the indexer was wired, or
# interrupted) would load `torch.empty` placeholders as indexer weights: no error, wrong top-k.

_INDEXER_NAMES = TtIndexer.WEIGHT_NAMES


def _write_indexer_cache(root, layer_idx, names=_INDEXER_NAMES, dtypes=TtIndexer.WEIGHT_DTYPES):
    for name in names:
        short = TtIndexer._cache_short_name(name)
        (root / f"layer_{layer_idx}.mla.indexer_{short}_dtype_{dtypes[name].name}_layout_TILE.tensorbin").touch()


def test_indexer_keys_are_ttindexer_names():
    assert set(INDEXER_KEYS) == {f"{name}.weight" for name in _INDEXER_NAMES}


def test_k31_attention_layer_with_indexer_cache_is_cached(tmp_path):
    mark_layer_cached(tmp_path, _MLA_LAYER)
    _write_indexer_cache(tmp_path, _MLA_LAYER)
    assert layer_is_cached(tmp_path, _MLA_LAYER, KimiK31Config)
    assert not layer_is_stale(tmp_path, _MLA_LAYER, KimiK31Config)


@pytest.mark.parametrize("missing", [None, *_INDEXER_NAMES], ids=lambda m: f"missing_{m or 'all'}")
def test_k31_attention_layer_missing_indexer_files_is_stale(tmp_path, missing):
    mark_layer_cached(tmp_path, _MLA_LAYER)
    if missing is not None:
        _write_indexer_cache(tmp_path, _MLA_LAYER, names=[n for n in _INDEXER_NAMES if n != missing])
    assert not layer_is_cached(tmp_path, _MLA_LAYER, KimiK31Config)
    assert layer_is_stale(tmp_path, _MLA_LAYER, KimiK31Config)
    # K3 has no indexer, so the same files are complete for it.
    assert layer_is_cached(tmp_path, _MLA_LAYER, KimiK3Config)


def test_k31_indexer_cache_at_the_wrong_dtype_is_stale(tmp_path):
    mark_layer_cached(tmp_path, _MLA_LAYER)
    _write_indexer_cache(tmp_path, _MLA_LAYER, dtypes=dict.fromkeys(_INDEXER_NAMES, ttnn.bfloat16))
    assert layer_is_stale(tmp_path, _MLA_LAYER, KimiK31Config)


def test_runtime_preflight_rejects_a_k31_layer_without_indexer(tmp_path):
    mark_layer_cached(tmp_path, _MLA_LAYER)
    preflight = dict(first_layer_idx=_MLA_LAYER, num_layers=1, model_cfg=KimiK31Config)
    assert not TtKimiK3Transformer.check_cache_complete(tmp_path, **preflight)
    _write_indexer_cache(tmp_path, _MLA_LAYER)
    assert TtKimiK3Transformer.check_cache_complete(tmp_path, **preflight)


def test_stale_k31_attention_layer_loads_only_its_attention_weights(monkeypatch, tmp_path):
    """The indexer is rebuilt from the layer's attention weights, not its ~59 GB of experts."""
    mark_layer_cached(tmp_path, _MLA_LAYER)
    requested = {}

    def _load_tensors(checkpoint_dir, names):
        requested.update(names)
        return dict.fromkeys(names)

    monkeypatch.setattr(kimi_k3_weights, "resolve_model_root", lambda checkpoint_dir: "model.")
    monkeypatch.setattr(kimi_k3_weights, "load_tensors", _load_tensors)
    monkeypatch.setattr(
        kimi_k3_weights, "load_layer_state_dict", lambda *a, **k: pytest.fail("opened the full layer checkpoint")
    )
    state = load_layer_state_dict_cached(tmp_path, _MLA_LAYER, tmp_path, model_cfg=KimiK31Config)
    assert set(state) == {"mla_weights"}
    assert TtIndexer.has_host_weights(state["mla_weights"])
    assert requested["indexer.k_norm_bias.weight"] == f"model.layers.{_MLA_LAYER}.self_attn.indexer.k_norm.bias"


# --- Which MoE built the layer --------------------------------------------------------------
#
# A marker does not record it, and the MoE block writes only the routed experts: TtMoe on such a layer would load
# `torch.empty` placeholders for its router, shared expert and latent projections.


def _write_ttmoe_cache(root, layer_idx):
    """The files TtMoe writes besides the routed experts; returns their names."""
    stems = ["gate.weight", "gate.e_score_correction_bias", "latent_proj.norm_weight"]
    stems += [f"shared_expert.{proj}" for proj in ("gate_proj", "up_proj", "down_proj")]
    stems += [f"latent_proj.{proj}" for proj in ("down_proj", "up_proj")]
    names = [f"layer_{layer_idx}.{stem}_dtype_BFLOAT8_B_layout_TILE.tensorbin" for stem in stems]
    for name in names:
        (root / name).touch()
    return names


@pytest.mark.parametrize("moe_impl, cached", [("ttmoe", False), ("block", True), (None, True)])
def test_block_built_layer_is_cached_for_the_block_only(tmp_path, moe_impl, cached):
    mark_layer_cached(tmp_path, _MLA_LAYER)
    assert layer_is_cached(tmp_path, _MLA_LAYER, moe_impl=moe_impl) is cached
    preflight = dict(first_layer_idx=_MLA_LAYER, num_layers=1, model_cfg=KimiK3Config)
    assert TtKimiK3Transformer.check_cache_complete(tmp_path, **preflight, moe_impl=moe_impl) is cached


def test_ttmoe_needs_each_of_its_own_files(tmp_path):
    """The layer is TtMoe's with every file and not without any one, exactly as TtMoe's own component checks say."""
    from models.demos.deepseek_v3_d_p.tt.moe.tt_latent_proj import TtLatentMoeProjections
    from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import TtMoEGatePrefill
    from models.demos.deepseek_v3_d_p.tt.moe.tt_shared_expert import TtSharedExpert
    from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker

    prefix = f"layer_{_MLA_LAYER}"

    def components():
        init_checker(tmp_path)
        return (
            TtMoEGatePrefill.check_cache_complete(tmp_path, f"{prefix}.gate")
            and TtSharedExpert.check_cache_complete(tmp_path, f"{prefix}.shared_expert")
            and TtLatentMoeProjections.check_cache_complete(tmp_path, f"{prefix}.latent_proj")
        )

    mark_layer_cached(tmp_path, _MLA_LAYER)
    names = _write_ttmoe_cache(tmp_path, _MLA_LAYER)
    assert components() and layer_is_cached(tmp_path, _MLA_LAYER, moe_impl="ttmoe")
    for name in names:
        (tmp_path / name).unlink()
        assert not components(), name
        assert not layer_is_cached(tmp_path, _MLA_LAYER, moe_impl="ttmoe"), name
        (tmp_path / name).touch()


def test_ttmoe_reads_a_block_built_layer_from_the_checkpoint(monkeypatch, tmp_path):
    """The whole layer, also when its attention files are stale; the block still takes it from the cache."""
    monkeypatch.setattr(kimi_k3_weights, "load_layer_state_dict", lambda *a, **k: {"gate_weights": "gate"})
    monkeypatch.setattr(kimi_k3_weights, "load_routed_expert_weights", lambda *a, **k: "experts")
    mark_layer_cached(tmp_path, _MLA_LAYER)
    whole = {"gate_weights": "gate", "routed_expert_weights": "experts"}
    load = lambda cfg, impl: load_layer_state_dict_cached(  # noqa: E731
        tmp_path, _MLA_LAYER, tmp_path, model_cfg=cfg, moe_impl=impl
    )
    assert load(KimiK3Config, None) == {}
    assert load(KimiK3Config, "ttmoe") == whole
    assert layer_is_stale(tmp_path, _MLA_LAYER, KimiK31Config)
    assert load(KimiK31Config, "ttmoe") == whole


def test_bf8_experts_are_looked_for_and_read_alone(monkeypatch, tmp_path):
    """A marker does not record the experts' precision: a layer built at bfp4 is incomplete for bfp8, and gets only its
    experts from the checkpoint."""
    monkeypatch.setattr(kimi_k3_weights, "load_layer_state_dict", lambda *a, **k: pytest.fail("read the whole layer"))
    monkeypatch.setattr(kimi_k3_weights, "load_routed_expert_weights", lambda *a, **k: "experts")
    mark_layer_cached(tmp_path, _MLA_LAYER)
    preflight = dict(first_layer_idx=_MLA_LAYER, num_layers=1, model_cfg=KimiK3Config, experts_per_chip=2)
    bf8 = dict(routed_expert_weights_dtype=ttnn.bfloat8_b)
    load = lambda: load_layer_state_dict_cached(tmp_path, _MLA_LAYER, tmp_path, experts_per_chip=2, **bf8)  # noqa: E731
    assert TtKimiK3Transformer.check_cache_complete(tmp_path, **preflight, routed_expert_weights_dtype=ttnn.bfloat4_b)
    names = [
        f"layer_{_MLA_LAYER}.routed_expert.local_{le}_{proj}_dtype_BFLOAT8_B_layout_TILE.tensorbin"
        for le in range(2)
        for proj in ("gate", "up", "down")
    ]
    for name in names:
        assert not TtKimiK3Transformer.check_cache_complete(tmp_path, **preflight, **bf8)
        assert load() == {"routed_expert_weights": "experts"}
        (tmp_path / name).touch()
    assert TtKimiK3Transformer.check_cache_complete(tmp_path, **preflight, **bf8)
    assert load() == {}


@pytest.mark.parametrize("dtype", [None, ttnn.bfloat4_b], ids=["default", "bf4"])
def test_a_layer_built_only_at_bf8_is_incomplete_at_the_default(monkeypatch, tmp_path, dtype):
    """The marker of a bfp8 build does not vouch for bfp4 files: they are looked for, and only the experts are read."""
    monkeypatch.setattr(kimi_k3_weights, "load_layer_state_dict", lambda *a, **k: pytest.fail("read the whole layer"))
    monkeypatch.setattr(kimi_k3_weights, "load_routed_expert_weights", lambda *a, **k: "experts")
    names = lambda tag: [  # noqa: E731
        f"layer_{_MLA_LAYER}.routed_expert.local_{le}_{proj}_dtype_{tag}_layout_TILE.tensorbin"
        for le in range(2)
        for proj in ("gate", "up", "down")
    ]
    mark_layer_cached(tmp_path, _MLA_LAYER)
    for name in names("BFLOAT8_B"):
        (tmp_path / name).touch()
    kw = dict(experts_per_chip=2, routed_expert_weights_dtype=dtype)
    preflight = dict(first_layer_idx=_MLA_LAYER, num_layers=1, model_cfg=KimiK3Config, **kw)
    load = lambda: load_layer_state_dict_cached(tmp_path, _MLA_LAYER, tmp_path, **kw)  # noqa: E731
    for name in names("BFLOAT4_B"):
        assert not TtKimiK3Transformer.check_cache_complete(tmp_path, **preflight)
        assert load() == {"routed_expert_weights": "experts"}
        (tmp_path / name).touch()
    assert TtKimiK3Transformer.check_cache_complete(tmp_path, **preflight)
    assert load() == {}


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_an_expert_without_any_file_does_not_hide_the_others(tmp_path, missing):
    """At the default precision, a layer with bfp8 files needs the bfp4 files of every expert, also when one expert has
    no file at either precision."""
    mark_layer_cached(tmp_path, _MLA_LAYER)
    name = f"layer_{_MLA_LAYER}.routed_expert.local_{{}}_{{}}_dtype_{{}}_layout_TILE.tensorbin"
    projections = ("gate", "up", "down")

    def touch(experts, tag):
        for le in experts:
            for proj in projections:
                (tmp_path / name.format(le, proj, tag)).touch()

    cached = lambda n: layer_is_cached(tmp_path, _MLA_LAYER, experts_per_chip=n)  # noqa: E731
    present = [le for le in range(3) if le != missing]
    assert cached(3)  # no bfp8 file: the marker is enough
    touch(present, "BFLOAT8_B")
    assert not cached(3)
    touch(present, "BFLOAT4_B")
    assert not cached(3)
    touch([missing], "BFLOAT4_B")
    assert cached(3)
    assert not cached(0)  # the number of experts is not known, so the files cannot vouch for all of them


# --- One directory listing per check ---------------------------------------------------------
#
# The preflight answers from one FastCacheChecker listing instead of a Path.glob per tensorbin per layer (a full
# directory scan each; minutes on a 17.6k-file Weka cache). It must give the verdict the per-file globs gave.


def _glob_reference(root, layers, model_cfg):
    """The preflight as it was: one `Path.glob` per attention tensorbin of each marked layer."""
    return all(
        (root / f".layer_{idx}.complete").is_file()
        and all(any(root.glob(pattern)) for pattern in kimi_k3_weights._attention_cache_globs(idx, model_cfg))
        for idx in layers
    )


@pytest.mark.parametrize("model_cfg", [KimiK3Config, KimiK31Config], ids=["kimi_k3", "kimi_k3_1"])
def test_preflight_matches_per_file_globs_with_each_file_removed(tmp_path, model_cfg):
    """A complete slice of KDA layers and one attention layer; remove each file in turn (markers included)."""
    layers = range(_MLA_LAYER + 1)
    for idx in layers:
        mark_layer_cached(tmp_path, idx)
        if idx != _MLA_LAYER:
            _write_kda_cache(tmp_path, idx, **_CURRENT)
    _write_kda_cache(tmp_path, _KDA_LAYER, **_LEGACY_BF16)  # leftovers that must not stand in for current files
    _write_indexer_cache(tmp_path, _MLA_LAYER)
    preflight = dict(first_layer_idx=layers[0], num_layers=len(layers), model_cfg=model_cfg)
    assert TtKimiK3Transformer.check_cache_complete(tmp_path, **preflight)
    assert _glob_reference(tmp_path, layers, model_cfg)

    for name in sorted(p.name for p in tmp_path.iterdir()):
        (tmp_path / name).unlink()
        assert TtKimiK3Transformer.check_cache_complete(tmp_path, **preflight) is _glob_reference(
            tmp_path, layers, model_cfg
        ), name
        for idx in layers:
            marked = (tmp_path / f".layer_{idx}.complete").is_file()
            assert layer_is_stale(tmp_path, idx, model_cfg) is (
                marked and not _glob_reference(tmp_path, [idx], model_cfg)
            )
        (tmp_path / name).touch()


@pytest.mark.parametrize("missing", [None, *_INDEXER_NAMES], ids=lambda m: f"missing_{m or 'none'}")
def test_indexer_check_matches_per_file_globs(tmp_path, missing):
    """`TtIndexer.check_cache_complete` (also DeepSeek-V3.2 / GLM's sparse-layer check) answers from one listing."""
    _write_indexer_cache(tmp_path, _MLA_LAYER, names=[n for n in _INDEXER_NAMES if n != missing])
    # decoys at a dtype no indexer weight uses
    _write_indexer_cache(tmp_path, _MLA_LAYER, dtypes=dict.fromkeys(_INDEXER_NAMES, ttnn.float32))
    prefix = f"layer_{_MLA_LAYER}.mla"
    expected = all(any(tmp_path.glob(pattern)) for pattern in TtIndexer.cache_globs(prefix))
    assert expected is (missing is None)
    assert TtIndexer.check_cache_complete(tmp_path, prefix) is expected
    assert not TtIndexer.check_cache_complete(tmp_path / "absent", prefix)
