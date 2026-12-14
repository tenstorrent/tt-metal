# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 runtime start-up from its weight cache: what the start-up completeness check asks of a cache.

The runtime (TtPrefillRuntime._build_model) is cache-only for this model: it asks
``TtPrefillTransformer.check_cache_complete`` (with the model's config) and refuses an incomplete cache instead of
loading placeholders. These host tests pin that check against hand-written file names of what the ML4 build
(tt/runners/mistral_large_4_weights.py) writes:

* a layer that attends to another layer's KV (39, 43, ..., 71) needs no KV branch;
* a layer that owns its KV needs kv_a_proj_with_mqa at bfloat16 (``mla_kv_a_proj_bf16``; that a bfloat8_b file of the
  same stem does not count is test_mistral_large_4_weights.py's);
* a MoE layer needs only its routed experts (the MoE block reads router and shared expert from the checkpoint);
* a ``full`` indexer layer needs its indexer tensorbins (TtIndexer's own check), a ``shared`` one none;
* a first stage needs the embedding table;
* every one of those files is needed: one missing makes the cache incomplete.

Plus the adapter's start-up: LeRoPE alpha from the checkpoint. One device test
runs adapter.build_runtime on the prepared cache (complete stages and an incomplete one) and checks it writes nothing.
"""

from __future__ import annotations

import json
import os
import types
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import INDEX_FILE, ML4Checkpoint
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer
from models.demos.deepseek_v3_d_p.tt.runners import mistral_large_4_weights as weights
from models.demos.deepseek_v3_d_p.tt.runners.adapters import mistral_large_4
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer

CONFIG = mistral_large_4_hf_config()
EXPERTS_PER_CHIP = 8  # 128 experts over a 4x4 stage
BF16_RM, BF8_TILE, BF16_TILE = (
    "_dtype_BFLOAT16_layout_ROW_MAJOR",
    "_dtype_BFLOAT8_B_layout_TILE",
    "_dtype_BFLOAT16_layout_TILE",
)
EMBEDDING = "embed_weight_dtype_BFLOAT16_layout_ROW_MAJOR.tensorbin"
SHARED_INDEXER_LAYERS = {i for i, t in enumerate(CONFIG.indexer_types) if t == "shared"}
KV_SHARING_LAYERS = {i for i, s in enumerate(CONFIG.kv_source_layers) if s != i}


def _build_files(layer: int) -> set[str]:
    """Hand-written: the files the ML4 build writes for a layer on a 4x4 SP-axis-0 stage (names as on the real
    cache), without indexer tensorbins."""
    files = {f"layer_{layer}.attn_norm_weight{BF16_RM}", f"layer_{layer}.ffn_norm_weight{BF16_RM}"}
    files |= {f"layer_{layer}.mla.{n}{BF8_TILE}" for n in ("q_proj", "wkv_b1", "wkv_b2", "o_proj")}
    files |= {f"layer_{layer}.mla_repl.{n}{BF8_TILE}" for n in ("wkv_b1", "wkv_b2")}
    files.add(f"layer_{layer}.mla.ssmax{BF16_TILE}")
    if layer not in KV_SHARING_LAYERS:
        files |= {f"layer_{layer}.mla.kv_a_layernorm{BF16_RM}", f"layer_{layer}.mla.kv_a_proj_with_mqa{BF16_TILE}"}
    if layer == 0:
        files |= {f"layer_0.ffn.{p}_proj{BF8_TILE}" for p in ("gate", "up", "down")}
    else:
        files |= {
            f"layer_{layer}.routed_expert.local_{le}_{p}_dtype_BFLOAT4_B_layout_TILE.tensorbin"
            for le in range(EXPERTS_PER_CHIP)
            for p in ("gate", "up", "down")
        }
    return {name if name.endswith(".tensorbin") else name + ".tensorbin" for name in files}


@pytest.fixture
def indexer_cache(monkeypatch):
    """TtIndexer.check_cache_complete stubbed (its file names belong to TtIndexer and its own tests): records the
    prefixes it is asked about and answers ``complete`` for each."""
    asked: list[str] = []
    state = types.SimpleNamespace(asked=asked, complete=True)

    def check(cache_path, cache_name_prefix, *args, **kwargs):
        asked.append(cache_name_prefix)
        return state.complete

    monkeypatch.setattr(TtIndexer, "check_cache_complete", staticmethod(check))
    return state


def _cache(tmp_path: Path, files) -> Path:
    for name in files:
        (tmp_path / name).touch()
    return tmp_path


def _start_up_check(cache: Path, first_layer: int, num_layers: int = 1, *, hf_config=CONFIG) -> bool:
    """The check as TtPrefillRuntime._build_model calls it for a stage of this model."""
    return TtPrefillTransformer.check_cache_complete(
        cache,
        num_layers,
        EXPERTS_PER_CHIP,
        first_k_dense=MistralLarge4Config.NUM_DENSE_LAYERS,
        first_layer_idx=first_layer,
        is_first_rank=first_layer == 0,
        model_cfg=MistralLarge4Config,
        hf_config=hf_config,
    )


# 0 dense + embedding, 1 MoE, 3 NoPE, 17 shared indexer, 35 KV source, 39 and 71 attend to layer 35's KV.
LAYERS = (0, 1, 3, 17, 35, 39, 71)


@pytest.mark.parametrize("layer", LAYERS)
def test_start_up_accepts_exactly_what_the_build_writes(tmp_path, indexer_cache, layer):
    files = _build_files(layer) | ({EMBEDDING} if layer == 0 else set())
    assert _start_up_check(_cache(tmp_path, files), layer)
    # The indexer is asked about on a "full" layer only.
    assert indexer_cache.asked == ([] if layer in SHARED_INDEXER_LAYERS else [f"layer_{layer}.mla"])
    for name in sorted(files):
        if ".mla_repl." in name:
            continue  # (written beside the TP-sharded wkv_b files; the start-up check reads the TP-sharded ones)
        (tmp_path / name).unlink()
        assert not _start_up_check(tmp_path, layer), f"layer {layer}: complete without {name}"
        (tmp_path / name).touch()


@pytest.mark.parametrize("layer", (1, 17, 39))
def test_full_indexer_layer_needs_its_indexer_files(tmp_path, indexer_cache, layer):
    indexer_cache.complete = False
    assert _start_up_check(_cache(tmp_path, _build_files(layer)), layer) == (layer in SHARED_INDEXER_LAYERS)


def test_a_stage_of_several_layers(tmp_path, indexer_cache):
    files = {EMBEDDING} | _build_files(0) | _build_files(1)
    assert _start_up_check(_cache(tmp_path, files), 0, 2)
    assert not _start_up_check(tmp_path, 0, 3), "layer 2 is not in the cache"


def test_a_kv_only_last_layer_that_attends_to_another_layers_kv_starts_from_the_build(tmp_path, indexer_cache):
    """A stage ending at layer 71 with kv_only_last_layer (the pipeline's KV-only tail layer) starts from what the
    build writes: the stage check asks for the last layer's full set under its own KV ownership, so 71 needs no
    kv_a files."""
    cache = _cache(tmp_path, _build_files(70) | _build_files(71))
    assert TtPrefillTransformer.check_cache_complete(
        cache,
        2,
        EXPERTS_PER_CHIP,
        first_k_dense=MistralLarge4Config.NUM_DENSE_LAYERS,
        first_layer_idx=70,
        is_first_rank=False,
        is_last_rank=True,
        kv_only_last_layer=True,
        model_cfg=MistralLarge4Config,
        hf_config=CONFIG,
    )


def test_moe_block_only_is_the_only_moe_difference(tmp_path, indexer_cache):
    """Only this config states MOE_BLOCK_ONLY; the same config without it still asks for TtMoe's gate and shared
    expert."""
    from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, report_and_clear

    cache = _cache(tmp_path, _build_files(1))
    not_block_only = type("NotBlockOnly", (MistralLarge4Config,), {"MOE_BLOCK_ONLY": False})
    init_checker(cache)
    try:
        assert TtPrefillBlock.check_cache_complete(
            cache, 1, False, EXPERTS_PER_CHIP, model_cfg=MistralLarge4Config, hf_config=CONFIG
        )
        assert not TtPrefillBlock.check_cache_complete(
            cache, 1, False, EXPERTS_PER_CHIP, model_cfg=not_block_only, hf_config=CONFIG
        )
    finally:
        report_and_clear()


# ---------------------------------------------------------------------------------------------------------------
# The adapter's start-up
# ---------------------------------------------------------------------------------------------------------------


def test_start_up_is_cache_only():
    assert MistralLarge4Adapter.builds_missing_weight_cache is False


def test_set_lerope_alpha_keeps_a_given_value_and_ignores_other_models():
    adapter = MistralLarge4Adapter()
    given = mistral_large_4_hf_config()
    given.lerope_alpha = [0.5] * 32
    adapter.set_lerope_alpha(given)
    assert given.lerope_alpha == [0.5] * 32
    other = types.SimpleNamespace(lerope=False, lerope_alpha=None)
    adapter.set_lerope_alpha(other)
    assert other.lerope_alpha is None


@pytest.mark.skipif(
    not (Path(MistralLarge4Adapter().hf_model_path) / INDEX_FILE).is_file(), reason="no Mistral Large 4 checkpoint"
)
def test_set_lerope_alpha_from_the_checkpoint():
    adapter = MistralLarge4Adapter()
    config = mistral_large_4_hf_config()
    assert config.lerope_alpha is None
    adapter.set_lerope_alpha(config)
    expected = ML4Checkpoint(adapter.hf_model_path).tensor("lerope.alpha").float()
    assert torch.equal(torch.tensor(config.lerope_alpha), expected) and expected.shape == (32,)


# ---------------------------------------------------------------------------------------------------------------
# Weight cache identity and runtime start-up from the prepared cache on a 4x4 stage mesh
# ---------------------------------------------------------------------------------------------------------------

MESH_SHAPE, SP_AXIS = (4, 4), 0


def _stage_params(cache_path: Path, first_layer: int, num_layers: int):
    from models.demos.common.prefill.adapter import PrefillRunParams

    return PrefillRunParams(
        mesh_shape=MESH_SHAPE,
        num_layers=num_layers,
        first_layer_idx=first_layer,
        is_first_rank=first_layer == 0,
        is_last_rank=True,
        max_seq_len=8192,  # (a multiple of 4096: KV slots start on DRAM bank 0)
        chunk_size=2048,
        num_users=1,
        capacity_factor=2,
        num_links=1,
        gate_mode_name="HOST_ALL",
        kv_only_last_layer=False,
        weight_cache_path=cache_path,
        sp_axis=SP_AXIS,
        tp_axis=1 - SP_AXIS,
        tp_shard_kv=True,
    )


def test_checkpoint_revision_requires_current_metadata_for_every_shard(tmp_path):
    from huggingface_hub._local_folder import write_download_metadata

    index = tmp_path / INDEX_FILE
    index.write_text(json.dumps({"weight_map": {"a": "one", "b": "two"}}))
    for name in ("one", "two"):
        (tmp_path / name).write_bytes(b"weights")
    for name in (INDEX_FILE, "one"):
        write_download_metadata(tmp_path, name, "a" * 40, "1" * 64)
    incomplete = ML4Checkpoint(tmp_path).identity
    write_download_metadata(tmp_path, "two", "b" * 40, "2" * 64)
    mixed = ML4Checkpoint(tmp_path).identity
    write_download_metadata(tmp_path, "two", "a" * 40, "2" * 64)
    complete = ML4Checkpoint(tmp_path).identity
    assert complete not in (incomplete, mixed)
    shard = tmp_path / "two"
    os.utime(shard, (shard.stat().st_atime, shard.stat().st_mtime + 60))
    assert ML4Checkpoint(tmp_path).identity != complete


def test_preparation_requires_the_mesh_replicas_even_when_startup_can_gather(tmp_path):
    layer = 17  # shared indexer
    mesh = types.SimpleNamespace(shape=MESH_SHAPE, arch=lambda: ttnn.Arch.BLACKHOLE)
    cache = _cache(tmp_path, _build_files(layer))
    assert weights.layer_cache_complete(cache, layer, mesh, CONFIG)
    for name in ("wkv_b1", "wkv_b2"):
        replica = cache / f"layer_{layer}.mla_repl.{name}{BF8_TILE}.tensorbin"
        replica.unlink()
        assert _start_up_check(cache, layer)
        assert not weights.layer_cache_complete(cache, layer, mesh, CONFIG)
        replica.touch()


def test_partial_cache_cannot_change_checkpoint(tmp_path, indexer_cache, monkeypatch, expect_error):
    """A complete layer and embedding in a partial cache cannot satisfy or seed a build for another source."""
    mesh = types.SimpleNamespace(shape=MESH_SHAPE, arch=lambda: ttnn.Arch.BLACKHOLE)
    cache = tmp_path / "cache"
    cache.mkdir()
    a, b = tmp_path / "a", tmp_path / "b"
    for source in (a, b):
        source.mkdir()
        (source / INDEX_FILE).write_text(json.dumps({"weight_map": {"tok_embeddings.weight": "shard"}}))
        (source / "shard").write_bytes(source.name.encode())

    # Same index and shard sizes, different checkpoint. Start with an unmarked directory, as for old caches.
    first, other = ML4Checkpoint(a), ML4Checkpoint(b)
    (cache / EMBEDDING).touch()
    with expect_error(RuntimeError, "Missing or invalid ML4 cache identity"):
        weights.build_missing_embedding_cache(first, cache, mesh, CONFIG)
    (cache / EMBEDDING).unlink()
    weights.check_cache_identity(first, cache, mesh, SP_AXIS, initialize=True)
    _cache(cache, {EMBEDDING} | _build_files(0))
    before = set(cache.iterdir())
    assert weights.build_missing_layer_caches(first, [0], cache, mesh, CONFIG) == []
    assert not weights.build_missing_embedding_cache(first, cache, mesh, CONFIG)
    with expect_error(RuntimeError, "ML4 cache identity mismatch"):
        weights.build_missing_layer_caches(other, [0, 1], cache, mesh, CONFIG)
    with expect_error(RuntimeError, "ML4 cache identity mismatch"):
        weights.build_missing_embedding_cache(other, cache, mesh, CONFIG)
    monkeypatch.setenv("PREFILL_HF_MODEL", str(b))
    with expect_error(RuntimeError, "ML4 cache identity mismatch"):
        MistralLarge4Adapter().build_runtime(
            mesh_device=mesh, hf_config=CONFIG, params=_stage_params(cache, 0, mistral_large_4.STAGE_CUT)
        )
    with expect_error(RuntimeError, "ML4 cache identity mismatch"):
        weights.build_missing_layer_caches(first, [0], cache, mesh, CONFIG, sp_axis=1)
    with monkeypatch.context() as patch:
        patch.setattr(weights, "CACHE_VERSION", weights.CACHE_VERSION + 1)
        with expect_error(RuntimeError, "ML4 cache identity mismatch"):
            weights.build_missing_layer_caches(first, [0], cache, mesh, CONFIG)
    (a / "shard").write_bytes(b"replacement")
    with expect_error(RuntimeError, "ML4 cache identity mismatch"):
        weights.build_missing_layer_caches(ML4Checkpoint(a), [0], cache, mesh, CONFIG)
    assert set(cache.iterdir()) == before


@pytest.fixture
def linked_cache(tmp_path, monkeypatch, mesh_device):
    """The prepared cache (``$TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE``) as a directory of symlinks under the adapter's
    weight_cache_path rule: start-up reads through them, and anything it writes lands here, never in the shared
    cache. Yields (the linked mesh directory, the real one)."""
    root = os.environ.get(MistralLarge4Adapter.ttnn_cache_env)
    if not root:
        pytest.skip(f"set {MistralLarge4Adapter.ttnn_cache_env} to the root of a prepared Mistral Large 4 cache")
    monkeypatch.setenv("PREFILL_TTNN_CACHE", root)
    real = MistralLarge4Adapter().weight_cache_path(MESH_SHAPE, SP_AXIS)
    monkeypatch.setenv("PREFILL_TTNN_CACHE", str(tmp_path))
    linked = MistralLarge4Adapter().weight_cache_path(MESH_SHAPE, SP_AXIS)
    assert linked.relative_to(tmp_path) == real.relative_to(root)
    checkpoint = ML4Checkpoint(MistralLarge4Adapter().hf_model_path)
    weights.check_cache_identity(checkpoint, real, mesh_device, SP_AXIS)
    weights.check_cache_identity(checkpoint, linked, mesh_device, SP_AXIS, initialize=True)
    initial = {f.name: f.stat().st_mtime_ns for f in linked.iterdir()}
    for f in real.glob("*.tensorbin"):
        (linked / f.name).symlink_to(f)
    before = {f.name: f.stat().st_mtime_ns for f in real.iterdir()}
    yield linked, real
    assert {f.name: f.stat().st_mtime_ns for f in linked.iterdir() if not f.is_symlink()} == initial
    assert {f.name: f.stat().st_mtime_ns for f in real.iterdir()} == before, "the shared cache changed"


def _device_params() -> dict:
    """The 4x4 stage's mesh as the ML4 attention and indexer device tests open it ([LINE, RING], the MoE block's
    fabric payload, the model's L1_SMALL)."""
    from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
    from models.demos.deepseek_v3_d_p.tests.test_mla import _ML4_FABRIC_PAYLOAD

    return torus_x_device_params(
        fabric_payload_size=_ML4_FABRIC_PAYLOAD, l1_small_size=MistralLarge4Config.L1_SMALL_SIZE
    )


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            MESH_SHAPE,
            _device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=MESH_SHAPE, topology="mesh-4x4"),
            id="torus-x-4x4",
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "first_layer, num_layers, refused",
    [
        # First stage: embedding, dense layer 0, MoE layer 1 (full indexers, own KV).
        pytest.param(0, 2, False, id="layers0-1"),
        # Layer 2's tensors unlinked from this test's view of the cache: refused before anything is loaded.
        pytest.param(0, 3, True, id="layers0-2-incomplete"),
    ],
)
@pytest.mark.timeout(1200)
def test_runtime_start_up_from_the_prepared_cache(
    monkeypatch, expect_error, mesh_device, device_params, linked_cache, first_layer, num_layers, refused
):
    """adapter.build_runtime for a stage of the prepared cache builds the runtime from the cache alone (the MoE block's
    router and shared expert from the checkpoint), or refuses an incomplete cache, writing nothing either way."""
    if os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        pytest.skip("device test")
    cache, _ = linked_cache
    # A short stage of the model's layers: check_binding admits only the model's two stages.
    monkeypatch.setattr(mistral_large_4, "is_galaxy_stage", lambda first, count, model_layers: True)
    adapter = MistralLarge4Adapter()
    hf_config = adapter.load_hf_config()
    params = _stage_params(cache, first_layer, num_layers)
    if refused:
        # The prepared cache holds every layer, so make the stage's last layer missing from the linked view.
        missing = list(cache.glob(f"layer_{first_layer + num_layers - 1}.*"))
        assert missing
        for f in missing:
            f.unlink()
        with expect_error(RuntimeError, "is not complete"):
            adapter.build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)
        return
    runtime = adapter.build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)
    assert runtime.model_built
    assert hf_config.lerope_alpha is not None and len(hf_config.lerope_alpha) == 32
    blocks = runtime.model.layers
    assert [b.mla.layer_idx for b in blocks] == list(range(first_layer, first_layer + num_layers))
    assert (runtime.model.embed is not None) == (first_layer == 0)
