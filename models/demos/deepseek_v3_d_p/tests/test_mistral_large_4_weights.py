# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 weights: checkpoint -> layer state dict -> TTNN cache -> 4x4 stage mesh (tt/runners/mistral_large_4_weights.py).

Host tests (run them on a mock cluster, see instructions in the module's test plan below):
  * shapes by layer kind, from the config alone, against hand-written values;
  * the real checkpoint's layers 0 (dense), 1 (MoE), 3 (NoPE), 17 (shared indexer), 35 (KV source) and 39 (KV-sharing
    NoPE) as state dicts, and the MoE block's non-routed weights through the adapter;
  * the prepared cache of those layers: complete, exactly the expected tensorbins, and the routed-expert slots holding
    the experts the MoE block expects there.

Device test (4x4 tray half, SP on axis 0, TP on the ring): the cached layers load onto the mesh at the expected per-chip
shapes, and a cache load equals a load from the checkpoint's tensors (the cache round trip).

The cache tests read ``$TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE`` (the root; the adapter's weight_cache_path rule picks
the mesh directory under it) and need the layers built first, host-only:
``models/demos/deepseek_v3_d_p/scripts/prepare_mistral_large_4_cache.py --mesh 4x4 --sp-axis 0 --layers 0 1 3 17 35 39``.
"""

from __future__ import annotations

import os
import types
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import INDEX_FILE, ML4Checkpoint
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.runners import mistral_large_4_weights as W
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm

REAL_LAYERS = (0, 1, 3, 17, 35, 39)
MESH_SHAPE, SP_AXIS = (4, 4), 0
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))

ADAPTER = MistralLarge4Adapter()
CONFIG = mistral_large_4_hf_config()
CHECKPOINT_DIR = Path(ADAPTER.hf_model_path)
needs_checkpoint = pytest.mark.skipif(
    not (CHECKPOINT_DIR / INDEX_FILE).is_file(), reason=f"no Mistral Large 4 checkpoint at {CHECKPOINT_DIR}"
)
needs_mock = pytest.mark.skipif(
    not MOCK, reason="host-only test: run it on a mock cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH)"
)


@pytest.fixture(scope="module")
def checkpoint():
    return ML4Checkpoint(CHECKPOINT_DIR)


def _cache_path(monkeypatch) -> Path:
    """The prepared cache's mesh directory, by the adapter's weight_cache_path rule under the test cache root."""
    root = os.environ.get(ADAPTER.ttnn_cache_env)
    if not root:
        pytest.skip(f"set {ADAPTER.ttnn_cache_env} to the root of a prepared Mistral Large 4 cache")
    monkeypatch.setenv("PREFILL_TTNN_CACHE", root)
    return ADAPTER.weight_cache_path(MESH_SHAPE, SP_AXIS)


# ---------------------------------------------------------------------------------------------------------------
# Shapes and names, from the config alone
# ---------------------------------------------------------------------------------------------------------------

# Hand-written from config.json: hidden 6144, 64 heads, qk_nope 64 + qk_rope 64, v 128, kv_lora 512, indexer 32 x 128,
# dense FFN 24576 (layer 0), MoE I 6144 with 128 experts.
_ATTENTION = {"q_proj.weight": (8192, 6144), "o_proj.weight": (6144, 8192), "softmax_scaling.scale": (64,)}
_INDEXER = {
    "indexer.wq_b.weight": (4096, 6144),
    "indexer.wk.weight": (128, 6144),
    "indexer.k_norm_bias.weight": (128,),
    "indexer.weights_proj.weight": (32, 6144),
    "indexer.q_input_norm.bias": (6144,),
    "indexer.softmax_scaling.scale": (32,),
}


@pytest.mark.parametrize(
    "layer, kv_a, kv_b, indexer, ffn",
    [
        (0, (576, 6144), (12288, 512), True, ("ffn_weights/gate_proj", (24576, 6144))),  # dense, RoPE, full indexer
        (3, (512, 6144), (16384, 512), True, ("routed_expert_weights/gate_proj", (6144, 6144))),  # NoPE: no rope part
        (17, (576, 6144), (12288, 512), False, ("shared_expert_weights/down_proj", (6144, 6144))),  # shared indexer
        (39, None, (16384, 512), True, ("gate_weights/weight", (128, 6144))),  # NoPE, reads layer 35's KV
    ],
)
def test_expected_layer_shapes(layer, kv_a, kv_b, indexer, ffn):
    shapes = W.expected_layer_shapes(CONFIG, layer)
    for name, shape in _ATTENTION.items():
        assert shapes[f"mla_weights/{name}"] == shape
    assert shapes["mla_weights/kv_b_proj.weight"] == kv_b
    assert shapes.get("mla_weights/kv_a_proj_with_mqa.weight") == kv_a
    assert ("mla_weights/kv_a_layernorm.weight" in shapes) == (kv_a is not None)
    for name, shape in _INDEXER.items():
        assert shapes.get(f"mla_weights/{name}") == (shape if indexer else None)
    assert shapes[ffn[0]] == ffn[1]
    assert ("ffn_weights/gate_proj" in shapes) == (layer == 0)


def test_owns_kv_follows_the_kv_sharing_schedule(expect_error):
    """Layers 39, 43, ..., 71 read layer 35's KV and own no KV branch; their cache stems have no kv_a."""
    assert [i for i in range(72) if not ttMLA.owns_kv(CONFIG, i)] == list(range(39, 72, 4))
    names = ttMLA.weight_names(direct_q=True, owns_kv=False)
    assert names == ["wkv_b1", "wkv_b2", "o_proj", "q_proj"]
    assert ttMLA.weight_names(direct_q=True) == ["kv_a_layernorm", "kv_a_proj_with_mqa"] + names
    # A config without the schedule (every other model) owns every layer's KV.
    assert ttMLA.owns_kv(types.SimpleNamespace(), 39)
    # The ML4 stems, every flag derived from the config: direct Q, SSMax on every layer, kv_a where the layer owns KV.
    assert ttMLA.layer_weight_names(CONFIG, 39) == names + ["ssmax"]
    assert ttMLA.layer_weight_names(CONFIG, 35) == ["kv_a_layernorm", "kv_a_proj_with_mqa"] + names + ["ssmax"]
    # ssmax and owns_kv are keyword-only: a third positional flag must not reach either.
    with expect_error(TypeError, "positional argument"):
        ttMLA.weight_names(False, True, False)


def test_kv_a_proj_is_bfloat16_for_this_model_only(tmp_path, expect_error):
    """ML4 caches and loads kv_a_proj_with_mqa at bfloat16 (mla_kv_a_proj_bf16); every other model keeps bfloat8_b, and
    its stems and completeness answer stay as they were. The dtype is part of the file name, so the completeness check
    of one dtype never accepts the other's file."""
    from models.demos.deepseek_v3_d_p.reference.deepseek_v3_2_config import deepseek_v32_hf_config
    from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
    from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import kimi_k3_1_hf_config
    from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import kimi_k3_hf_config
    from models.demos.deepseek_v3_d_p.reference.mistral_small_4_config import mistral4_hf_config

    assert ttMLA.kv_a_proj_dtype(CONFIG) == ttnn.bfloat16
    others = (glm_5_3_hf_config, kimi_k3_1_hf_config, kimi_k3_hf_config, mistral4_hf_config, deepseek_v32_hf_config)
    for build in others:
        config = build()
        assert ttMLA.kv_a_proj_dtype(config) == ttnn.bfloat8_b, build.__name__
        assert not hasattr(config, "mla_kv_a_proj_bf16"), build.__name__
    assert ttMLA.kv_weight_suffixes(ttnn.bfloat8_b) == {
        "kv_a_layernorm": "_dtype_BFLOAT16_layout_ROW_MAJOR.tensorbin",
        "kv_a_proj_with_mqa": "_dtype_BFLOAT8_B_layout_TILE.tensorbin",
    }
    assert ttMLA.kv_weight_suffixes(ttnn.bfloat16)["kv_a_proj_with_mqa"] == "_dtype_BFLOAT16_layout_TILE.tensorbin"

    from models.demos.deepseek_v3_d_p.utils import fast_cache_checker

    def complete(**kwargs) -> bool:
        fast_cache_checker.init_checker(tmp_path)  # it lists the directory once: re-read after each change
        try:
            return ttMLA.check_cache_complete(tmp_path, "layer_1.mla", **kwargs)
        finally:
            fast_cache_checker.report_and_clear()

    # A q_lora layer's cache (GLM-5.3's names) with its bfloat8_b kv_a: complete as before at the default dtype, full
    # and kv_only; incomplete when bfloat16 is asked for. A cache holding only the bfloat16 file is the reverse.
    for name in ttMLA.weight_names():
        suffix = "_dtype_BFLOAT8_B_layout_TILE" if name != "kv_a_layernorm" else "_dtype_BFLOAT16_layout_ROW_MAJOR"
        (tmp_path / f"layer_1.mla.{name}{suffix}.tensorbin").touch()
    for kv_only in (False, True):
        assert complete(kv_only=kv_only)
        assert not complete(kv_only=kv_only, kv_a_proj_dtype=ttnn.bfloat16)
    (tmp_path / "layer_1.mla.kv_a_proj_with_mqa_dtype_BFLOAT16_layout_TILE.tensorbin").touch()
    (tmp_path / "layer_1.mla.kv_a_proj_with_mqa_dtype_BFLOAT8_B_layout_TILE.tensorbin").unlink()
    for kv_only in (False, True):
        assert not complete(kv_only=kv_only)
        assert complete(kv_only=kv_only, kv_a_proj_dtype=ttnn.bfloat16)

    # The merged q_a | kv_a projection stores kv_a as bfloat8_b: a config asking for both is refused.
    merged = mistral4_hf_config()
    merged.mla_kv_a_proj_bf16 = True
    with expect_error(ValueError, "mla_merge_qkv_a"):
        ttMLA.check_supported(merged, 1, has_indexer=False, tp_factor=4)


def test_mla_weights_names_the_indexer_k_norm_bias_as_ttindexer_does():
    t = torch.zeros(1)
    out = W.mla_weights({"indexer.k_norm.bias": t, "indexer.k_norm.weight": t, "q_proj.weight": t})
    assert sorted(out) == ["indexer.k_norm.weight", "indexer.k_norm_bias.weight", "q_proj.weight"]


def _meta_state_dict(layer: int) -> dict:
    """A state dict of meta tensors at the expected shapes (no memory)."""
    sd: dict = {}
    for path, shape in W.expected_layer_shapes(CONFIG, layer).items():
        key, _, name = path.partition("/")
        tensor = torch.empty(shape, device="meta")
        if key == "routed_expert_weights":
            sd.setdefault("_expert", {})[name] = tensor
        elif name:
            sd.setdefault(key, {})[name] = tensor
        else:
            sd[key] = tensor
    if "_expert" in sd:
        sd["routed_expert_weights"] = [sd.pop("_expert")] * CONFIG.n_routed_experts
    return sd


@pytest.mark.parametrize(
    "layer, corrupt, message",
    [
        (
            39,
            lambda sd: sd["mla_weights"].update({"kv_a_layernorm.weight": torch.empty(512, device="meta")}),
            "unexpected",
        ),
        (35, lambda sd: sd["mla_weights"].pop("kv_a_proj_with_mqa.weight"), "missing"),
        (
            3,
            lambda sd: sd["mla_weights"].update({"kv_a_proj_with_mqa.weight": torch.empty(576, 6144, device="meta")}),
            "!=",
        ),
        (1, lambda sd: sd.update({"routed_expert_weights": sd["routed_expert_weights"][:127]}), "127 routed experts"),
    ],
    ids=["kv-sharing-layer-with-kv_a", "kv-owner-without-kv_a", "nope-layer-with-rope-columns", "expert-count"],
)
def test_check_layer_state_dict_rejects(expect_error, layer, corrupt, message):
    sd = _meta_state_dict(layer)
    W.check_layer_state_dict(sd, CONFIG, layer)  # the uncorrupted dict passes
    corrupt(sd)
    with expect_error(ValueError, message):
        W.check_layer_state_dict(sd, CONFIG, layer)


# ---------------------------------------------------------------------------------------------------------------
# The real checkpoint
# ---------------------------------------------------------------------------------------------------------------


@needs_checkpoint
@pytest.mark.parametrize("layer", REAL_LAYERS)
def test_real_layer_state_dict(checkpoint, layer):
    sd = W.layer_state_dict(checkpoint, layer)
    W.check_layer_state_dict(sd, CONFIG, layer)
    # The state dict carries the checkpoint's tensors under the shared names: q_proj is wq dequantized.
    assert torch.equal(sd["mla_weights"]["q_proj.weight"], checkpoint.tensor(f"layers.{layer}.attention.wq.weight"))
    assert sd["mla_weights"]["q_proj.weight"].dtype == torch.bfloat16


@needs_checkpoint
def test_moe_block_nonrouted_weights(checkpoint):
    w = ADAPTER.moe_block_nonrouted_weights(1)
    assert sorted(w) == ["down", "gate", "router_weight", "up"]  # no router_bias: the softmax router has none
    assert all(t.dtype == torch.float32 for t in w.values())
    assert tuple(w["router_weight"].shape) == (128, 6144) and tuple(w["down"].shape) == (6144, 6144)
    assert torch.equal(w["up"], checkpoint.tensor("layers.1.shared_experts.w3.weight").float())


# ---------------------------------------------------------------------------------------------------------------
# The prepared cache, host-only (mock cluster)
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mock_mesh():
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MESH_SHAPE))
    yield mesh
    ttnn.close_mesh_device(mesh)


def _expected_stems(layer: int) -> set[str]:
    """Hand-written: what the 4x4 SP-axis-0 cache of a layer holds (cache stems, before ``_dtype_``)."""
    mla = {"mla.q_proj", "mla.wkv_b1", "mla.wkv_b2", "mla.o_proj", "mla.ssmax", "mla_repl.wkv_b1", "mla_repl.wkv_b2"}
    if layer not in range(39, 72, 4):
        mla |= {"mla.kv_a_layernorm", "mla.kv_a_proj_with_mqa"}
    ffn = (
        {"ffn.gate_proj", "ffn.up_proj", "ffn.down_proj"}
        if layer == 0
        else {f"routed_expert.local_{le}_{p}" for le in range(8) for p in ("gate", "up", "down")}
    )
    if layer not in (17, 18, 21, 22):  # a "shared" indexer layer owns no indexer
        mla |= {
            f"mla.indexer_{n}"
            for n in ("wk", "k_norm", "k_norm_bias", "weights_proj", "wq_b_kshard", "q_input_norm", "q_input_norm_bias")
        } | {"mla.indexer_ssmax"}
    return {f"layer_{layer}.{s}" for s in {"attn_norm_weight", "ffn_norm_weight"} | mla | ffn}


@needs_mock
@pytest.mark.parametrize("layer", REAL_LAYERS)
def test_prepared_layer_cache(monkeypatch, mock_mesh, layer):
    """The layer's cache holds exactly what the build writes, and the start-up check calls it complete."""
    cache = _cache_path(monkeypatch)
    stems = {p.name.split("_dtype_")[0] for p in cache.iterdir() if p.name.startswith(f"layer_{layer}.")}
    assert stems == _expected_stems(layer)
    assert W.layer_cache_complete(cache, layer, mock_mesh, CONFIG), f"layer {layer} cache incomplete at {cache}"
    experts = [p.name for p in cache.iterdir() if p.name.startswith(f"layer_{layer}.routed_expert.")]
    assert all("_dtype_BFLOAT4_B_" in name for name in experts)


@needs_mock
@needs_checkpoint
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("layer, slot", [(1, 0), (39, 7)])
def test_routed_expert_slot_holds_the_block_expert(monkeypatch, mock_mesh, checkpoint, layer, slot):
    """Chip n's cached slot ``slot`` holds checkpoint expert perm[n * 8 + slot], with perm the MoE block's own map
    (moe_block_ffn.block_order_perm), as that expert's bfloat4_b conversion."""
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import block_order_perm

    cache = _cache_path(monkeypatch)
    epc = W.experts_per_chip(CONFIG, MESH_SHAPE)
    perm = block_order_perm(mock_mesh, epc, SP_AXIS)
    for proj, native in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
        cached = ttnn.load_tensor(
            str(cache / f"layer_{layer}.routed_expert.local_{slot}_{proj}_dtype_BFLOAT4_B_layout_TILE.tensorbin")
        )
        per_chip = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(cached)]
        assert len(per_chip) == 16
        for n, got in enumerate(per_chip):
            # The block's chip n is mesh chip (n // 4, n % 4) with SP on axis 0, the order get_device_tensors lists.
            expert = int(perm[n * epc + slot])
            weight = checkpoint.tensor(f"layers.{layer}.experts.{expert}.{native}.weight")
            expected = ttnn.to_torch(
                ttnn.from_torch(weight.T.contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
            )
            assert torch.equal(got.reshape(expected.shape), expected), f"layer {layer} chip {n} slot {slot} {proj}"


# ---------------------------------------------------------------------------------------------------------------
# Device: load the prepared cache onto the 4x4 stage mesh
# ---------------------------------------------------------------------------------------------------------------


def _per_chip(tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]


# Per-chip shapes on the 4x4 mesh, TP 4 on axis 1, hand-written: q_proj and kv_a K-sharded (6144 / 4 = 1536 rows),
# o_proj K-sharded (8192 / 4), wkv_b TP-sharded over the heads (64 / 4) and replicated (all 64), the SSMax weight
# N-sharded over the q columns (8192 / 4, or 12288 / 4 for a NoPE layer's padded q).
def _mla_shapes(layer: int) -> dict[str, tuple]:
    nope = 128 if layer % 4 == 3 else 64
    q_columns = 12288 if nope == 128 else 8192  # a NoPE layer's q is padded to 64 x 192 columns
    shapes = {
        "q_proj": (1536, q_columns),
        "ssmax": (1, 1, 2, q_columns // 4),
        "wkv_b1": (1, 64, nope, 512),
        "wkv_b2": (1, 64, 512, 128),
        "o_proj": (2048, 6144),
    }
    if ttMLA.owns_kv(CONFIG, layer):
        shapes |= {"kv_a_proj_with_mqa": (1536, 576), "kv_a_layernorm": (1, 1, 16, 32)}
    return shapes


@pytest.mark.parametrize(
    "mesh_device",
    [
        pytest.param(
            MESH_SHAPE,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=MESH_SHAPE, topology="mesh-4x4"),
            id="4x4-sp0",
        )
    ],
    indirect=True,
)
@pytest.mark.timeout(1200)
@needs_checkpoint
def test_device_load_real_layers(monkeypatch, mesh_device, checkpoint):
    """Every prepared layer loads onto the stage mesh from the cache alone, at the expected per-chip shapes (the routed
    experts through the MoE block's own reader); and for the attention, norms and dense FFN, a cache load is
    identical to a load of the checkpoint's tensors (the round trip)."""
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import device_sources

    if MOCK:
        pytest.skip("device test")
    assert tuple(mesh_device.shape) == MESH_SHAPE
    cache = _cache_path(monkeypatch)
    tp_axis = 1 - SP_AXIS
    flags = W._mla_flags(CONFIG, mesh_device, tp_axis)
    for layer in REAL_LAYERS:
        logger.info(f"layer {layer}: loading from {cache}")
        stems = {p.name.split("_dtype_")[0] for p in cache.iterdir() if p.name.startswith(f"layer_{layer}.")}
        assert stems == _expected_stems(layer), f"build layer {layer}'s cache first"
        sd = W.layer_state_dict(checkpoint, layer)

        def mla(weights):
            return ttMLA._convert_and_cache_weights(
                weights,
                mesh_device,
                CONFIG,
                layer,
                SP_AXIS,
                tp_axis,
                cache if weights is None else None,
                device=mesh_device,
                **flags,
            )

        from_cache, from_weights = mla(None), mla(sd["mla_weights"])
        expected = _mla_shapes(layer)
        assert sorted(from_cache) == sorted(expected), f"layer {layer} MLA tensors"
        for name, shape in expected.items():
            chips = _per_chip(from_cache[name])
            assert len(chips) == 16 and all(tuple(c.shape)[-len(shape) :] == shape for c in chips), (layer, name)
            assert all(torch.equal(a, b) for a, b in zip(chips, _per_chip(from_weights[name]))), (layer, name)

        for norm in ("attn_norm", "ffn_norm"):

            def load(weight):
                return TtDistributedRmsNorm._convert_and_cache_weight(
                    weight,
                    CONFIG.hidden_size,
                    mesh_device,
                    cache if weight is None else None,
                    f"layer_{layer}.{norm}",
                    device=mesh_device,
                    cluster_axis=tp_axis,
                )

            assert all(torch.equal(a, b) for a, b in zip(_per_chip(load(None)), _per_chip(load(sd[f"{norm}_weight"]))))

        if layer == 0:
            from models.demos.deepseek_v3_d_p.tt.moe.tt_shared_expert import TtSharedExpert

            def ffn(weights):
                return TtSharedExpert._convert_and_cache_weights(
                    weights,
                    CONFIG.hidden_size,
                    CONFIG.intermediate_size,
                    mesh_device,
                    ttnn.bfloat8_b,
                    cache if weights is None else None,
                    "layer_0.ffn",
                    device=mesh_device,
                    tp_axis=tp_axis,
                )

            cached, direct = ffn(None), ffn(sd["ffn_weights"])
            assert sorted(cached) == sorted(direct)
            for name in cached:
                assert all(torch.equal(a, b) for a, b in zip(_per_chip(cached[name]), _per_chip(direct[name]))), name
        else:
            srcs = device_sources(mesh_device, layer, W.experts_per_chip(CONFIG, MESH_SHAPE), cache)
            assert len(srcs) == 8 * 3
            assert all(tuple(t.shape)[-2:] == (6144, 6144) and t.dtype == ttnn.bfloat4_b for t in srcs)
            for t in srcs:
                ttnn.deallocate(t)
        del sd
        logger.info(f"layer {layer}: loaded and matched")
