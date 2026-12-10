# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""LoRA adapters to and from HuggingFace PEFT (``ttml.models.peft``).

The device-free tests pin the block math. The device tests merge an exported adapter with the ``peft`` library onto
the ``transformers`` model, as the inference server does, and compare its logits with the ttml LoRA model's: that is
what pins the RoPE row maps of ``B`` and the per-projection split of fused layers.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
from ttml.common.utils import build_causal_mask
from ttml.models.hf_layout import HfTensor, HfTensors
from ttml.models.peft import (
    LoraLayer,
    adapter_config,
    export_peft,
    export_peft_from_checkpoint,
    load_peft,
    lora_layers,
    lora_targets,
    lora_to_peft,
    peft_keys,
    peft_to_lora,
)
from ttml.modules import LoraBlocks, LoraConfig, LoraModel

RANK = 4

# ── Device-free: the block math ──


def _qkv_layer(adapted=(True, True, True), shared=False) -> LoraLayer:
    held = HfTensors(
        (HfTensor("m.q_proj.weight", (8, 6)), HfTensor("m.k_proj.weight", (4, 6)), HfTensor("m.v_proj.weight", (4, 6))),
        from_hf=lambda q, k, v: [q[::-1], k[::-1], v],  # a row map on q and k, as RoPE's
        to_hf=lambda q, k, v: [q[::-1], k[::-1], v],
    )
    return LoraLayer("x/lora_A", "x/lora_B", held, adapted, shared, RANK, 2.0)


def test_an_adapter_per_projection_round_trips():
    rng = np.random.default_rng(0)
    layer = _qkv_layer(adapted=(True, False, True))
    a = rng.standard_normal((2 * RANK, 6)).astype(np.float32)
    b = rng.standard_normal((16, RANK)).astype(np.float32)
    b[8:12] = 0.0  # k is not adapted
    tensors = lora_to_peft(a, b, layer)
    assert sorted(tensors) == sorted([*peft_keys("m.q_proj.weight"), *peft_keys("m.v_proj.weight")])
    q_a, q_b = peft_keys("m.q_proj.weight")
    np.testing.assert_array_equal(tensors[q_a], a[:RANK])
    np.testing.assert_array_equal(tensors[q_b], b[:8][::-1])  # PEFT's q rows are HF's: the inverse row map
    back_a, back_b = peft_to_lora(tensors, layer)
    np.testing.assert_array_equal(back_a, a)
    np.testing.assert_array_equal(back_b, b)


def test_a_shared_a_is_copied_to_each_projection_and_must_come_back_equal(expect_error):
    rng = np.random.default_rng(1)
    layer = _qkv_layer(shared=True)
    a = rng.standard_normal((RANK, 6)).astype(np.float32)
    b = rng.standard_normal((16, RANK)).astype(np.float32)
    tensors = lora_to_peft(a, b, layer)
    for name in ("m.q_proj.weight", "m.k_proj.weight", "m.v_proj.weight"):
        np.testing.assert_array_equal(tensors[peft_keys(name)[0]], a)
    back_a, back_b = peft_to_lora(tensors, layer)
    np.testing.assert_array_equal(back_a, a)
    np.testing.assert_array_equal(back_b, b)
    tensors[peft_keys("m.v_proj.weight")[0]] = tensors[peft_keys("m.v_proj.weight")[0]] + 1.0
    with expect_error(ValueError, "a different A per projection"):
        peft_to_lora(tensors, layer)


def test_shapes_are_checked(expect_error):
    layer = _qkv_layer()
    with expect_error(ValueError, "x/lora_B"):
        lora_to_peft(np.zeros((3 * RANK, 6)), np.zeros((15, RANK)), layer)
    with expect_error(ValueError, "x/lora_A"):
        lora_to_peft(np.zeros((2 * RANK, 6)), np.zeros((16, RANK)), layer)


def test_the_adapter_config_is_what_peft_writes():
    config = adapter_config([_qkv_layer()], "meta-llama/Llama-3.2-1B")
    assert config["peft_type"] == "LORA" and config["r"] == RANK and config["lora_alpha"] == 8
    assert config["base_model_name_or_path"] == "meta-llama/Llama-3.2-1B"
    assert config["target_modules"] == ["k_proj", "q_proj", "v_proj"]
    assert config["rank_pattern"] == {} and config["alpha_pattern"] == {}


def test_lora_targets_give_fused_layers_an_adapter_per_projection(expect_error):
    from ttml.models.llama import LlamaConfig, hf_layout

    layout = hf_layout(
        LlamaConfig(
            hidden_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=2,
            intermediate_size=64,
            vocab_size=64,
        )
    )
    targets, blocks = lora_targets(layout, ["q_proj", "v_proj", "o_proj"])
    assert r"^blocks\.0\.attention\.qkv_linear$" in targets and r"^blocks\.1\.attention\.out_linear$" in targets
    assert blocks[r"^blocks\.0\.attention\.qkv_linear$"] == LoraBlocks((64, 32, 32), (True, False, True))
    with expect_error(ValueError, "name all of them or none"):
        lora_targets(layout, ["q_proj"], per_projection=False)
    with expect_error(ValueError, "no HF projections named"):
        lora_targets(layout, ["c_attn"])


# ── Device: against transformers + peft ──

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

SEQ = 32
TARGETS = ["q_proj", "v_proj", "o_proj", "gate_proj"]


def _randomize(model, layers, seed: int) -> None:
    """Random LoRA weights, zero in the rows of the blocks that aren't adapted (as training keeps them). The update
    moves the logits by a quarter to two thirds of their norm, so a dropped or misplaced adapter shows."""
    rng = np.random.default_rng(seed)
    arrays = {}
    current = dict(dcp.canonical_parameters(model, names=[n for layer in layers for n in (layer.a, layer.b)]))
    for layer in layers:
        a = current[layer.a]
        b = current[layer.b]
        arrays[layer.a] = rng.standard_normal(a.shape).astype(np.float32) * 0.1
        b_new = rng.standard_normal(b.shape).astype(np.float32) * 0.05
        start = 0
        for tensor, has_adapter in zip(layer.held.tensors, layer.adapted):
            if not has_adapter:
                b_new[..., start : start + tensor.rows, :] = 0.0
            start += tensor.rows
        arrays[layer.b] = b_new
    dcp.assign_canonical(model, arrays)


def _ttml_logits(model, ids) -> np.ndarray:
    logits = model(
        ttml.autograd.Tensor.from_numpy(
            ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
        ),
        build_causal_mask(SEQ, device=True),
    )
    values = logits.to_numpy(ttnn.DataType.FLOAT32)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return values.reshape(SEQ, -1)


def _hf_logits(base_dir, auto_cls, ids, adapter_dir=None) -> np.ndarray:
    """HF's float32 logits for *ids*: the base model, or the base model with the adapter merged by ``peft``."""
    model = auto_cls.from_pretrained(base_dir, dtype=torch.float32)
    if adapter_dir is not None:
        model = peft.PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    with torch.no_grad():
        return model.eval()(torch.from_numpy(ids)).logits[0].numpy()


# The adapter's effect on the logits, ttml's against HF's: bf16 numerics measured 2-3.5%; an adapter on the wrong rows,
# or one the forward skips, is off by half of it or more.
MAX_DELTA_ERROR = 0.06


def assert_adapter_matches_peft(model, lora, ids, base_dir, adapter_dir, auto_cls, base_logits) -> None:
    """``lora``'s logits move from the base model's (*base_logits*, ttml) as the ``peft`` merge moves HF's."""
    vocab = model.config.vocab_size
    lora.eval()
    moved = _ttml_logits(lora, ids)[:, :vocab] - base_logits
    hf_base = _hf_logits(base_dir, auto_cls, ids)
    expected = _hf_logits(base_dir, auto_cls, ids, adapter_dir) - hf_base
    assert np.linalg.norm(expected) > 0.1 * np.linalg.norm(hf_base), "premise: the adapter moves the logits"
    error = np.linalg.norm(moved - expected) / np.linalg.norm(expected)
    assert error < MAX_DELTA_ERROR, f"the adapter's effect is {error:.1%} off the peft merge's"


def _base_logits(model, ids) -> np.ndarray:
    model.eval()
    logits = _ttml_logits(model, ids)[:, : model.config.vocab_size]
    model.train()
    return logits


def _llama(directory):
    from test_llama_safetensors_loader import hf_llama

    from ttml.models.llama import Llama, LlamaConfig, hf_layout, load_from_safetensors

    hf_llama(directory, tied=False)
    model = Llama(LlamaConfig.from_hf(directory, max_position_embeddings=SEQ))
    load_from_safetensors(model, directory)
    return model, hf_layout(model.config, model.parameters())


@pytest.mark.requires_device
def test_a_llama_adapter_merged_by_peft_moves_the_logits_as_ttml_does(tmp_path):
    base_dir, adapter_dir = tmp_path / "base", tmp_path / "adapter"
    model, layout = _llama(base_dir)
    ids = np.random.default_rng(7).integers(0, model.config.vocab_size, (1, SEQ))
    base_logits = _base_logits(model, ids)
    targets, blocks = lora_targets(layout, TARGETS)
    lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=targets, target_blocks=blocks))
    _randomize(lora, lora_layers(lora, layout), seed=3)
    export_peft(lora, layout, adapter_dir, base_model_name_or_path=str(base_dir))

    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    assert config["target_modules"] == sorted(TARGETS)
    assert_adapter_matches_peft(model, lora, ids, base_dir, adapter_dir, transformers.LlamaForCausalLM, base_logits)


@pytest.mark.requires_device
def test_a_llama_adapter_loads_back_bit_for_bit(tmp_path, expect_error):
    base_dir, adapter_dir = tmp_path / "base", tmp_path / "adapter"
    model, layout = _llama(base_dir)
    targets, blocks = lora_targets(layout, TARGETS)
    config = LoraConfig(rank=RANK, alpha=8, target_modules=targets, target_blocks=blocks)
    lora = LoraModel(model, config)
    layers = lora_layers(lora, layout)
    _randomize(lora, layers, seed=4)
    export_peft(lora, layout, adapter_dir, base_model_name_or_path="base-model")
    saved = dict(dcp.canonical_parameters(lora, names=[n for layer in layers for n in (layer.a, layer.b)]))

    fresh, _ = _llama(tmp_path / "base2")
    fresh_lora = LoraModel(fresh, config)
    with expect_error(ValueError, "is for 'base-model'"):
        load_peft(fresh_lora, layout, adapter_dir, base_model_name_or_path="another-model")
    load_peft(fresh_lora, layout, adapter_dir, base_model_name_or_path="base-model")
    for name, array in dcp.canonical_parameters(fresh_lora, names=saved):
        assert array.view(np.uint16).tobytes() == saved[name].view(np.uint16).tobytes(), name


def _assert_same_adapter(expected_dir, got_dir) -> None:
    from safetensors.numpy import load_file

    expected = load_file(str(expected_dir / "adapter_model.safetensors"))
    got = load_file(str(got_dir / "adapter_model.safetensors"))
    assert sorted(got) == sorted(expected)
    for key in expected:
        np.testing.assert_array_equal(got[key], expected[key], err_msg=key)
    assert (got_dir / "adapter_config.json").read_text() == (expected_dir / "adapter_config.json").read_text()


@pytest.mark.requires_device
def test_a_dcp_checkpoint_exports_the_adapter_the_live_model_does(tmp_path, expect_error):
    """Offline, from what a LoRA run saves with ``trainable_only``: an adapter per projection on the fused layers (q
    and v of qkv, gate of gate/up), read back as such from lora_A's rows."""
    model, layout = _llama(tmp_path / "base")
    targets, blocks = lora_targets(layout, TARGETS)
    lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=targets, target_blocks=blocks))
    _randomize(lora, lora_layers(lora, layout), seed=7)
    export_peft(lora, layout, tmp_path / "live", base_model_name_or_path="base")
    dcp.save(str(tmp_path / "ckpt"), model=lora, trainable_only=True)

    with expect_error(ValueError, "do not match"):  # k_proj had no adapter of its own
        export_peft_from_checkpoint(tmp_path / "ckpt", layout, tmp_path / "wrong", "base", [*TARGETS, "k_proj"], 8)
    with expect_error(ValueError, "do not match"):  # o_proj had one
        export_peft_from_checkpoint(tmp_path / "ckpt", layout, tmp_path / "wrong", "base", ["q_proj", "v_proj"], 8)
    assert not (tmp_path / "wrong").exists()
    offline = export_peft_from_checkpoint(tmp_path / "ckpt", layout, tmp_path / "offline", "base", TARGETS, 8)
    _assert_same_adapter(tmp_path / "live", offline)


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "targets", [["q_proj", "k_proj", "v_proj", "down_proj"], ["gate_proj", "up_proj"]], ids=["attention", "mlp"]
)
def test_a_qwen3_adapter_merged_by_peft_moves_the_logits_as_ttml_does(tmp_path, targets):
    """The MLP case also pins that a wrapped projection is not skipped by the fused SwiGLU."""
    from test_qwen3_hf_io import hf_qwen3, ttml_config

    from ttml.models.qwen3 import Qwen3, hf_layout, load_from_safetensors

    base_dir, adapter_dir = tmp_path / "base", tmp_path / "adapter"
    ids, _ = hf_qwen3(base_dir, tied=False)
    model = Qwen3(ttml_config(tied=False))
    load_from_safetensors(model, base_dir, model.config)
    base_logits = _base_logits(model, ids)
    layout = hf_layout(model.config, model.parameters())
    target_modules, blocks = lora_targets(layout, targets)
    lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=target_modules, target_blocks=blocks))
    _randomize(lora, lora_layers(lora, layout), seed=5)
    export_peft(lora, layout, adapter_dir, base_model_name_or_path=str(base_dir))
    assert_adapter_matches_peft(model, lora, ids, base_dir, adapter_dir, transformers.Qwen3ForCausalLM, base_logits)


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_a_tp_model_writes_the_adapter_a_single_device_one_does(tmp_path):
    """Shared-A adapters on the TP layers; the same canonical weights on a TP=2 and a replicated model. Each model's
    ``trainable_only`` checkpoint exports offline the adapter the model does."""
    from test_llama_safetensors_loader import e2e_config, hf_tensors, write_hf_checkpoint

    from ttml.models import EmbeddingPlacement
    from ttml.models.llama import Llama, hf_layout, load_from_safetensors
    from ttml.parallel import TPStrategy

    source = tmp_path / "source"
    source.mkdir()
    write_hf_checkpoint(source, hf_tensors())
    adapters = {}
    arrays = None
    for strategy in (TPStrategy.TENSOR, TPStrategy.NONE):
        model = Llama(e2e_config(strategy, EmbeddingPlacement.Replicated))
        load_from_safetensors(model, source)
        layout = hf_layout(model.config, model.parameters())
        targets, blocks = lora_targets(layout, ["q_proj", "k_proj", "v_proj", "o_proj"], per_projection=False)
        lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=targets, target_blocks=blocks))
        layers = lora_layers(lora, layout)
        if arrays is None:
            _randomize(lora, layers, seed=6)
            arrays = dict(dcp.canonical_parameters(lora, names=[n for layer in layers for n in (layer.a, layer.b)]))
        else:
            dcp.assign_canonical(lora, {name: np.asarray(a, dtype=np.float32) for name, a in arrays.items()})
        out = tmp_path / strategy.name
        export_peft(lora, layout, out, base_model_name_or_path="base")
        adapters[strategy] = out
        ckpt = tmp_path / f"{strategy.name}_ckpt"
        dcp.save(str(ckpt), model=lora, trainable_only=True)
        hf_targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
        offline = export_peft_from_checkpoint(
            ckpt, layout, tmp_path / f"{strategy.name}_offline", "base", hf_targets, 8
        )
        _assert_same_adapter(out, offline)
    from safetensors.numpy import load_file

    tp = load_file(str(adapters[TPStrategy.TENSOR] / "adapter_model.safetensors"))
    single = load_file(str(adapters[TPStrategy.NONE] / "adapter_model.safetensors"))
    assert sorted(tp) == sorted(single)
    for key in single:
        np.testing.assert_array_equal(tp[key], single[key], err_msg=key)


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_a_b_whose_declared_rows_disagree_with_the_layout_is_refused(tmp_path, expect_error):
    """Under TP, B's rows are put back in order by the segments its layer declares, then cut by the layout's HF
    tensors. Declared as [k; q; v], the same row total, they would be cut wrong: both exports refuse, writing nothing.
    """
    from test_llama_safetensors_loader import (
        MODEL_HEAD_DIM,
        N_HEADS,
        N_KV_HEADS,
        e2e_config,
        hf_tensors,
        write_hf_checkpoint,
    )

    from ttml.models import EmbeddingPlacement
    from ttml.models.llama import Llama, hf_layout, load_from_safetensors
    from ttml.parallel import TPStrategy

    source = tmp_path / "source"
    source.mkdir()
    write_hf_checkpoint(source, hf_tensors())
    model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.Replicated))
    load_from_safetensors(model, source)
    layout = hf_layout(model.config, model.parameters())
    targets = ["q_proj", "k_proj", "v_proj"]
    target_modules, blocks = lora_targets(layout, targets, per_projection=False)
    lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=target_modules, target_blocks=blocks))
    q_rows, kv_rows = N_HEADS * MODEL_HEAD_DIM, N_KV_HEADS * MODEL_HEAD_DIM
    model.blocks[0].attention.qkv_linear.lora_B.checkpoint_layout = {"fused": (2, (kv_rows, q_rows, kv_rows))}

    with expect_error(ValueError, "disagree"):
        export_peft(lora, layout, tmp_path / "live", base_model_name_or_path="base")
    assert not (tmp_path / "live").exists()
    dcp.save(str(tmp_path / "ckpt"), model=lora, trainable_only=True)  # the checkpoint records the same rows
    with expect_error(ValueError, "disagree"):
        export_peft_from_checkpoint(tmp_path / "ckpt", layout, tmp_path / "offline", "base", targets, 8)
    assert not (tmp_path / "offline").exists()


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_a_tp_model_holds_an_adapter_per_projection(tmp_path):
    """Adapters per projection under TP (q and v of qkv, gate of gate/up), as PEFT has them. A TP=2 model's adapter,
    merged by ``peft`` onto the ``transformers`` model, moves the logits as the TP model does; the TP model writes the
    adapter files a single-device one with the same weights does; and the single-device adapter, a different A per
    projection, loads into a TP model bit for bit."""
    from test_llama_safetensors_loader import hf_llama

    from ttml.models.llama import Llama, LlamaConfig, hf_layout, load_from_safetensors
    from ttml.parallel import TPStrategy

    base_dir = tmp_path / "base"
    hf_llama(base_dir, tied=False)

    def build(strategy):
        model = Llama(LlamaConfig.from_hf(base_dir, max_position_embeddings=SEQ, tp_strategy=strategy))
        load_from_safetensors(model, base_dir)
        layout = hf_layout(model.config, model.parameters())
        target_modules, blocks = lora_targets(layout, TARGETS)
        lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=target_modules, target_blocks=blocks))
        return model, lora, layout

    def mesh_logits(model, ids) -> np.ndarray:
        """``[seq, vocab]`` logits of a model on the mesh: the devices' outputs side by side (a TP model's vocab
        shards, or a replicated model's copies), cut to the vocab."""
        logits = model(
            ttml.autograd.Tensor.from_numpy(
                ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
            ),
            build_causal_mask(SEQ, device=True),
        )
        device = ttml.autograd.AutoContext.get_instance().get_device()
        composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 3)
        values = logits.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        return values.reshape(SEQ, -1)[:, : model.config.vocab_size]

    arrays = None
    for strategy in (TPStrategy.NONE, TPStrategy.TENSOR):
        model, lora, layout = build(strategy)
        layers = lora_layers(lora, layout)
        assert not any(layer.shared_a for layer in layers if len(layer.held.tensors) > 1), "premise: per projection"
        ids = np.random.default_rng(7).integers(0, model.config.vocab_size, (1, SEQ))
        base_logits = mesh_logits(model, ids)  # lora_B starts at zero: the base model's logits
        if arrays is None:
            _randomize(lora, layers, seed=8)
            arrays = dict(dcp.canonical_parameters(lora, names=[n for layer in layers for n in (layer.a, layer.b)]))
        else:
            dcp.assign_canonical(lora, {name: np.asarray(a, dtype=np.float32) for name, a in arrays.items()})
        export_peft(lora, layout, tmp_path / strategy.name, base_model_name_or_path=str(base_dir))
    tp_dir = tmp_path / TPStrategy.TENSOR.name

    # The TP model's adapter effect, against the peft merge of the adapter it wrote (float32, on the HF model).
    moved = mesh_logits(model, ids) - base_logits
    hf_base = _hf_logits(base_dir, transformers.LlamaForCausalLM, ids)
    expected = _hf_logits(base_dir, transformers.LlamaForCausalLM, ids, tp_dir) - hf_base
    assert np.linalg.norm(expected) > 0.1 * np.linalg.norm(hf_base), "premise: the adapter moves the logits"
    error = np.linalg.norm(moved - expected) / np.linalg.norm(expected)
    assert error < MAX_DELTA_ERROR, f"the TP adapters' effect is {error:.1%} off the peft merge's"
    _assert_same_adapter(tmp_path / TPStrategy.NONE.name, tp_dir)

    _, fresh, layout = build(TPStrategy.TENSOR)
    load_peft(fresh, layout, tmp_path / TPStrategy.NONE.name, base_model_name_or_path=str(base_dir))
    names = [n for layer in lora_layers(fresh, layout) for n in (layer.a, layer.b)]
    for name, array in dcp.canonical_parameters(fresh, names=names):
        assert array.view(np.uint16).tobytes() == arrays[name].view(np.uint16).tobytes(), name
