# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""PEFT adapter export/load under FSDP and 2-D FSDP x TP meshes.

Its own module because ``test_peft_adapters.py`` holds the module-scoped ``tp_mesh`` fixture open, whereas these tests
open ``("dp", "fsdp")`` and ``("fsdp", "tp")`` meshes through ``fresh_device_mesh``.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
import ttnn
from llama_safetensors_helpers import SEQ_LEN, VOCAB, e2e_config, hf_tensors, write_hf_checkpoint
from ttml.common.utils import build_causal_mask
from ttml.formats.peft import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    export_peft,
    export_peft_from_checkpoint,
    load_peft,
    lora_layers,
    lora_targets,
)
from ttml.fsdp import _ShardedState
from ttml.models import EmbeddingPlacement
from ttml.models.llama import Llama, load_from_safetensors
from ttml.modules import LoraConfig, LoraModel
from ttml.parallel import TPStrategy

pytestmark = [
    pytest.mark.requires_device,
    pytest.mark.timeout(1800),
]

TARGETS = ["q_proj", "v_proj", "o_proj", "gate_proj"]
FSDP_RANK = 8


def _randomize_adapters(model, layers, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    names = [n for layer in layers for n in (layer.a, layer.b)]
    current = dict(dcp.canonical_parameters(model, names=names))
    arrays: dict[str, np.ndarray] = {}
    for layer in layers:
        arrays[layer.a] = rng.standard_normal(current[layer.a].shape).astype(np.float32) * 0.1
        b_new = rng.standard_normal(current[layer.b].shape).astype(np.float32) * 0.05
        start = 0
        for ref, has_adapter in zip(layer.rule.target.tensors, layer.adapted, strict=True):
            if not has_adapter:
                b_new[..., start : start + ref.shape[0], :] = 0.0
            start += ref.shape[0]
        arrays[layer.b] = b_new
    dcp.assign_canonical(model, arrays)
    return dict(dcp.canonical_parameters(model, names=names))


def _assert_same_adapter_dir(expected_dir, got_dir) -> None:
    from safetensors.numpy import load_file

    expected = load_file(str(expected_dir / ADAPTER_WEIGHTS_NAME))
    got = load_file(str(got_dir / ADAPTER_WEIGHTS_NAME))
    assert sorted(got) == sorted(expected)
    for key in expected:
        np.testing.assert_array_equal(got[key], expected[key], err_msg=key)
    assert (got_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8") == (
        expected_dir / ADAPTER_CONFIG_NAME
    ).read_text(encoding="utf-8")


def _forward_tokens(model) -> None:
    ids = np.arange(SEQ_LEN, dtype=np.uint32).reshape(1, 1, 1, -1) % VOCAB
    model(
        ttml.autograd.Tensor.from_numpy(ids, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        build_causal_mask(SEQ_LEN, device=True),
    )
    ttml.autograd.AutoContext.get_instance().reset_graph()


def test_fsdp_peft_reshard_and_round_trip(fresh_device_mesh, tmp_path, expect_error):
    """Under FSDP with ``reshard_after_forward=False``:
    - ``export_peft`` refuses while modules are gathered, then matches ``export_peft_from_checkpoint`` after reshard.
    - A failing ``load_peft`` leaves gathered FSDP state and ``_cached_shards`` untouched.
    - A valid ``load_peft`` reshards gathered modules, clears ``_cached_shards``, and restores weights bit-for-bit.
    """
    with fresh_device_mesh((1, 2), ("dp", "fsdp"), what="PEFT FSDP round-trip"):
        source = tmp_path / "source"
        source.mkdir()
        write_hf_checkpoint(source, hf_tensors())

        model = Llama(e2e_config(TPStrategy.NONE, EmbeddingPlacement.Replicated))
        load_from_safetensors(model, source)
        spec = Llama.hf_spec(model.config, model.parameters())
        targets, blocks = lora_targets(spec, TARGETS)
        lora = LoraModel(
            model, LoraConfig(rank=FSDP_RANK, alpha=2.0 * FSDP_RANK, target_modules=targets, target_blocks=blocks)
        )
        layers = lora_layers(lora, spec)
        saved_a = _randomize_adapters(lora, layers, seed=101)

        for block in model.blocks:
            ttml.fsdp.fully_shard(block, reshard_after_forward=False)

        _forward_tokens(lora)
        for block in model.blocks:
            assert block._fsdp_state.sharded_state == _ShardedState.UNSHARDED, "precondition"
            assert block._fsdp_state._cached_shards, "precondition"

        # Pure-read export refuses while unsharded.
        with expect_error(dcp.CheckpointError, "reshard"):
            export_peft(lora, spec, tmp_path / "unsharded_out", base_model_name_or_path="base")
        assert not (tmp_path / "unsharded_out").exists()

        for block in model.blocks:
            block.reshard()
        assert all(block._fsdp_state.sharded_state == _ShardedState.SHARDED for block in model.blocks)

        adapter_a = export_peft(lora, spec, tmp_path / "adapter_a", base_model_name_or_path="base")
        ckpt = tmp_path / "ckpt"
        dcp.save(str(ckpt), model=lora, trainable_only=True)
        offline_a = export_peft_from_checkpoint(ckpt, spec, tmp_path / "offline_a", "base", TARGETS, 2.0 * FSDP_RANK)
        _assert_same_adapter_dir(adapter_a, offline_a)

        # Mutate adapters, gather again via forward, and verify load_peft error-atomicity + reshard + bit-exact restore.
        _randomize_adapters(lora, layers, seed=202)
        _forward_tokens(lora)
        for block in model.blocks:
            assert block._fsdp_state.sharded_state == _ShardedState.UNSHARDED, "precondition"
            assert block._fsdp_state._cached_shards, "precondition"

        with expect_error(FileNotFoundError, "does not exist"):
            load_peft(lora, spec, tmp_path / "missing_adapter", base_model_name_or_path="base")
        for block in model.blocks:
            assert block._fsdp_state.sharded_state == _ShardedState.UNSHARDED
            assert block._fsdp_state._cached_shards

        load_peft(lora, spec, adapter_a, base_model_name_or_path="base")
        for block in model.blocks:
            assert block._fsdp_state.sharded_state == _ShardedState.SHARDED
            assert not block._fsdp_state._cached_shards

        for name, array in dcp.canonical_parameters(lora, names=list(saved_a)):
            assert array.view(np.uint16).tobytes() == saved_a[name].view(np.uint16).tobytes(), name

        # Forward + reshard still works cleanly on the loaded FSDP adapters.
        _forward_tokens(lora)
        for block in model.blocks:
            block.reshard()


def test_fsdp_tp_peft_round_trip(fresh_device_mesh, tmp_path):
    """On a 2x2 ``("fsdp", "tp")`` mesh, column-parallel ``lora_B`` is sharded on TP (dim -2) AND FSDP (dim -1,
    halving the local rank dim). Verifies ``export_peft``, ``export_peft_from_checkpoint``, and ``load_peft`` all
    recover the exact canonical rank and weights bit-for-bit."""
    with fresh_device_mesh((2, 2), ("fsdp", "tp"), what="PEFT FSDP x TP round-trip", require_mgd=True):
        source = tmp_path / "source"
        source.mkdir()
        write_hf_checkpoint(source, hf_tensors())

        def _build(*, strategy: TPStrategy = TPStrategy.TENSOR, use_fsdp: bool = True):
            model = Llama(e2e_config(strategy, EmbeddingPlacement.Replicated))
            load_from_safetensors(model, source)
            spec = Llama.hf_spec(model.config, model.parameters())
            targets, blocks = lora_targets(spec, TARGETS)
            lora = LoraModel(
                model,
                LoraConfig(rank=FSDP_RANK, alpha=2.0 * FSDP_RANK, target_modules=targets, target_blocks=blocks),
            )
            if use_fsdp:
                for block in model.blocks:
                    ttml.fsdp.fully_shard(block)
            return model, lora, spec

        model, lora, spec = _build()
        # Precondition: FSDP sharded column-parallel lora_B along its rank dimension (-1).
        local_qkv_b_shape = tuple(int(d) for d in model.blocks[0].attention.qkv_linear.lora_B.tensor.shape())
        assert local_qkv_b_shape[-1] == FSDP_RANK // 2, f"expected FSDP rank-dim shard, got {local_qkv_b_shape}"

        layers = lora_layers(lora, spec)
        assert all(layer.rank == FSDP_RANK for layer in layers)
        saved = _randomize_adapters(lora, layers, seed=303)

        live_out = export_peft(lora, spec, tmp_path / "live", base_model_name_or_path="base")
        ckpt = tmp_path / "ckpt"
        dcp.save(str(ckpt), model=lora, trainable_only=True)
        offline_out = export_peft_from_checkpoint(ckpt, spec, tmp_path / "offline", "base", TARGETS, 2.0 * FSDP_RANK)
        _assert_same_adapter_dir(live_out, offline_out)

        # Replicated (unsharded) model with the same canonical weights exports the exact same adapter files.
        _, rep_lora, rep_spec = _build(strategy=TPStrategy.NONE, use_fsdp=False)
        dcp.assign_canonical(rep_lora, {name: np.asarray(a, dtype=np.float32) for name, a in saved.items()})
        rep_out = export_peft(rep_lora, rep_spec, tmp_path / "replicated", base_model_name_or_path="base")
        _assert_same_adapter_dir(rep_out, live_out)

        _, fresh_lora, fresh_spec = _build()
        load_peft(fresh_lora, fresh_spec, live_out, base_model_name_or_path="base")
        for name, array in dcp.canonical_parameters(fresh_lora, names=list(saved)):
            assert array.view(np.uint16).tobytes() == saved[name].view(np.uint16).tobytes(), name
