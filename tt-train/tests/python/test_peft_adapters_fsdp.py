# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""PEFT adapter export, offline checkpoint export, and loading under FSDP and 2-D FSDP x TP meshes.

Its own module because ``test_peft_adapters.py`` holds the module-scoped ``tp_mesh`` fixture open, whereas these tests
open ``("dp", "fsdp")`` and ``("fsdp", "tp")`` meshes through ``fresh_device_mesh``.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
import ttnn
from llama_safetensors_helpers import SEQ_LEN, VOCAB, assert_same_tensors, e2e_config, hf_tensors, write_hf_checkpoint
from lora_test_helpers import assert_same_adapter_dir, randomize_adapters
from ttml.common.utils import build_causal_mask
from ttml.formats.peft import export_peft, export_peft_from_checkpoint, load_peft, lora_layers, lora_targets
from ttml.fsdp import _ShardedState
from ttml.models import EmbeddingPlacement
from ttml.models.llama import Llama, load_from_safetensors
from ttml.modules import LoraConfig, LoraModel
from ttml.parallel import TPStrategy

pytestmark = [
    pytest.mark.requires_device,
    pytest.mark.timeout(1800),
    pytest.mark.usefixtures("strict_ccl_topology"),
]

TARGETS = ["q_proj", "v_proj", "o_proj", "gate_proj"]
FSDP_RANK = 8


def _forward_tokens(model) -> np.ndarray:
    ids = np.arange(SEQ_LEN, dtype=np.uint32).reshape(1, 1, 1, -1) % VOCAB
    device = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttnn.create_mesh_composer(device, ttnn.MeshComposerConfig([0, 1]))
    logits = model(
        ttml.autograd.Tensor.from_numpy(ids, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        build_causal_mask(SEQ_LEN, device=True),
    ).to_numpy(ttnn.DataType.FLOAT32, composer=composer)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return logits


def test_fsdp_peft_reshard_and_export_parity(fresh_device_mesh, tmp_path, expect_error):
    """Under FSDP with ``reshard_after_forward=False``:
    - ``export_peft`` refuses while modules are gathered.
    - After ``reshard()``, ``export_peft`` matches an unsharded model and ``export_peft_from_checkpoint`` bit-for-bit.
    - A pre-reshard failing ``load_peft`` leaves gathered FSDP state untouched; a post-reshard ``validate_model``
      failure reshards without writing weights; a valid ``load_peft`` reshards and restores weights.
    """
    with fresh_device_mesh((1, 2), ("dp", "fsdp"), what="PEFT FSDP export"):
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
        saved = randomize_adapters(lora, layers, seed=101)
        unsharded_out = export_peft(lora, spec, tmp_path / "unsharded_ref", base_model_name_or_path="base")

        for block in model.blocks:
            ttml.fsdp.fully_shard(block, reshard_after_forward=False)

        ref_logits = _forward_tokens(lora)
        assert np.all(np.isfinite(ref_logits)) and np.linalg.norm(ref_logits) > 1e-3
        np.testing.assert_array_equal(ref_logits[0, 0], ref_logits[0, 1])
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

        fsdp_out = export_peft(lora, spec, tmp_path / "fsdp_out", base_model_name_or_path="base")
        assert_same_adapter_dir(unsharded_out, fsdp_out)
        ckpt = tmp_path / "ckpt"
        dcp.save(str(ckpt), model=lora, trainable_only=True)
        offline_out = export_peft_from_checkpoint(
            ckpt, spec, tmp_path / "offline_out", "base", TARGETS, 2.0 * FSDP_RANK
        )
        assert_same_adapter_dir(fsdp_out, offline_out)

        # Mutate adapters, gather again via forward, and verify load_peft error-atomicity + reshard + bit-exact restore.
        mutated = randomize_adapters(lora, layers, seed=202)
        mutated_logits = _forward_tokens(lora)
        assert np.linalg.norm(mutated_logits - ref_logits) > 1e-3, "premise: mutated adapters must change logits"
        for block in model.blocks:
            assert block._fsdp_state.sharded_state == _ShardedState.UNSHARDED, "precondition"
            assert block._fsdp_state._cached_shards, "precondition"

        # Pre-reshard failures (missing path, NaN weight) leave gathered FSDP state untouched.
        with expect_error(FileNotFoundError, "does not exist"):
            load_peft(lora, spec, tmp_path / "missing_adapter", base_model_name_or_path="base")
        for block in model.blocks:
            assert block._fsdp_state.sharded_state == _ShardedState.UNSHARDED
            assert block._fsdp_state._cached_shards

        from safetensors.numpy import load_file, save_file
        from ttml.formats.peft import ADAPTER_CONFIG_NAME, ADAPTER_WEIGHTS_NAME

        bad_tensors = load_file(str(fsdp_out / ADAPTER_WEIGHTS_NAME))
        b_key = next(k for k in sorted(bad_tensors) if k.endswith(".lora_B.weight"))
        nan_dir = tmp_path / "nan_adapter"
        nan_dir.mkdir()
        (nan_dir / ADAPTER_CONFIG_NAME).write_bytes((fsdp_out / ADAPTER_CONFIG_NAME).read_bytes())
        nan_arr = bad_tensors[b_key].astype(np.float32)
        nan_arr[0, 0] = np.nan
        save_file({**bad_tensors, b_key: nan_arr}, str(nan_dir / ADAPTER_WEIGHTS_NAME))
        with expect_error(ValueError, "non-finite"):
            load_peft(lora, spec, nan_dir, base_model_name_or_path="base")
        for block in model.blocks:
            assert block._fsdp_state.sharded_state == _ShardedState.UNSHARDED
            assert block._fsdp_state._cached_shards

        # Post-reshard validate_model failure (F32 -> BF16 overflow) reshards as documented, before clearing
        # _cached_shards or writing weights.
        ovf_dir = tmp_path / "ovf_adapter"
        ovf_dir.mkdir()
        (ovf_dir / ADAPTER_CONFIG_NAME).write_bytes((fsdp_out / ADAPTER_CONFIG_NAME).read_bytes())
        ovf_arr = bad_tensors[b_key].astype(np.float32)
        ovf_arr[0, 0] = np.float32(3.4e38)
        save_file({**bad_tensors, b_key: ovf_arr}, str(ovf_dir / ADAPTER_WEIGHTS_NAME))
        with expect_error(ValueError, "overflows to non-finite"):
            load_peft(lora, spec, ovf_dir, base_model_name_or_path="base")
        for block in model.blocks:
            assert block._fsdp_state.sharded_state == _ShardedState.SHARDED
            assert block._fsdp_state._cached_shards
        assert_same_tensors(dict(dcp.canonical_parameters(lora, names=list(mutated))), mutated)

        # Re-gather via forward and verify a valid load_peft reshards and restores weights bit-for-bit.
        _forward_tokens(lora)
        for block in model.blocks:
            assert block._fsdp_state.sharded_state == _ShardedState.UNSHARDED, "precondition"
            assert block._fsdp_state._cached_shards, "precondition"

        load_peft(lora, spec, fsdp_out, base_model_name_or_path="base")
        for block in model.blocks:
            assert block._fsdp_state.sharded_state == _ShardedState.SHARDED
            assert not block._fsdp_state._cached_shards
        assert_same_tensors(dict(dcp.canonical_parameters(lora, names=list(saved))), saved)

        restored_logits = _forward_tokens(lora)
        np.testing.assert_array_equal(restored_logits, ref_logits)
        for block in model.blocks:
            block.reshard()


def test_fsdp_tp_peft_export_and_backward(fresh_device_mesh, tmp_path):
    """On a 2x2 ``("fsdp", "tp")`` mesh, column-parallel ``lora_B`` is sharded on TP (dim -2) AND FSDP (dim -1,
    halving the local rank dim). Verifies ``export_peft``, ``export_peft_from_checkpoint``, and ``load_peft`` recover
    the exact canonical rank and weights bit-for-bit, and runs a forward + backward + ``sync_gradients`` step."""
    with fresh_device_mesh((2, 2), ("fsdp", "tp"), what="PEFT FSDP x TP export and backward", require_mgd=True):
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
        saved = randomize_adapters(lora, layers, seed=303)

        live_out = export_peft(lora, spec, tmp_path / "live", base_model_name_or_path="base")
        ckpt = tmp_path / "ckpt"
        dcp.save(str(ckpt), model=lora, trainable_only=True)
        offline_out = export_peft_from_checkpoint(ckpt, spec, tmp_path / "offline", "base", TARGETS, 2.0 * FSDP_RANK)
        assert_same_adapter_dir(live_out, offline_out)

        # Replicated (unsharded) model loaded from the same generated canonical arrays exports the exact same files.
        _, rep_lora, rep_spec = _build(strategy=TPStrategy.NONE, use_fsdp=False)
        base_logits = _forward_tokens(rep_lora)
        dcp.assign_canonical(rep_lora, saved)
        rep_out = export_peft(rep_lora, rep_spec, tmp_path / "replicated", base_model_name_or_path="base")
        assert_same_adapter_dir(rep_out, live_out)
        rep_logits = _forward_tokens(rep_lora)
        assert np.all(np.isfinite(rep_logits)) and np.linalg.norm(rep_logits) > 1e-3
        adapter_delta = float(np.linalg.norm(rep_logits[0, 0] - base_logits[0, 0]) / np.linalg.norm(base_logits[0, 0]))
        assert adapter_delta > 0.1, f"premise check: adapters barely moved logits ({adapter_delta:.2%})"
        for coord in ((0, 1), (1, 0), (1, 1)):
            np.testing.assert_array_equal(rep_logits[coord], rep_logits[0, 0])

        fresh_model, fresh_lora, fresh_spec = _build()
        load_peft(fresh_lora, fresh_spec, live_out, base_model_name_or_path="base")
        assert_same_tensors(dict(dcp.canonical_parameters(fresh_lora, names=list(saved))), saved)

        # Forward (matching replicated reference) + backward + sync_gradients on load_peft-restored 2x2 FSDP x TP.
        ids = np.arange(SEQ_LEN, dtype=np.uint32).reshape(1, 1, 1, -1) % VOCAB
        logits = fresh_lora(
            ttml.autograd.Tensor.from_numpy(ids, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
            build_causal_mask(SEQ_LEN, device=True),
        )
        device = ttml.autograd.AutoContext.get_instance().get_device()
        # ColumnParallelLinear(gather_output=False, axis_name="tp") shards vocab on dim 3 across mesh axis 1 ("tp").
        logits_composer = ttnn.create_mesh_composer(device, ttnn.MeshComposerConfig([0, 3]))
        fresh_logits = logits.to_numpy(ttnn.DataType.FLOAT32, composer=logits_composer)
        assert fresh_logits.shape == (2, 1, SEQ_LEN, VOCAB) and np.all(np.isfinite(fresh_logits))
        np.testing.assert_array_equal(fresh_logits[0, 0], fresh_logits[1, 0])
        # Measured 1.82% (0.01816) on Blackhole QB2 from BF16 TP all-reduce summation order (vs >10% adapter delta);
        # 3% matches verify.py's default BF16 logit tolerance with safe headroom.
        rel_err = float(np.linalg.norm(fresh_logits[0, 0] - rep_logits[0, 0]) / np.linalg.norm(rep_logits[0, 0]))
        print(f"2x2 FSDP x TP load_peft logit rel_err={rel_err:.5f}")
        assert rel_err < 3e-2, f"FSDP x TP restored logits drifted {rel_err:.2%} from replicated reference"
        loss = ttml.ops.unary.mean(logits)
        loss.backward(False)
        ttml.sync_gradients(fresh_lora.parameters())
        assert all(block._fsdp_state.sharded_state == _ShardedState.SHARDED for block in fresh_model.blocks)
        grad_composer = ttnn.create_mesh_composer(device, ttnn.MeshComposerConfig([0, 1]))
        params = fresh_lora.parameters()
        for layer in layers:
            for name in (layer.a, layer.b):
                assert params[name].is_grad_initialized(), f"{name}: missing grad"
                grad = ttml.autograd.Tensor(params[name].get_grad(), False).to_numpy(
                    ttnn.DataType.FLOAT32, composer=grad_composer
                )
                assert np.all(np.isfinite(grad)) and np.any(grad != 0.0), f"{name}: non-finite or zero grad"
        ttml.autograd.AutoContext.get_instance().reset_graph()
