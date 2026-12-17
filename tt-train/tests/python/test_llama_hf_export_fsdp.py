# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""An FSDP-sharded Llama exports the files it was loaded from, live and from its dcp checkpoint.

Its own module, since ``fsdp_mesh`` and ``tp_mesh`` are both module-scoped fixtures with different axis names.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
import ttnn
from llama_safetensors_helpers import (
    SEQ_LEN,
    VOCAB,
    assert_same_tensors,
    coverage_config,
    hf_tensors,
    read_safetensors_dir,
    store_as,
    write_hf_checkpoint,
)
from ttml.common.utils import build_causal_mask
from ttml.formats import hf
from ttml.fsdp import _ShardedState
from ttml.models import WeightTyingType
from ttml.models.llama import Llama, load_from_safetensors

pytestmark = pytest.mark.requires_device


def test_fsdp_fp32_gathered_model_refuses_until_resharded_then_exports_fp32(fsdp_mesh, tmp_path, expect_error):
    """Under reshard_after_forward=False, a forward pass leaves FSDP modules holding BF16 gathered views while FP32
    master shards sit in _cached_shards. hf.export is a pure read and refuses until the caller reshards collectively,
    then exports FP32 without downcasting."""
    source = tmp_path / "source"
    source.mkdir()
    hf_expected = write_hf_checkpoint(source, hf_tensors(dtype=np.float32))
    model = Llama(coverage_config())
    store_as(model, ttnn.DataType.FLOAT32)
    load_from_safetensors(model, source)
    for block in model.blocks:
        ttml.fsdp.fully_shard(block, reshard_after_forward=False)

    ids = np.arange(SEQ_LEN, dtype=np.uint32).reshape(1, 1, 1, -1) % VOCAB
    model(
        ttml.autograd.Tensor.from_numpy(ids, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        build_causal_mask(SEQ_LEN, device=True),
    )
    ttml.autograd.AutoContext.get_instance().reset_graph()
    assert model.blocks[0]._fsdp_state.sharded_state == _ShardedState.UNSHARDED, "precondition"

    with expect_error(dcp.CheckpointError, "reshard"):
        hf.export(model, tmp_path / "export")
    assert model.blocks[0]._fsdp_state.sharded_state == _ShardedState.UNSHARDED
    assert not (tmp_path / "export").exists()

    for block in model.blocks:
        block.reshard()
    assert model.blocks[0]._fsdp_state.sharded_state == _ShardedState.SHARDED

    export = hf.export(model, tmp_path / "export")
    assert_same_tensors(read_safetensors_dir(export), hf_expected)

    dcp.save(str(tmp_path / "ckpt"), model=model)
    offline = hf.export_from_checkpoint(tmp_path / "ckpt", (Llama, model.config), tmp_path / "offline")
    assert_same_tensors(read_safetensors_dir(offline), hf_expected)


def test_fsdp_bf16_model_and_checkpoint_export_bit_for_bit(fsdp_mesh, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    hf_expected = write_hf_checkpoint(source, hf_tensors(dtype=ml_dtypes.bfloat16))
    model = Llama(coverage_config())
    load_from_safetensors(model, source)
    ttml.fsdp.fully_shard(model)
    assert model._fsdp_state.sharded_state == _ShardedState.SHARDED

    assert_same_tensors(read_safetensors_dir(hf.export(model, tmp_path / "export")), hf_expected)

    dcp.save(str(tmp_path / "ckpt"), model=model)
    offline = hf.export_from_checkpoint(tmp_path / "ckpt", (Llama, model.config), tmp_path / "offline")
    assert_same_tensors(read_safetensors_dir(offline), hf_expected)


@pytest.mark.parametrize(
    ("tying", "np_dtype", "ttnn_dtype"),
    [
        (WeightTyingType.Disabled, ml_dtypes.bfloat16, ttnn.DataType.BFLOAT16),
        (WeightTyingType.Enabled, ml_dtypes.bfloat16, ttnn.DataType.BFLOAT16),
        (WeightTyingType.Disabled, np.float32, ttnn.DataType.FLOAT32),
    ],
    ids=["untied_bf16", "tied_bf16", "untied_f32"],
)
def test_fsdp_load_reshards_gathered_model_clears_cache_and_preserves_state_on_error(
    fsdp_mesh, tmp_path, expect_error, tying, np_dtype, ttnn_dtype
):
    """hf.load leaves a gathered FSDP model untouched on checkpoint errors, and on a valid load reshards it,
    clears stale _cached_shards, and installs weights that survive a subsequent forward + reshard (covering untied
    BF16, root-sharded tied BF16, and FP32 master-shard storage)."""
    tied = tying == WeightTyingType.Enabled
    source_a = tmp_path / "source_a"
    source_b = tmp_path / "source_b"
    source_a.mkdir()
    source_b.mkdir()
    write_hf_checkpoint(source_a, hf_tensors(dtype=np_dtype, tied=tied, seed=1))
    hf_b = write_hf_checkpoint(source_b, hf_tensors(dtype=np_dtype, tied=tied, seed=2))

    model = Llama(coverage_config(weight_tying=tying))
    store_as(model, ttnn_dtype)
    load_from_safetensors(model, source_a)
    for block in model.blocks:
        ttml.fsdp.fully_shard(block, reshard_after_forward=False)
    ttml.fsdp.fully_shard(model, reshard_after_forward=False)
    sharded_modules = (*model.blocks, model)

    ids = np.arange(SEQ_LEN, dtype=np.uint32).reshape(1, 1, 1, -1) % VOCAB
    mask = build_causal_mask(SEQ_LEN, device=True)
    model(ttml.autograd.Tensor.from_numpy(ids, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32), mask)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    for mod in sharded_modules:
        assert mod._fsdp_state.sharded_state == _ShardedState.UNSHARDED, "precondition"
        assert mod._fsdp_state._cached_shards, "precondition: gathered module should hold cached shards"

    # A failing load must not reshard the gathered FSDP modules or clear their cached shards.
    with expect_error(FileNotFoundError, "does not exist"):
        load_from_safetensors(model, tmp_path / "missing")
    for mod in sharded_modules:
        assert mod._fsdp_state.sharded_state == _ShardedState.UNSHARDED
        assert mod._fsdp_state._cached_shards

    # Loading into the gathered FSDP model reshards it and clears stale _cached_shards.
    load_from_safetensors(model, source_b)
    for mod in sharded_modules:
        assert mod._fsdp_state.sharded_state == _ShardedState.SHARDED
        assert not mod._fsdp_state._cached_shards

    # Confirm the newly loaded sharded weights survive a subsequent forward + reshard + export cycle.
    model(ttml.autograd.Tensor.from_numpy(ids, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32), mask)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    for mod in sharded_modules:
        mod.reshard()
    assert_same_tensors(read_safetensors_dir(hf.export(model, tmp_path / "export")), hf_b)
