# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""FSDP coverage for the shared ``ttml.formats.hf.load`` loader.

Its own module because ``fsdp_mesh`` is a module-scoped ``[1, 2]`` mesh fixture.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttml
import ttnn
from bf16_ulp import assert_within_bf16_ulp
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.common.utils import build_causal_mask
from ttml.formats import hf
from ttml.fsdp import _ShardedState
from ttml.models.qwen3 import Qwen3, load_from_safetensors

from hf_io_test_helpers import (
    QWEN3_LOGITS_MAX_ULP as LOGITS_MAX_ULP,
    QWEN3_LOGITS_P99_ULP as LOGITS_P99_ULP,
    QWEN3_SEQ as SEQ,
    QWEN3_VOCAB as VOCAB,
    hf_qwen3,
    ttml_qwen3_config as ttml_config,
)

pytestmark = pytest.mark.requires_device


def test_load_hf_reshards_gathered_fsdp_and_clears_cached_shards(fsdp_mesh, tmp_path):
    """Loading through ``hf.load`` into an FSDP model after a ``reshard_after_forward=False`` forward reshards,
    clears ``_cached_shards``, reproduces the checkpoint bit-for-bit on export, and matches HF forward logits."""
    source = tmp_path / "source"
    ids, expected = hf_qwen3(source, tied=False)
    model = Qwen3(ttml_config(tied=False))
    for block in model.blocks:
        ttml.fsdp.fully_shard(block, reshard_after_forward=False)

    prompt = ttml.autograd.Tensor.from_numpy(
        ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
    )
    mask = build_causal_mask(SEQ, device=True)
    model(prompt, mask)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    assert all(b._fsdp_state.sharded_state == _ShardedState.UNSHARDED for b in model.blocks), "precondition"
    assert all(b._fsdp_state._cached_shards for b in model.blocks), "precondition: unshard populates _cached_shards"

    result = load_from_safetensors(model, source, model.config)
    assert result.left_at_init == () and result.unused == ()
    for block in model.blocks:
        assert block._fsdp_state.sharded_state == _ShardedState.SHARDED
        assert not block._fsdp_state._cached_shards

    export = hf.export(model, tmp_path / "export", hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(export), read_safetensors_dir(source))

    # Post-load FSDP forward pass must agree across devices and match HF float32 reference logits.
    model.eval()
    logits = model(prompt, mask)
    device = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttnn.create_mesh_composer(device, ttnn.MeshComposerConfig([0, 1]))
    per_device = logits.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    np.testing.assert_array_equal(per_device[0, 0], per_device[0, 1])
    got = per_device[0, 0].reshape(SEQ, -1)[:, :VOCAB]
    assert_within_bf16_ulp(
        got,
        expected,
        "logits vs HF (FSDP)",
        LOGITS_MAX_ULP,
        LOGITS_P99_ULP,
        p99_floor_binades=0,
    )
