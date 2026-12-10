# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""FSDP coverage for the shared ``ttml.models.hf_layout.load_hf`` loader.

Its own module because ``fsdp_mesh`` is a module-scoped ``[1, 2]`` mesh fixture.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttml
import ttnn
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.common.utils import build_causal_mask
from ttml.fsdp import _ShardedState
from ttml.models.qwen3 import Qwen3, export_hf_model, load_from_safetensors

from test_qwen3_hf_io import SEQ, VOCAB, hf_qwen3, ttml_config

pytestmark = pytest.mark.requires_device


def test_load_hf_reshards_gathered_fsdp_and_clears_cached_shards(fsdp_mesh, tmp_path):
    """Loading through ``load_hf`` into an FSDP model after a ``reshard_after_forward=False`` forward reshards,
    clears ``_cached_shards``, and reproduces the checkpoint bit-for-bit on export."""
    source = tmp_path / "source"
    hf_qwen3(source, tied=False)
    model = Qwen3(ttml_config(tied=False))
    for block in model.blocks:
        ttml.fsdp.fully_shard(block, reshard_after_forward=False)

    ids = np.arange(SEQ, dtype=np.uint32).reshape(1, 1, 1, -1) % VOCAB
    model(
        ttml.autograd.Tensor.from_numpy(ids, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        build_causal_mask(SEQ, device=True),
    )
    ttml.autograd.AutoContext.get_instance().reset_graph()
    assert model.blocks[0]._fsdp_state.sharded_state == _ShardedState.UNSHARDED, "precondition"

    result = load_from_safetensors(model, source, model.config)
    assert result.left_at_init == () and result.unused == ()
    assert model.blocks[0]._fsdp_state.sharded_state == _ShardedState.SHARDED
    assert not model.blocks[0]._fsdp_state._cached_shards

    export = export_hf_model(model, model.config, tmp_path / "export", hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(export), read_safetensors_dir(source))
