# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The C++ tensor-parallel Llama must be callable from Python.

``DistributedLlama`` only overrides ``operator()(tensor, optional<mask>)``. Without its own ``__call__`` binding,
``model(x, mask)`` fell through to ``ModuleBase.__call__(tensor, other)`` and raised
"Not implemented", and ``model(x, None)`` matched no overload at all.
"""

import re

import numpy as np
import pytest
import ttml
import ttnn
from ttml.common.utils import build_causal_mask
from tp_block import assert_identical_across_devices

pytestmark = pytest.mark.requires_device

# At TP=2 every shard stays tile-aligned: one 32-wide head and KV group per device,
# and 32 vocab columns of the LM head.
HIDDEN = VOCAB = 64
SEQ = 32

# Parameters the model's modules build replicated across tp: the embedding and the norms. Each must hold one value on
# every device.
REPLICATED = re.compile(r"/(tok_emb|ln\w*|\w*_norm)/")


def _llama():
    cfg = ttml.models.llama.CppLlamaConfig()
    cfg.num_heads = 2
    cfg.num_groups = 2
    cfg.embedding_dim = HIDDEN
    cfg.num_blocks = 1
    cfg.vocab_size = VOCAB
    cfg.max_sequence_length = SEQ
    return ttml.models.distributed.llama.create_llama_model(cfg)


def test_mask_none_matches_dense_causal_mask(tp_mesh):
    model = _llama()
    model.eval()
    tokens = np.random.RandomState(0).randint(0, VOCAB, size=(1, 1, 1, SEQ)).astype(np.uint32)
    x = ttml.autograd.Tensor.from_numpy(tokens, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    # The LM head output stays vocab-sharded; concatenating the shards gives the full logits.
    device = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 3)

    try:
        dense = model(x, build_causal_mask(SEQ, device=True)).to_numpy(composer=composer)
        causal = model(x, None).to_numpy(composer=composer)
    finally:
        # Also on failure, so the graph's device tensors don't outlive this test.
        ttml.autograd.AutoContext.get_instance().reset_graph()

    assert dense.shape == causal.shape == (1, 1, SEQ, VOCAB)
    pcc = np.corrcoef(dense.ravel(), causal.ravel())[0, 1]
    assert pcc > 0.999, f"PCC {pcc}"


def test_replicated_parameters_hold_one_value_on_every_device(tp_mesh):
    tp_axis = ttml.mesh().axis_index("tp")
    checked = []
    for name, param in _llama().parameters().items():
        if REPLICATED.search(name):
            assert ttml.sharding.shard_dim(param, tp_axis) is None, f"{name} is sharded across tp"
            assert_identical_across_devices(param.get_value(ttml.autograd.PreferredPrecision.NATIVE), name)
            checked.append(name)
    assert any("/tok_emb/" in name for name in checked), checked
