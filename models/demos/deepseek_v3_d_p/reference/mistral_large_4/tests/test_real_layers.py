# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Real-weight smoke of the oracle on the covered layer kinds (host only; one layer resident at a time).

Agreement with HF on real weights is owned by ``test_real_layers_vs_hf.py``. Inputs here are seeded
stand-ins, not real activations: the tests establish that each real layer loads, runs finite and
deterministic, selects a valid sparse key set at more than ``index_topk`` tokens, and that chunked
prefill reproduces single-shot. They do not establish accuracy.
"""

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.mistral_large_4 import KVLatent, ml4_attention, ml4_decoder_layer
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.tests.real_checkpoint import (
    REAL_LAYERS,
    causal_selection,
    open_checkpoint,
    seeded_hidden,
    source_latent,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.tests.reduced import max_relative_error, same_selection

SPARSE_TOKENS = 2304  # more than index_topk (2048), so the last 256 queries drop keys
LAYER_TOKENS = 8  # a MoE layer reads only the experts these tokens select (at most 32 of 128)


@pytest.fixture(scope="module")
def checkpoint():
    return open_checkpoint()


@pytest.fixture(scope="module")
def lerope_alpha(checkpoint):
    return checkpoint.lerope_alpha()


@pytest.mark.timeout(600)
@pytest.mark.parametrize("layer", REAL_LAYERS)
def test_real_attention_sparse_and_chunked(checkpoint, lerope_alpha, layer):
    dims = checkpoint.dims
    weights = checkpoint.attention(layer)
    hidden = seeded_hidden(dims.hidden_size, SPARSE_TOKENS, seed=layer)
    shared = source_latent(checkpoint, layer, lerope_alpha, SPARSE_TOKENS)
    reused = None if dims.runs_indexer[layer] else causal_selection(SPARSE_TOKENS, dims.index_topk, seed=layer)
    single = ml4_attention(dims, layer, weights, hidden, lerope_alpha=lerope_alpha, shared_kv=shared, prev_topk=reused)

    assert single.output.shape == (1, SPARSE_TOKENS, dims.hidden_size) and torch.isfinite(single.output).all()
    topk = single.topk[0]
    valid = topk >= 0
    assert torch.equal(valid.sum(-1), torch.arange(1, SPARSE_TOKENS + 1).clamp(max=dims.index_topk))
    assert (topk <= torch.arange(SPARSE_TOKENS)[:, None]).all()
    last = topk[-1].sort().values
    assert (last[1:] != last[:-1]).all(), "a query selected the same key twice"
    if dims.shares_kv(layer):
        assert single.state.kv is None
    else:
        assert single.state.kv.k_pass.shape == (SPARSE_TOKENS, dims.kv_lora_rank)
        assert single.state.kv.k_rot.shape == (SPARSE_TOKENS, dims.rope_dim(layer))
        assert torch.isfinite(single.state.kv.k_pass).all() and torch.isfinite(single.state.kv.k_rot).all()

    # Chunked at a boundary past index_topk, in float32: selections may differ only where scores tie
    # to rounding, so compare the outputs and report the selection overlap.
    split = 2176
    first = ml4_attention(
        dims,
        layer,
        weights,
        hidden[:, :split],
        lerope_alpha=lerope_alpha,
        shared_kv=None if shared is None else KVLatent(shared.k_pass[:split], shared.k_rot[:split]),
        prev_topk=None if reused is None else reused[:, :split],
    )
    second = ml4_attention(
        dims,
        layer,
        weights,
        hidden[:, split:],
        lerope_alpha=lerope_alpha,
        start_pos=split,
        state=first.state,
        shared_kv=shared,
        prev_topk=None if reused is None else reused[:, split:],
    )
    chunked = torch.cat([first.output, second.output], dim=1)
    error = max_relative_error(chunked, single.output)
    exact_selection = same_selection(torch.cat([first.topk, second.topk], dim=1), single.topk)
    print(f"layer {layer}: chunked vs single-shot max relative error {error:.2e}, same selection {exact_selection}")
    # Measured 0 (bit-identical, same selection) on all covered layers on the development host; the
    # bound leaves room for a BLAS build that sums in a different order.
    assert error < 1e-3


@pytest.mark.timeout(900)
@pytest.mark.parametrize("layer", REAL_LAYERS)
def test_real_decoder_layer_is_finite_and_deterministic(checkpoint, lerope_alpha, layer):
    dims = checkpoint.dims
    weights = checkpoint.layer(layer)
    hidden = seeded_hidden(dims.hidden_size, LAYER_TOKENS, seed=100 + layer)
    if layer == 0:
        # Layer 0's real input: token embeddings.
        hidden = checkpoint.embedding(torch.arange(1000, 1000 + LAYER_TOKENS)[None])
    shared = source_latent(checkpoint, layer, lerope_alpha, LAYER_TOKENS)
    reused = None if dims.runs_indexer[layer] else causal_selection(LAYER_TOKENS, dims.index_topk, seed=layer)

    def run():
        return ml4_decoder_layer(
            dims, layer, weights, hidden, lerope_alpha=lerope_alpha, shared_kv=shared, prev_topk=reused
        )

    first, second = run(), run()
    assert first.output.shape == hidden.shape and torch.isfinite(first.output).all()
    assert torch.equal(first.output, second.output)
    update = first.output - hidden
    print(f"layer {layer}: input RMS {hidden.pow(2).mean().sqrt():.3e}, update RMS {update.pow(2).mean().sqrt():.3e}")
    assert update.abs().max() > 0
