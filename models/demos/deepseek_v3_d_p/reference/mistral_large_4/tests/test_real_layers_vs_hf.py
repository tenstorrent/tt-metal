# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The oracle against HF transformers' ``mistral_large4`` modules at the real dimensions with real weights.

Runs in the environment that has transformers main, like ``test_oracle_vs_hf.py`` (see its docstring
for the command). HF's modules are built from the checkpoint's own ``config.json`` and loaded, with a
strict ``load_state_dict``, from this package's checkpoint reader, so the reader's names and shapes
are checked against HF's parameters. Inputs are seeded stand-ins for normalized activations.

One layer's attention (and at most 32 routed experts) is resident at a time.
"""

import pytest
import torch

pytest.importorskip("transformers.models.mistral_large4", reason="needs transformers main (mistral_large4)")

from transformers import AutoConfig  # noqa: E402
from transformers.cache_utils import KVSharingDict  # noqa: E402
from transformers.masking_utils import create_compression_mask  # noqa: E402
from transformers.models.mistral_large4.modeling_mistral_large4 import (  # noqa: E402
    MistralLarge4TextAttention,
    MistralLarge4TextMLP,
    MistralLarge4TextMoE,
    MistralLarge4TextRotaryEmbedding,
)

from models.demos.deepseek_v3_d_p.reference.mistral_large_4 import (  # noqa: E402
    ML4Dims,
    ml4_attention,
    ml4_dense_ffn,
    ml4_moe,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.tests.real_checkpoint import (  # noqa: E402
    REAL_LAYERS,
    causal_selection,
    checkpoint_dir,
    open_checkpoint,
    seeded_hidden,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.tests.reduced import max_relative_error  # noqa: E402

SPARSE_TOKENS = 2304  # more than index_topk (2048), so the last 256 queries drop keys
MOE_TOKENS = 8  # at most 32 routed experts are read
# float32 on both sides with the same operations. On the host these were developed on, every case
# was bit-identical to HF (error 0, identical selections); the bounds leave room for a BLAS build
# that sums in a different order. A wrong parameter misses by orders of magnitude more, which
# test_real_attention_comparison_detects_a_wrong_scale demonstrates on real weights.
ATTENTION_TOLERANCE = 2e-4
FEED_FORWARD_TOLERANCE = 2e-5
DETECTION = 1.0  # in units of the output RMS
# Selections may differ only where two scores tie to float32 rounding.
MIN_SELECTION_OVERLAP = 0.9995


@pytest.fixture(scope="module")
def checkpoint():
    return open_checkpoint()


@pytest.fixture(scope="module")
def text_config():
    config = AutoConfig.from_pretrained(checkpoint_dir()).text_config
    config._attn_implementation = "eager"
    return config


@pytest.fixture(scope="module")
def position_embeddings(checkpoint, text_config):
    rotary = MistralLarge4TextRotaryEmbedding(text_config)
    with torch.no_grad():
        rotary.alpha.copy_(checkpoint.lerope_alpha())
        return rotary(torch.zeros(1), torch.arange(SPARSE_TOKENS)[None])


def test_dims_match_hf_parsed_checkpoint_config(checkpoint, text_config):
    assert ML4Dims.from_text_config(text_config.to_dict()) == checkpoint.dims


def _hf_attention(text_config, checkpoint, layer, hidden, position_embeddings, shared_kv_states, prev_topk=None):
    module = MistralLarge4TextAttention(text_config, layer).eval()
    module.load_state_dict(checkpoint.attention(layer), strict=True)
    with torch.no_grad():
        output, _, topk = module(
            hidden_states=hidden,
            position_embeddings=position_embeddings,
            attention_mask=create_compression_mask(config=text_config, inputs_embeds=hidden, attention_mask=None),
            shared_kv_states=shared_kv_states,
            position_ids=torch.arange(hidden.shape[1])[None],
            prev_topk_indices=prev_topk,
        )
    return output, topk.to(torch.int64)


def _selection_overlap(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Fraction of HF's selected (query, key) pairs the oracle also selected."""
    tokens = actual.shape[1]
    selected = torch.zeros(2, tokens, tokens + 1, dtype=torch.bool)
    for side, topk in enumerate((actual[0], expected[0])):
        selected[side].scatter_(1, torch.where(topk >= 0, topk, tokens), True)
    selected = selected[:, :, :tokens]
    return ((selected[0] & selected[1]).sum() / selected[1].sum()).item()


@pytest.mark.timeout(900)
@pytest.mark.parametrize("layer", REAL_LAYERS)
def test_real_attention_matches_hf(checkpoint, text_config, position_embeddings, layer):
    dims = checkpoint.dims
    alpha = checkpoint.lerope_alpha()
    hidden = seeded_hidden(dims.hidden_size, SPARSE_TOKENS, seed=layer)
    reused = None if dims.runs_indexer[layer] else causal_selection(SPARSE_TOKENS, dims.index_topk, seed=layer)
    shared_kv_states = KVSharingDict()
    shared = None
    if dims.shares_kv(layer):
        # Both sides produce the source layer's latent from the same seeded input.
        source = dims.kv_source_layers[layer]
        source_hidden = seeded_hidden(dims.hidden_size, SPARSE_TOKENS, seed=source)
        _hf_attention(text_config, checkpoint, source, source_hidden, position_embeddings, shared_kv_states)
        shared = ml4_attention(dims, source, checkpoint.attention(source), source_hidden, lerope_alpha=alpha).state.kv
        (hf_pass, hf_rot) = shared_kv_states["nope"]
        assert max_relative_error(shared.k_pass, hf_pass[0, 0]) < FEED_FORWARD_TOLERANCE
        assert shared.k_rot.shape[-1] == hf_rot.shape[-1] == 0

    hf_output, hf_topk = _hf_attention(
        text_config, checkpoint, layer, hidden, position_embeddings, shared_kv_states, prev_topk=reused
    )
    result = ml4_attention(
        dims, layer, checkpoint.attention(layer), hidden, lerope_alpha=alpha, shared_kv=shared, prev_topk=reused
    )
    overlap = _selection_overlap(result.topk, hf_topk)
    error = max_relative_error(result.output, hf_output)
    print(f"layer {layer}: attention max relative error {error:.2e}, selection overlap {overlap:.6f}")
    assert overlap >= MIN_SELECTION_OVERLAP
    assert error < ATTENTION_TOLERANCE


@pytest.mark.timeout(900)
def test_real_attention_comparison_detects_a_wrong_scale(checkpoint, text_config, position_embeddings):
    """Negative control on real weights: a 10% SSMax bias error, or a shifted LeRoPE alpha, in the oracle
    alone misses HF by more than the output's RMS, and a wrong indexer SSMax changes the selection."""
    dims = checkpoint.dims
    layer = 1
    alpha = checkpoint.lerope_alpha()
    hidden = seeded_hidden(dims.hidden_size, SPARSE_TOKENS, seed=layer)
    weights = checkpoint.attention(layer)
    hf_output, hf_topk = _hf_attention(text_config, checkpoint, layer, hidden, position_embeddings, KVSharingDict())

    def oracle(changed: dict, lerope_alpha=alpha):
        return ml4_attention(dims, layer, {**weights, **changed}, hidden, lerope_alpha=lerope_alpha)

    wrong_bias = oracle({"softmax_scaling.bias": weights["softmax_scaling.bias"] * 1.1})
    assert max_relative_error(wrong_bias.output, hf_output) > DETECTION
    wrong_alpha = oracle({}, lerope_alpha=alpha + 0.1)
    assert max_relative_error(wrong_alpha.output, hf_output) > DETECTION
    wrong_indexer = oracle({"indexer.softmax_scaling.scale": weights["indexer.softmax_scaling.scale"] + 0.2})
    assert _selection_overlap(wrong_indexer.topk, hf_topk) < MIN_SELECTION_OVERLAP


def test_real_dense_ffn_matches_hf(checkpoint, text_config):
    dims = checkpoint.dims
    weights = checkpoint.dense_ffn(0)
    module = MistralLarge4TextMLP(text_config).eval()
    module.load_state_dict({f"{name}.weight": tensor for name, tensor in weights.items()}, strict=True)
    hidden = seeded_hidden(dims.hidden_size, 64, seed=0)
    with torch.no_grad():
        hf_output = module(hidden)
    error = max_relative_error(ml4_dense_ffn(weights, hidden), hf_output)
    print(f"layer 0: dense FFN max relative error {error:.2e}")
    assert error < FEED_FORWARD_TOLERANCE


@pytest.mark.timeout(1200)
def test_real_moe_matches_hf(checkpoint, text_config):
    """Layer 1's MoE on 8 tokens: same experts, same output. HF's stacked expert tensors are allocated
    uninitialized and only the experts the tokens select are filled, so memory stays near 15 GB."""
    dims = checkpoint.dims
    layer = 1
    weights = checkpoint.moe(layer)
    hidden = seeded_hidden(dims.hidden_size, MOE_TOKENS, seed=layer)
    module = MistralLarge4TextMoE(text_config).eval()
    intermediate = dims.moe_intermediate_size
    with torch.no_grad():
        module.gate.weight.copy_(weights["gate_weights"]["weight"])
        for name, tensor in weights["shared_expert_weights"].items():
            getattr(module.shared_experts, name).weight.copy_(tensor)
        _, _, hf_experts = module.gate(hidden)
        selected = sorted(hf_experts.unique().tolist())
        for expert in selected:
            expert_weights = weights["routed_expert_weights"][expert]
            module.experts.gate_up_proj[expert, :intermediate].copy_(expert_weights["gate_proj"])
            module.experts.gate_up_proj[expert, intermediate:].copy_(expert_weights["up_proj"])
            module.experts.down_proj[expert].copy_(expert_weights["down_proj"])
        hf_output = module(hidden)
    output = ml4_moe(dims, weights, hidden)
    error = max_relative_error(output, hf_output)
    print(f"layer {layer}: MoE max relative error {error:.2e}, {len(selected)} experts selected")
    assert len(selected) > dims.num_experts_per_tok, "every token chose the same experts; routing is not exercised"
    assert error < FEED_FORWARD_TOLERANCE
