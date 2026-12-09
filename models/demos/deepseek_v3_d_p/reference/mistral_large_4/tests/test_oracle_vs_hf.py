# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The oracle against HF transformers' own ``mistral_large4`` modules on a reduced random model.

These tests need a transformers build that has ``mistral_large4`` (main; the repo's pinned release
does not), so they run in a separate environment, from the repository root:

    PYTHONPATH=$PWD <venv>/bin/python -m pytest --noconftest -c /dev/null -p no:cacheprovider \
        models/demos/deepseek_v3_d_p/reference/mistral_large_4/tests/test_oracle_vs_hf.py

Under the repo's own environment the module is skipped; a skip is not evidence.

Each oracle block is fed HF's own input to that block, so a difference is attributed to the block
and a discrete top-k difference cannot cascade. The whole-stack test then runs free.
"""

from dataclasses import dataclass, field

import pytest
import torch

pytest.importorskip("transformers.models.mistral_large4", reason="needs transformers main (mistral_large4)")

from transformers.models.mistral_large4.configuration_mistral_large4 import (  # noqa: E402
    MistralLarge4Config,
    MistralLarge4TextConfig,
)
from transformers.models.mistral_large4.modeling_mistral_large4 import (  # noqa: E402
    MistralLarge4ForConditionalGeneration,
    MistralLarge4TextModel,
    MistralLarge4TextRotaryEmbedding,
)

from models.demos.deepseek_v3_d_p.reference.mistral_large_4 import (  # noqa: E402
    KVLatent,
    ML4Dims,
    ml4_attention,
    ml4_decoder_layer,
    ml4_dense_ffn,
    ml4_final_logits,
    ml4_layer_streamed_forward,
    ml4_moe,
    ml4_route,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.attention import (  # noqa: E402
    rope_cos_sin,
    rope_frequencies,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import NATIVE_TO_HF_ATTENTION  # noqa: E402
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.tests.reduced import (  # noqa: E402
    KV_SHARING_LAYER,
    KV_SOURCE_LAYER,
    NUM_LAYERS,
    max_relative_error,
    reduced_dims,
    reduced_text_config,
    same_selection,
)

SEQ_LEN = 48
# "dense": every causal key is selected, so the test isolates the attention arithmetic.
# "sparse": 8 of up to 48 keys, so the indexer's selection decides the output.
INDEX_TOPK = {"dense": 128, "sparse": 8}
# Both sides compute in float32 with the same operations; they differ by summation order only.
# Measured worst block over all layers and both modes: 9.2e-7 (attention), 3.8e-7 (feed-forward);
# the free-running eight-layer stack: 7.4e-6. The bound is about 5x the measured worst case.
TOLERANCE = 5e-6
# A deliberately wrong parameter must miss by far more than rounding to count as detected.
DETECTION = 100 * TOLERANCE


@dataclass
class HFRun:
    dims: ML4Dims
    model: MistralLarge4TextModel
    alpha: torch.Tensor
    layer_inputs: list = field(default_factory=list)
    layer_outputs: list = field(default_factory=list)
    attention_inputs: list = field(default_factory=list)
    attention_outputs: list = field(default_factory=list)
    topk: list = field(default_factory=list)
    mlp_inputs: list = field(default_factory=list)
    mlp_outputs: list = field(default_factory=list)
    cache: object = None

    def weights(self, layer: int) -> dict:
        """HF's parameters of one layer in the layout ``ML4Checkpoint.layer`` returns."""
        state = self.model.layers[layer].state_dict()
        weights = {
            "input_layernorm": state["input_layernorm.weight"],
            "post_attention_layernorm": state["post_attention_layernorm.weight"],
            "attention": {
                name[len("self_attn.") :]: tensor for name, tensor in state.items() if name.startswith("self_attn.")
            },
        }
        if self.dims.is_moe[layer]:
            intermediate = self.dims.moe_intermediate_size
            gate_up, down = state["mlp.experts.gate_up_proj"], state["mlp.experts.down_proj"]
            weights["moe"] = {
                "gate_weights": {"weight": state["mlp.gate.weight"]},
                "routed_expert_weights": [
                    {
                        "gate_proj": gate_up[expert, :intermediate],
                        "up_proj": gate_up[expert, intermediate:],
                        "down_proj": down[expert],
                    }
                    for expert in range(self.dims.n_routed_experts)
                ],
                "shared_expert_weights": _ffn_weights(state, "mlp.shared_experts."),
            }
        else:
            weights["ffn"] = _ffn_weights(state, "mlp.")
        return weights


def _ffn_weights(state: dict, prefix: str) -> dict:
    return {name: state[f"{prefix}{name}.weight"] for name in ("gate_proj", "up_proj", "down_proj")}


def _randomize_identity_initialized(model: torch.nn.Module, seed: int) -> None:
    """Give every parameter HF initializes to an identity (norm gains, SSMax, LeRoPE alpha) a random value."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("softmax_scaling.scale"):
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
            elif name.endswith("softmax_scaling.bias"):
                parameter.copy_(1 + torch.randn(parameter.shape, generator=generator) * 0.1)
            elif name.endswith("rotary_emb.alpha"):
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.3)
            elif parameter.ndim == 1 and name.endswith("norm.weight"):
                parameter.copy_(1 + torch.randn(parameter.shape, generator=generator) * 0.1)
            elif parameter.ndim == 1 and name.endswith("norm.bias"):
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)


@pytest.fixture(scope="module", params=list(INDEX_TOPK))
def hf_run(request) -> HFRun:
    index_topk = INDEX_TOPK[request.param]
    torch.manual_seed(1234)
    config = MistralLarge4TextConfig(**reduced_text_config(index_topk))
    model = MistralLarge4TextModel(config).eval()
    _randomize_identity_initialized(model, seed=5678)
    run = HFRun(dims=reduced_dims(index_topk), model=model, alpha=model.rotary_emb.alpha.detach().clone())

    def on_attention(module, args, kwargs, output):
        run.attention_inputs.append(kwargs["hidden_states"])
        run.attention_outputs.append(output[0])
        run.topk.append(output[2])

    def on_mlp(module, args, output):
        run.mlp_inputs.append(args[0])
        run.mlp_outputs.append(output)

    def on_layer(module, args, kwargs, output):
        run.layer_inputs.append(args[0])
        run.layer_outputs.append(output[0])

    for layer in model.layers:
        layer.register_forward_hook(on_layer, with_kwargs=True)
        layer.self_attn.register_forward_hook(on_attention, with_kwargs=True)
        layer.mlp.register_forward_hook(on_mlp)
    input_ids = torch.randint(0, config.vocab_size, (1, SEQ_LEN), generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        run.cache = model(input_ids=input_ids, use_cache=True).cache
    assert len(run.layer_outputs) == NUM_LAYERS
    return run


def _oracle_attention(run: HFRun, layer: int, *, weights=None, alpha=None, shared_kv=None):
    """The oracle's attention on HF's input to layer ``layer``, with HF's top-k where the layer reuses one."""
    dims = run.dims
    if dims.shares_kv(layer) and shared_kv is None:
        shared_kv = _oracle_attention(run, dims.kv_source_layers[layer]).state.kv
    return ml4_attention(
        dims,
        layer,
        run.weights(layer)["attention"] if weights is None else weights,
        run.attention_inputs[layer],
        lerope_alpha=run.alpha if alpha is None else alpha,
        shared_kv=shared_kv,
        prev_topk=None if dims.runs_indexer[layer] else run.topk[layer].to(torch.int64),
    )


def test_dims_match_hf_config(hf_run):
    """The dims the oracle derives from a config dict equal those of HF's own resolved config object."""
    assert ML4Dims.from_text_config(hf_run.model.config.to_dict()) == hf_run.dims
    assert hf_run.model.config.kv_sharing_modes[KV_SOURCE_LAYER] == "store"
    assert hf_run.model.config.kv_sharing_modes[KV_SHARING_LAYER] == "reuse_but_indexer"


def test_checkpoint_attention_names_are_hf_parameter_names(hf_run):
    """The reader's name table produces exactly HF's attention parameter names."""
    hf_names = {name for name, _ in hf_run.model.layers[0].self_attn.named_parameters()}
    assert set(NATIVE_TO_HF_ATTENTION.values()) == hf_names


def test_rope_tables_match_hf_at_model_dimensions():
    """LeRoPE/YaRN cos and sin equal HF's bit for bit at the real model's parameters, up to position 2^20."""
    config = MistralLarge4TextConfig()  # the defaults are the released model
    rotary = MistralLarge4TextRotaryEmbedding(config)
    alpha = torch.randn(config.qk_rope_head_dim // 2, generator=torch.Generator().manual_seed(0)) * 0.5
    with torch.no_grad():
        rotary.alpha.copy_(alpha)
    dims = ML4Dims.from_text_config(config.to_dict())
    positions = torch.cat([torch.arange(0, 4096), torch.arange(2**20 - 4096, 2**20)])
    with torch.no_grad():
        hf_cos, hf_sin = rotary(torch.zeros(1, dtype=torch.float32), positions[None])
    cos, sin = rope_cos_sin(rope_frequencies(dims, alpha), positions, torch.float32)
    pairs = config.qk_rope_head_dim // 2
    assert torch.equal(cos, hf_cos[0, :, :pairs]) and torch.equal(sin, hf_sin[0, :, :pairs])
    assert hf_cos.shape[-1] == 2 * pairs and torch.equal(hf_cos[0, :, pairs:], hf_cos[0, :, :pairs])

    # A float64 activation gets the same float32-rounded tables from HF, cast; so must the oracle.
    # Near 2^20 a float64 angle would differ from these by up to 0.03 in cos and sin.
    with torch.no_grad():
        hf_cos64, hf_sin64 = rotary(torch.zeros(1, dtype=torch.float64), positions[None])
    cos64, sin64 = rope_cos_sin(rope_frequencies(dims, alpha), positions, torch.float64)
    assert cos64.dtype == hf_cos64.dtype == torch.float64
    assert torch.equal(cos64, hf_cos64[0, :, :pairs]) and torch.equal(sin64, hf_sin64[0, :, :pairs])


@pytest.mark.parametrize("layer", range(NUM_LAYERS))
def test_attention_matches_hf(hf_run, layer):
    """Attention output, selected keys, latent KV and indexer keys of every layer kind equal HF's."""
    dims = hf_run.dims
    result = _oracle_attention(hf_run, layer)
    assert same_selection(result.topk, hf_run.topk[layer])
    assert max_relative_error(result.output, hf_run.attention_outputs[layer]) < TOLERANCE
    hf_cache = hf_run.cache.layers[layer]
    if dims.shares_kv(layer):
        assert result.state.kv is None
    else:
        assert max_relative_error(result.state.kv.k_pass, hf_cache.keys[0, 0]) < TOLERANCE
        assert result.state.kv.k_rot.shape == (SEQ_LEN, dims.rope_dim(layer))
        if dims.rope_dim(layer):
            assert max_relative_error(result.state.kv.k_rot, hf_cache.values[0, 0]) < TOLERANCE
    if dims.runs_indexer[layer]:
        (hf_index_keys,) = hf_cache.compressed_states.values()
        assert max_relative_error(result.state.index_keys, hf_index_keys[0]) < TOLERANCE
    else:
        assert result.state.index_keys is None


@pytest.mark.parametrize(
    "parameter",
    ["softmax_scaling.scale", "softmax_scaling.bias", "kv_a_layernorm.weight", "lerope_alpha"],
)
def test_attention_comparison_detects_a_wrong_scale(hf_run, parameter):
    """Negative control: a 10% error in one scale-like parameter of a RoPE layer fails the comparison."""
    layer = 1
    weights = dict(hf_run.weights(layer)["attention"])
    alpha = hf_run.alpha
    if parameter == "lerope_alpha":
        alpha = alpha + 0.1
    elif parameter == "softmax_scaling.scale":
        weights[parameter] = weights[parameter] + 0.1
    else:
        weights[parameter] = weights[parameter] * 1.1
    result = _oracle_attention(hf_run, layer, weights=weights, alpha=alpha)
    assert max_relative_error(result.output, hf_run.attention_outputs[layer]) > DETECTION


def test_attention_comparison_detects_a_wrong_indexer_scale(hf_run):
    """Negative control: a wrong indexer SSMax changes which keys a sparse layer selects."""
    if hf_run.dims.index_topk >= SEQ_LEN:
        pytest.skip("every key is selected in the dense mode, so the indexer's scores cannot matter")
    layer = 1
    weights = dict(hf_run.weights(layer)["attention"])
    weights["indexer.softmax_scaling.scale"] = weights["indexer.softmax_scaling.scale"] + 0.5
    result = _oracle_attention(hf_run, layer, weights=weights)
    assert not same_selection(result.topk, hf_run.topk[layer])


def test_kv_sharing_comparison_detects_a_wrong_latent(hf_run):
    """Negative control: with the source layer's latent shifted by one position the KV-sharing layer misses HF."""
    latent = _oracle_attention(hf_run, KV_SOURCE_LAYER).state.kv
    shifted = KVLatent(k_pass=latent.k_pass.roll(1, dims=0), k_rot=latent.k_rot)
    result = _oracle_attention(hf_run, KV_SHARING_LAYER, shared_kv=shifted)
    assert max_relative_error(result.output, hf_run.attention_outputs[KV_SHARING_LAYER]) > DETECTION


@pytest.mark.parametrize("layer", range(NUM_LAYERS))
def test_feed_forward_matches_hf(hf_run, layer):
    dims, weights = hf_run.dims, hf_run.weights(layer)
    x = hf_run.mlp_inputs[layer]
    if dims.is_moe[layer]:
        output = ml4_moe(dims, weights["moe"], x)
    else:
        output = ml4_dense_ffn(weights["ffn"], x)
    assert max_relative_error(output, hf_run.mlp_outputs[layer]) < TOLERANCE


def test_router_matches_hf(hf_run):
    """Routing weights and selected experts equal HF's router; the weights of a token sum to the route scale."""
    layer = 1
    x = hf_run.mlp_inputs[layer]
    with torch.no_grad():
        _, hf_weights, hf_experts = hf_run.model.layers[layer].mlp.gate(x)
    weights, experts = ml4_route(hf_run.dims, hf_run.weights(layer)["moe"]["gate_weights"]["weight"], x[0])
    order, hf_order = experts.argsort(dim=-1), hf_experts.argsort(dim=-1)
    assert torch.equal(experts.gather(1, order), hf_experts.gather(1, hf_order))
    assert max_relative_error(weights.gather(1, order), hf_weights.gather(1, hf_order)) < TOLERANCE
    assert torch.allclose(weights.sum(-1), torch.full((SEQ_LEN,), hf_run.dims.routed_scaling_factor))
    # Far from uniform: otherwise a wrong router scale would not show in the MoE output.
    assert weights.max() > 0.5


@pytest.mark.parametrize("layer", range(NUM_LAYERS))
def test_decoder_layer_matches_hf(hf_run, layer):
    dims = hf_run.dims
    source = dims.kv_source_layers[layer]
    result = ml4_decoder_layer(
        dims,
        layer,
        hf_run.weights(layer),
        hf_run.layer_inputs[layer],
        lerope_alpha=hf_run.alpha,
        shared_kv=_oracle_attention(hf_run, source).state.kv if source != layer else None,
        prev_topk=None if dims.runs_indexer[layer] else hf_run.topk[layer].to(torch.int64),
    )
    assert max_relative_error(result.output, hf_run.layer_outputs[layer]) < TOLERANCE
    assert same_selection(result.topk, hf_run.topk[layer])


def test_layer_streamed_stack_matches_hf(hf_run):
    """The free-running stack, with its own top-k reuse and KV sharing between layers, equals HF's."""
    requested = []

    def layer_weights(layer: int) -> dict:
        requested.append(layer)
        return hf_run.weights(layer)

    selections = {}
    output, states = ml4_layer_streamed_forward(
        hf_run.dims,
        layer_weights,
        hf_run.layer_inputs[0],
        lerope_alpha=hf_run.alpha,
        on_layer=lambda layer, result: selections.__setitem__(layer, result.topk),
    )
    assert requested == list(range(NUM_LAYERS))
    assert [state.kv is None for state in states] == [hf_run.dims.shares_kv(layer) for layer in range(NUM_LAYERS)]
    assert all(same_selection(selections[layer], hf_run.topk[layer]) for layer in range(NUM_LAYERS))
    # Rounding differences compound over eight layers.
    assert max_relative_error(output, hf_run.layer_outputs[-1]) < NUM_LAYERS * TOLERANCE


def test_chunked_prefill_matches_hf_single_shot(hf_run):
    """Layers run in three uneven chunks with explicit state equal HF's single-shot outputs."""
    dims = hf_run.dims
    bounds = [0, 20, 37, SEQ_LEN]
    latents, selections = {}, {}
    for layer in range(NUM_LAYERS):
        source = dims.kv_source_layers[layer]
        state, outputs, topks = None, [], []
        for begin, end in zip(bounds[:-1], bounds[1:]):
            shared = latents[source] if source != layer else None
            result = ml4_decoder_layer(
                dims,
                layer,
                hf_run.weights(layer),
                hf_run.layer_inputs[layer][:, begin:end],
                lerope_alpha=hf_run.alpha,
                start_pos=begin,
                state=state,
                shared_kv=KVLatent(shared.k_pass[:end], shared.k_rot[:end]) if shared is not None else None,
                prev_topk=None if dims.runs_indexer[layer] else hf_run.topk[layer][:, begin:end].to(torch.int64),
            )
            state = result.state
            outputs.append(result.output)
            topks.append(result.topk)
        latents[layer], selections[layer] = state.kv, torch.cat(topks, dim=1)
        assert same_selection(selections[layer], hf_run.topk[layer]), f"layer {layer}"
        assert max_relative_error(torch.cat(outputs, dim=1), hf_run.layer_outputs[layer]) < TOLERANCE, f"layer {layer}"


def test_final_logits_match_hf():
    """Final norm, LM head and the tanh soft cap equal HF's causal-LM wrapper, with logits beyond the cap."""
    torch.manual_seed(7)
    text_config = reduced_text_config(index_topk=128)
    vision_config = {
        "model_type": "pixtral",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "patch_size": 14,
        "image_size": 28,
    }
    model = MistralLarge4ForConditionalGeneration(
        MistralLarge4Config(text_config=text_config, vision_config=vision_config)
    ).eval()
    _randomize_identity_initialized(model, seed=11)
    with torch.no_grad():
        model.lm_head.weight.mul_(20)  # push logits past the cap so the tanh matters
    last_layer_outputs = []
    model.model.language_model.layers[-1].register_forward_hook(
        lambda module, args, output: last_layer_outputs.append(output[0])
    )
    input_ids = torch.randint(0, text_config["vocab_size"], (1, 16), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        hf_logits = model(input_ids=input_ids).logits
    logits = ml4_final_logits(
        reduced_dims(index_topk=128),
        last_layer_outputs[0],
        model.model.language_model.norm.weight.detach(),
        model.lm_head.weight.detach(),
    )
    cap = text_config["final_logit_softcapping"]
    assert hf_logits.abs().max() > 0.9 * cap, "logits never approach the cap; the soft cap is not exercised"
    assert max_relative_error(logits, hf_logits) < TOLERANCE
