# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only contracts of the Mistral Large 4 oracle that need no HF build and no checkpoint.

Agreement with HF's modules is owned by ``test_oracle_vs_hf.py``. This module owns hand-computed
formula values, determinism, chunked == single-shot, the selection contract, and argument rejection.
"""

import importlib.util
import subprocess
import sys

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.mistral_large_4 import (
    KVLatent,
    ML4Dims,
    ml4_attention,
    ml4_decoder_layer,
    ml4_decoder_layer_state,
    ml4_final_logits,
    ml4_layer_streamed_forward,
    ml4_route,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.attention import (
    rope_cos_sin,
    rotate_interleaved,
    ssmax_scale,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.tests.reduced import (
    KV_SHARING_LAYER,
    KV_SOURCE_LAYER,
    NUM_LAYERS,
    max_relative_error,
    random_alpha,
    random_layer_weights,
    reduced_dims,
    reduced_text_config,
    same_selection,
)

SEQ_LEN = 48
SPARSE_TOPK = 8


def _hidden(dims: ML4Dims, tokens: int = SEQ_LEN, seed: int = 0, dtype=torch.float32) -> torch.Tensor:
    return torch.randn(1, tokens, dims.hidden_size, generator=torch.Generator().manual_seed(seed)).to(dtype)


def _run_stack(dims: ML4Dims, hidden: torch.Tensor, results: dict | None = None, states=None, with_states=False):
    output, new_states = ml4_layer_streamed_forward(
        dims,
        lambda layer: random_layer_weights(dims, layer),
        hidden,
        lerope_alpha=random_alpha(dims),
        states=states,
        on_layer=None if results is None else results.__setitem__,
    )
    return (output, new_states) if with_states else output


def test_ssmax_scale_hand_values():
    """Position 0 gives the bias alone (ln 1 = 0); position 1 adds scale * ln 2, per head."""
    queries = torch.ones(2, 2, 1)
    scaled = ssmax_scale(queries, torch.tensor([0, 1]), torch.tensor([1.0, 0.0]), torch.tensor([0.5, 2.0]))
    expected = torch.tensor([[[0.5], [2.0]], [[0.5 + 0.6931472], [2.0]]])
    assert torch.allclose(scaled, expected, atol=1e-6)


def test_rotate_interleaved_hand_values():
    """Pairs (1, 0) and (0, 2) rotated by 90 and 180 degrees give (0, 1) and (0, -2), firsts then seconds."""
    x = torch.tensor([[1.0, 0.0, 0.0, 2.0]])
    rotated = rotate_interleaved(x, torch.tensor([[0.0, -1.0]]), torch.tensor([[1.0, 0.0]]))
    assert torch.allclose(rotated, torch.tensor([[0.0, 0.0, 1.0, -2.0]]), atol=1e-7)


def test_router_hand_values():
    """Logits ln(1, 2, 3, 4, 10, 20, 30, 40): the top four hold 10:20:30:40, renormalized to 0.1 .. 0.4."""
    dims = reduced_dims(SPARSE_TOPK)
    gate = torch.zeros(dims.n_routed_experts, dims.hidden_size)
    gate[:, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]).log()
    x = torch.zeros(1, dims.hidden_size)
    x[0, 0] = 1.0
    weights, experts = ml4_route(dims, gate, x)
    order = experts[0].argsort()
    assert experts[0][order].tolist() == [4, 5, 6, 7]
    assert torch.allclose(weights[0][order], torch.tensor([0.1, 0.2, 0.3, 0.4]), atol=1e-6)


def test_final_logits_hand_values():
    """Hidden (1, -1) has RMS 1; logits 30 and -300 cap to 30 tanh(1) = 22.848 and 30 tanh(-10) = -30."""
    dims = reduced_dims(SPARSE_TOPK)
    hidden = torch.tensor([[[1.0, -1.0]]], dtype=torch.float64)
    head = torch.tensor([[30.0, 0.0], [0.0, 300.0]], dtype=torch.float64)
    logits = ml4_final_logits(dims, hidden, torch.ones(2, dtype=torch.float64), head)
    assert torch.allclose(logits[0, 0], torch.tensor([22.8478, -30.0], dtype=torch.float64), atol=2e-4)


def test_selection_contract():
    """A query selects causal keys only: all of them while fewer than index_topk exist, then exactly index_topk."""
    dims = reduced_dims(SPARSE_TOPK)
    result = ml4_attention(
        dims, 0, random_layer_weights(dims, 0)["attention"], _hidden(dims), lerope_alpha=random_alpha(dims)
    )
    topk = result.topk[0]
    assert topk.shape == (SEQ_LEN, SPARSE_TOPK) and topk.dtype == torch.int64
    for position in range(SEQ_LEN):
        selected = topk[position][topk[position] >= 0]
        assert len(selected) == min(position + 1, SPARSE_TOPK) == len(selected.unique())
        assert selected.max() <= position
        if position < SPARSE_TOPK:
            assert sorted(selected.tolist()) == list(range(position + 1))


def test_unselected_keys_do_not_reach_the_output():
    """Poisoning every latent row that no query selects with NaN leaves the output unchanged."""
    dims = reduced_dims(SPARSE_TOPK)
    alpha = random_alpha(dims)
    source = ml4_attention(
        dims,
        KV_SOURCE_LAYER,
        random_layer_weights(dims, KV_SOURCE_LAYER)["attention"],
        _hidden(dims),
        lerope_alpha=alpha,
    )
    weights = random_layer_weights(dims, KV_SHARING_LAYER)["attention"]
    hidden = _hidden(dims, seed=1)
    clean = ml4_attention(dims, KV_SHARING_LAYER, weights, hidden, lerope_alpha=alpha, shared_kv=source.state.kv)
    unselected = torch.ones(SEQ_LEN, dtype=torch.bool)
    unselected[clean.topk[clean.topk >= 0]] = False
    assert unselected.any(), "every key is selected by some query; the case does not exercise sparsity"
    poisoned_pass = source.state.kv.k_pass.clone()
    poisoned_pass[unselected] = float("nan")
    poisoned = ml4_attention(
        dims,
        KV_SHARING_LAYER,
        weights,
        hidden,
        lerope_alpha=alpha,
        shared_kv=KVLatent(poisoned_pass, source.state.kv.k_rot),
    )
    assert torch.equal(poisoned.output, clean.output)


def test_stack_is_deterministic_and_finite():
    dims = reduced_dims(SPARSE_TOPK)
    first = _run_stack(dims, _hidden(dims))
    second = _run_stack(dims, _hidden(dims))
    assert torch.isfinite(first).all()
    assert torch.equal(first, second)


def test_float64_rope_tables_are_the_float32_tables_at_long_positions():
    """The float64 oracle rotates by the float32-rounded angles (the model's), not by exact ones.

    At position 2^20 - 1 a frequency of 0.3 rad per position gives an angle near 3e5, where float32
    spacing is 1/32 rad, so tables from a float64 angle would differ visibly.
    """
    frequencies = torch.tensor([0.3, 0.0123], dtype=torch.float32)
    positions = torch.arange(2**20 - 64, 2**20)
    cos32, sin32 = rope_cos_sin(frequencies, positions, torch.float32)
    cos64, sin64 = rope_cos_sin(frequencies, positions, torch.float64)
    assert cos64.dtype == sin64.dtype == torch.float64
    assert torch.equal(cos64, cos32.double()) and torch.equal(sin64, sin32.double())
    exact = (positions.double()[:, None] * frequencies.double()).cos()
    assert (cos64 - exact).abs().max() > 1e-3, "the case does not distinguish float32 from float64 angles"


def test_float64_agrees_with_float32():
    """The float64 oracle gives the float32 result to float32 rounding, with the same selections."""
    dims = reduced_dims(SPARSE_TOPK)
    results32, results64 = {}, {}
    out32 = _run_stack(dims, _hidden(dims), results32)
    out64 = _run_stack(dims, _hidden(dims, dtype=torch.float64), results64)
    assert out64.dtype == torch.float64
    assert all(same_selection(results32[layer].topk, results64[layer].topk) for layer in range(NUM_LAYERS))
    # Measured 1.1e-5 for this seed; float32 rounding compounding over eight layers.
    assert max_relative_error(out32.double(), out64) < 1e-4


@pytest.mark.parametrize("bounds", [[0, 20, 37, SEQ_LEN], [0, 1, SEQ_LEN], [0, SEQ_LEN - 1, SEQ_LEN]])
def test_chunked_prefill_equals_single_shot(bounds):
    """Every layer kind run in chunks with explicit state reproduces its single-shot output and state.

    Each layer is fed the single-shot run's input and, where it reuses a top-k, the single-shot top-k,
    so the comparison isolates the chunking.
    """
    dims = reduced_dims(SPARSE_TOPK)
    alpha = random_alpha(dims)
    single = {}
    hidden = _hidden(dims, dtype=torch.float64)
    _run_stack(dims, hidden, single)
    for layer in range(NUM_LAYERS):
        source = dims.kv_source_layers[layer]
        layer_input = hidden if layer == 0 else single[layer - 1].output
        state, outputs, topks = None, [], []
        for begin, end in zip(bounds[:-1], bounds[1:]):
            shared = single[source].state.kv if source != layer else None
            result = ml4_decoder_layer(
                dims,
                layer,
                random_layer_weights(dims, layer),
                layer_input[:, begin:end],
                lerope_alpha=alpha,
                start_pos=begin,
                state=state,
                shared_kv=KVLatent(shared.k_pass[:end], shared.k_rot[:end]) if shared is not None else None,
                prev_topk=None if dims.runs_indexer[layer] else single[layer].topk[:, begin:end],
            )
            state = result.state
            outputs.append(result.output)
            topks.append(result.topk)
        assert same_selection(torch.cat(topks, dim=1), single[layer].topk), f"layer {layer}"
        # float64: chunking changes only the summation order, far below this bound.
        assert max_relative_error(torch.cat(outputs, dim=1), single[layer].output) < 1e-12, f"layer {layer}"
        if not dims.shares_kv(layer):
            assert max_relative_error(state.kv.k_pass, single[layer].state.kv.k_pass) < 1e-12
        if dims.runs_indexer[layer]:
            assert max_relative_error(state.index_keys, single[layer].state.index_keys) < 1e-12


@pytest.mark.parametrize("layer", range(NUM_LAYERS))
def test_state_built_without_attending_equals_the_layers_state(layer):
    """The linear-time state, built in two chunks, is the state the full layer returns."""
    dims = reduced_dims(SPARSE_TOPK)
    alpha = random_alpha(dims)
    single = {}
    hidden = _hidden(dims)
    _run_stack(dims, hidden, single)
    layer_input = hidden if layer == 0 else single[layer - 1].output
    weights = random_layer_weights(dims, layer)
    state = ml4_decoder_layer_state(dims, layer, weights, layer_input[:, :20], lerope_alpha=alpha)
    state = ml4_decoder_layer_state(
        dims, layer, weights, layer_input[:, 20:], lerope_alpha=alpha, start_pos=20, state=state
    )
    expected = single[layer].state
    assert (state.kv is None) == (expected.kv is None) == dims.shares_kv(layer)
    assert (state.index_keys is None) == (expected.index_keys is None) == (not dims.runs_indexer[layer])
    if state.kv is not None:
        assert max_relative_error(state.kv.k_pass, expected.kv.k_pass) < 1e-6
        assert state.kv.k_rot.shape == expected.kv.k_rot.shape
        if dims.rope_dim(layer):
            assert max_relative_error(state.kv.k_rot, expected.kv.k_rot) < 1e-6
    if state.index_keys is not None:
        assert max_relative_error(state.index_keys, expected.index_keys) < 1e-6


def test_chunked_stack_equals_single_shot_stack(expect_error):
    """The free-running stack fed in chunks, carrying its returned states, reproduces the single-shot stack."""
    dims = reduced_dims(SPARSE_TOPK)
    hidden = _hidden(dims, dtype=torch.float64)
    single, single_states = _run_stack(dims, hidden, with_states=True)
    states, outputs = None, []
    for begin, end in [(0, 20), (20, 21), (21, SEQ_LEN)]:
        output, states = _run_stack(dims, hidden[:, begin:end], states=states, with_states=True)
        outputs.append(output)
    assert max_relative_error(torch.cat(outputs, dim=1), single) < 1e-12
    assert len(states) == NUM_LAYERS and states[KV_SHARING_LAYER].kv is None
    assert max_relative_error(states[KV_SOURCE_LAYER].kv.k_pass, single_states[KV_SOURCE_LAYER].kv.k_pass) < 1e-12
    with expect_error(ValueError, "states cover"):
        _run_stack(dims, hidden[:, :4], states=states[:-1])


def test_blocked_attention_equals_unblocked(monkeypatch):
    """Shrinking the memory bounds, so queries and keys are processed in many blocks, changes nothing material."""
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4 import attention

    dims = reduced_dims(SPARSE_TOPK)
    hidden = _hidden(dims, dtype=torch.float64)
    reference_results, blocked_results = {}, {}
    reference = _run_stack(dims, hidden, reference_results)
    monkeypatch.setattr(attention, "_MAX_SCORE_ELEMENTS", 4 * dims.index_n_heads * SEQ_LEN)
    monkeypatch.setattr(attention, "_MAX_EXPANDED_KEYS", 2 * SPARSE_TOPK)
    blocked = _run_stack(dims, hidden, blocked_results)
    assert all(
        same_selection(blocked_results[layer].topk, reference_results[layer].topk) for layer in range(NUM_LAYERS)
    )
    assert max_relative_error(blocked, reference) < 1e-12


def test_attention_rejects_state_that_does_not_fit_the_layer(expect_error):
    dims = reduced_dims(SPARSE_TOPK)
    alpha = random_alpha(dims)
    hidden = _hidden(dims)

    def attention(layer, **kwargs):
        return ml4_attention(
            dims, layer, random_layer_weights(dims, layer)["attention"], hidden, lerope_alpha=alpha, **kwargs
        )

    source_kv = attention(KV_SOURCE_LAYER).state.kv
    with expect_error(ValueError, "shared_kv is required exactly on a KV-sharing layer"):
        attention(KV_SHARING_LAYER)
    with expect_error(ValueError, "shared_kv is required exactly on a KV-sharing layer"):
        attention(0, shared_kv=source_kv)
    with expect_error(ValueError, "shared_kv covers"):
        attention(KV_SHARING_LAYER, shared_kv=KVLatent(source_kv.k_pass[:-1], source_kv.k_rot[:-1]))
    with expect_error(ValueError, "prev_topk is required exactly"):
        attention(2)
    with expect_error(ValueError, "prev_topk is required exactly"):
        attention(0, prev_topk=torch.zeros(1, SEQ_LEN, SPARSE_TOPK, dtype=torch.int64))
    with expect_error(ValueError, "state is required exactly when start_pos > 0"):
        attention(0, start_pos=4)
    with expect_error(ValueError, "float32 or float64"):
        ml4_attention(
            dims, 0, random_layer_weights(dims, 0)["attention"], hidden.to(torch.bfloat16), lerope_alpha=alpha
        )


def test_dims_reject_inconsistent_schedules(expect_error):
    config = reduced_text_config(SPARSE_TOPK)
    with expect_error(ValueError, "must read the KV of an earlier layer that owns it"):
        ML4Dims.from_text_config({**config, "kv_source_layers": [0, 1, 2, 3, 4, 5, 7, 3]})
    with expect_error(ValueError, "differ in RoPE use"):
        ML4Dims.from_text_config({**config, "kv_source_layers": [0, 1, 2, 3, 4, 5, 6, 2]})
    with expect_error(ValueError, "layer 0 must run the indexer"):
        ML4Dims.from_text_config({**config, "indexer_types": ["shared"] + ["full"] * (NUM_LAYERS - 1)})
    with expect_error(ValueError, "attention_factor 1.0"):
        ML4Dims.from_text_config({**config, "rope_parameters": {**config["rope_parameters"], "attention_factor": 2.0}})


def test_importing_the_package_does_not_load_the_reference_stack():
    """Production code may read ``ML4Dims``: importing the package loads neither torch nor the oracle."""
    package = "models.demos.deepseek_v3_d_p.reference.mistral_large_4"
    code = (
        f"import sys; from {package} import ML4Dims; from {package}.config import INDEX_NORM_EPS; "
        f"loaded = [m for m in ('torch', '{package}.attention', '{package}.checkpoint') if m in sys.modules]; "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_dims_from_the_in_tree_config_equal_the_checkpoint_config():
    """The model's single config source and the checkpoint's config.json describe the same model."""
    in_tree = "models.demos.deepseek_v3_d_p.reference.mistral_large_4_config"
    if importlib.util.find_spec(in_tree) is None:
        pytest.skip("reference/mistral_large_4_config.py is not in this tree yet (added by tt_metal_tracker-5nmd.2.3)")
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4.tests.real_checkpoint import checkpoint_dir

    module = importlib.import_module(in_tree)
    assert ML4Dims.from_hf_attr_config(module.mistral_large_4_hf_config()) == ML4Dims.from_checkpoint(checkpoint_dir())
