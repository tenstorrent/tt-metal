# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Python binding tests for ttml.ops.attention.SDPABackward.Relay and Llama wiring."""

from __future__ import annotations

import numpy as np
import pytest
import ttnn

import ttml


def _is_blackhole() -> bool:
    try:
        return "blackhole" in ttnn.get_arch_name().lower()
    except Exception:
        return False


pytestmark = [
    pytest.mark.requires_device,
    pytest.mark.skipif(not _is_blackhole(), reason="relay_sdpa_bw is supported on Blackhole only"),
]


@pytest.fixture(autouse=True)
def _reset_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


def _to_ag(arr: np.ndarray, requires_grad: bool = False):
    t = ttml.autograd.Tensor.from_numpy(arr, layout=ttnn.TILE_LAYOUT, new_type=ttnn.bfloat16)
    t.set_requires_grad(requires_grad)
    return t


def _backward_ran_relay(out) -> bool:
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out.backward(False)
    finally:
        captured = ttnn.graph.end_graph_capture()
    return any("RelaySDPABackwardDeviceOperation" in name for name in ttnn.graph.extract_calltrace(captured))


def test_sdpa_backward_relay_matches_default_and_rejects_mask(expect_error):
    rng = np.random.default_rng(42)
    q_np, k_np, v_np, dout_np = (rng.uniform(-1.0, 1.0, size=(1, 2, 256, 64)).astype(np.float32) for _ in range(4))

    def _run(mode):
        q, k, v, dout = _to_ag(q_np, True), _to_ag(k_np, True), _to_ag(v_np, True), _to_ag(dout_np)
        out = ttml.ops.attention.scaled_dot_product_attention(q, k, v, mask=None, backward=mode)
        out.set_grad(dout.get_value())
        ran_relay = _backward_ran_relay(out)
        ttnn.synchronize_device(ttml.autograd.AutoContext.get_instance().get_device())
        res = tuple(
            t.to_numpy().astype(np.float64)
            for t in (out, q.get_grad_tensor(), k.get_grad_tensor(), v.get_grad_tensor())
        )
        ttml.autograd.AutoContext.get_instance().reset_graph()
        return res, ran_relay

    def_res, def_ran = _run(ttml.ops.attention.SDPABackward.Default)
    rel_res, rel_ran = _run(ttml.ops.attention.SDPABackward.Relay)
    assert not def_ran
    assert rel_ran
    np.testing.assert_array_equal(rel_res[0], def_res[0])
    for name, rel, ref in zip(("dQ", "dK", "dV"), rel_res[1:], def_res[1:]):
        rel_l2 = np.linalg.norm(rel - ref) / np.linalg.norm(ref)
        assert np.isfinite(rel_l2) and rel_l2 < 1e-2, f"{name} rel_l2={rel_l2}"

    # Both Python overloads (autograd Tensor and raw ttnn.Tensor mask) reject an explicit mask.
    q, k, v = _to_ag(q_np), _to_ag(k_np), _to_ag(v_np)
    mask_ag = _to_ag(np.tril(np.ones((1, 1, 256, 256), dtype=np.float32)))
    for mask_arg in (mask_ag, mask_ag.get_value()):
        for is_causal in (True, False):
            with expect_error(RuntimeError, "explicit attention mask"):
                ttml.ops.attention.scaled_dot_product_attention(
                    q, k, v, mask=mask_arg, backward=ttml.ops.attention.SDPABackward.Relay, is_causal=is_causal
                )


@pytest.mark.parametrize("raw_mask", [False, True], ids=["autograd", "ttnn"])
@pytest.mark.parametrize("is_causal", [True, False])
def test_default_explicit_mask_overrides_is_causal(raw_mask, is_causal):
    # Only key 1 is visible. Query 0 would return 0 under causal masking and 1/32 without a mask.
    zeros = np.zeros((1, 1, 32, 32), dtype=np.float32)
    values = zeros.copy()
    values[:, :, 1, :] = 1.0
    mask = zeros.copy()
    mask[:, :, :, 1] = 1.0
    dout = zeros.copy()
    dout[:, :, 0, :] = 1.0

    q, k, v = _to_ag(zeros, True), _to_ag(zeros, True), _to_ag(values, True)
    mask_ag = _to_ag(mask)
    out = ttml.ops.attention.scaled_dot_product_attention(
        q, k, v, mask=mask_ag.get_value() if raw_mask else mask_ag, is_causal=is_causal
    )
    out.set_grad(_to_ag(dout).get_value())
    out.backward(False)
    np.testing.assert_allclose(out.to_numpy(), 1.0, rtol=1e-2)
    np.testing.assert_allclose(v.get_grad_tensor().to_numpy(), values, rtol=1e-2)


@pytest.mark.parametrize("mode", [ttml.ops.attention.SDPABackward.Default, ttml.ops.attention.SDPABackward.Relay])
def test_full_attention_first_query_reaches_every_value(mode):
    # Uniform scores: the first query sees the second half of V only in full attention.
    seq_len = 256
    zeros = np.zeros((1, 1, seq_len, 64), dtype=np.float32)
    values = zeros.copy()
    values[:, :, seq_len // 2 :, :] = 1.0
    dout = zeros.copy()
    dout[:, :, 0, :] = 1.0
    q, k, v = _to_ag(zeros, True), _to_ag(zeros, True), _to_ag(values, True)
    out = ttml.ops.attention.scaled_dot_product_attention(q, k, v, backward=mode, is_causal=False)
    out.set_grad(_to_ag(dout).get_value())
    assert _backward_ran_relay(out) == (mode == ttml.ops.attention.SDPABackward.Relay)
    np.testing.assert_allclose(out.to_numpy(), 0.5, rtol=1e-2)
    np.testing.assert_allclose(v.get_grad_tensor().to_numpy(), 1.0 / seq_len, rtol=1e-2)


def test_llama_config_sdpa_backward_relay_matches_default(expect_error):
    from ttml.models.llama import Llama, LlamaConfig

    base_kw = dict(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
        max_position_embeddings=256,
    )

    def _run_llama(mode):
        ttml.manual_seed(123)
        model = Llama(LlamaConfig(**base_kw, sdpa_backward=mode))
        tokens = ttml.autograd.Tensor.from_numpy(
            (np.arange(256, dtype=np.uint32) % 64).reshape(1, 1, 1, 256),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            new_type=ttnn.uint32,
        )
        logits = model(tokens, None)
        dlogits = _to_ag(np.linspace(-0.5, 0.5, int(np.prod(logits.shape())), dtype=np.float32).reshape(logits.shape()))
        logits.set_grad(dlogits.get_value())
        ran_relay = _backward_ran_relay(logits)
        ttnn.synchronize_device(ttml.autograd.AutoContext.get_instance().get_device())
        out = logits.to_numpy().astype(np.float64)
        grads = {
            n: p.get_grad_tensor().to_numpy().astype(np.float64)
            for n, p in model.parameters().items()
            if p.is_grad_initialized()
        }
        ttml.autograd.AutoContext.get_instance().reset_graph()
        return out, grads, ran_relay

    def_logits, def_grads, def_ran = _run_llama(ttml.ops.attention.SDPABackward.Default)
    rel_logits, rel_grads, rel_ran = _run_llama(ttml.ops.attention.SDPABackward.Relay)
    assert not def_ran
    assert rel_ran
    np.testing.assert_array_equal(rel_logits, def_logits)
    assert def_grads
    assert set(rel_grads) == set(def_grads)
    for name, ref in def_grads.items():
        got = rel_grads[name]
        assert np.all(np.isfinite(ref)) and np.all(np.isfinite(got)), f"{name} has non-finite gradients"
        denom = np.linalg.norm(ref)
        if denom == 0.0:
            np.testing.assert_array_equal(got, ref)
        else:
            rel_l2 = np.linalg.norm(got - ref) / denom
            assert np.isfinite(rel_l2) and rel_l2 < 2e-2, f"{name} rel_l2={rel_l2}"

    with expect_error(ValueError, "use_composite_sdpa"):
        LlamaConfig(**base_kw, use_composite_sdpa=True, sdpa_backward=ttml.ops.attention.SDPABackward.Relay)
