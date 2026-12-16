# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttml.models.qwen3_5 against HF transformers (fp32, CPU) on a tiny random Qwen3.5: logits and parameter gradients."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
pytest.importorskip("safetensors.torch")

import qwen3_5_tiny as tiny  # noqa: E402
import ttml  # noqa: E402

import ttnn  # noqa: E402

pytestmark = pytest.mark.requires_device

SEQ = 128
# ttml runs bf16 weights and activations; HF runs fp32 on the same (bf16-representable) weights. Measured on Blackhole:
# logits 0.036, parameter gradients 0.04 to 0.11 (largest: the last DeltaNet layer's A_log / dt_bias).
LOGITS_TOL = 0.05
GRAD_TOL = 0.15


@pytest.fixture(scope="module", params=[128, 256], ids=["head128", "head256"])
def tiny_checkpoint(request, tmp_path_factory):
    # 256 is the released models' attention head; the RoPE kernel takes heads wider than 128 with bf16 accumulation.
    return tiny.make_tiny_checkpoint(tmp_path_factory.mktemp("qwen3_5_tiny"), head_dim=request.param)


def test_forward_and_gradients_match_hf(tiny_checkpoint):
    """Logits and the gradient of every parameter (in HF layout) of mean(logits * w), relative L2 error."""
    from tensor_helpers import relative_l2
    from ttml.models.qwen3_5.safetensors_loader import hf_text_tensors

    path, ref, cfg = tiny_checkpoint
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, cfg.vocab_size, size=(1, SEQ))
    w = rng.standard_normal((1, SEQ, cfg.vocab_size)).astype(np.float32)

    ref.zero_grad()
    logits_ref = ref(input_ids=torch.from_numpy(tokens)).logits
    (logits_ref * torch.from_numpy(w)).mean().backward()

    model = tiny.ttml_model(path, cfg)
    logits = model(
        tiny.to_tensor(tokens.reshape(1, 1, 1, SEQ).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        tiny.to_tensor(np.tril(np.ones((1, 1, SEQ, SEQ), np.float32))),
    )
    weights = tiny.to_tensor(w.reshape(1, 1, SEQ, cfg.vocab_size), dtype=tiny.FP32)
    ttml.ops.unary.mean(ttml.ops.binary.mul(logits, weights)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    logits_err = relative_l2(
        logits.to_numpy(tiny.FP32)[..., : cfg.vocab_size].reshape(-1), logits_ref.detach().numpy().reshape(-1)
    )

    hf_grads = {
        ("model.language_model." + n[len("model.") :] if n.startswith("model.") else n): p.grad.numpy()
        for n, p in ref.named_parameters()
    }
    errors = {}
    for name, g in hf_text_tensors(model, cfg, gradients=True):
        expected = hf_grads.pop(name)
        errors[name] = relative_l2(g.reshape(expected.shape), expected)
    assert not hf_grads, f"no ttml gradient for {sorted(hf_grads)}"
    print(
        f"logits {logits_err:.4f}\n" + "\n".join(f"{e:.4f} {n}" for n, e in sorted(errors.items(), key=lambda x: -x[1]))
    )
    assert logits_err < LOGITS_TOL, logits_err
    worst = {n: e for n, e in errors.items() if e >= GRAD_TOL}
    assert not worst, worst


def test_rejects_sequences_longer_than_the_rope_tables(tiny_checkpoint, expect_error):
    path, _, cfg = tiny_checkpoint
    model = tiny.ttml_model(path, cfg)
    seq = cfg.max_position_embeddings + 64
    tokens = np.zeros((1, 1, 1, seq), np.uint32)
    with expect_error(ValueError, "max_position_embeddings"):
        model(tiny.to_tensor(tokens, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32), None)
