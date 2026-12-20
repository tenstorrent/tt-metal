# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from ttml.trainers.grpo_trainer import grpo_trainer


def test_grpo_completion_weights_use_fp32(monkeypatch):
    lengths = torch.tensor([0, 256, 257, 300])
    mask_bf16 = (torch.arange(320) < lengths[:, None]).to(torch.bfloat16)
    mask = SimpleNamespace(get_value=lambda precision=torch.bfloat16: mask_bf16.to(precision))
    weights = []

    def create_tensor(value, *, requires_grad):
        assert not requires_grad
        weights.append(value)
        return value.to(torch.bfloat16)

    monkeypatch.setattr(
        grpo_trainer,
        "ttnn",
        SimpleNamespace(sum=torch.sum, maximum=torch.clamp_min, div=torch.div),
    )
    monkeypatch.setattr(
        grpo_trainer,
        "ttml",
        SimpleNamespace(
            autograd=SimpleNamespace(
                PreferredPrecision=SimpleNamespace(FULL=torch.float32),
                create_tensor=create_tensor,
            ),
            ops=SimpleNamespace(
                unary=SimpleNamespace(exp=torch.exp, clip=torch.clamp, mean=torch.mean),
                binary=SimpleNamespace(min=torch.minimum),
                reshape=SimpleNamespace(reshape=torch.reshape),
            ),
        ),
    )
    log_probs = torch.zeros_like(mask_bf16)
    old_log_probs = MagicMock()
    old_log_probs.shape.return_value = log_probs.shape
    old_log_probs.__sub__.return_value = log_probs
    advantages = torch.ones((len(lengths), 1), dtype=torch.bfloat16)

    grpo_trainer.GRPOTrainer._compute_grpo_loss(None, old_log_probs, log_probs, mask, advantages, len(lengths), eps=0.2)

    (actual,) = weights
    expected = mask_bf16.float() / lengths.clamp_min(1)[:, None]
    torch.testing.assert_close(actual.float(), expected, rtol=1e-6, atol=0)
