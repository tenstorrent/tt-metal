# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.kimi_k3_moonvit_v2.tt.model_config import MoonViTConfig


def test_encoder_norm_eps_matches_reference():
    config = MoonViTConfig.from_hf_config({})
    x = torch.full((1, 4), 0.001, dtype=torch.bfloat16)
    reference = torch.nn.RMSNorm(4, elementwise_affine=False)

    actual = torch.nn.functional.rms_norm(x, (4,), eps=config.norm_eps)

    torch.testing.assert_close(actual, reference(x), rtol=0, atol=0)
