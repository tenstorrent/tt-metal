# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


def test_topk_stable_golden_canonicalizes_bf16_denormals():
    denormal = torch.tensor([1], dtype=torch.uint16).view(torch.bfloat16)
    row = torch.arange(2, 66, dtype=torch.float32).neg().to(torch.bfloat16)
    row[0] = 0.0
    row[1] = denormal
    input_tensor = row.reshape(1, 1, 1, 64).expand(1, 1, 32, 64).contiguous()
    golden = ttnn.get_golden_function(ttnn.topk)

    values, indices = golden(input_tensor, 2, dim=-1, largest=True, sorted=True, stable=True)

    assert torch.equal(indices, torch.tensor([0, 1]).expand(1, 1, 32, 2))
    assert torch.equal(values.view(torch.int16), torch.zeros_like(values.view(torch.int16)))


def test_topk_stable_golden_canonicalizes_negative_zero():
    input_tensor = torch.tensor([-0.0, 0.0], dtype=torch.float32)
    golden = ttnn.get_golden_function(ttnn.topk)

    values, indices = golden(input_tensor, 1, dim=-1, largest=True, sorted=True, stable=True)
    assert not torch.signbit(values).any()
    assert indices.tolist() == [0]
