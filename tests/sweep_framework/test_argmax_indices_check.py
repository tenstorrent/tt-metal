# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tests.sweep_framework.sweeps.reduction.argmax import argmax


@pytest.mark.parametrize("shift_indices", [False, True])
def test_argmax_sweep_rejects_incorrect_indices(device, monkeypatch, shift_indices):
    to_torch = ttnn.to_torch

    def convert_output(tensor, *args, **kwargs):
        indices = to_torch(tensor, *args, **kwargs)
        if shift_indices:
            indices = indices.long()
            selected = indices[..., ::5, :]
            selected.copy_(torch.where(selected == 127, selected - 1, selected + 1))
        return indices

    monkeypatch.setattr(ttnn, "to_torch", convert_output)
    (matched, message), _ = argmax.run_argmax(
        input_shape=(1, 1, 128, 128),
        dim=3,
        keepdim=True,
        input_a_dtype=ttnn.bfloat16,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        input_a_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        device=device,
    )

    assert bool(matched) is not shift_indices, message
