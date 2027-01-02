# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import ttnn
from models.demos.gemma4.tt.model import Gemma4Model


@pytest.mark.parametrize("indices, use_slice", [([0, 48, -1], False), ([48, 48, -1], True)])
def test_last_token_extraction_handles_single_token_and_padding(monkeypatch, indices, use_slice):
    hidden = torch.arange(3 * 64 * 2).reshape(3, 1, 64, 2)
    model = SimpleNamespace(hidden_size=2, mesh_device=None, _replicate_to_mesh_mapper=lambda: None)
    slice_tile = Mock(side_effect=lambda tensor, start, stop: tensor[:, :, start[2] : stop[2]])
    monkeypatch.setattr(ttnn, "slice", slice_tile)
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda tensor: [tensor])
    monkeypatch.setattr(ttnn, "to_torch", lambda tensor: tensor)
    monkeypatch.setattr(ttnn, "from_torch", lambda tensor, **kwargs: tensor)
    actual = Gemma4Model.extract_last_tokens_batched_prefill(model, hidden, indices, 3, 64)
    expected = torch.stack([hidden[row, 0, idx] for row, idx in enumerate(indices[:2])])
    torch.testing.assert_close(actual[0, 0, :2], expected)
    assert slice_tile.called == use_slice
    if use_slice:
        assert slice_tile.call_args.args[1][2] == 32
        assert slice_tile.call_args.args[2][2] == 64
