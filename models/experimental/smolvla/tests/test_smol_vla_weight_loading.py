# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only check that the SmolVLA vision loader does not silently leave the tower at random init.

Run from the repository root without TTNN:
    python -m pytest --confcutdir=models/experimental/smolvla/tests models/experimental/smolvla/tests/test_smol_vla_weight_loading.py
"""

import importlib
import sys
from unittest import mock

import pytest
import torch
import torch.nn as nn

_STUBBED = (
    "ttnn",
    "models.tt_transformers.tt.common",
    "models.tt_transformers.tt.generator",
    "models.tt_transformers.tt.model_config",
    "models.experimental.smolvla.tt.ttnn_optimized_vit_smolvla",
)


@pytest.fixture(scope="module")
def load_vision_weights_strict():
    """Import the loader; on hardware-free machines stub the device stack only while the module is in use."""
    try:
        import ttnn

        have_ttnn = hasattr(ttnn, "Tensor")
    except Exception:
        have_ttnn = False
    target = "models.experimental.smolvla.tt.smol_vla"
    with pytest.MonkeyPatch.context() as mp:
        if not have_ttnn:
            for name in _STUBBED:
                mp.setitem(sys.modules, name, mock.MagicMock())
            sys.modules.pop(target, None)
        try:
            module = importlib.import_module(target)
            yield module.load_vision_weights_strict
        finally:
            if not have_ttnn:
                # Imported against stubs: drop it so later tests never see a module bound to mocks.
                sys.modules.pop(target, None)


@pytest.fixture
def expect_error():
    # Standalone runs omit the repository conftest and its fixture.
    return lambda error, message: pytest.raises(error, match=message)  # allow-pytest.raises: isolated CPU tests


PREFIX = "model.vlm_with_expert.vlm.model.vision_model."


class _WrappedTower(nn.Module):
    def __init__(self, tower):
        super().__init__()
        self.vision_model = tower


@pytest.fixture(params=[False, True], ids=["unwrapped", "wrapped"])
def vision_model(request):
    tower = nn.Linear(4, 4)
    tower.register_buffer("position_ids", torch.arange(4))
    model = _WrappedTower(tower) if request.param else tower
    return model, tower


def _state_dict(prefix):
    return {prefix + "weight": torch.ones(4, 4), prefix + "bias": torch.ones(4)}


def test_loads_matching_prefix(load_vision_weights_strict, vision_model):
    model, tower = vision_model
    state_dict = _state_dict(PREFIX)
    state_dict[PREFIX + "position_ids"] = torch.arange(4) + 1
    load_vision_weights_strict(model, state_dict)
    assert torch.equal(tower.weight, torch.ones(4, 4))
    assert torch.equal(tower.position_ids, torch.arange(4) + 1)


def test_wrong_prefix_raises(load_vision_weights_strict, expect_error, vision_model):
    model, _ = vision_model
    with expect_error(KeyError, "vision_model"):
        load_vision_weights_strict(model, _state_dict("vlm.vision_model."))


def test_missing_key_raises(load_vision_weights_strict, expect_error, vision_model):
    model, _ = vision_model
    sd = _state_dict(PREFIX)
    del sd[PREFIX + "bias"]
    with expect_error(RuntimeError, "missing from state dict"):
        load_vision_weights_strict(model, sd)


def test_missing_buffer_key_is_tolerated(load_vision_weights_strict, vision_model):
    model, tower = vision_model
    load_vision_weights_strict(model, _state_dict(PREFIX))
    assert torch.equal(tower.weight, torch.ones(4, 4))
    assert torch.equal(tower.position_ids, torch.arange(4))
