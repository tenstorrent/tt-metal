from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from models.demos.blackhole.qwen36.tt.gdn.tp import TPGatedDeltaNet
from models.demos.qwen38_flash_next.tt import gdn
from models.demos.qwen38_flash_next.tt.gdn import Qwen38GatedDeltaNet


@pytest.mark.parametrize(
    "B, source",
    [
        (4, "_zero_conv0_batched"),
        (1, "_zero_conv0"),
    ],
)
def test_prefill_zero_uses_persistent_device_source(monkeypatch, B, source):
    model = object.__new__(Qwen38GatedDeltaNet)
    model._stable_state = True
    model.conv_states = [object()]

    model._zero_conv0_batched = SimpleNamespace(shape=(1, 4, 256))
    model._zero_conv0 = SimpleNamespace(shape=(1, 1, 256))

    owned = object()
    clone = Mock(return_value=owned)
    upload = Mock(side_effect=AssertionError("Unexpected host upload"))

    monkeypatch.setattr(gdn.ttnn, "clone", clone)
    monkeypatch.setattr(
        TPGatedDeltaNet,
        "_batched_prefill_zero",
        upload,
    )

    result = model._batched_prefill_zero(B, 256)

    assert result is owned
    assert result is not getattr(model, source)
    clone.assert_called_once_with(getattr(model, source))
    upload.assert_not_called()


@pytest.mark.parametrize(
    "stable, has_state, B",
    [
        (False, True, 4),
        (True, False, 4),
        (True, True, 2),
    ],
)
def test_prefill_zero_falls_back_to_parent(monkeypatch, stable, has_state, B):
    model = object.__new__(Qwen38GatedDeltaNet)
    model._stable_state = stable
    model.conv_states = [object()] if has_state else None

    model._zero_conv0_batched = SimpleNamespace(shape=(1, 4, 256))
    model._zero_conv0 = SimpleNamespace(shape=(1, 1, 256))

    owned = object()
    fallback = Mock(return_value=owned)
    clone = Mock(side_effect=AssertionError("Unexpected clone"))

    monkeypatch.setattr(
        TPGatedDeltaNet,
        "_batched_prefill_zero",
        fallback,
    )
    monkeypatch.setattr(gdn.ttnn, "clone", clone)

    assert model._batched_prefill_zero(B, 256) is owned

    fallback.assert_called_once_with(B, 256)
    clone.assert_not_called()
