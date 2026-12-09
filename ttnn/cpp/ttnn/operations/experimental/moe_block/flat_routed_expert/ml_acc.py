"""Scratch: accuracy of Mistral-Large shapes (H6144 I6144 E128 K4) on the flat expert; env knobs as the sweep's."""
import pytest
from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert import (
    test_flat_routed_expert_checks as T,
)

import os

_F = T.weights_py.FlatRoutedExpert
T.weights_py.FlatRoutedExpert = lambda *a, **k: _F(*a, **{**k, "pin": int(os.environ.get("ML_PIN", k.get("pin", 1)))})
T.cases.MODELS["mistral_large"] = dict(name="Mistral-Large", H=6144, I=6144, E=128, K=4, act="silu")


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", T.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("routing", ["uniform", "zipf"])
@pytest.mark.parametrize("chunk", [2048, 8192])
def test_ml_acc(device, chunk, routing):
    T._check_accuracy(T.FlatCase("mistral_large", "8x4", chunk, routing), device)
