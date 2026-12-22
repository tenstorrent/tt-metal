# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from ttnn.model_preprocessing import default_preprocessor


@pytest.mark.parametrize(
    "kwargs, expected_keys",
    [({}, ["bias", "weight"]), ({"bias": False}, ["weight"]), ({"elementwise_affine": False}, [])],
    ids=["affine", "no_bias", "no_affine"],
)
def test_layer_norm_preprocessing_keeps_only_existing_parameters(kwargs, expected_keys):
    parameters = default_preprocessor(torch.nn.LayerNorm(64, **kwargs), "norm", None)

    assert sorted(parameters.keys()) == expected_keys
