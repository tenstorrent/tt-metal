# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A missing key read as an attribute raises AttributeError, as the attribute protocol requires."""

import copy

import pytest

from ttnn.dot_access import make_dot_access_dict
from ttnn.model_preprocessing import (
    Conv2dArgs,
    ConvTranspose2dArgs,
    GroupNormArgs,
    MaxPool2dArgs,
    make_parameter_dict,
)

FACTORIES = [
    make_dot_access_dict,
    make_parameter_dict,
    Conv2dArgs,
    ConvTranspose2dArgs,
    MaxPool2dArgs,
    GroupNormArgs,
]


@pytest.mark.parametrize("factory", FACTORIES)
def test_missing_attribute(factory, expect_error):
    mapping = factory({"weight": 1})

    assert mapping.weight == 1
    assert not hasattr(mapping, "bias")
    assert getattr(mapping, "bias", None) is None
    with expect_error(AttributeError, "bias"):
        mapping.bias
    with expect_error(AttributeError, "bias"):
        del mapping.bias
    # Item access is unchanged.
    with expect_error(KeyError, "bias"):
        mapping["bias"]


@pytest.mark.parametrize("factory", FACTORIES)
def test_deepcopy(factory):
    mapping = factory({"weight": [1]})

    copied = copy.deepcopy(mapping)

    assert type(copied) is type(mapping)
    assert copied == mapping
    assert copied.weight is not mapping.weight


@pytest.mark.parametrize("factory", FACTORIES)
def test_delete_attribute(factory):
    mapping = factory({"weight": 1})

    del mapping.weight

    assert "weight" not in mapping
