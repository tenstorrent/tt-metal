# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

from models.experimental.alpamayo2_edge.common.config import load_config, resolve_model_dir
from models.experimental.alpamayo2_edge.common.inputs import inputs_from
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.validation import cases

P100_MESH = pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)


@pytest.fixture(scope="session")
def weights() -> str:
    """The weight set the official capture is read for; tests/pcc/conftest.py adds seeded random weights."""
    return "checkpoint"


@pytest.fixture(scope="session")
def model_dir():
    return resolve_model_dir()


@pytest.fixture(scope="session")
def cfg(model_dir):
    return load_config(model_dir)


@pytest.fixture(scope="session")
def sample_inputs():
    """`synthetic_sample(0)` as the official package prepared it: the input of every full-pipeline golden."""
    return inputs_from(load(cases.INPUTS)["16x9"])


@pytest.fixture(scope="module")
def official(weights) -> dict:
    """The official model on `synthetic_sample(0)` with the driving CoT teacher-forced on two samples."""
    return load(cases.FORCED, weights)
