# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Fixtures of the block PCC tests: the weights they run on."""

import pytest

from models.experimental.alpamayo2_edge.common.config import load_config, resolve_model_dir
from models.experimental.alpamayo2_edge.common.weights import make_random_checkpoint
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.validation import cases


def pytest_configure(config):
    config.addinivalue_line("markers", "checkpoint_only: runs on the checkpoint only (tests/_util.py)")


def pytest_collection_modifyitems(config, items):
    keep, drop = [], []
    for item in items:
        callspec = getattr(item, "callspec", None)
        random_run = callspec is not None and callspec.params.get("weights") == "random"
        (drop if random_run and item.get_closest_marker("checkpoint_only") else keep).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


@pytest.fixture(scope="session", params=["checkpoint", "random"])
def weights(request) -> str:
    """Every weight-dependent block test runs on the checkpoint and on seeded random weights of its shapes, each
    against its own official capture.

    Random weights move the activations away from the trained distribution, so a numerics bug that the trained
    weights happen to hide shows up in one of the two; `-k checkpoint` or `-k random` selects one.
    """
    return request.param


# `model_dir` and `cfg` override tests/conftest.py's. Both are redefined so that each is cached per `weights` value: a
# parent session fixture depending on an overridden one would keep its first value.
@pytest.fixture(scope="session")
def model_dir(weights, tmp_path_factory):
    checkpoint = resolve_model_dir()
    if weights == "checkpoint":
        return checkpoint
    return make_random_checkpoint(checkpoint, tmp_path_factory.mktemp("random_checkpoint"), seed=cases.RANDOM_SEED)


@pytest.fixture(scope="session")
def cfg(model_dir):
    return load_config(model_dir)


@pytest.fixture(scope="module")
def blocks(weights) -> dict:
    """The official single-block goldens of `weights`, with their inputs."""
    return load(cases.BLOCKS, weights)
