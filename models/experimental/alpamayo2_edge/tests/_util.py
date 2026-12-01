# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the test modules."""

import pytest
import torch

from models.experimental.alpamayo2_edge.common.config import num_layers_override

# Bring-up floor for every PCC gate; the measured values are in the README.
PCC = 0.99

# For a tests/pcc/ test whose result does not depend on the weights: tests/pcc/conftest.py deselects its random-weights
# run, so it runs once, on the checkpoint.
weights_agnostic = pytest.mark.weights_agnostic

full_depth_only = pytest.mark.skipif(
    num_layers_override() is not None,
    reason="pins a full-depth result; ALPAMAYO_NUM_LAYERS builds a shallower model",
)


def pcc(golden: torch.Tensor, actual: torch.Tensor) -> float:
    """Pearson correlation in fp64, for logging; gates use `assert_quality`, which also rejects NaN."""
    stacked = torch.stack([golden.flatten().double(), actual.flatten().double()])
    return torch.corrcoef(stacked)[0, 1].item()
