# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the test modules."""

import pytest
import torch

from models.experimental.alpamayo2_edge.common.config import num_layers_override
from models.experimental.alpamayo2_edge.tt.model_config import TRACE_REGION_SIZE

# For a tests/pcc/ test that runs on the checkpoint only: tests/pcc/conftest.py does not collect its random-weights
# run. Each use says why.
checkpoint_only = pytest.mark.checkpoint_only

full_depth_only = pytest.mark.skipif(
    num_layers_override() is not None,
    reason="pins a full-depth result; ALPAMAYO_NUM_LAYERS builds a shallower model",
)


def pcc(golden: torch.Tensor, actual: torch.Tensor) -> float:
    """Pearson correlation in fp64, for logging; gates use `assert_quality`, which also rejects NaN."""
    stacked = torch.stack([golden.flatten().double(), actual.flatten().double()])
    return torch.corrcoef(stacked)[0, 1].item()


traced_model = pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION_SIZE}], indirect=True)
