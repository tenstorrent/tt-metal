# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the test modules."""

import dataclasses

import pytest
import torch

from models.experimental.alpamayo2_edge.common.config import num_layers_override
from models.experimental.alpamayo2_edge.tt.model_config import (
    FULL_PRECISION,
    TRACE_REGION_SIZE,
    Precision,
    precision_from_env,
)
from models.experimental.alpamayo2_edge.validation.cases import PCC

# What the tests build the model at: ALPAMAYO_PRECISION, LOW_PRECISION by default.
PRECISION = precision_from_env()

TEXT_PRECISION = ("prefill", "decode", "decode_weights", "lm_head_weights", "kv_cache")
VISION_PRECISION = ("vision", "vision_activations")
# The expert attends over the cache, so its dtype counts too.
EXPERT_PRECISION = ("expert", "expert_weights", "kv_cache")


def gate(full: float, lowered: float, fields: tuple[str, ...] = ()) -> float:
    """``full`` while each ``Precision`` field in ``fields`` (every field if none) is at ``FULL_PRECISION``,
    else ``lowered``. ``FULL_PRECISION`` holds every field's highest value, so no setting is above it."""
    names = fields or tuple(f.name for f in dataclasses.fields(Precision))
    return full if all(getattr(PRECISION, n) == getattr(FULL_PRECISION, n) for n in names) else lowered


# Per-step logits of the language model, alone or after the vision tower. Lowered on purpose below the standard
# cases.PCC when the text or vision blocks run below FULL_PRECISION: at the default precision single steps drop
# to about 0.93.
LOGITS_PCC = gate(PCC, 0.90, TEXT_PRECISION + VISION_PRECISION)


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
