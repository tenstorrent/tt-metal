# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the test modules."""

import dataclasses

import pytest
import torch

from models.experimental.alpamayo2_edge.common.config import num_layers_override
from models.experimental.alpamayo2_edge.common.inputs import ModelInputs
from models.experimental.alpamayo2_edge.tt.model_config import (
    FULL_PRECISION,
    TRACE_REGION_SIZE,
    Precision,
    precision_from_env,
)
from models.experimental.alpamayo2_edge.tt.vision.frames import select_frames
from models.experimental.alpamayo2_edge.validation.cases import PCC
from models.experimental.alpamayo2_edge.validation.samples import CAMERA_FRAME_COUNTS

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


def stream_tick(inputs: ModelInputs, tick: int) -> tuple[ModelInputs, list[tuple[int, int]]]:
    """The test sample as a stream's prompt at ``tick``, with a (camera index, capture) key per frame.

    The sample lists each camera's frames together, in ``CAMERA_FRAME_COUNTS`` order, at one grid per camera; the
    prompt keeps its text and grids. At each tick every camera's frames move one capture on. Each capture gets
    its own random pixels, at the sample's scale and drawn from its key, so a key always names the same pixels
    and no capture resembles the one whose slot it takes.
    """
    grids = inputs.image_grid_thw.split(list(CAMERA_FRAME_COUNTS.values()))
    assert all((g == g[0]).all() for g in grids), "the sample lists each camera's frames together"
    mean, std = inputs.patches.mean(), inputs.patches.std()
    frames, keys, start = [], [], 0
    for camera_index, count in enumerate(CAMERA_FRAME_COUNTS.values()):
        shape = select_frames(inputs.patches, inputs.image_grid_thw, [start]).shape
        for capture in range(tick, tick + count):
            generator = torch.Generator().manual_seed(camera_index * 1_000_003 + capture)
            frames.append(torch.randn(shape, generator=generator, dtype=inputs.patches.dtype) * std + mean)
            keys.append((camera_index, capture))
        start += count
    return dataclasses.replace(inputs, patches=torch.cat(frames)), keys
