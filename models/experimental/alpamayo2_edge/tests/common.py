# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Configs, inputs, the reference model and checks shared by the vision tower, language model
and full model tests.

The observation is one capture of every camera of the driving profile, at its frame count
and the camera resolution, as random frames: a car driving straight on, seeing noise. The
reference runs in float32 on the checkpoint's bf16 weights.

``ALPAMAYO_VISION_NUM_LAYERS`` and ``ALPAMAYO_TEXT_NUM_LAYERS`` shorten the vision encoder and
the language model's decoder, the action expert's with it, for quick runs.
"""

import os
from functools import lru_cache

import torch
from loguru import logger

from models.common.utility_functions import comp_pcc
from models.experimental.alpamayo2_edge.config import PromptConfig, TextConfig, VisionConfig
from models.experimental.alpamayo2_edge.host.cameras import CAMERA_FRAME_COUNTS
from models.experimental.alpamayo2_edge.host.generation import mask_logits
from models.experimental.alpamayo2_edge.host.prompt import Observation, Prompt, build_prompt
from models.experimental.alpamayo2_edge.reference.model import VisionLanguageModel
from models.experimental.alpamayo2_edge.weights import load_hf_config, load_tokenizer

FRAME_HEIGHT, FRAME_WIDTH = 1080, 1920
# Camera by camera, oldest frame first: the order the prompt lists the frames in.
CAMERAS = [camera for camera, count in CAMERA_FRAME_COUNTS.items() for _ in range(count)]
# Capture times before the newest frame of the driving profile, for cameras with five and three frames.
FRAME_OFFSETS_US = {5: [-2_000_000, -1_000_000, -500_000, -100_000, 0], 3: [-1_000_000, -100_000, 0]}
HISTORY_STEPS, HISTORY_STEP_S, SPEED_MPS = 20, 0.1, 10.0
NAV_TEXT = "Continue straight."
# Single modules on the reference's own inputs; gates for outputs that compound layers are in
# vision_common.py, text_common.py and expert_common.py.
MODULE_PCC = 0.999


def _num_layers(variable: str) -> int | None:
    value = os.environ.get(variable)
    return int(value) if value else None


@lru_cache
def vision_config() -> VisionConfig:
    return VisionConfig.from_hf_config(load_hf_config(), num_hidden_layers=_num_layers("ALPAMAYO_VISION_NUM_LAYERS"))


@lru_cache
def text_config() -> TextConfig:
    return TextConfig.from_hf_config(load_hf_config(), num_hidden_layers=_num_layers("ALPAMAYO_TEXT_NUM_LAYERS"))


@lru_cache
def prompt_config() -> PromptConfig:
    return PromptConfig.from_hf_config(load_hf_config())


def is_most_likely(logits: torch.Tensor, token: int) -> bool:
    """Whether ``token`` has the highest allowed logit: bf16 logits can tie at the top, and a device top-k
    need not break the tie the way the host's argmax does."""
    allowed = mask_logits(logits.float(), prompt_config())
    return bool(allowed[token] == allowed.max())


@lru_cache
def driving_observation(nav_text: str = NAV_TEXT, seed: int = 0) -> Observation:
    """``seed`` draws the frames."""
    generator = torch.Generator().manual_seed(seed)
    frames = torch.randint(0, 256, (len(CAMERAS), 3, FRAME_HEIGHT, FRAME_WIDTH), dtype=torch.uint8, generator=generator)
    timestamps = [offset for count in CAMERA_FRAME_COUNTS.values() for offset in FRAME_OFFSETS_US[count]]
    history = torch.zeros(HISTORY_STEPS, 3)
    history[:, 0] = torch.arange(1 - HISTORY_STEPS, 1) * SPEED_MPS * HISTORY_STEP_S
    return Observation(
        frames=frames,
        cameras=torch.tensor(CAMERAS),
        timestamps_us=torch.tensor(timestamps),
        ego_history_xyz=history,
        nav_text=nav_text,
    )


@lru_cache
def driving_prompt(nav_text: str = NAV_TEXT, seed: int = 0) -> Prompt:
    return build_prompt(driving_observation(nav_text, seed), vision_config(), prompt_config(), load_tokenizer())


@lru_cache
def reference_model() -> VisionLanguageModel:
    return VisionLanguageModel.from_checkpoint(vision_config(), text_config())


def assert_pcc(expected, actual, pcc: float):
    passed, message = comp_pcc(expected, actual, pcc)
    logger.info(f"PCC {message} (required {pcc})")
    assert passed, f"PCC {message} below {pcc}"
