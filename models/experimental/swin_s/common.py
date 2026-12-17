# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

from loguru import logger
from transformers import SwinConfig, SwinForImageClassification

SWIN_S_L1_SMALL_SIZE = 32768

SWIN_S_HF_MODEL = "microsoft/swin-small-patch4-window7-224"

# Blocks in each of Swin-S's four stages.
SWIN_S_DEPTHS = [2, 2, 18, 2]
NUM_LAYERS_ENV = "SWIN_NUM_LAYERS"


def num_layers_from_env():
    """SWIN_NUM_LAYERS as an int of at least 1, or None when it is unset."""
    value = os.environ.get(NUM_LAYERS_ENV)
    if value is None or value == "":
        return None
    num_layers = int(value)
    if num_layers < 1:
        raise ValueError(f"{NUM_LAYERS_ENV} must be at least 1, got {num_layers}")
    return num_layers


def swin_s_depths():
    """Blocks per stage: SWIN_S_DEPTHS, each capped at SWIN_NUM_LAYERS when it is set.

    Every stage and patch merging still runs, so a reduced model runs every kernel of the full one, but it is not
    the trained classifier. Blocks alternate between regular and shifted windows, so 1 leaves out the shifted
    ones and 2 is the smallest count that runs both.
    """
    num_layers = num_layers_from_env()
    depths = SWIN_S_DEPTHS if num_layers is None else [min(depth, num_layers) for depth in SWIN_S_DEPTHS]
    logger.info(f"Swin-S blocks per stage: {depths}" + (f" ({NUM_LAYERS_ENV}={num_layers})" if num_layers else ""))
    return depths


def load_torch_model(model_location_generator=None, use_pretrained_weight=True, depths=None):
    """The Hugging Face Swin-S classifier, the reference for the TT model, with ``depths`` blocks per stage.

    With ``use_pretrained_weight`` it carries the ImageNet-1k weights of SWIN_S_HF_MODEL; otherwise the same
    architecture with Hugging Face's random initialization. ``depths`` defaults to swin_s_depths(); a model with
    fewer blocks per stage takes the weights of the blocks it has.
    """
    if model_location_generator is None or "TT_GH_CI_INFRA" not in os.environ:
        model_name = SWIN_S_HF_MODEL
    else:
        model_name = str(model_location_generator(SWIN_S_HF_MODEL, download_if_ci_v2=True))
    depths = swin_s_depths() if depths is None else depths
    if use_pretrained_weight:
        model = SwinForImageClassification.from_pretrained(model_name, depths=depths)
    else:
        model = SwinForImageClassification(SwinConfig.from_pretrained(model_name, depths=depths))
    return model.eval()
