# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

import torch
from loguru import logger
from torchvision import models

SWIN_S_L1_SMALL_SIZE = 32768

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


def load_torch_model(torch_model, i=0, j=0, module="model", model_location_generator=None):
    if model_location_generator == None or "TT_GH_CI_INFRA" not in os.environ:
        model = models.swin_s(weights="IMAGENET1K_V1")
        state_dict = model.state_dict()
    else:
        weights_path = (
            model_location_generator("vision-models/swin_s", model_subdir="", download_if_ci_v2=True)
            / "swin_s-5e29d889.pth"
        )
        state_dict = torch.load(weights_path)

    if module == "mlp":
        mlp_state_dict = {k: v for k, v in state_dict.items() if (k.startswith(f"features.{i}.{j}.mlp."))}
        new_state_dict = {}
        keys = [name for name, parameter in torch_model.state_dict().items()]
        values = [parameter for name, parameter in mlp_state_dict.items()]

        for i in range(len(keys)):
            new_state_dict[keys[i]] = values[i]

    elif module == "patchmerging":
        patchmerging_state_dict = {k: v for k, v in state_dict.items() if (k.startswith(f"features.{i}."))}
        new_state_dict = {}
        keys = [name for name, parameter in torch_model.state_dict().items()]
        values = [parameter for name, parameter in patchmerging_state_dict.items()]

        for i in range(len(keys)):
            new_state_dict[keys[i]] = values[i]

    elif module == "attention":
        ds_state_dict = {k: v for k, v in state_dict.items() if (k.startswith(f"features.{i}.{j}.attn."))}
        new_state_dict = {}
        keys = [name for name, parameter in torch_model.state_dict().items()]
        values = [parameter for name, parameter in ds_state_dict.items()]

        for i in range(len(keys)):
            new_state_dict[keys[i]] = values[i]

    elif module == "transformer_block":
        ds_state_dict = {k: v for k, v in state_dict.items() if (k.startswith(f"features.{i}.{j}."))}
        new_state_dict = {}
        keys = [name for name, parameter in torch_model.state_dict().items()]
        values = [parameter for name, parameter in ds_state_dict.items()]

        for i in range(len(keys)):
            new_state_dict[keys[i]] = values[i]

    else:
        # A model with fewer blocks per stage takes the weights of the blocks it has.
        model_keys = torch_model.state_dict().keys()
        new_state_dict = {k: v for k, v in state_dict.items() if k in model_keys}

    torch_model.load_state_dict(new_state_dict)
    torch_model.eval()
    return torch_model
