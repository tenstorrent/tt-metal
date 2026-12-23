# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

import ttnn
from loguru import logger
from PIL import Image
from transformers import SwinConfig, SwinForImageClassification, ViTImageProcessor

SWIN_L1_SMALL_SIZE = 32768

# The Hugging Face classifiers of the Swin v1 variants. All of them split the image into 4x4 patches and attend
# within 7x7 windows; they differ in width, blocks per stage and heads, which the model reads from their configs.
SWIN_VARIANTS = {
    "tiny": "microsoft/swin-tiny-patch4-window7-224",
    "small": "microsoft/swin-small-patch4-window7-224",
    "base": "microsoft/swin-base-patch4-window7-224",
    "large": "microsoft/swin-large-patch4-window7-224",
}
# Math fidelity of the matmuls and the conv. HiFi2 multiplies with every mantissa bit of the first operand; with
# LoFi the pretrained classifiers' PCC drops below 0.98 at 224x224.
SWIN_MATH_FIDELITY = ttnn.MathFidelity.HiFi2
VARIANT_ENV = "SWIN_VARIANT"
DEFAULT_VARIANT = "small"
NUM_LAYERS_ENV = "SWIN_NUM_LAYERS"


def variant_from_env():
    """SWIN_VARIANT, one of SWIN_VARIANTS' keys, or DEFAULT_VARIANT when it is unset."""
    variant = os.environ.get(VARIANT_ENV) or DEFAULT_VARIANT
    if variant not in SWIN_VARIANTS:
        raise ValueError(f"{VARIANT_ENV} must be one of {', '.join(SWIN_VARIANTS)}, got {variant!r}")
    return variant


def num_layers_from_env():
    """SWIN_NUM_LAYERS as an int of at least 1, or None when it is unset."""
    value = os.environ.get(NUM_LAYERS_ENV)
    if value is None or value == "":
        return None
    num_layers = int(value)
    if num_layers < 1:
        raise ValueError(f"{NUM_LAYERS_ENV} must be at least 1, got {num_layers}")
    return num_layers


def capped_depths(depths):
    """Blocks per stage: depths, each capped at SWIN_NUM_LAYERS when it is set.

    Every stage and patch merging still runs, so a reduced model runs every kernel of the full one, but it is not
    the trained classifier. Blocks alternate between regular and shifted windows, so 1 leaves out the shifted
    ones and 2 is the smallest count that runs both.
    """
    num_layers = num_layers_from_env()
    return list(depths) if num_layers is None else [min(depth, num_layers) for depth in depths]


def load_torch_model(model_location_generator=None, use_pretrained_weight=True, variant=None, full_depth=False):
    """The Hugging Face classifier of a Swin v1 variant, the reference for the TT model.

    ``variant`` defaults to SWIN_VARIANT. The blocks per stage are the variant's, capped at SWIN_NUM_LAYERS unless
    ``full_depth``; a model with fewer blocks per stage takes the weights of the blocks it has. With
    ``use_pretrained_weight`` it carries the variant's pretrained weights; otherwise the same architecture with
    Hugging Face's random initialization.
    """
    variant = variant_from_env() if variant is None else variant
    hf_model = SWIN_VARIANTS[variant]
    if model_location_generator is None or "TT_GH_CI_INFRA" not in os.environ:
        model_name = hf_model
    else:
        model_name = str(model_location_generator(hf_model, download_if_ci_v2=True))
    config = SwinConfig.from_pretrained(model_name)
    depths = list(config.depths) if full_depth else capped_depths(config.depths)
    num_layers = num_layers_from_env()
    logger.info(
        f"Swin {variant} ({hf_model}), blocks per stage: {depths}"
        + (f" ({NUM_LAYERS_ENV}={num_layers})" if num_layers and not full_depth else "")
    )
    if use_pretrained_weight:
        model = SwinForImageClassification.from_pretrained(model_name, depths=depths)
    else:
        config.depths = depths
        model = SwinForImageClassification(config)
    return model.eval()


def model_args(config):
    """The TtSwinTransformer arguments that come from a Hugging Face SwinConfig."""
    return dict(
        patch_size=[config.patch_size, config.patch_size],
        embed_dim=config.embed_dim,
        depths=list(config.depths),
        num_heads=list(config.num_heads),
        window_size=[config.window_size, config.window_size],
        mlp_ratio=config.mlp_ratio,
    )


def image_processor(resolution=224):
    """The image processor of the Swin v1 classifiers (their preprocessor_config.json, the same for every variant),
    at resolution: it resizes the whole image to resolution x resolution with bicubic interpolation, without
    cropping, and normalizes it with the training set's mean and std."""
    return ViTImageProcessor(
        size={"height": resolution, "width": resolution},
        resample=Image.BICUBIC,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )


def get_batch(data_loader, resolution=224):
    """The next batch of data_loader as (images, labels), preprocessed as the Hugging Face model's inputs are."""
    examples = next(data_loader)
    images = [example.image.convert("RGB") for example in examples]
    pixel_values = image_processor(resolution)(images=images, return_tensors="pt").pixel_values
    return pixel_values, [example.label for example in examples]
