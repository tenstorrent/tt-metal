# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os
import zipfile

import requests
from loguru import logger
from PIL import Image
from transformers import AutoConfig, SegformerForImageClassification, SegformerForSemanticSegmentation

NUM_LAYERS_ENV = "SEGFORMER_NUM_LAYERS"
VARIANT_ENV = "SEGFORMER_VARIANT"
DEFAULT_VARIANT = "b0"

# The Hugging Face models of each SegFormer variant: semantic segmentation over the 150 ADE20K classes and image
# classification over 1000 classes, which share the encoder. The variants differ in their channels per stage, blocks
# per stage and decoder width, which the model reads from their configs.
SEGFORMER_VARIANTS = {
    "b0": ("nvidia/segformer-b0-finetuned-ade-512-512", "nvidia/mit-b0"),
    "b1": ("nvidia/segformer-b1-finetuned-ade-512-512", "nvidia/mit-b1"),
    "b2": ("nvidia/segformer-b2-finetuned-ade-512-512", "nvidia/mit-b2"),
    "b3": ("nvidia/segformer-b3-finetuned-ade-512-512", "nvidia/mit-b3"),
    "b4": ("nvidia/segformer-b4-finetuned-ade-512-512", "nvidia/mit-b4"),
    "b5": ("nvidia/segformer-b5-finetuned-ade-640-640", "nvidia/mit-b5"),
}
# The side of the square images each variant's segmentation model was fine-tuned on, which its image processor resizes
# to: the tests, the runner and the evaluation run at it. The classification models' processors resize to 512.
INPUT_SIZES = {"b0": 512, "b1": 512, "b2": 512, "b3": 512, "b4": 512, "b5": 640}

# The image of the whole-model PCC checks: two cats on a couch, from the COCO validation set.
SAMPLE_IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
# Trace region of the tests that capture the segmentation model: B5 at 640x640 records 26.5 MB of trace buffers.
TRACE_REGION_SIZE = 28 * 1024 * 1024

_MODEL_CLASSES = {
    "semantic_sub": SegformerForSemanticSegmentation,
    "image_classification": SegformerForImageClassification,
}


def variant_from_env():
    """SEGFORMER_VARIANT, one of SEGFORMER_VARIANTS' keys, or DEFAULT_VARIANT when it is unset."""
    variant = os.environ.get(VARIANT_ENV) or DEFAULT_VARIANT
    if variant not in SEGFORMER_VARIANTS:
        raise ValueError(f"{VARIANT_ENV} must be one of {', '.join(SEGFORMER_VARIANTS)}, got {variant!r}")
    return variant


def hf_model_name(module="semantic_sub", variant=None):
    """The Hugging Face model of module ("semantic_sub" or "image_classification") for variant, SEGFORMER_VARIANT
    by default."""
    semantic, classification = SEGFORMER_VARIANTS[variant_from_env() if variant is None else variant]
    return semantic if module == "semantic_sub" else classification


def input_size(variant=None):
    """The input side of variant, SEGFORMER_VARIANT by default."""
    return INPUT_SIZES[variant_from_env() if variant is None else variant]


def num_layers_from_env():
    """The number of blocks per stage SEGFORMER_NUM_LAYERS asks for, or None when it is unset."""
    value = os.environ.get(NUM_LAYERS_ENV)
    if value is None or value == "":
        return None
    num_layers = int(value)
    if num_layers < 1:
        raise ValueError(f"{NUM_LAYERS_ENV} must be at least 1, got {num_layers}")
    return num_layers


def sample_image():
    """The image at SAMPLE_IMAGE_URL."""
    return Image.open(requests.get(SAMPLE_IMAGE_URL, stream=True, timeout=30).raw)


def semantic_pcc_threshold(config, model_location_generator=None):
    """PCC threshold of the segmentation logits on sample_image() for the model of config.

    With fewer blocks per stage the decoder takes features it was not trained on, and its logits match less closely.
    A SEGFORMER_NUM_LAYERS cap at or above a stage's depth leaves the model whole, at the full threshold.
    """
    full = load_config(model_location_generator=model_location_generator, full_depth=True)
    return 0.97 if list(config.depths) != list(full.depths) else 0.979


def _model_location(module, model_location_generator, variant):
    model_name = hf_model_name(module, variant)
    if model_location_generator is not None and "TT_GH_CI_INFRA" in os.environ:
        return str(model_location_generator(model_name, download_if_ci_v2=True))
    return model_name


def load_config(module="semantic_sub", model_location_generator=None, full_depth=False, variant=None):
    """The Hugging Face config of module for variant (SEGFORMER_VARIANT by default), with at most
    SEGFORMER_NUM_LAYERS blocks in each encoder stage when it is set.

    Every stage is kept, as the decoder takes all of their outputs. The blocks of a stage are identical, so a
    reduced model still runs every kernel of the full one, but it is not the trained model. The reference and the
    TTNN model are both built from this config, so they are reduced the same way. full_depth keeps every block,
    for the tests of a single block.
    """
    config = AutoConfig.from_pretrained(_model_location(module, model_location_generator, variant))
    num_layers = None if full_depth else num_layers_from_env()
    if num_layers is not None:
        config.depths = [min(depth, num_layers) for depth in config.depths]
    logger.info(
        f"SegFormer {variant_from_env() if variant is None else variant} ({hf_model_name(module, variant)}), "
        f"blocks per stage: {config.depths}" + (f" ({NUM_LAYERS_ENV}={num_layers})" if num_layers else "")
    )
    return config


def load_torch_model(module="semantic_sub", model_location_generator=None, full_depth=False, variant=None):
    """The Hugging Face reference model of variant (SEGFORMER_VARIANT by default) with its trained weights, built
    from load_config.

    module is "semantic_sub" (the semantic segmentation model) or "image_classification" (the encoder with a
    classification head). Tests of a part of the model take the matching submodule of the semantic one; those of
    a single block pass full_depth, so that every block is there whatever SEGFORMER_NUM_LAYERS is.
    """
    location = _model_location(module, model_location_generator, variant)
    config = load_config(module, model_location_generator, full_depth=full_depth, variant=variant)
    model = _MODEL_CLASSES[module].from_pretrained(location, config=config)
    return model.eval()


def stage_side(config, stage, side=None):
    """The side of stage's token map for a side x side image, input_size() by default: each stage's patch embedding
    divides the side by its stride, rounding up as its padded convolution does."""
    side = input_size() if side is None else side
    for stride in config.strides[: stage + 1]:
        side = -(-side // stride)
    return side


def download_and_unzip_dataset(model_location_generator, dataset_path, dataset_name):
    if model_location_generator == None or "TT_GH_CI_INFRA" not in os.environ:
        if not os.path.exists(f"models/demos/vision/segmentation/segformer/demo/{dataset_name}"):
            os.system("bash models/demos/vision/segmentation/segformer/demo/data_download.sh")
        return f"models/demos/vision/segmentation/segformer/demo/{dataset_name}"
    else:
        zip_path = (
            model_location_generator(f"vision-models/{dataset_path}", model_subdir="", download_if_ci_v2=True)
            / f"{dataset_name}.zip"
        )
        extract_dir = zip_path.parent / f"{dataset_name}"

        if not extract_dir.exists():
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(extract_dir)
        file_path = str(extract_dir / dataset_name)
        return file_path
