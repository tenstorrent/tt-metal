# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os
import zipfile
from pathlib import Path

from loguru import logger
from transformers import AutoConfig, SegformerForImageClassification, SegformerForSemanticSegmentation

NUM_LAYERS_ENV = "SEGFORMER_NUM_LAYERS"


def num_layers_from_env():
    """The number of blocks per stage SEGFORMER_NUM_LAYERS asks for, or None when it is unset."""
    value = os.environ.get(NUM_LAYERS_ENV)
    if value is None or value == "":
        return None
    num_layers = int(value)
    if num_layers < 1:
        raise ValueError(f"{NUM_LAYERS_ENV} must be at least 1, got {num_layers}")
    return num_layers


def load_config(config_name="configs/segformer_semantic_config.json", full_depth=False):
    """The model config, with at most SEGFORMER_NUM_LAYERS blocks in each encoder stage when it is set.

    Every stage is kept, as the decoder takes all of their outputs. The blocks of a stage are identical, so a
    reduced model still runs every kernel of the full one, but it is not the trained model. The reference and the
    TTNN model are both built from this config, so they are reduced the same way. full_depth keeps every block,
    for the tests of a single block.
    """
    script_dir = Path(__file__).parent.resolve()
    config_path = script_dir / config_name
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    config = AutoConfig.from_pretrained(config_path)
    num_layers = None if full_depth else num_layers_from_env()
    if num_layers is not None:
        config.depths = [min(depth, num_layers) for depth in config.depths]
        logger.info(f"SegFormer blocks per stage: {config.depths} ({NUM_LAYERS_ENV}={num_layers})")
    return config


SEMANTIC_HF_MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"
CLASSIFICATION_HF_MODEL = "nvidia/mit-b0"

_MODELS = {
    "semantic_sub": (
        SegformerForSemanticSegmentation,
        SEMANTIC_HF_MODEL,
        "configs/segformer_semantic_config.json",
    ),
    "image_classification": (
        SegformerForImageClassification,
        CLASSIFICATION_HF_MODEL,
        "configs/segformer_img_classification_config.json",
    ),
}


def load_torch_model(module="semantic_sub", model_location_generator=None, full_depth=False):
    """The Hugging Face reference model with its trained weights, built from load_config.

    module is "semantic_sub" (the semantic segmentation model) or "image_classification" (the encoder with a
    classification head). Tests of a part of the model take the matching submodule of the semantic one; those of
    a single block pass full_depth, so that every block is there whatever SEGFORMER_NUM_LAYERS is.
    """
    model_class, model_name, config_name = _MODELS[module]
    if model_location_generator is not None and "TT_GH_CI_INFRA" in os.environ:
        model_name = str(model_location_generator(model_name, download_if_ci_v2=True))
    model = model_class.from_pretrained(model_name, config=load_config(config_name, full_depth=full_depth))
    return model.eval()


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
