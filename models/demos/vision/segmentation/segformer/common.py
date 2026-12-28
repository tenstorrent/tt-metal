# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os
import re
import zipfile
from pathlib import Path

import torch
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


def load_config(config_name="configs/segformer_semantic_config.json"):
    """The model config, with at most SEGFORMER_NUM_LAYERS blocks in each encoder stage when it is set.

    Every stage is kept, as the decoder takes all of their outputs. The blocks of a stage are identical, so a
    reduced model still runs every kernel of the full one, but it is not the trained model. The reference and the
    TTNN model are both built from this config, so they are reduced the same way.
    """
    script_dir = Path(__file__).parent.resolve()
    config_path = script_dir / config_name
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    config = AutoConfig.from_pretrained(config_path)
    num_layers = num_layers_from_env()
    if num_layers is not None:
        config.depths = [min(depth, num_layers) for depth in config.depths]
        logger.info(f"SegFormer blocks per stage: {config.depths} ({NUM_LAYERS_ENV}={num_layers})")
    return config


def _segformer_ckpt_key_to_reference(k):
    """Map a transformers-5.x Segformer checkpoint key to this demo's reference-model key name.

    transformers 5.x refactored the HF Segformer state_dict: it renamed the encoder containers
    (``encoder.{patch_embeddings,block,layer_norm}.{i}`` -> ``stages.{i}.{patch_embeddings,blocks,
    layer_norm}``), the attention/mlp submodules (``self.{query,key,value}``/``output.dense`` ->
    ``{q,k,v,o}_proj``; ``sr``/``self.layer_norm`` -> ``sequence_reduction.*``; ``layer_norm_1/2``
    -> ``layernorm_before/after``; ``mlp.dense1/2`` -> ``mlp.fc1/2``) and the decode head
    (``decode_head.linear_c`` -> ``decode_head.linear_projections``). The CI .pth carries the new
    (5.x) names while the reference model uses the original names, so remap new -> old by name
    (parameter shapes are identical). Order: most-specific submodule renames first.
    """
    k = k.replace("attention.sequence_reduction.sequence_reduction", "attention.self.sr")
    k = k.replace("attention.sequence_reduction.layer_norm", "attention.self.layer_norm")
    k = k.replace("attention.q_proj", "attention.self.query")
    k = k.replace("attention.k_proj", "attention.self.key")
    k = k.replace("attention.v_proj", "attention.self.value")
    k = k.replace("attention.o_proj", "attention.output.dense")
    k = k.replace("layernorm_before", "layer_norm_1")
    k = k.replace("layernorm_after", "layer_norm_2")
    k = k.replace("mlp.fc1", "mlp.dense1")
    k = k.replace("mlp.fc2", "mlp.dense2")
    k = re.sub(r"segformer\.stages\.(\d+)\.patch_embeddings\.", r"segformer.encoder.patch_embeddings.\1.", k)
    k = re.sub(r"segformer\.stages\.(\d+)\.blocks\.(\d+)\.", r"segformer.encoder.block.\1.\2.", k)
    k = re.sub(r"segformer\.stages\.(\d+)\.layer_norm\.", r"segformer.encoder.layer_norm.\1.", k)
    k = re.sub(r"decode_head\.linear_projections\.(\d+)\.", r"decode_head.linear_c.\1.", k)
    return k


def _name_under_prefix(key, prefix):
    """The part of key after prefix, when prefix spans whole dot-separated names of key, or else None:
    ``block.2.1`` covers ``encoder.block.2.1.mlp`` but not ``encoder.block.2.10.mlp``."""
    marker = "." + prefix.strip(".") + "."
    position = ("." + key).find(marker)
    if position < 0:
        return None
    return ("." + key)[position + len(marker) :]


def _reference_state_dict(reference_model, state_dict, target_prefix):
    """The checkpoint's weights under reference_model's parameter names.

    The checkpoint keys are first renamed to the reference names (``_segformer_ckpt_key_to_reference``;
    a no-op for checkpoints that already use them), then narrowed to those under target_prefix (as whole names), the
    reference names of the module's weights in the whole model. Each parameter of reference_model takes
    the one key whose part after target_prefix is its name, or else ends with it.
    """
    checkpoint = {}
    for key, value in state_dict.items():
        key = _segformer_ckpt_key_to_reference(key)
        if not target_prefix:
            checkpoint[key] = value
            continue
        name = _name_under_prefix(key, target_prefix)
        if name is not None:
            checkpoint[name] = value

    new_state_dict = {}
    for name in reference_model.state_dict():
        if name in checkpoint:
            new_state_dict[name] = checkpoint[name]
            continue
        matches = [key for key in checkpoint if key.endswith("." + name)]
        if len(matches) != 1:
            raise KeyError(
                f"{len(matches)} checkpoint weights match {name!r} under prefix {target_prefix!r}"
                + (f": {matches}" if matches else "")
            )
        new_state_dict[name] = checkpoint[matches[0]]
    return new_state_dict


def load_torch_model(reference_model, target_prefix, module="semantic_sub", model_location_generator=None):
    if model_location_generator == None or "TT_GH_CI_INFRA" not in os.environ:
        if module == "image_classification":
            torch_model = SegformerForImageClassification.from_pretrained("nvidia/mit-b0")
        elif module == "semantic_sub":
            torch_model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
        state_dict = torch_model.state_dict()
    else:
        if module == "image_classification":
            weights = (
                model_location_generator(
                    "vision-models/segformer-classification", model_subdir="", download_if_ci_v2=True
                )
                / "pytorch_model.bin"
            )
        elif module == "semantic_sub":
            weights = (
                model_location_generator(
                    "vision-models/segformer-segmentation", model_subdir="", download_if_ci_v2=True
                )
                / "segformer_b0_ade_512_512.pth"
            )
        state_dict = torch.load(weights)

    reference_model.load_state_dict(_reference_state_dict(reference_model, state_dict, target_prefix))
    reference_model.eval()
    return reference_model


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
