# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The official NVlabs model and its input preparation, for the scripts that run in the capture environment."""

import json
import re
from pathlib import Path

from transformers.initialization import no_init_weights

from alpamayo2_edge.config import Alpamayo2EdgeConfig, normalize_checkpoint_config
from alpamayo2_edge.helper import prepare_model_inputs
from alpamayo2_edge.models.alpamayo2_edge import Alpamayo2Edge
from alpamayo2_edge.models.utils import fuse_traj_tokens
from models.experimental.alpamayo2_edge.common.weights import load_weights

_LAYER_KEY = re.compile(r"\.layers\.(\d+)\.")


def official_config(model_dir: Path, num_layers: int | None) -> Alpamayo2EdgeConfig:
    """The checkpoint's config as the official package reads it, in fp32 with SDPA attention, cut to `num_layers`
    vision, LM and expert layers."""
    config = Alpamayo2EdgeConfig(**normalize_checkpoint_config(json.loads((model_dir / "config.json").read_text())))
    config._name_or_path = str(model_dir)
    config.set_dtype("float32")
    config._attn_implementation = "sdpa"
    if num_layers is not None:
        config.vlm_config.vision_config.num_hidden_layers = num_layers
        config.vlm_config.text_config.num_hidden_layers = num_layers
        config.expert_config.llm_config.num_hidden_layers = num_layers
    return config


def load_official(model_dir: Path, num_layers: int | None) -> Alpamayo2Edge:
    """The official model in fp32 with SDPA attention, eval mode, cut to `num_layers` vision, LM and expert layers.

    Weights come through `load_weights`, so a random checkpoint from `make_random_checkpoint` loads too.
    """
    with no_init_weights():
        model = Alpamayo2Edge(official_config(model_dir, num_layers))
    state = {
        name: tensor
        for name, tensor in load_weights(model_dir, "").items()
        if num_layers is None or (match := _LAYER_KEY.search(name)) is None or int(match[1]) < num_layers
    }
    model.load_state_dict(state, strict=True)
    return model.float().eval()


def official_inputs(model: Alpamayo2Edge, sample: dict) -> tuple[dict, dict]:
    """The official prepared sample, and the `ModelInputs` fields the TT model takes, from the official path."""
    prepared = prepare_model_inputs(sample, model.config, model.tokenizer)
    tokenized = prepared["tokenized_data"]
    history = {key: prepared[key] for key in ("ego_history_xyz", "ego_history_rot")}
    input_ids = fuse_traj_tokens(
        model.history_traj_tokenizer,
        model.future_traj_tokenizer,
        tokenized["input_ids"],
        history,
        model.config.traj_ids,
    )
    position_ids, rope_deltas = model.vlm.model.get_rope_index(
        input_ids,
        tokenized["mm_token_type_ids"],
        image_grid_thw=tokenized["image_grid_thw"],
        attention_mask=tokenized["attention_mask"],
    )
    fields = {
        "input_ids": input_ids,
        "attention_mask": tokenized["attention_mask"],
        "mm_token_type_ids": tokenized["mm_token_type_ids"],
        "patches": tokenized["pixel_values"],
        "image_grid_thw": tokenized["image_grid_thw"],
        "position_ids": position_ids,
        "rope_deltas": rope_deltas,
        "ego_history_xyz": history["ego_history_xyz"][:, 0],
        "ego_history_rot": history["ego_history_rot"][:, 0],
    }
    return prepared, fields
