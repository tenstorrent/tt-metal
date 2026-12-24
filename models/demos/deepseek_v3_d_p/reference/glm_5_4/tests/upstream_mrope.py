# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Live GLM loop oracle. Run separately because this Transformers revision needs Python >=3.11."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def main() -> None:
    source = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(source))
    from transformers.models.glm_loop import configuration_glm_loop as config
    from transformers.models.glm_loop import modeling_glm_loop as model

    for module in (config, model):
        expected = source.joinpath(*module.__name__.split(".")).with_suffix(".py")
        assert Path(module.__file__).resolve() == expected, module.__file__

    # Only the vision merge factor and position helper are needed from the multimodal model.
    class Positions:
        get_vision_position_ids = model.GlmLoopModel.get_vision_position_ids
        config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))

    rotary = model.GlmLoopRotaryEmbedding(config.GlmLoopTextConfig())
    results = {}
    for name, (length, images) in json.load(sys.stdin).items():
        tokens = torch.zeros(1, length, dtype=torch.long)
        types = torch.zeros_like(tokens)
        grids = []
        for start, end, height, width in images:
            types[:, start:end] = 1
            grids.append([1, 2 * height, 2 * width])
        ids, delta = model.GlmLoopModel.get_rope_index(Positions(), tokens, types, image_grid_thw=torch.tensor(grids))
        cos, sin = rotary(torch.zeros(1), ids)
        q = (torch.arange(length * 2 * 64).reshape(1, length, 2, 64).float() % 43 - 21) / 13
        k = (torch.arange(length * 64).reshape(1, length, 1, 64).float() % 29 - 14) / 7
        mla = model.apply_rotary_pos_emb_interleave(q.transpose(1, 2), k.transpose(1, 2), cos, sin, unsqueeze_dim=1)
        index = model.apply_rotary_pos_emb_interleave(q, k, cos, sin, unsqueeze_dim=2)
        results[name] = ids, delta, cos, sin, q, k, mla, index
    torch.save(results, sys.argv[2])


if __name__ == "__main__":
    main()
