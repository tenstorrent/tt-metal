# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TT vision tower and projector against the official model's capture on one Blackhole P100."""


import pytest
from loguru import logger

from models.experimental.alpamayo2_edge.common.inputs import inputs_from
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tests._util import PCC, pcc
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.common.vision import vision_cu_seqlens
from models.experimental.alpamayo2_edge.tt.vision import (
    POS_EMBED_KEY,
    TtProjector,
    TtVisionTower,
    identity_rope,
    vision_block,
)
from models.experimental.alpamayo2_edge.validation import cases
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality


def test_vision_block(device, cfg, model_dir, blocks):
    """Block 0 over two images whose windows are not tile-aligned: a 20x36 grid and a 14x26 grid."""
    golden = blocks["vision_block"]
    rows = cases.BLOCK_CU_SEQLENS[-1]
    visual = load_weights(model_dir, "vlm.model.visual.", num_layers=1)
    del visual[POS_EMBED_KEY]
    state = TtVisionTower.convert_state(visual, projector={})
    block = vision_block(cfg.vision, device=device)
    block.load_torch_state_dict({k.removeprefix("blocks.0."): v for k, v in state.items() if k.startswith("blocks.0.")})
    out = block.forward(
        tensor.bf16_tensor(golden["x"], device=device),
        pos_embeds=identity_rope(rows, device=device, head_dim=cfg.vision.hidden // cfg.vision.heads),
        cu_seqlens=list(cases.BLOCK_CU_SEQLENS),
    )
    assert_quality(golden["out"], tensor.to_torch(out), pcc=PCC)


def test_projector(device, cfg, model_dir, blocks):
    golden = blocks["projector"]
    projector = TtProjector(cfg.vision, cfg.projector, device=device)
    state = TtVisionTower.convert_state({}, projector=load_weights(model_dir, "vlm.model.projector."))
    projector.load_torch_state_dict({k.removeprefix("projector."): v for k, v in state.items()})
    out = tensor.to_torch(projector.forward(tensor.bf16_tensor(golden["x"], device=device)))
    assert out.shape == (cases.BLOCK_CU_SEQLENS[-1] // cfg.vision.merge**2, cfg.projector.out)
    assert_quality(golden["out"], out, pcc=PCC)


@pytest.mark.timeout(1500)
@pytest.mark.parametrize("aspect", list(cases.ASPECTS))
def test_vision_tower(device, cfg, weights, aspect):
    inputs = inputs_from(load(cases.INPUTS)[aspect])
    patches, grid = inputs.patches, inputs.image_grid_thw
    golden = load(cases.VISION, weights)[aspect]
    n = patches.shape[0]
    cu_seqlens = vision_cu_seqlens(grid)
    logger.info(
        f"{aspect}: {cfg.vision.layers} blocks, grids {sorted(set(map(tuple, grid.tolist())))}, {n} patches, "
        f"{len(cu_seqlens) - 1} images"
    )

    tower = TtVisionTower.from_checkpoint(cfg, device=device)
    out = tensor.to_torch(tower.forward(tensor.bf16_tensor(patches, device=device), grid))
    assert tower.pos_embeds.get(grid) is tower.pos_embeds.get(grid), "position embeddings must be uploaded once"
    assert out.shape == golden.shape
    logger.info(f"{aspect} tower+projector PCC {pcc(golden, out) * 100:.4f} %")
    assert_quality(golden, out, pcc=PCC)
