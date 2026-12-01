# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TT vision tower and projector against the official model's capture on one Blackhole P100."""

from dataclasses import replace

import pytest
from loguru import logger

from models.experimental.alpamayo2_edge.common.inputs import inputs_from
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tests._util import PCC, pcc
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.tests.conftest import P100_MESH
from models.experimental.alpamayo2_edge.tt.vision import (
    POS_EMBED_KEY,
    PosEmbedCache,
    TtProjector,
    TtVisionTower,
    identity_rope,
    vision_cu_seqlens,
)
from models.experimental.alpamayo2_edge.validation import cases
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality


@pytest.fixture(scope="module")
def visual_weights(model_dir):
    return load_weights(model_dir, "vlm.model.visual.")


@pytest.fixture(scope="module")
def projector_weights(model_dir):
    return load_weights(model_dir, "vlm.model.projector.")


@pytest.fixture(scope="module")
def blocks(weights) -> dict:
    return load(cases.BLOCKS, weights)


def _tt_tower(vcfg, pcfg, visual_weights, projector_weights, mesh_device) -> TtVisionTower:
    tower = TtVisionTower(vcfg, pcfg, mesh_device=mesh_device)
    tower.load_torch_state_dict(TtVisionTower.convert_state(visual_weights, projector_weights))
    return tower


@P100_MESH
def test_vision_block(mesh_device, cfg, visual_weights, projector_weights, blocks):
    """Block 0 over two images whose windows are not tile-aligned: a 20x36 grid and a 14x26 grid."""
    golden = blocks["vision_block"]
    rows = cases.BLOCK_CU_SEQLENS[-1]
    tower = _tt_tower(replace(cfg.vision, layers=1), cfg.projector, visual_weights, projector_weights, mesh_device)
    out = tower.blocks[0].forward(
        tensor.bf16_tensor(golden["x"], device=mesh_device),
        pos_embeds=identity_rope(rows, mesh_device=mesh_device),
        cu_seqlens=list(cases.BLOCK_CU_SEQLENS),
    )
    assert_quality(golden["out"], tensor.to_torch(out), pcc=PCC)


@P100_MESH
def test_projector(mesh_device, cfg, projector_weights, blocks):
    golden = blocks["projector"]
    projector = TtProjector(cfg.vision, cfg.projector, mesh_device=mesh_device)
    projector.load_torch_state_dict(projector_weights)
    out = tensor.to_torch(projector.forward(tensor.bf16_tensor(golden["x"], device=mesh_device)))
    assert out.shape == (cases.BLOCK_CU_SEQLENS[-1] // cfg.vision.merge**2, cfg.projector.out)
    assert_quality(golden["out"], out, pcc=PCC)


@P100_MESH
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("aspect", list(cases.ASPECTS))
def test_vision_tower(mesh_device, cfg, weights, visual_weights, projector_weights, aspect):
    inputs = inputs_from(load(cases.INPUTS)[aspect])
    patches, grid = inputs.patches, inputs.image_grid_thw
    golden = load(cases.VISION, weights)[aspect]
    n = patches.shape[0]
    cu_seqlens = vision_cu_seqlens(grid)
    logger.info(
        f"{aspect}: {cfg.vision.layers} blocks, grids {sorted(set(map(tuple, grid.tolist())))}, {n} patches, "
        f"{len(cu_seqlens) - 1} images"
    )

    tower = _tt_tower(cfg.vision, cfg.projector, visual_weights, projector_weights, mesh_device)
    pos_cache = PosEmbedCache(visual_weights[POS_EMBED_KEY], merge=cfg.vision.merge, mesh_device=mesh_device)
    tt_patches = tensor.bf16_tensor(patches, device=mesh_device)
    tt_pos = pos_cache.get(grid)
    assert pos_cache.get(grid) is tt_pos, "position embeddings must be uploaded once per grid"

    out = tensor.to_torch(tower.forward(tt_patches, tt_pos, cu_seqlens))
    assert out.shape == golden.shape
    logger.info(f"{aspect} tower+projector PCC {pcc(golden, out) * 100:.4f} %")
    assert_quality(golden, out, pcc=PCC)
