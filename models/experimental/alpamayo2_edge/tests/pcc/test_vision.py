# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TT vision tower and projector against the official model's capture on one Blackhole P100."""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.alpamayo2_edge.common.inputs import inputs_from
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tests._util import PRECISION, VISION_PRECISION, gate, pcc
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.tt.text.model_config import PREFILL_INPUT_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.vision.attention import heads_width
from models.experimental.alpamayo2_edge.tt.vision.attention_layout import FrameLayoutCache
from models.experimental.alpamayo2_edge.tt.vision.encoder_layer import TtVisionEncoderLayer
from models.experimental.alpamayo2_edge.tt.vision.frames import pack_group, token_rows
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower
from models.experimental.alpamayo2_edge.tt.vision.model_config import residual_grid, sharded_memory_config
from models.experimental.alpamayo2_edge.tt.vision.patch_merger import TtPatchMerger
from models.experimental.alpamayo2_edge.validation import cases
from models.experimental.alpamayo2_edge.validation.cases import PCC
from models.tt_dit.utils.check import assert_quality

# Lowered on purpose below the standard cases.PCC when the vision blocks run below FULL_PRECISION: at the default
# precision the whole tower lands at about 0.975 to 0.98. A single block and the projector keep the standard gate.
TOWER_PCC = gate(PCC, 0.96, VISION_PRECISION)

# The block goldens' two images, as `cases.BLOCK_CU_SEQLENS` delimits them.
BLOCK_GRIDS = torch.tensor([[1, 20, 36], [1, 14, 26]])


def _group(x: torch.Tensor, device, memory_config=ttnn.DRAM_MEMORY_CONFIG) -> ttnn.Tensor:
    """The block goldens' packed `[n, d]` rows laid out as the tower runs their frame group."""
    return ttnn.from_torch(
        pack_group(x, BLOCK_GRIDS),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
    )


def _tower_tokens(device, tower: TtVisionTower, patches: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """The image tokens `[num_tokens, text_hidden]` of one op-by-op tower run, prepared and gathered as the
    prefill prepares and gathers them."""
    uploaded = [
        ttnn.to_device(p, device, memory_config=PREFILL_INPUT_MEMORY_CONFIG) for p in tower.host_patches(patches, grid)
    ]
    outputs = tower(tower.group_inputs(uploaded, grid))
    stacked = torch.cat([ttnn.to_torch(out).reshape(-1, out.shape[-1]) for out in outputs])
    return stacked[tower.token_rows(grid)].float()


def test_vision_block(device, cfg, model_dir, blocks):
    """Block 0 over two images whose frames are not tile-aligned, each its own attention segment."""
    assert [0, *BLOCK_GRIDS.prod(-1).cumsum(0).tolist()] == list(cases.BLOCK_CU_SEQLENS)
    golden = blocks["vision_block"]
    vcfg = cfg.vision
    state = load_weights(model_dir, "vlm.model.visual.", num_layers=1)
    block = TtVisionEncoderLayer(device, vcfg, PRECISION, state, "encoder.layers.0.")
    x = _group(golden["x"], device)
    residual = sharded_memory_config(x.shape[-2], x.shape[-1], residual_grid(device, vcfg.hidden))
    layout = FrameLayoutCache(device, heads_width(vcfg), PRECISION.vision_activations).layout(BLOCK_GRIDS)
    out = block(ttnn.to_memory_config(x, residual), layout)
    host = ttnn.to_torch(out).reshape(-1, vcfg.hidden).float()[token_rows(BLOCK_GRIDS, 1)]
    assert_quality(golden["out"], host, pcc=PCC)


def test_projector(device, cfg, model_dir, blocks):
    golden = blocks["projector"]
    projector = TtPatchMerger(
        device, cfg.vision, cfg.projector, PRECISION, load_weights(model_dir, "vlm.model.projector.")
    )
    out = projector(_group(golden["x"], device, ttnn.L1_MEMORY_CONFIG))
    host = ttnn.to_torch(out).reshape(-1, cfg.projector.out).float()[token_rows(BLOCK_GRIDS, cfg.vision.merge**2)]
    assert host.shape == (cases.BLOCK_CU_SEQLENS[-1] // cfg.vision.merge**2, cfg.projector.out)
    assert_quality(golden["out"], host, pcc=PCC)


@pytest.mark.timeout(1500)
@pytest.mark.parametrize("aspect", list(cases.ASPECTS))
def test_vision_tower(device, cfg, weights, aspect):
    inputs = inputs_from(load(cases.INPUTS)[aspect])
    grid = inputs.image_grid_thw
    golden = load(cases.VISION, weights)[aspect]
    logger.info(
        f"{aspect}: {cfg.vision.layers} blocks, grids {sorted(set(map(tuple, grid.tolist())))}, "
        f"{inputs.patches.shape[0]} patches, {grid.shape[0]} images"
    )

    out = _tower_tokens(device, TtVisionTower.from_checkpoint(device, cfg, PRECISION), inputs.patches, grid)
    assert out.shape == golden.shape
    logger.info(f"{aspect} tower+projector PCC {pcc(golden, out) * 100:.4f} %")
    assert_quality(golden, out, pcc=TOWER_PCC)
