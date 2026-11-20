# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The step's ends on the device (fused/model/ends.py): first the two layout conversions alone against the host
(test_layout: only ttnn ops and one L1 tensor in the site's layout; no fused program runs), then a whole step as one
trace (test_step): token ids -> embedding -> the root's streams -> the fused layers -> head -> greedy ids.

    HY4_MOCK=1 run_in_ktree.sh mk11_endstrace_mock <this file>
    TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mk11_ends_layout <this file> -x -k layout
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
from models.experimental.hy4_preview.fused.ihc_site.op import IhcSite
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.model import ends
from models.experimental.hy4_preview.fused.model.program import Stack, is_mock
from models.experimental.hy4_preview.fused.model.tests.test_chain import (
    LAYERS, MOE_FIDELITY, PROMPT, Chain, full_status, galaxy, head_reference, host_logits,
)
from models.experimental.hy4_preview.reference.ihc import IHCConfig, ihc_expand
from models.experimental.hy4_preview.tests.common import HY4_HF_MODEL_ENV, pcc
from models.experimental.hy4_preview.tt.common import MeshPlan
from models.experimental.hy4_preview.tt.decoder_layer import streams_to_torch
from models.experimental.hy4_preview.tt.model import HEAD_GROUP, WEIGHT_CACHE_ENV, Checkpoint, ModelConfig, WeightCache, build_head

C = 6144


def build_ends(mesh_device, layers):
    plan = MeshPlan(mesh_device)
    cfg = ModelConfig(num_layers=layers)
    ckpt = Checkpoint(os.environ[HY4_HF_MODEL_ENV])
    weights = None
    if os.environ.get(WEIGHT_CACHE_ENV):
        weights = WeightCache(os.environ[WEIGHT_CACHE_ENV], plan)
        if not weights.complete(HEAD_GROUP):
            weights = None
    return (plan,) + tuple(build_head(plan, cfg, ckpt, weights))


@galaxy
def test_layout(mesh_device):
    """IN: the ttnn embedding of 8 tokens as streams pages on every chip against the host's pages of the reference
    embedding. OUT: known streams in the root's pages (other data on the other 31 chips) through the mask, the
    broadcast and the layout back, against the host."""
    plan, embedding, _, _ = build_ends(mesh_device, 6)
    site = IhcSite(mesh_device, IHCConfig(dim=C), f_dtype=ttnn.bfloat16, **A.SITE)
    config = site._memory_config(C)
    g = torch.Generator().manual_seed(4)
    tokens = torch.randint(0, 120832, (8,), generator=g)
    ids = embedding.host_token_ids(tokens)
    pages = ends.pages_from_embedding(ends.embedding_whole(plan, embedding, ids), config)
    mask = ends.root_mask(mesh_device)
    streams = torch.randn(8, 4, C, generator=g)
    shards = []
    for chip in range(mesh_device.get_num_devices()):
        data = streams if chip == 0 else torch.randn(8, 4, C, generator=g)
        m = ihc_layout.streams_to_pages(data).reshape(1, 1, 32, C)
        shards.append(ttnn.from_torch(m, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT))
    held = site.streams_to_device(torch.zeros(8, 4, C))
    ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, mesh_device.shape), held)
    out = ends.streams_from_pages(plan, held, mask)
    if is_mock():
        return
    ttnn.synchronize_device(mesh_device)
    from models.experimental.hy4_preview.tests.common import hy4_tensors

    (table,) = hy4_tensors(["model.embed_tokens.weight"])
    want = ihc_layout.streams_to_pages(ihc_expand(table[tokens].unsqueeze(0), 4)[0].float())
    got = [ttnn.to_torch(t).float()[0, 0] for t in ttnn.get_device_tensors(pages)]
    equal = sum(torch.equal(v, want) for v in got)
    back = streams_to_torch(plan, out, 4)
    logger.info(
        f"HY4_MK11 ends layout IN: the embedding as streams pages equal to the host's on {equal} of {len(got)} chips (max abs "
        f"{max(float((v - want).abs().max()) for v in got):.3e}); memory config of the result {pages.memory_config().memory_layout}; "
        f"OUT: the root's streams back in the modules' layout: equal to the host's {torch.equal(back, streams)} (max abs "
        f"{float((back - streams).abs().max()):.3e})"
    )
    assert equal == len(got) and torch.equal(back, streams)
