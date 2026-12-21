# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared inputs and observations for the reduced stages and full GLM-5.4 trunk."""

import torch

import ttnn
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS_PER_CHIP
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

SP = 8
CHUNK = PREFILL_CHUNK_TOKENS_PER_CHIP * SP
SEQ = 8 * CHUNK  # cache length: a multiple of the chunk and of 8192 (KV slots start on DRAM bank 0)
FORMAT = MlaKvCacheFormat.SCALED_FP8


def raw_shards(t: ttnn.Tensor) -> list[torch.Tensor]:
    """Per-device host copies in mesh order, bit-exact. Read through a mesh composer: single-device to_torch rejects
    FP8 (the KVPE caches)."""
    mesh = t.device()
    whole = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
    return list(torch.chunk(whole, mesh.get_num_devices(), dim=0))


def token_rows(mesh_device, per_dev: list) -> torch.Tensor:
    """[chunk rows, hidden] fp32 in token order from per-device copies: SP chips hold contiguous row blocks (a chunk is
    not load-balanced), hidden is split over TP."""
    rows, cols = mesh_device.shape
    grid = [torch.cat(per_dev[r * cols : (r + 1) * cols], dim=-1) for r in range(rows)]
    h = torch.cat(grid, dim=-2)
    return h.reshape(-1, h.shape[-1]).float()


class AckSink:
    def __init__(self):
        self.layers = []

    def layers_completed(self, start, end, *_):
        self.layers += list(range(start, end))


def stage_metadata(rt, slot, start, end):
    return rt._meta_words_dev((slot, start, end))
