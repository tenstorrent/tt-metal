# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Build Flash runner payloads and read sharded outputs."""

import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.common.prefill.prefill_chunk import forward_metadata_words, validate_chunks
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import CHUNK

CAPACITY = 3 * CHUNK
PAD = 2**32 - 1


def build_payload(mesh, chunk, seed, vocab=129280, *, prompt=None, capacity=CAPACITY):
    validate_chunks([chunk], chunk_size=CHUNK, forward_chunks=1, num_users=2, max_seq_len=capacity)
    valid = chunk.actual_end - chunk.actual_start
    tokens = torch.randint(0, vocab, (valid,), generator=torch.Generator().manual_seed(seed))
    if prompt is not None:
        tokens = prompt[chunk.actual_start : chunk.actual_end]
    padded = tokens.tolist() + [PAD] * (CHUNK - valid)
    ordered = rotate_chunk_tokens(padded, chunk.actual_start, 8)
    ids = ttnn.from_torch(
        torch.tensor(ordered).view(8, 1, 640),
        dtype=ttnn.uint32,
        mesh_mapper=ttnn.create_mesh_mapper(
            mesh, ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(0), ttnn.PlacementReplicate()])
        ),
    )
    meta = ttnn.from_torch(
        torch.tensor(forward_metadata_words([chunk], 1)).view(1, 1, 1, 3),
        dtype=ttnn.uint32,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    return ids, meta, tokens


def read_shards(tensor):
    return torch.stack([ttnn.to_torch(x).long().reshape(-1) for x in ttnn.get_device_tensors(tensor)])


def gather_rows(tensor):
    return torch.cat([ttnn.to_torch(x).reshape(160, -1) for x in ttnn.get_device_tensors(ttnn.from_device(tensor))])
