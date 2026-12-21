# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Fixed-shape SP32 Flash embedding and sharded Engram lookup."""

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.ngram import EngramHasher
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand

from .engram import EngramLookup
from .input import FlashInput


def checkpoint_hasher(checkpoint: FlashCheckpoint) -> EngramHasher:
    config = json.loads((checkpoint.root / "inference" / "config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(checkpoint.root, local_files_only=True)
    hasher = EngramHasher.build(config, tokenizer)
    if (
        hasher.layer_ids != tuple(checkpoint.text["engram_layer_ids"])
        or hasher.primes.sum(dim=(1, 2)).tolist() != checkpoint.text["engram_num_embeddings"]
    ):
        raise ValueError("Incompatible Flash Engram table geometry")
    return hasher


class FlashFront:
    """Each chip embeds its 160 local IDs with a full copy of the embedding.

    Blocks 1 and 14 borrow their own lookup output until the next call.
    The first four-stream mix selects stream zero with a read-only one-hot vector.
    """

    def __init__(self, mesh, checkpoint: FlashCheckpoint, cache: Path, *, num_users: int, max_seq_len: int):
        self.input = FlashInput(mesh, num_users, max_seq_len, serving=True)
        self.lookup = EngramLookup.from_cache(self.input, checkpoint_hasher(checkpoint), cache, checkpoint)
        weight = checkpoint.load("embed.weight")["embed.weight"]
        if weight.shape[1] != 5120 or weight.dtype != torch.bfloat16:
            raise ValueError("Expected native Flash BF16 embeddings of width 5120")
        self.vocab = weight.shape[0]
        self.weight = ttnn.from_torch(weight, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        pre = torch.zeros(1, 1, 160, 4)
        pre[..., 0] = 1
        self.pre = ttnn.from_torch(pre, device=mesh, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

    def __call__(self, ids, metadata):
        local, positions, _ = self.input(ids, metadata)
        rows = self.lookup()
        safe = ttnn.minimum(local, self.vocab - 1)
        embedded = ttnn.embedding(safe, self.weight, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        streams = mhc_expand(ttnn.typecast(ttnn.unsqueeze_to_4D(embedded), ttnn.float32), 4)
        return streams, self.pre, positions, rows
