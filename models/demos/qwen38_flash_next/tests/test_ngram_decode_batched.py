# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The slot decode's n-gram lookup (Qwen38FlashNextDecoderLayer.decode_ngram_values): one lookup for every user of
the mesh must give exactly what one lookup per column gave, embeddings and the users' advancing n-gram contexts, over
several steps with users that sit a step out. Host only."""

from types import SimpleNamespace

import torch

from models.demos.qwen38_flash_next.tt import ngram_embedding as ne
from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer
from models.demos.qwen38_flash_next.tt.ngram_embedding import NGramConfig, Qwen38NGramEmbedding

ROWS, COLS = 8, 4


class _Checkpoint:
    def __init__(self, table):
        self.table = table

    def ngram_table(self):
        return self.table


def _ngram():
    cfg = NGramConfig(vocab_size=500, ngram_vocab_size_base=101, seed=42, eos_token_id=2)
    _, sizes, offsets = ne._hash_constants(
        cfg.vocab_size, cfg.ngram_size, cfg.heads_per_ngram, cfg.ngram_vocab_size_base, cfg.seed, cfg.ple_layer_index
    )
    rows = int(offsets[-1] + sizes[-1])
    table = torch.randn(rows, cfg.row_width, generator=torch.Generator().manual_seed(3)).bfloat16()
    return Qwen38NGramEmbedding(None, cfg, _Checkpoint(table)), cfg


def _per_column(layer, ids, active):
    """The previous decode_ngram_values: one forward_host per column of users."""
    embs = []
    for c, state in enumerate(layer.ple_states):
        emb, context = layer.ngram.forward_host(ids[:, c : c + 1], previous_context=state.token_context)
        step = torch.as_tensor(active[:, c], dtype=torch.bool)
        state.token_context[step] = context[step].to(torch.long)
        embs.append(emb)
    return torch.cat(embs, dim=1).to(torch.bfloat16)


def _layer(ngram, cfg):
    contexts = [torch.full((ROWS, cfg.ngram_size - 1), cfg.eos_token_id, dtype=torch.long) for _ in range(COLS)]
    return SimpleNamespace(ngram=ngram, ple_states=[SimpleNamespace(token_context=c) for c in contexts])


def test_batched_decode_ngram_equals_per_column():
    ngram, cfg = _ngram()
    batched, reference = _layer(ngram, cfg), _layer(ngram, cfg)
    g = torch.Generator().manual_seed(9)
    for step in range(6):
        ids = torch.randint(0, cfg.vocab_size, (ROWS, COLS), generator=g)
        active = torch.rand(ROWS, COLS, generator=g) > (0.0 if step == 0 else 0.3)  # some users sit a step out
        got = Qwen38FlashNextDecoderLayer.decode_ngram_values(batched, ids, active)
        want = _per_column(reference, ids, active)
        assert got.shape == (ROWS, COLS, cfg.embed_dim) and got.dtype == torch.bfloat16
        assert torch.equal(got, want), f"step {step}: embeddings differ"
        for c in range(COLS):
            assert torch.equal(
                batched.ple_states[c].token_context, reference.ple_states[c].token_context
            ), f"step {step}: column {c} contexts differ"
