# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QWEN38_NGRAM_PRELOAD: the memory-mapped n-gram table read into the page cache at startup (NgramTable.preload,
posix_fadvise WILLNEED on each shard's byte range of its safetensors file). Host only."""

import json
import os
import struct

import numpy as np
import torch

from models.demos.qwen38_flash_next.tt.ngram_embedding import NGramConfig, Qwen38NGramEmbedding
from models.demos.qwen38_flash_next.tt.weight_mapping import NgramTable

ROWS, DIM = 37, 160


def _shard_file(path, key, values):
    """A one-tensor BF16 safetensors file (raw uint16 values) -> (data start, data bytes)."""
    data = values.astype(np.uint16).tobytes()
    header = json.dumps({key: {"dtype": "BF16", "shape": list(values.shape), "data_offsets": [0, len(data)]}}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.write(data)
    return 8 + len(header), len(data)


def test_preload_advises_every_shard_and_keeps_the_rows(tmp_path, monkeypatch):
    g = np.random.default_rng(0)
    shards, ranges, values = [], {}, []
    for i in range(2):
        v = g.integers(0, 1 << 15, size=(ROWS, DIM), dtype=np.uint16)
        path = str(tmp_path / f"shard{i}.safetensors")
        key = f"ngram_embedding.shard_{i}.weight"
        ranges[path] = _shard_file(path, key, v)
        shards.append((path, key))
        values.append(v)
    table = NgramTable(shards)

    calls = []
    real_open = os.open
    names = {}

    def fake_open(path, flags):
        fd = real_open(path, flags)
        names[fd] = path
        return fd

    monkeypatch.setattr(os, "open", fake_open)
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, n, advice: calls.append((names[fd], off, n, advice)))
    assert table.preload(background=False) is None
    assert sorted(calls) == sorted((p, off, n, os.POSIX_FADV_WILLNEED) for p, (off, n) in ranges.items())

    thread = table.preload()  # the default: a daemon thread
    thread.join(timeout=10)
    assert not thread.is_alive() and thread.daemon and len(calls) == 4

    ids = torch.tensor([0, ROWS - 1, ROWS, 2 * ROWS - 1])  # first / last row of each shard
    got = table[ids].view(torch.uint16).numpy()
    want = np.stack([values[0][0], values[0][-1], values[1][0], values[1][-1]])
    assert np.array_equal(got, want)


class _Checkpoint:
    def __init__(self, table):
        self.table = table

    def ngram_table(self):
        return self.table


def test_preload_is_a_no_op_for_an_in_memory_table():
    cfg = NGramConfig(vocab_size=500, ngram_vocab_size_base=101, seed=42, eos_token_id=2)
    ngram = Qwen38NGramEmbedding(None, cfg, _Checkpoint(torch.zeros(8, cfg.row_width).bfloat16()))
    assert ngram.preload() is None
