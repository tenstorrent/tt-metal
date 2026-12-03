# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MTP token table's file: used only with the stamp of the embedding and the layer it is asked for.

Host only, no checkpoint: a small layer (enorm, E) and a small embedding stand for the model's. The table is made and
kept once; the kept file is loaded while its stamp holds (the layer's ``table_rows`` is not called again), and made
again (never loaded, never an error) when the embedding or the layer is another, when the file is format 1 (the bare
tensor, no stamp), when it is cut short, and when it is a pickle of something that is not a table: the file is read
with ``weights_only=True``, so such a pickle's code does not run.
"""

from __future__ import annotations

import os
import pickle

import pytest
import torch

from models.experimental.hy4_preview.fused.mtp import block_input as BI

VOCAB, WIDTH = 300, 96


class SmallParts:
    """Parts' three members the table is made of."""

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.enorm = (1 + 0.1 * torch.randn(WIDTH, generator=g)).to(torch.bfloat16).float()
        self.E = (torch.randn(WIDTH, WIDTH, generator=g) / WIDTH**0.5).to(torch.bfloat16).float()
        self.calls = 0

    def table_rows(self, embeddings):
        self.calls += 1
        return BI.Parts.table_rows(self, embeddings)


def embedding(seed=1):
    return torch.randn(VOCAB, WIDTH, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16).float()


def same(a, b):
    return a.dtype == b.dtype == torch.bfloat16 and torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_made_once_then_loaded(tmp_path):
    parts, emb = SmallParts(), embedding()
    table = BI.token_table(parts, emb, str(tmp_path), chunk=128)
    assert tuple(table.shape) == (VOCAB, WIDTH) and parts.calls == 3
    kept = torch.load(tmp_path / BI.TABLE_FILE, weights_only=True)
    assert kept["stamp"] == BI.table_stamp(parts, emb) and kept["stamp"]["vocab"] == VOCAB
    assert same(BI.token_table(parts, emb, str(tmp_path)), table) and parts.calls == 3, "the second call loads"
    assert not [n for n in os.listdir(tmp_path) if n != BI.TABLE_FILE], "nothing is left beside the file"


def test_the_stamp_names_the_embedding_and_the_layer():
    parts, emb = SmallParts(), embedding()
    stamp = BI.table_stamp(parts, emb)
    other = emb.clone()
    other[VOCAB // 2, 3] += 1.0  # (one value of a row in the hashed middle range)
    assert BI.table_stamp(parts, other)["embedding"] != stamp["embedding"]
    assert BI.table_stamp(SmallParts(seed=5), emb)["layer"] != stamp["layer"]
    assert BI.table_stamp(parts, emb.to(torch.bfloat16)) == stamp, "BF16 rows or the same rows as fp32: one stamp"
    assert BI.table_stamp(parts, emb[: VOCAB - 1])["vocab"] == VOCAB - 1


@pytest.mark.parametrize("what", ["embedding", "layer"])
def test_a_table_of_another_checkpoint_is_made_again(tmp_path, what):
    parts, emb = SmallParts(), embedding()
    first = BI.token_table(parts, emb, str(tmp_path))
    parts2, emb2 = (parts, embedding(seed=9)) if what == "embedding" else (SmallParts(seed=9), emb)
    before = parts2.calls
    second = BI.token_table(parts2, emb2, str(tmp_path))
    assert parts2.calls > before and not same(first, second)
    assert torch.load(tmp_path / BI.TABLE_FILE, weights_only=True)["stamp"] == BI.table_stamp(parts2, emb2)


def run_marker(path):
    open(path, "w").write("ran")


class Runs:
    """A pickle whose loading calls a function (what weights_only=False would run)."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (run_marker, (self.marker,))


@pytest.mark.parametrize("what", ["format 1", "cut short", "a pickle with code", "another shape"])
def test_a_file_that_is_not_this_table_is_made_again(tmp_path, what):
    parts, emb = SmallParts(), embedding()
    cache = tmp_path / "cache"
    cache.mkdir()
    path, marker = cache / BI.TABLE_FILE, tmp_path / "marker"
    good = BI.token_table(parts, emb, str(cache))
    if what == "format 1":
        torch.save(good, path)  # (the bare tensor, as mtp_token_table_bf16.pt was)
    elif what == "cut short":
        path.write_bytes(path.read_bytes()[:1000])
    elif what == "a pickle with code":
        # (SAST: a pickle with code, written on purpose: the loader reads with weights_only=True and must not run it)
        # bearer:disable python_lang_avoid_pickle
        path.write_bytes(pickle.dumps({"stamp": BI.table_stamp(parts, emb), "table": Runs(str(marker))}))
    else:
        torch.save({"stamp": BI.table_stamp(parts, emb), "table": good[:-1].clone()}, path)
    before = parts.calls
    assert same(BI.token_table(parts, emb, str(cache)), good) and parts.calls > before
    assert not marker.exists(), "the file's pickle ran code"
    table, why = BI._read_table(path, BI.table_stamp(parts, emb))
    assert why is None and same(table, good), "the file was written over with the table"
