# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QWEN38_NGRAM_PRELOAD: the memory-mapped n-gram table read into the page cache at startup (NgramTable.preload ->
NgramPreload: posix_fadvise WILLNEED on each shard's byte range of its safetensors file, then one read through it),
its completion signal, the model's bounded wait for it, and the cold / warm lookup benchmark. Host only."""

import json
import os
import struct
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.qwen38_flash_next.tests import benchmark_ngram_preload as bench
from models.demos.qwen38_flash_next.tt import run_config as rc
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.ngram_embedding import NGramConfig, Qwen38NGramEmbedding, _hash_constants
from models.demos.qwen38_flash_next.tt.run_config import RunConfig
from models.demos.qwen38_flash_next.tt.weight_mapping import NgramPreload, NgramTable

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


def _table(tmp_path, shards=2):
    """An NgramTable over `shards` one-tensor files -> (table, {path: (data start, data bytes)}, [values per shard])."""
    g = np.random.default_rng(0)
    paths, ranges, values = [], {}, []
    for i in range(shards):
        v = g.integers(0, 1 << 15, size=(ROWS, DIM), dtype=np.uint16)
        path = str(tmp_path / f"shard{i}.safetensors")
        key = f"ngram_embedding.shard_{i}.weight"
        ranges[path] = _shard_file(path, key, v)
        paths.append((path, key))
        values.append(v)
    return NgramTable(paths), ranges, values


def test_preload_advises_and_reads_every_shard_and_keeps_the_rows(tmp_path, monkeypatch):
    table, ranges, values = _table(tmp_path)
    assert table.byte_ranges() == tuple((p, off, n) for p, (off, n) in ranges.items())

    calls = []
    real_open = os.open
    names = {}

    def fake_open(path, flags):
        fd = real_open(path, flags)
        names[fd] = path
        return fd

    monkeypatch.setattr(os, "open", fake_open)
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, n, advice: calls.append((names[fd], off, n, advice)))
    preload = table.preload(background=False)  # done on return
    assert sorted(calls) == sorted((p, off, n, os.POSIX_FADV_WILLNEED) for p, (off, n) in ranges.items())
    total = sum(n for _, n in ranges.values())
    assert preload.started and preload.done and preload.state() == "ready" and preload.wait(0)
    assert preload.bytes_read == preload.total_bytes == total and preload.seconds >= 0

    ids = torch.tensor([0, ROWS - 1, ROWS, 2 * ROWS - 1])  # first / last row of each shard
    got = table[ids].view(torch.uint16).numpy()
    want = np.stack([values[0][0], values[0][-1], values[1][0], values[1][-1]])
    assert np.array_equal(got, want)


def test_a_background_preload_signals_completion(tmp_path, monkeypatch):
    """started is not done: wait() returns False while the reads run (and on a timeout), True once they finished."""
    table, ranges, _ = _table(tmp_path)
    release = threading.Event()
    real_preadv = os.preadv

    def held_preadv(fd, buffers, offset):
        release.wait(10)
        return real_preadv(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", held_preadv)
    preload = table.preload()  # the default: a daemon thread
    assert preload.started and not preload.done and preload.state() == "loading"
    assert not preload.wait(0.05) and preload.bytes_read == 0 and preload.seconds is None
    release.set()
    assert preload.wait(10) and preload.state() == "ready"
    assert preload._thread.daemon and preload.bytes_read == sum(n for _, n in ranges.values())
    assert "GiB read in" in preload.describe()


def test_a_preload_reads_in_chunks(tmp_path):
    """Ranges longer than the read size take several reads; every byte is counted once."""
    table, ranges, _ = _table(tmp_path)
    odd_read_size = 4096 + 2  # not a divisor of a shard's bytes: the last read of each range is a short one
    preload = NgramPreload(table.byte_ranges(), read_bytes=odd_read_size).start(background=False)
    assert preload.state() == "ready" and preload.bytes_read == sum(n for _, n in ranges.values())


def test_a_failed_preload_is_reported_not_raised(tmp_path):
    """A file shorter than its range (or any read error) ends the preload as failed: wait() returns False and the error
    is kept; nothing raises in the caller (decode then reads rows from disk)."""
    path = tmp_path / "short.bin"
    path.write_bytes(b"x" * 100)
    preload = NgramPreload([(str(path), 0, 200)]).start(background=False)
    assert preload.done and preload.failed and preload.state() == "failed" and not preload.wait(0)
    assert preload.bytes_read == 100 and isinstance(preload.error, OSError) and "OSError" in preload.describe()


def test_resident_fraction_after_a_preload(tmp_path):
    """mincore over the memory maps: every page of a table just read is in the page cache."""
    table, _, _ = _table(tmp_path)
    table.preload(background=False)
    fraction = table.resident_fraction()
    assert fraction is None or fraction == 1.0  # None: no mincore on this host


class _Checkpoint:
    def __init__(self, table):
        self.table = table

    def ngram_table(self):
        return self.table


def test_preload_is_a_no_op_for_an_in_memory_table():
    cfg = NGramConfig(vocab_size=500, ngram_vocab_size_base=101, seed=42, eos_token_id=2)
    ngram = Qwen38NGramEmbedding(None, cfg, _Checkpoint(torch.zeros(8, cfg.row_width).bfloat16()))
    assert ngram.preload() is None


def _model_with(preload, wait_s):
    return SimpleNamespace(ngram_preload=preload, args=SimpleNamespace(ngram_preload_wait_s=wait_s))


def test_the_model_waits_for_the_preload_up_to_its_limit(tmp_path, monkeypatch):
    """wait_for_ngram_preload: 'ready' once the reads finished; 'loading' (a warning, no error) when the limit
    (args.ngram_preload_wait_s, QWEN38_NGRAM_PRELOAD_WAIT_S) passes first; 'off' without a preload."""
    wait = Qwen38FlashNextModel.wait_for_ngram_preload
    report = Qwen38FlashNextModel.ngram_preload_report
    assert wait(_model_with(None, 600)) == "off" and report(_model_with(None, 600)) is None

    table, _, _ = _table(tmp_path)
    release = threading.Event()
    real_preadv = os.preadv
    monkeypatch.setattr(os, "preadv", lambda fd, b, off: release.wait(10) and real_preadv(fd, b, off))
    model = _model_with(table.preload(), wait_s=0)
    t0 = time.perf_counter()
    assert wait(model) == "loading" and wait(model, timeout_s=0.05) == "loading"
    assert time.perf_counter() - t0 < 5  # bounded: it did not wait for the reads
    assert report(model)["state"] == "loading"
    release.set()
    assert wait(model, timeout_s=10) == "ready"
    r = report(model)
    assert r["state"] == "ready" and r["bytes_read"] == r["total_bytes"] > 0 and r["seconds"] >= 0


def test_the_preload_wait_setting(monkeypatch):
    assert RunConfig().ngram_preload_wait_s == rc.DEFAULT_NGRAM_PRELOAD_WAIT_S
    assert RunConfig.from_env({rc.NGRAM_PRELOAD_WAIT_ENV: "0"}).ngram_preload_wait_s == 0
    args = SimpleNamespace()
    RunConfig.from_env({rc.NGRAM_PRELOAD_WAIT_ENV: "30"}).apply_to_args(args)
    assert args.ngram_preload and args.ngram_preload_wait_s == 30


def test_cold_and_warm_lookup_benchmark(tmp_path):
    """benchmark_ngram_preload.measure on a small memory-mapped table: every phase timed, the preload waited for."""
    cfg = NGramConfig(vocab_size=500, ngram_vocab_size_base=101, seed=42, eos_token_id=2)
    _, sizes, _ = _hash_constants(
        cfg.vocab_size, cfg.ngram_size, cfg.heads_per_ngram, cfg.ngram_vocab_size_base, cfg.seed, cfg.ple_layer_index
    )
    rows_per_shard = -(-int(sizes.sum()) // 2)
    g = np.random.default_rng(1)
    shards = []
    for i in range(2):
        path = str(tmp_path / f"shard{i}.safetensors")
        key = f"ngram_embedding.shard_{i}.weight"
        _shard_file(path, key, g.integers(0, 1 << 15, size=(rows_per_shard, cfg.row_width), dtype=np.uint16))
        shards.append((path, key))
    ngram = Qwen38NGramEmbedding(None, cfg, _Checkpoint(NgramTable(shards)))
    result = bench.measure(ngram, steps=3, users=4, drop_cache=True)
    assert result["preload"]["state"] == "ready"
    assert result["preload"]["bytes_read"] == result["preload"]["total_bytes"] == 2 * rows_per_shard * cfg.row_width * 2
    for phase in ("before_preload", "after_preload", "repeat"):
        assert result[phase]["steps"] == 3 and 0 <= result[phase]["median_ms"] <= result[phase]["max_ms"]


def _old_gather(table, ids):
    """NgramTable.__getitem__ before 2026-11-26 (a nonzero + np.memmap index per shard): the reference."""
    flat = ids.reshape(-1).long()
    shard, row = flat // table.rows_per_shard, flat % table.rows_per_shard
    out = np.empty((flat.numel(), table.dim), dtype=np.uint16)
    for s in torch.unique(shard).tolist():
        sel = (shard == s).nonzero().flatten()
        out[sel.numpy()] = table._maps[s][row[sel].numpy()]
    return torch.from_numpy(out).view(torch.bfloat16).reshape(*ids.shape, table.dim)


@pytest.mark.parametrize("shape", [(64,), (4, 8, 16), (0,)])
def test_the_gather_returns_the_per_shard_loops_rows(tmp_path, shape):
    """Unsorted ids with repeats, across every shard, any shape (and none): the same bits as the old per-shard loop."""
    table, _, _ = _table(tmp_path, shards=3)
    ids = torch.randint(0, table.num_rows, shape, generator=torch.Generator().manual_seed(5))
    got, want = table[ids], _old_gather(table, ids)
    assert got.shape == (*shape, DIM) and torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_the_gather_rejects_rows_past_the_table(tmp_path, expect_error):
    table, _, _ = _table(tmp_path)
    with expect_error(AssertionError, "out of range"):
        table[torch.tensor([table.num_rows])]


def test_populating_the_page_tables_keeps_the_rows(tmp_path):
    table, _, values = _table(tmp_path)
    assert table.populate_page_tables()  # Linux >= 5.14 (MADV_POPULATE_READ)
    got = table[torch.tensor([1, ROWS + 2])].view(torch.uint16).numpy()
    assert np.array_equal(got, np.stack([values[0][1], values[1][2]]))


def test_a_preload_populates_the_page_tables_after_it_is_done(tmp_path):
    """The table's preload runs populate_page_tables once the reads are reported done; a failing step is recorded,
    not raised, and leaves the preload ready."""
    table, _, _ = _table(tmp_path)
    seen = []
    preload = NgramPreload(table.byte_ranges(), after=lambda: seen.append(preload.done) or True)
    preload.start(background=False)
    assert seen == [True] and preload.after_ok is True and preload.state() == "ready"

    def broken():
        raise OSError("no madvise")

    preload = NgramPreload(table.byte_ranges(), after=broken).start(background=False)
    assert preload.after_ok is False and preload.state() == "ready"
    assert table.preload(background=False).after_ok is True  # the table's own preload populates


@pytest.mark.parametrize("shards", [1, 3])
def test_one_gather_reads_the_rows_of_every_shard_in_the_order_asked(tmp_path, shards):
    """NgramTable.rows: unsorted ids with repeats, the first and last row of every shard among them."""
    table, _, values = _table(tmp_path, shards=shards)
    edges = [s * ROWS + r for s in range(shards) for r in (0, ROWS - 1)]
    ids = np.array(edges + [5, 5, table.num_rows - 1, 0, ROWS // 2], dtype=np.int64)
    got = table.rows(ids)
    assert got.dtype == np.uint16 and got.flags.writeable
    assert np.array_equal(got, np.concatenate(values)[ids])


@pytest.mark.parametrize("users, n", [(32, 1), (32, 4), (3, 70)])
@pytest.mark.parametrize("ple_layer_index", [0, 1])
def test_the_numpy_hash_is_the_torch_hash(users, n, ple_layer_index):
    """hash_rows == hash_indices: random ids with EOS tokens in the inputs and in the contexts (a segment restarts
    after each), over several steps of carried context."""
    from models.demos.qwen38_flash_next.tt.ngram_embedding import hash_indices, hash_rows

    eos = 7
    kwargs = dict(
        vocab_size=248320,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=20000000,
        seed=42,
        eos_token_id=eos,
        ple_layer_index=ple_layer_index,
    )
    g = torch.Generator().manual_seed(users * n + ple_layer_index)
    prev = torch.full((users, 2), eos, dtype=torch.long)
    for _ in range(6):
        ids = torch.randint(0, 248320, (users, n), generator=g)
        ids[torch.rand(users, n, generator=g) < 0.2] = eos
        want = hash_indices(ids, previous_context=prev, **kwargs)
        got = hash_rows(ids.numpy(), prev.numpy(), **kwargs)
        assert got.dtype == np.int64 and np.array_equal(got, want.numpy())
        prev = torch.cat([prev, ids], dim=1)[:, -2:]


def test_the_lookup_of_a_mapped_table_is_the_sparse_lookup(tmp_path):
    """Qwen38NGramEmbedding over an NgramTable (hash_rows + one gather, no unique) returns the bits of hash_indices +
    sparse_rows, repeated rows included; without a context it starts from EOS."""
    from models.demos.qwen38_flash_next.tt.ngram_embedding import hash_indices, sparse_rows

    cfg = NGramConfig(vocab_size=64, ngram_vocab_size_base=5, seed=3, eos_token_id=2, embed_dim=16 * DIM)
    _, sizes, offsets = _hash_constants(cfg.vocab_size, cfg.ngram_size, cfg.heads_per_ngram, 5, cfg.seed, 0)
    rows = int(offsets[-1] + sizes[-1])
    table, _, _ = _table(tmp_path, shards=-(-rows // ROWS))
    ngram = Qwen38NGramEmbedding(None, cfg, _Checkpoint(table))
    ids = torch.randint(0, 64, (5, 9), generator=torch.Generator().manual_seed(1))
    ids[:, 3:5] = ids[:, 0:2]  # repeated n-grams: repeated rows
    for prev in (None, torch.tensor([[1, 2]] * 5)):
        kwargs = dict(vocab_size=64, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=5, seed=3, eos_token_id=2)
        indices = hash_indices(ids, previous_context=prev, **kwargs)
        want = sparse_rows(lambda unique: table[unique], indices, row_width=DIM, heads=16)
        got, context = ngram.forward_host(ids, previous_context=prev)
        assert torch.equal(ngram.indices(ids, prev), indices)
        assert got.dtype == torch.bfloat16 and torch.equal(got.view(torch.int16), want.view(torch.int16))
        assert torch.equal(context, ids[:, -2:])


def test_a_large_gather_in_threads_returns_the_same_rows(tmp_path, monkeypatch):
    """At GATHER_THREAD_ROWS rows and more the gather runs in parts on threads: the rows of the one-call gather, in
    order, whatever the split (a last part shorter than the others)."""
    from models.demos.qwen38_flash_next.tt import weight_mapping

    table, _, values = _table(tmp_path, shards=3)
    ids = np.random.default_rng(2).integers(0, table.num_rows, 1001)
    want = table.rows(ids)
    monkeypatch.setattr(weight_mapping, "GATHER_THREAD_ROWS", 64)
    got = table.rows(ids)
    assert np.array_equal(got, want) and np.array_equal(got, np.concatenate(values)[ids])


def _small_ngram():
    """A Qwen38NGramEmbedding over an in-memory table that covers every row of its small hash."""
    cfg = NGramConfig(vocab_size=64, ngram_vocab_size_base=5, seed=3, eos_token_id=2, embed_dim=16 * DIM)
    _, sizes, offsets = _hash_constants(cfg.vocab_size, cfg.ngram_size, cfg.heads_per_ngram, 5, cfg.seed, 0)
    table = torch.randn(int(offsets[-1] + sizes[-1]), DIM, generator=torch.Generator().manual_seed(4)).bfloat16()
    return Qwen38NGramEmbedding(None, cfg, _Checkpoint(table))


def test_a_lookup_started_ahead_is_taken_only_for_equal_inputs():
    """prefetch: the next forward_host with equal ids and context returns the thread's result (the bits of a plain
    lookup); other ids, another context or no context look their rows up; drop_prefetched forgets what is left."""
    ngram = _small_ngram()
    g = torch.Generator().manual_seed(6)
    ids, other = torch.randint(0, 64, (4, 12), generator=g), torch.randint(0, 64, (4, 12), generator=g)
    context = torch.randint(0, 64, (4, 2), generator=g)
    want, want_context = ngram._lookup_host(ids, context)

    ngram.prefetch(ids, context)
    ids_then = ids.clone()
    for asked_ids, asked_context in ((other, context), (ids, context + 1), (ids, None)):
        ngram.forward_host(asked_ids, previous_context=asked_context)
    assert ngram.stats()["ahead"] == 0 and len(ngram._prefetched) == 1
    ids += 1  # the caller's tensors may change after the call: the lookup holds its own
    got, got_context = ngram.forward_host(ids_then, previous_context=context)
    assert ngram.stats()["ahead"] == 1 and ngram.stats()["lookups"] == 4 and not ngram._prefetched
    assert torch.equal(got.view(torch.int16), want.view(torch.int16)) and torch.equal(got_context, want_context)

    ngram.prefetch(ids, None)  # without a context: from EOS, taken by a call without one
    got, _ = ngram.forward_host(ids)
    assert ngram.stats()["ahead"] == 2
    assert torch.equal(got.view(torch.int16), ngram._lookup_host(ids, None)[0].view(torch.int16))

    ngram.prefetch(other, context)
    ngram.drop_prefetched()
    ngram.forward_host(other, previous_context=context)
    assert ngram.stats()["ahead"] == 2 and not ngram._prefetched
    ngram.close()


def test_lookups_started_ahead_are_bounded(monkeypatch):
    from models.demos.qwen38_flash_next.tt import ngram_embedding

    monkeypatch.setattr(ngram_embedding, "PREFETCH_PENDING", 2)
    ngram = _small_ngram()
    batches = [torch.full((1, 3), i) for i in range(4)]
    for ids in batches:
        ngram.prefetch(ids)
    assert [int(ids[0, 0]) for ids, _, _ in ngram._prefetched] == [2, 3]  # the oldest are dropped
    ngram.close()


@pytest.mark.parametrize("ahead", [True, False])
def test_a_slot_prefill_starts_every_pass_lookup_ahead(ahead):
    """Qwen38FlashNextModel._slot_pass_inputs as the slot prefill loops use it (the first pass's lookups, then one
    pass ahead): the contexts it predicts are the ones PLEUserState.ngram_forward_rows leaves, so every lookup of
    every pass is taken from the thread: users of different lengths (one ends inside a pass, one before the last
    pass, a column whose users all ended, a row without a user), and a context kept from before for the row that
    does not prefill. The embeddings and the contexts are those of the lookups without it. Every pass's tokens are
    built once; without the lookups ahead none before its own pass."""
    from models.demos.qwen38_flash_next.tt.ple_state import PLEUserState

    rows, cols, n = 3, 2, 8
    lengths = torch.tensor([[20, 16], [13, 3], [0, 5]])
    new = lengths > 0
    g = torch.Generator().manual_seed(9)
    prompts = {
        r * cols + c: torch.randint(0, 64, (int(lengths[r, c]),), generator=g) for r, c in new.nonzero().tolist()
    }

    def run(lookup_ahead):
        ngram = _small_ngram()
        ngram._upload = lambda host: host  # no device: forward returns the host values
        states = [PLEUserState.empty(2, batch_size=rows) for _ in range(cols)]
        states[0].token_context[2] = torch.tensor([7, 9])  # a live user that does not prefill keeps its context
        layer = SimpleNamespace(ple=object(), layer_idx=1, ngram=ngram, ple_states=states)
        model = Qwen38FlashNextModel.__new__(Qwen38FlashNextModel)
        model.rows, model.cols, model.layers, model.ngram_lookup_ahead = rows, cols, [layer], lookup_ahead
        model.slots = SimpleNamespace(chip=lambda s: divmod(s, cols))
        passes = [(0, n), (n, n), (2 * n, n)]
        built, built_at_pass = [], []
        pass_tokens = model._slot_pass_tokens
        model._slot_pass_tokens = lambda *args: built.append(args[3:]) or pass_tokens(*args)
        before, embeddings = model._ngram_stats(), []
        for ids, valid in model._slot_pass_inputs(prompts, lengths, new, passes):
            built_at_pass.append(len(built))
            for c, state in enumerate(states):  # the PLE layer of the pass (decoder_layer._ple_slots)
                if valid[:, c].any():
                    embeddings.append(state.ngram_forward_rows(ngram, ids[:, c], valid[:, c]))
        assert built == passes and built_at_pass == ([2, 3, 3] if lookup_ahead else [1, 2, 3])
        stats = model._ngram_stats()
        model._end_ngram_prefill("test", before)
        assert not ngram._prefetched
        ngram.close()
        return stats, embeddings, [state.token_context.clone() for state in states]

    stats, embeddings, contexts = run(ahead)
    assert stats["lookups"] == 5 and stats["ahead"] == (5 if ahead else 0)  # column 1 has no token in the last pass
    _, want_embeddings, want_contexts = run(False)
    assert all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(embeddings, want_embeddings))
    assert all(torch.equal(a, b) for a, b in zip(contexts, want_contexts))
    assert torch.equal(contexts[0][2], torch.tensor([7, 9]))


def test_the_prefill_log_counts_the_row_split_embedding_writes():
    """_ngram_stats adds the row split's writes of each PLE layer's n-gram step input (MeshInputs.written) to the
    uploads, so the row-split prefill line does not report 0 uploads."""
    ngram = _small_ngram()
    layer = SimpleNamespace(ple=object(), layer_idx=1, ngram=ngram, ple_states=[])
    model = Qwen38FlashNextModel.__new__(Qwen38FlashNextModel)
    model.layers = [layer]
    written = {("ngram", 1): [0, 0.0], ("ngram", 5): [7, 9.0], "token_ids": [7, 9.0]}  # layer 5 is no PLE layer
    model._row_split = SimpleNamespace(inputs=SimpleNamespace(written=written))
    before = model._ngram_stats()
    ngram.forward_host(torch.zeros(2, 4, dtype=torch.long))
    written[("ngram", 1)] = [2, 0.004]
    after = model._ngram_stats()
    assert after["lookups"] - before["lookups"] == 1
    assert after["uploads"] - before["uploads"] == 2 and after["upload_s"] - before["upload_s"] == pytest.approx(0.004)
    ngram.close()
    del model._row_split  # a model without a row split (a stand-in, or never split): no writes to add
    assert model._ngram_stats()["uploads"] == 0
