# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device tests of the PLE host path (``ttnn/ple_host.py``) against the HF reference hash and the checkpoint's own row reader.

Real checkpoint, small slices only: the table is mmapped, never loaded. Oracles: (1) the HF ``Qwen4MoeTextNGramEmbedding`` hash,
copied verbatim below (independent of ``reference.py``); (2) ``HostPLEEmbedding.lookup`` (torch ids + ``pread`` rows).
"""

import math
import os

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import (
    PleHostLookup,
    PleTable,
    ngram_ids,
    ngram_token_ids_decode_step,
    pread_rows,
)

# ---- HF reference, verbatim from modeling_qwen4_moe.py (Qwen4MoeTextNGramEmbedding) -------------------------------------------
_MASK64, _SPLITMIX_GAMMA = (1 << 64) - 1, 0x9E3779B97F4A7C15
_SPLITMIX_M1, _SPLITMIX_M2, _PRIME_1 = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 10007


def _splitmix64(value):
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed):
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(unigram_vocab_size, 1)) // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    return torch.tensor(
        [
            2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
            for i in range(ngram_size)
        ],
        dtype=torch.long,
    )


def _is_prime(value):
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def _find_nth_prime_after(start, count):
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def hf_hash_buffers(cfg, ple_layer_index):
    sizes, offsets, total = [], [], 0
    for head in range(cfg.ple_heads):
        size = _find_nth_prime_after(cfg.ngram_vocab_size_base - 1, ple_layer_index * cfg.ple_heads + head + 1)
        sizes.append(size), offsets.append(total)
        total += size
    padded = math.ceil(total / cfg.ngram_divisible_by) * cfg.ngram_divisible_by
    multipliers = _build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.ple_seed)
    return multipliers, torch.tensor(sizes), torch.tensor(offsets), padded


def hf_shift_right_ignore_eos(token_ids, shift, eos_token_id):
    if shift == 0:
        return token_ids
    batch_size, seq_len = token_ids.shape
    positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
    eos_positions = torch.where(token_ids == eos_token_id, positions, -1)
    previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
    previous_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
    segment_start = previous_eos + 1
    position_in_segment = positions.unsqueeze(0) - segment_start
    source_positions = positions - shift
    gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
    shifted = token_ids.gather(dim=1, index=gather_positions)
    valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, token_ids.new_full((), eos_token_id))


def hf_ngram_ids(input_ids, previous_context, cfg, multipliers, sizes, offsets):
    """HF ``Qwen4MoeTextNGramEmbedding.forward`` up to ``ngram_ids`` (rows are looked up by the caller)."""
    token_history = torch.cat([previous_context, input_ids], dim=-1)
    shifted_tokens = [hf_shift_right_ignore_eos(token_history, s, cfg.eos_token_id) for s in range(cfg.ngram_size)]
    blocks = []
    for ngram in range(2, cfg.ngram_size + 1):
        start_idx = (ngram - 2) * cfg.heads_per_ngram
        end_idx = start_idx + cfg.heads_per_ngram
        mixed_ids = shifted_tokens[0] * multipliers[0]
        for position in range(1, ngram):
            mixed_ids = torch.bitwise_xor(mixed_ids, shifted_tokens[position] * multipliers[position])
        head_vocab_sizes, head_offsets = sizes[start_idx:end_idx], offsets[start_idx:end_idx]
        ngram_ids_ = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
        blocks.append(ngram_ids_ + head_offsets.view(1, 1, -1))
    return torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]


# ---- fixtures ----------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def table(checkpoint_dir):
    return PleTable.open(checkpoint_dir)


@pytest.fixture(scope="module")
def cfg(table):
    return table.cfg


@pytest.fixture(scope="module")
def ckpt(table):
    return table.embedding.source


def bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int16)


def random_tokens(rng, cfg, n, eos_rate=0.25):
    """Random ids with EOS injected at ``eos_rate`` (EOS segments matter for the hash) and small ids (repeats)."""
    tokens = rng.integers(0, cfg.vocab_size, size=n)
    tokens[rng.random(n) < 0.3] = rng.integers(0, 6)
    tokens[rng.random(n) < eos_rate] = cfg.eos_token_id
    return [int(t) for t in tokens]


def oracle_context(cfg, prompt_tail):
    """The HF cache context after a prompt tail: last ngram_size-1 tokens, left-padded with EOS."""
    k = cfg.ngram_size - 1
    return torch.tensor([([cfg.eos_token_id] * k + list(prompt_tail))[-k:]], dtype=torch.long)


# ---- config / geometry -------------------------------------------------------------------------------------------------------
def test_dims_and_geometry_from_config(table, cfg, ckpt):
    assert (cfg.hidden_size, cfg.ple_embedding_width, cfg.residual_branches) == (2048, 2048, 4)
    assert (cfg.ple_heads, cfg.ple_head_dim, cfg.ngram_size, cfg.ple_conv_state_len) == (16, 128, 3, 9)
    assert (cfg.ple_layers, cfg.ngram_shards) == ((1,), 128)
    assert table.embedding.layer == 1 and table.rows_per_shard == 1_250_028
    assert table.rows_per_shard * cfg.ngram_shards == 160_003_584
    prefix = "model.language_model.layers.1.ple."
    assert (
        ckpt.metadata(prefix + "key_proj.weight").shape == (cfg.residual_width, cfg.ple_embedding_width) == (8192, 2048)
    )
    assert ckpt.metadata(prefix + "value_proj.weight").shape == (2048, 2048)
    assert ckpt.metadata(prefix + "conv1d.weight").shape == (8192, 1, 4)
    assert len(table._files) == 11 and table.mode == "pread"


def test_hash_spec_matches_hf_and_checkpoint(table, cfg, ckpt):
    multipliers, sizes, offsets, padded = hf_hash_buffers(
        cfg, 0
    )  # hash index = position in ple_layer_ids, not the layer
    assert table.multipliers == tuple(multipliers.tolist())
    assert table.head_vocab_sizes == tuple(sizes.tolist()) and table.head_offsets == tuple(offsets.tolist())
    assert padded == table.rows_per_shard * cfg.ngram_shards
    prefix = "model.language_model.layers.1.ple.ple_embedding."
    for name, hf in (
        ("layer_multipliers", multipliers),
        ("ngram_heads_vocab_sizes", sizes),
        ("ngram_heads_offsets", offsets),
    ):
        assert torch.equal(ckpt.tensor(prefix + name).long(), hf), name
    # the layer number (1) would give different primes: the derivation must NOT use it
    assert hf_hash_buffers(cfg, 1)[1].tolist() != sizes.tolist()


# ---- hash: scalar decode step == vectorised lanes == HF, on >= 64 random histories --------------------------------------------
def test_hash_matches_hf_on_random_histories(table, cfg):
    rng = np.random.default_rng(1234)
    multipliers, sizes, offsets, _ = hf_hash_buffers(cfg, 0)
    k, lanes, steps = cfg.ngram_size - 1, 96, 14
    tokens = np.array([random_tokens(rng, cfg, steps) for _ in range(lanes)], dtype=np.int64)
    contexts = np.array([random_tokens(rng, cfg, k) for _ in range(lanes)], dtype=np.int64)
    ids, history = ngram_ids(tokens, contexts, table.eos, table.multipliers, table.head_vocab_sizes, table.head_offsets)
    hf = hf_ngram_ids(torch.from_numpy(tokens), torch.from_numpy(contexts), cfg, multipliers, sizes, offsets)
    assert ids.shape == (lanes, steps, cfg.ple_heads)
    assert np.array_equal(ids, hf.numpy())
    assert np.array_equal(history, np.concatenate([contexts, tokens], axis=1))
    for lane in range(lanes):  # the scalar decode step chained token by token (plain python ints)
        context, got = tuple(contexts[lane].tolist()), []
        for token in tokens[lane].tolist():
            step_ids, context = ngram_token_ids_decode_step(
                token, context, eos_token_id=table.eos, multipliers=table.multipliers,
                head_vocab_sizes=table.head_vocab_sizes, head_offsets=table.head_offsets,
            )  # fmt: skip
            got.append(step_ids)
        assert np.array_equal(np.array(got), ids[lane]), lane
        assert context == tuple(history[lane, -k:].tolist())
    assert ids.max() < table.rows_per_shard * cfg.ngram_shards and ids.min() >= 0


def test_hash_fresh_history_is_eos(table, cfg):
    token = 12345
    scalar = ngram_token_ids_decode_step(
        token, None, eos_token_id=table.eos, multipliers=table.multipliers,
        head_vocab_sizes=table.head_vocab_sizes, head_offsets=table.head_offsets,
    )  # fmt: skip
    explicit = ngram_token_ids_decode_step(
        token, (table.eos, table.eos), eos_token_id=table.eos, multipliers=table.multipliers,
        head_vocab_sizes=table.head_vocab_sizes, head_offsets=table.head_offsets,
    )  # fmt: skip
    assert scalar == explicit and scalar[1] == (table.eos, token)


# ---- gather: bit-exact rows --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["pread", "mmap"])
def test_gather_edge_rows_of_every_shard(checkpoint_dir, mode):
    """First and last row of all 128 shards (every file boundary), in shuffled order with duplicates."""
    table = PleTable.open(checkpoint_dir, mode)
    cfg, ckpt = table.cfg, table.embedding.source
    ids = np.array(
        [s * table.rows_per_shard + r for s in range(cfg.ngram_shards) for r in (0, table.rows_per_shard - 1)]
    )
    ids = np.concatenate([ids, ids[:7]])
    np.random.default_rng(0).shuffle(ids)
    out = np.empty((len(ids), table.width), dtype=np.int16)
    table.gather(ids, out)
    for row, index in zip(out, ids.tolist()):
        shard, local = divmod(index, table.rows_per_shard)
        ref = ckpt.tensor_rows(table.embedding.table_names[shard], torch.tensor([local]))
        assert np.array_equal(row, ref.view(torch.int16).numpy()[0]), index
    table.release_mappings()


@pytest.mark.parametrize("mode", ["pread", "mmap"])
def test_rows_bit_exact_on_64_random_histories(checkpoint_dir, mode):
    """Single lane stepped token by token == HostPLEEmbedding.lookup chained with its returned context (torch + pread path)."""
    table = PleTable.open(checkpoint_dir, mode)
    cfg = table.cfg
    rng = np.random.default_rng(7)
    lookup = PleHostLookup(table, lanes=1, release_every=1)  # mmap mode: bound the RSS (each fault maps a 2 MB folio)
    for history in range(64):
        tokens = random_tokens(rng, cfg, int(rng.integers(1, 9)))
        lookup.reset()
        context = None
        for token in tokens:
            ref, context = table.embedding.lookup(torch.tensor([[token]]), context)
            got = lookup.step([token])
            assert torch.equal(bits(got[0]), bits(ref.reshape(-1))), (history, token)
        assert torch.equal(torch.from_numpy(lookup.contexts[0]), context[0])
    # the reference over the whole history at once agrees with the step chain too
    tokens = random_tokens(rng, cfg, 12)
    full, _ = table.embedding.lookup(torch.tensor([tokens]))
    lookup.reset()
    for t, token in enumerate(tokens):
        assert torch.equal(bits(lookup.step([token])[0]), bits(full[0, t]))


def test_32_lane_batch_with_prompt_tails(table, cfg):
    """32 lanes of different histories, stepped jointly; lane u == the reference on lane u alone; short/long/empty prompt tails."""
    rng = np.random.default_rng(99)
    lanes, steps = 32, 6
    tails = [
        random_tokens(rng, cfg, int(rng.integers(0, 5))) for _ in range(lanes)
    ]  # 0..4 tokens: shorter and longer than the window
    stream = np.array([random_tokens(rng, cfg, steps) for _ in range(lanes)])
    lookup = PleHostLookup(table, lanes=lanes)
    for u in range(lanes):
        lookup.reset(u, tails[u])
    contexts = [oracle_context(cfg, tails[u]) for u in range(lanes)]
    ptr = lookup.staging.data_ptr()
    for s in range(steps):
        block = lookup.step(stream[:, s].tolist())
        assert (
            block.data_ptr() == ptr
            and block.shape == (lanes, cfg.ple_embedding_width)
            and block.dtype == torch.bfloat16
        )
        for u in range(lanes):
            ref, contexts[u] = table.embedding.lookup(torch.tensor([[int(stream[u, s])]]), contexts[u])
            assert torch.equal(bits(block[u]), bits(ref.reshape(-1))), (s, u)
    for u in range(lanes):
        assert torch.equal(torch.from_numpy(lookup.contexts[u]), contexts[u][0])


def test_history_shorter_than_window(table, cfg):
    """First, second and third token of a sequence (context padded with EOS), prompt tails of 0, 1, 2 and 3 tokens."""
    lookup = PleHostLookup(table, lanes=1)
    for tail in ([], [5], [5, 6], [5, 6, 7]):
        lookup.reset(0, tail)
        assert lookup.contexts[0].tolist() == ([cfg.eos_token_id] * 2 + tail)[-2:]
        context = oracle_context(cfg, tail)
        for token in (99, cfg.eos_token_id, 100):
            ref, context = table.embedding.lookup(torch.tensor([[token]]), context)
            assert torch.equal(bits(lookup.step([token])[0]), bits(ref.reshape(-1))), (tail, token)


def test_resets_and_eos_segment(table, cfg):
    lookup, restarted = PleHostLookup(table, lanes=4), PleHostLookup(table, lanes=4)
    eos = cfg.eos_token_id
    for tokens in ([10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]):
        lookup.step(tokens), restarted.step(tokens)
    lookup.reset(2)  # lane 2 restarts; the others keep their history
    got = lookup.step([40, 41, 42, 43])
    assert torch.equal(bits(got[2]), bits(PleHostLookup(table, lanes=1).step([42])[0]))  # == a brand new lane
    keep = restarted.step([40, 41, 42, 43])
    assert torch.equal(bits(got[[0, 1, 3]]), bits(keep[[0, 1, 3]]))
    lookup.reset()  # all lanes
    assert (lookup.contexts == eos).all()
    # an EOS cuts the n-gram: the row after [.., EOS, c] does not depend on what preceded the EOS
    rows = []
    for prefix in ([1, 2], [300, 4000], []):
        lookup.reset()
        for token in (*prefix, eos):
            lookup.step([token])
        rows.append(lookup.step([777])[0].clone())
    assert torch.equal(bits(rows[0]), bits(rows[1])) and torch.equal(bits(rows[0]), bits(rows[2]))


def test_partial_batch_zero_rows_and_out_buffer(table, cfg):
    lookup = PleHostLookup(table, lanes=32)
    lookup.step(list(range(1, 33)))
    block = lookup.step([5, 6, 7])  # only 3 lanes advance; rows 3.. are zero (no stale rows of the previous step)
    assert not block[:3].eq(0).all(dim=-1).any() and block[3:].eq(0).all()
    other = torch.full((32, cfg.ple_embedding_width), 7.0, dtype=torch.bfloat16)
    before = lookup.staging.clone()
    got = lookup.step([8, 9], out=other)  # caller-owned double buffer
    assert got is other and torch.equal(lookup.staging, before) and other[2:].eq(0).all()


def test_lookup_tokens_lanes_chain_equals_steps(table, cfg):
    rng = np.random.default_rng(5)
    lanes, steps = 8, 4
    tokens = np.array([random_tokens(rng, cfg, steps) for _ in range(lanes)], dtype=np.int64)
    contexts = np.array([random_tokens(rng, cfg, 2) for _ in range(lanes)], dtype=np.int64)
    saved = contexts.copy()
    rows, chain = table.lookup_tokens_lanes(tokens, contexts)
    assert np.array_equal(contexts, saved) and rows.shape == (lanes, steps, cfg.ple_embedding_width)
    assert chain.shape == (lanes, steps + 1, 2) and np.array_equal(chain[:, 0], contexts)
    seq = PleHostLookup(table, lanes=lanes)
    seq.contexts[:] = contexts
    for s in range(steps):
        got = seq.step(tokens[:, s].tolist())
        assert np.array_equal(got.view(torch.int16).numpy(), rows[:, s]), s
        assert np.array_equal(seq.contexts, chain[:, s + 1]), s


def test_release_mappings_keeps_bytes(checkpoint_dir, table, expect_error):
    mapped = PleTable.open(checkpoint_dir, "mmap")
    lookup = PleHostLookup(mapped, lanes=4, release_every=1)  # drop the page-table entries after every step
    plain = PleHostLookup(table, lanes=4)
    for tokens in ([1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]):
        assert torch.equal(lookup.step(tokens), plain.step(tokens))
    assert mapped._maps and not table._maps
    with expect_error(ValueError):
        PleTable.open(checkpoint_dir, "bogus")


def test_validation(table, cfg, expect_error):
    lookup = PleHostLookup(table, lanes=4)
    for bad in ([], [1, 2, 3, 4, 5], [-1], [cfg.vocab_size], [0, cfg.vocab_size + 5]):
        with expect_error(ValueError):
            lookup.step(bad)
    with expect_error(ValueError):
        lookup.reset(0, [cfg.vocab_size])
    assert lookup.steps == 0 and (lookup.contexts == cfg.eos_token_id).all()  # a rejected step changes nothing


def test_matches_pkg_config_dims(checkpoint_dir):
    ckpt = Qwen4Checkpoint(checkpoint_dir)
    table = PleTable.open(checkpoint_dir)
    lookup = PleHostLookup(table)
    assert lookup.staging.shape == (32, ckpt.config.ple_embedding_width) and lookup.contexts.shape == (32, 2)


@pytest.mark.parametrize("advise", [False, True])
def test_pread_rows_evicted_file(tmp_path, advise, expect_error):
    """Rows evicted from the page cache come back byte-exact with and without the WILLNEED queue; truncation is an error."""
    data = np.random.default_rng(3).integers(0, 256, size=1 << 24, dtype=np.uint8).tobytes()
    path = tmp_path / "rows.bin"
    path.write_bytes(data)
    fd = os.open(path, os.O_RDONLY)
    os.fsync(os.open(path, os.O_RDWR))
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    offsets = [
        int(o) * 2 for o in np.random.default_rng(4).integers(0, (len(data) - 256) // 2, size=300)
    ]  # some rows straddle pages
    out = bytearray(len(offsets) * 256)
    pread_rows([fd] * len(offsets), offsets, memoryview(out), 256, advise)
    assert bytes(out) == b"".join(data[o : o + 256] for o in offsets)
    with expect_error(ValueError):  # a row past the end of the file is truncated, not silently zero
        pread_rows([fd], [len(data) - 100], memoryview(bytearray(256)), 256, advise)
    os.close(fd)


def test_advise_table_same_rows(checkpoint_dir, table):
    assert table.advise  # default
    advised = PleHostLookup(table, lanes=4)
    plain = PleHostLookup(PleTable.open(checkpoint_dir, advise=False), lanes=4)
    for tokens in ([1, 2, 3, 4], [5, 6, 7, 8]):
        assert torch.equal(advised.step(tokens), plain.step(tokens))
