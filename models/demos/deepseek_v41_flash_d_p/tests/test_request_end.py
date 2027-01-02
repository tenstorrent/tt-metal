# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Which chunks run the decoder layers under DECODER_SKIP=exact / replay128, and the decoder tail's history read. Host only."""

from types import SimpleNamespace

import pytest

from models.demos.common.prefill.prefill_chunk import PrefillChunk, decode_forward_metadata, forward_metadata_words
from models.demos.deepseek_v41_flash_d_p.tt import history_gather
from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model
from models.demos.deepseek_v41_flash_d_p.tt.sparse_attention import TtSparseAttention

CHUNK, TAIL, STRIPE = 5120, 1024, 160


def ran(request_end, last_rows, start=0):
    m = SimpleNamespace(last_rows=last_rows)
    ends = [min(s + CHUNK, request_end) for s in range(start, request_end, CHUNK)]
    return [TtDS41Model.runs_decoder(m, e, request_end) for e in ends]


def test_exact_runs_the_decoder_on_the_chunks_within_its_reach():
    assert ran(4 * CHUNK, 2688) == [False, False, False, True]
    assert ran(3 * CHUNK + 2688, 2688) == [False, False, False, True]
    assert ran(3 * CHUNK + 64, 2688) == [False, False, True, True]  # a short last chunk needs the one before it
    assert ran(64, 2688) == [True]


def test_replay128_runs_it_on_the_last_chunk_only():
    assert ran(3 * CHUNK + 64, 0) == [False, False, False, True]


@pytest.mark.parametrize("forward_chunks", [1, 2])
def test_request_end_word_round_trip(forward_chunks):
    layout = dict(token_window=3, cached_prefix=True, request_end=True)
    c = PrefillChunk(2, CHUNK, 2 * CHUNK, (1, 2, 3), cached_prefix=128, request_end=40000)
    words = forward_metadata_words([c], forward_chunks, **layout)
    assert decode_forward_metadata(words, forward_chunks, **layout)[0] == c


@pytest.mark.parametrize("start", [0, 31744, 31776, 32768, 100000, 163840 - 128])
def test_the_tail_reads_the_history_in_the_main_chunks_layout(monkeypatch, start):
    rows = 163840 // CHUNK * STRIPE
    monkeypatch.setattr(history_gather, "gather", lambda ckv, local_rows, at: (local_rows, rows))
    monkeypatch.setattr(history_gather, "Held", lambda buf: buf)
    ckv = SimpleNamespace(
        ratio=1,
        stripe=STRIPE,
        width=512,
        tok_width=512,
        rows=rows,
        max_seq=163840,
        geo=SimpleNamespace(chunk=CHUNK),
        history_rows=rows,
    )
    att = SimpleNamespace(geo=SimpleNamespace(chunk=TAIL), d=512, gather="rows")
    got, nb, stride = TtSparseAttention._compressed(att, ckv, start)
    assert got == min(-(-(start + TAIL) // CHUNK) * STRIPE, rows) and got == nb * STRIPE and stride == rows
