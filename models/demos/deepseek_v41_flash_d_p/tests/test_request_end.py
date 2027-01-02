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


class Model(SimpleNamespace):
    """The model's chunk rules, with one decoder window whose skipped or truncated rows are tracked as TtWindowCache does."""

    tail_from_cap, exact_rows = lambda self: True, TtDS41Model.exact_rows
    last_start, chunk_last = TtDS41Model.last_start, TtDS41Model.chunk_last

    def __init__(self, mode):
        last_rows = 2688 if mode == "exact" else 0
        super().__init__(
            skip_mode=mode, decoder=list(range(20, 40)), cfg=SimpleNamespace(window=128), last_rows=last_rows
        )

    def serve(self, request_start, request_end, chunk=CHUNK, first_end=None):
        """``last`` of every chunk, each put through the model's own refusal."""
        out, start, missing = [], request_start, request_start  # rows below ``missing`` are not computed
        while start < request_end:
            end = min(first_end if first_end and start == request_start else start + chunk, request_end)
            last = self.chunk_last(start, end, request_end, first=start == request_start)
            self._last, self._req = last is True, request_start
            masked = start > 0 and missing > start - 128
            state = SimpleNamespace(
                window={i: SimpleNamespace(carry_masked=lambda s, m=masked: m) for i in self.decoder}
            )
            TtDS41Model._check_last_start(self, start, end, state)
            if last is False:
                missing = end
            out.append(last)
            start = end
        return out, missing


@pytest.fixture(autouse=True)
def block64(monkeypatch):
    monkeypatch.setenv("DS41_KV_BLOCK_SIZE", "64")


def test_exact_runs_the_decoder_on_the_chunks_within_its_reach():
    m = Model("exact")
    assert m.serve(0, 4 * CHUNK)[0] == [False, False, False, True]
    assert m.serve(0, 3 * CHUNK + 2688)[0] == [False, False, False, True]
    assert m.serve(0, 3 * CHUNK + 64)[0] == [False, False, None, True]  # a short last chunk needs the one before it
    assert m.serve(0, 64)[0] == [True]


def test_replay128_runs_every_layer_when_the_last_chunk_is_shorter_than_its_tail():
    m = Model("replay128")
    assert m.serve(0, 3 * CHUNK + 640)[0] == [False, False, False, True]
    assert m.serve(0, 3 * CHUNK + 64)[0] == [False, False, None, None]
    assert m.serve(0, 64)[0] == [True]


@pytest.mark.parametrize("mode, reach", [("exact", 2668), ("replay128", 128)])
@pytest.mark.parametrize("request_start", [0, 1920, 37312])
def test_no_length_is_refused_and_the_rows_decode_reads_are_computed(mode, reach, request_start):
    m = Model(mode)
    for n in [*range(1, 2 * CHUNK, 31), *range(2 * CHUNK - 70, 3 * CHUNK, 7)]:
        for first_end in (None, (request_start // CHUNK + 1) * CHUNK):
            end = request_start + n
            _, missing = m.serve(request_start, end, first_end=first_end)
            assert missing <= max(request_start, end // 64 * 64 - reach), (n, first_end, missing)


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
