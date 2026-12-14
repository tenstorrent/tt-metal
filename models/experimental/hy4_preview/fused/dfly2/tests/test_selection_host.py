# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host only (spec hy4_specs/dfly2_device_spec.md 3.5, WP4): the selection of a DFly2 draft row on the device,
"source row + own block", against vLLM's list builder.

    python -m pytest models/experimental/hy4_preview/fused/dfly2/tests/test_selection_host.py

1. The kernels' own arithmetic (kernels/sm_common.hpp source_list, compiled on the host: sparse_mla/tests/
   host_source.cpp) against the host model (fused/dfly2/selection.py) on random and edge words.
2. The row reader's assembly of a list chunk by chunk (sm_reader.cpp SM_SOURCE: the table part read from row
   1 + src, the block part written behind it), transcribed, against the model's list.
3. The model over 32 chips against the Python transcription of vLLM's ``_build_dfly_reuse_indices_kernel``
   (reference/dfly2.py reuse_indices) on random snapshots of five layers and random blocks: every draft row reads
   exactly the positions vLLM's list holds, and every row of a block the same history on every chip.
4. The overflow rule: a chip whose share of the source row's picks leaves no room for the block's rows keeps the
   block's rows, drops the history's tail (the snapshot's order) and counts the row; the positions read are vLLM's
   minus exactly those entries.
"""

import random
import subprocess
from pathlib import Path

import pytest
import torch

from models.experimental.hy4_preview.fused.dfly2 import selection as S
from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames
from models.experimental.hy4_preview.reference import dfly2 as D

HOST_SOURCE = Path(__file__).parents[2] / "sparse_mla" / "tests" / "host_source.cpp"
LAYERS = 5
ROWS = 8
CHUNK = 128  # sparse_mla chunk_rows


@pytest.fixture(scope="module")
def host_source(tmp_path_factory):
    exe = tmp_path_factory.mktemp("host_source") / "host_source"
    # (SAST: the command is this test's own (a helper it built); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Werror", "-o", str(exe), str(HOST_SOURCE)], check=True)
    return exe


def _random_table(rng, users, chip):
    """A chip's snapshot table with random counts (some above the cap, as a broken count row could hold) and ids."""
    table = torch.zeros(1 + users, S.TOPK, dtype=torch.int64)
    for s in range(users):
        # bearer:disable python_lang_weak_random
        n = rng.choice([0, 1, 5, 127, 128, 129, 1000, 2040, 2041, 2042, 2047, 2048])
        table[0, s] = n
        # bearer:disable python_lang_weak_random
        table[1 + s, :n] = torch.tensor([rng.randrange(1 << 16) for _ in range(n)], dtype=torch.int64)
    return table


def test_kernel_header(host_source):
    """sm_common.hpp source_list == the model on every word: hist, the block's rows first .. first + own - 1, the
    entries dropped."""
    rng = random.Random(11)
    cases = [
        # (table count, src, users, top, start, chip, cap)
        (0, 0, 8, 0, 0, 0, 2048),
        (2048, 0, 8, 127, 121, 0, 2048),  # a full chip and a block of 7 on it: 7 dropped
        (2042, 3, 8, 127, 121, 0, 2048),  # one too many
        (2041, 3, 8, 127, 121, 0, 2048),  # exactly full
        (65536, 1, 8, 127, 125, 0, 2048),  # a count above the cap is clamped first
        (0xFFFFFFFF, 1, 8, 4095, 4090, 31, 2048),
        (100, S.NONE, 8, 4095, 4090, 31, 2048),  # no source row: the block only
        (100, 8, 8, 4095, 4090, 31, 2048),  # a source word past the table: no history
        (100, 2, 8, S.NONE, 0, 5, 2048),  # an idle row: nothing
        (100, 2, 8, 1 << 27, 0, 5, 2048),
        (100, 2, 8, 50, 60, 0, 2048),  # start above top: history only
        (5, 2, 8, 130, 125, 0, 4),  # a cap below the block: its newest rows
    ]
    for _ in range(20000):
        # bearer:disable python_lang_weak_random
        top = rng.choice([rng.randrange(0, 300), rng.randrange(0, 1 << 20), rng.randrange(4090, 4100), S.NONE])
        start = max(0, top - rng.randrange(0, 7)) if top != S.NONE else 0  # bearer:disable python_lang_weak_random
        cases.append(
            (
                # bearer:disable python_lang_weak_random
                rng.choice([0, 1, 2041, 2042, 2048, 2049, rng.randrange(0, 2049), rng.randrange(0, 1 << 32)]),
                rng.choice([0, 3, 7, 8, S.NONE]),  # bearer:disable python_lang_weak_random
                8,
                top,
                start,
                rng.randrange(32),  # bearer:disable python_lang_weak_random
                rng.choice([2048, 2048, 2048, 128, 3]),  # bearer:disable python_lang_weak_random
            )
        )
    text = "".join(" ".join(str(v) for v in c) + "\n" for c in cases)
    # bearer:disable python_lang_os_command_injection
    out = subprocess.run([str(host_source)], input=text, capture_output=True, text=True, check=True).stdout.split("\n")
    cut = 0
    for case, line in zip(cases, out):
        count, src, users, top, start, chip, cap = case
        hist, first, own, dropped = (int(v) for v in line.split())
        table = torch.zeros(1 + users, users, dtype=torch.int64)  # (the count row; the ids are not compared here)
        if src < users:
            table[0, src] = count
        want = S.source_list(table, src, top, start, chip, users, cap)
        want_own = S.own_rows(top, start, chip, cap) if top < S.IDLE_FROM else []
        assert (hist, dropped) == (want.hist, want.dropped), (case, line)
        assert own == len(want_own) and (own == 0 or want_own == list(range(first, first + own))), (case, line)
        assert hist + own <= cap, (case, line)
        cut += dropped != 0
    print(f"HY4_DFLY2 selection host: sm_common.hpp source_list on {len(cases)} words equal to the model ({cut} cut)")


def reader_ids(table, l: S.ChipList, src: int, first: int) -> list:
    """sm_reader.cpp SM_SOURCE's assembly of one token row's ids, chunk by chunk, as the kernel does it."""
    n = len(l.ids)
    out = []
    for c in range(-(-n // CHUNK)):
        lo, valid = c * CHUNK, min(CHUNK, n - c * CHUNK)
        from_table = min(l.hist - lo, valid) if l.hist > lo else 0
        idx = [int(v) for v in table[1 + src, lo : lo + from_table].tolist()] if from_table else []
        idx += [first + (lo + i - l.hist) for i in range(from_table, valid)]
        out += idx
    return out


def test_reader_assembly():
    """The chunk loop of the reader gives the model's list, also when the history ends inside a chunk, at a chunk's
    edge, or fills the list."""
    rng = random.Random(3)
    for chip in (0, 7, 31):
        table = _random_table(rng, ROWS, chip)
        for src in range(ROWS):
            for top in (chip * 128 + 3, chip * 128 + 127, 4096 * 3 + chip * 128 + 64):
                for w in range(1, 8):
                    start = max(0, top - (w - 1))
                    l = S.source_list(table, src, top, start, chip)
                    own = S.own_rows(top, start, chip)
                    first = own[0] if own else 0
                    assert reader_ids(table, l, src, first) == l.ids, (chip, src, top, w)


def _scenario(rng, width, max_context):
    """One draft pass of ROWS token rows: conversations with blocks of ``width`` rows (a last short one when the rows
    do not divide), each with its anchor, a distinct source row of the pass before and, for each of the five layers,
    the source row's picks (positions below the anchor, best first, at most 2048, -1 padded)."""
    blocks, row = [], 0
    sources = list(range(ROWS))
    rng.shuffle(sources)
    while row < ROWS:
        w = min(width, ROWS - row)
        # bearer:disable python_lang_weak_random
        anchor = rng.choice([1, 2, 100, 2047, 2048, 2049, 4095, 4096, rng.randrange(1, max_context)])
        blocks.append(dict(first=row, width=w, anchor=anchor, source=sources[len(blocks)]))
        row += w
    snapshots = torch.full((LAYERS, ROWS, S.TOPK), -1, dtype=torch.int64)
    for b in blocks:
        for i in range(LAYERS):
            a = b["anchor"]
            # bearer:disable python_lang_weak_random
            n = min(S.TOPK, a, rng.choice([S.TOPK, S.TOPK, rng.randrange(0, S.TOPK + 1)]))
            picks = rng.sample(range(a), n)
            snapshots[i, b["source"], :n] = torch.tensor(picks, dtype=torch.int64)
    return blocks, snapshots


def _vllm_sets(blocks, snapshots, width):
    """reuse_indices for the pass: per layer, per block, per row offset j the set of positions vLLM's list holds."""
    out = D.reuse_indices(
        snapshots,
        list(range(LAYERS)),
        [True] * len(blocks),
        [b["source"] for b in blocks],
        [b["anchor"] for b in blocks],
        S.TOPK,
        0,
        width,
    )
    sets = []
    for i in range(LAYERS):
        per = []
        for k, b in enumerate(blocks):
            per.append([set(v for v in out[i, k * width + j].tolist() if v >= 0) for j in range(b["width"])])
        sets.append(per)
    return sets


def _pages(blocks):
    srcs, tops, starts = [S.NONE] * ROWS, [S.NONE] * ROWS, [0] * ROWS
    for b in blocks:
        for j in range(b["width"]):
            r = b["first"] + j
            srcs[r], tops[r], starts[r] = b["source"], b["anchor"] + j, b["anchor"]
    return srcs, tops, starts


@pytest.mark.parametrize("width", [1, 2, 3, 4, 6, 7])
def test_against_vllm_builder(width):
    """Random snapshots and blocks: over the 32 chips each draft row reads exactly vLLM's list, as a set of positions
    (history = the source row's picks below the anchor, then the block causally), no position twice; on every chip
    every row of a block takes the same history, in the snapshot's order; nothing is dropped."""
    rng = random.Random(100 + width)
    total = 0
    for trial in range(6):
        blocks, snapshots = _scenario(rng, width, max_context=1 << 20 if trial % 2 else 70000)
        want = _vllm_sets(blocks, snapshots, width)
        srcs, tops, starts = _pages(blocks)
        for i in range(LAYERS):
            tables = [S.chip_table(snapshots[i], c) for c in range(S.CHIPS)]
            got, dropped = S.device_positions(tables, srcs, tops, starts)
            for k, b in enumerate(blocks):
                for j in range(b["width"]):
                    r = b["first"] + j
                    assert got[r] == want[i][k][j], (width, trial, i, k, j, len(got[r] ^ want[i][k][j]))
                    assert sum(dropped[r]) == 0
                    total += len(got[r])
            for c in range(S.CHIPS):
                lists = S.source_lists(tables[c], srcs, tops, starts, c)
                for b in blocks:
                    head = lists[b["first"]]
                    for j in range(1, b["width"]):
                        l = lists[b["first"] + j]
                        assert l.hist == head.hist and l.ids[: l.hist] == head.ids[: head.hist]
                    picks = [int(p) for p in snapshots[i, b["source"]].tolist() if p >= 0]
                    assert S.positions(head.ids[: head.hist], c) == [p for p in picks if kv_frames.chip_of(p) == c]
    print(f"HY4_DFLY2 selection vs vLLM builder, blocks of {width}: {total} (row, position) pairs equal over 32 chips")


def test_overflow_rule():
    """Every pick of the source row on one chip (2048 of the 2048), the block's rows on the same chip: per row j the
    list keeps its j + 1 block rows and the first 2047 - j picks; the rows cut are counted; the positions read are
    vLLM's minus exactly the dropped tail. A second chip with 2041 picks and a block of 7 fits exactly."""
    chip = 9
    anchor = 20 * kv_frames.PERIOD + chip * kv_frames.STRIPE_BLOCK + 40  # the block a .. a + 6 on chip 9
    on_chip = [p for p in range(anchor) if kv_frames.chip_of(p) == chip]
    rng = random.Random(5)
    for n_picks, other in ((2048, 0), (2041, 7)):
        picks = rng.sample(on_chip, n_picks) + rng.sample(
            [p for p in range(anchor) if kv_frames.chip_of(p) != chip], other
        )
        rng.shuffle(picks)
        picks = sorted(picks, key=lambda p: kv_frames.chip_of(p) != chip)[:2048]  # this chip's picks first (best)
        snapshots = torch.full((LAYERS, ROWS, S.TOPK), -1, dtype=torch.int64)
        snapshots[:, 2, : len(picks)] = torch.tensor(picks, dtype=torch.int64)
        blocks = [dict(first=0, width=7, anchor=anchor, source=2)]
        want = _vllm_sets(blocks, snapshots, 7)
        srcs, tops, starts = _pages(blocks)
        tables = [S.chip_table(snapshots[0], c) for c in range(S.CHIPS)]
        got, dropped = S.device_positions(tables, srcs, tops, starts)
        lists = S.source_lists(tables[chip], srcs, tops, starts, chip)
        ordered = [p for p in picks if kv_frames.chip_of(p) == chip]
        cut_rows = 0
        for j in range(7):
            over = max(0, len(ordered) + j + 1 - S.TOPK)
            assert dropped[j][chip] == over and sum(dropped[j]) == over, (n_picks, j, dropped[j])
            assert len(lists[j].ids) == min(S.TOPK, len(ordered) + j + 1)
            assert S.positions(lists[j].ids[lists[j].hist :], chip) == list(range(anchor, anchor + j + 1))
            lost = set(ordered[len(ordered) - over :]) if over else set()
            assert got[j] == want[0][0][j] - lost and lost <= want[0][0][j], (n_picks, j)
            cut_rows += over != 0
        # (the kernel's counter: token rows with a cut, summed over the launches)
        assert cut_rows == (7 if n_picks == 2048 else 0), cut_rows
    print("HY4_DFLY2 selection overflow: the history's tail dropped, the block's rows kept, 7 rows counted")
