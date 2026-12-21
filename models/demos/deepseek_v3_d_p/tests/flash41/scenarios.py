# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Additional Flash workloads. Account for committed positions separately from padded compute."""

from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import CHUNK, SlotState

LIMIT = 1 << 20
CAPACITY = (LIMIT + CHUNK - 1) // CHUNK * CHUNK


def _full(n):
    return [(0, a, a + CHUNK) for a in range(0, n // CHUNK * CHUNK, CHUNK)]


# Turns populates both slots. The remaining scenarios restart slot zero
# while the last committed records of slot one must stay intact.
SCENARIOS = {
    "turns": [(0, 0, 2536), (1, 0, 5120), (0, 2496, 6072), (1, 4032, 8256), (0, 5120, 10240)],
    "fresh": _full(CHUNK),
    "resumed": _full(148480) + [(0, 145408, 150528), (0, 148480, 153600)],
    "sustained": _full(153600),
    "limit": _full(LIMIT) + [(0, LIMIT - CHUNK, LIMIT)],
}


def account(capacity, requests):
    state = SlotState(2, capacity)
    for slot, start, end in requests:
        chunk = PrefillChunk(slot, start, end)
        state.validate(chunk)
        previous = state.ends[slot]
        state.commit(chunk)
        committed = state.ends[slot]
        if committed <= previous:
            raise ValueError("Timing workload must advance the committed prefix")
        yield dict(
            slot=slot,
            actual_start=start,
            actual_end=end,
            new_tokens=committed - previous,
            recomputed_tokens=previous - start,
            uncommitted_tokens=end - committed,
            padding_tokens=CHUNK - (end - start),
        )


def summarize(records, times):
    if not records or len(times) != len(records):
        raise ValueError("Incomplete Flash workload")
    origin = times[0][0]
    rows = []
    total = 0
    for r, (submit, callbacks) in zip(records, times):
        if len(callbacks) != 40 or callbacks[-1] <= submit:
            raise ValueError("Expected 40 completions and a positive elapsed interval")
        total += r["new_tokens"]
        elapsed = callbacks[-1] - origin
        rows.append(
            dict(
                r,
                submit_ns=submit - origin,
                completed_ns=callbacks[-1] - origin,
                chunk_ms=(callbacks[-1] - submit) / 1e6,
                elapsed_ms=elapsed / 1e6,
                committed_tokens=total,
                cumulative_tokens_per_s=total * 1e9 / elapsed,
            )
        )
    return dict(ttfs_ms=rows[0]["chunk_ms"], tokens_per_s=rows[-1]["cumulative_tokens_per_s"], chunks=rows)
