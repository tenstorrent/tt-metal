# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reconcile the two Flash rank logs with a full-depth d-gen producer."""

import json
import re

from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk

from ..tt.stage import CHUNK, DEPTH, FlashStage

_CHUNKS = (DEPTH + CHUNK - 1) // CHUNK
_START = re.compile(
    r"\[pp rank (\d+)\] CHUNK_START c=(\d+) compute_start=(\d+(?:\.\d+)?) slot=(\d+) \[(\d+),(\d+)\)"
    r" provided=\S+(?: chunks=(.+))?$"
)
_LANE = re.compile(r"(\d+):\[(\d+),(\d+)\)")
_WORKER = re.compile(
    r"\[pp rank (\d+)/2\] stage=(\d+)/2 .*?layers=\[(\d+), (\d+)\).*?chunk_size=(\d+) "
    r"forward_chunks=(\d+) max_seq_len=(\d+) num_users=(\d+) sp=4 tp=4 sp_axis=0 traced=1"
)


def _forward(line):
    match = _START.search(line.rstrip())
    if not match:
        raise ValueError("Malformed CHUNK_START record")
    rank, number, clock, slot, lo, hi, lanes = match.groups()
    rank, number, slot, lo, hi = map(int, (rank, number, slot, lo, hi))
    first = PrefillChunk(slot, lo, hi)
    if lanes is None:
        return rank, number, float(clock), (first,)
    matches = list(_LANE.finditer(lanes))
    chunks = tuple(PrefillChunk(*map(int, m.groups())) for m in matches)
    if not chunks or first != chunks[0] or ",".join(m.group() for m in matches) != lanes:
        raise ValueError("Malformed packed positions or incorrect first lane")
    return rank, number, float(clock), chunks


def _cadence(starts):
    """Rank 1 start-to-start rate. Only count a complete forward followed by another matched start."""
    windows = {}
    for (start, chunks), (end, _) in zip(starts, starts[1:]):
        if end <= start:
            # A host clock adjustment invalidates timing, not the slot audit.
            return []
        if any(c.actual_end - c.actual_start != CHUNK for c in chunks):
            continue
        first = min(c.actual_start for c in chunks)
        last = max(c.actual_start for c in chunks)
        # Forty depth steps per window. At 16 slots this groups 640 full chunks.
        band = first // (40 * CHUNK)
        row = windows.setdefault(band, dict(prior_min=first, prior_max=last, forwards=0, tokens=0, seconds=0.0))
        row["prior_min"] = min(row["prior_min"], first)
        row["prior_max"] = max(row["prior_max"], last)
        row["forwards"] += 1
        row["tokens"] += len(chunks) * CHUNK
        row["seconds"] += end - start
    return [dict(row, tokens_per_second=row["tokens"] / row["seconds"]) for _, row in sorted(windows.items())]


def full_depth_results(config, runner, producer):
    """Only count matching starts. A separate live runtime summary proves retirement."""
    stages, positions = {}, {}
    calls = [0, 0]
    starts = []
    pending = {}
    for line in runner:
        if config_line := _WORKER.search(line):
            rank, index, first, end, size, width, extent, users = map(int, config_line.groups())
            if rank != index or rank in stages or width not in (1, 4) or users % width:
                raise ValueError("Invalid or repeated full-depth worker")
            stage = FlashStage.build(config, rank, forward_chunks=width, users=users)
            if (tuple(stage.layout.layers), CHUNK, stage.layout.padded_extent) != (
                tuple(range(first, end)),
                size,
                extent,
            ):
                raise ValueError("Worker does not match the Flash stage layout")
            if stages and (width, users) != (forward_chunks, slots):
                raise ValueError("Different full-depth configuration on the two ranks")
            forward_chunks, slots = width, users
            stages[rank] = stage
            positions[rank] = dict.fromkeys(range(users), 0)
            forwards = _CHUNKS * slots // width
        if "CHUNK_START " not in line:
            continue
        rank, number, clock, chunks = _forward(line)
        if rank not in stages or number != calls[rank] or number > forwards:
            raise ValueError(f"Unexpected rank or forward {rank=} {number=}")
        if number == forwards:
            # A fresh client reuses slot zero after all requests retire.
            if chunks != (PrefillChunk(0, 0, CHUNK),) + (EMPTY_CHUNK,) * (forward_chunks - 1):
                raise ValueError("Unexpected reconnect prefix")
        else:
            if any(c.is_empty or c.actual_end != min(c.actual_start + CHUNK, DEPTH) for c in chunks):
                raise ValueError("Full-depth forward contains padding or an incorrect tail")
            positions[rank] = stages[rank].validate_forward(chunks, prefix_lengths=positions[rank])
            if rank == 1:
                starts.append((clock, chunks))
        if number in pending:
            if pending.pop(number) != chunks:
                raise ValueError(f"Stage disagreement at forward {number}")
        else:
            pending[number] = chunks
        calls[rank] += 1

    if len(stages) != 2:
        raise ValueError("Expected two Flash stage headers from one worker run")
    chunks = _CHUNKS * slots
    common = min(*calls, forwards)
    ends = [min(positions[0][slot], positions[1][slot]) for slot in range(slots)]
    tokens = sum(ends)
    reports = [s.rstrip() for s in producer if s.startswith("Flash ")]
    summary = [s for s in reports if s.startswith("Flash F") and " BackendRuntime " in s]
    if summary:
        prefix = f"Flash F{forward_chunks} BackendRuntime "
        expected = dict(
            live=True,
            slots=list(range(slots)),
            tokens=DEPTH * slots,
            chunks=chunks,
            forwards=forwards,
            padding=chunks * CHUNK - DEPTH * slots,
        )
        if len(summary) != 1 or not summary[0].startswith(prefix) or json.loads(summary[0][len(prefix) :]) != expected:
            raise ValueError("Inconsistent d-gen retirement summary")
    retired = bool(summary) and common == forwards and tokens == slots * DEPTH
    timer = "Flash runtime full_depth_ns="
    clocks = [s.removeprefix(timer) for s in reports if s.startswith(timer)]
    if len(clocks) > 1 or (clocks and (not clocks[0].isdecimal() or int(clocks[0]) <= 0)):
        raise ValueError("Invalid d-gen full-depth timer")
    elapsed = int(clocks[0]) * 1e-9 if clocks and retired else None
    return dict(
        forward_chunks=forward_chunks,
        slots=slots,
        rank_forwards=calls,
        matched_forwards=common,
        chunks=common * forward_chunks,
        expected_chunks=chunks,
        positions=ends,
        tokens=tokens,
        padding=common * forward_chunks * CHUNK - tokens,
        cadence=_cadence(starts[:common]),
        runtime_seconds=elapsed,
        runtime_tokens_per_second=tokens / elapsed if elapsed else None,
        retired=retired,
        reconnect_started=min(calls) == forwards + 1,
    )
