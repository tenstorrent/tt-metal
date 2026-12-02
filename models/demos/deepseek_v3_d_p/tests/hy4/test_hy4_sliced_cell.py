# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The chip-local programs AROUND the routed-expert op of a sliced MoE layer (``tt/hy4/shared_experts.py`` with the
serving form's trims out, skip, xg) on ONE chip as ONE trace: the time of a replay and every output checked.

    row index                     kernels/shared_index.cpp                                   == the host's, exactly
    untilize + row gather (xg)    kernels/used_untilize_reader | _compute, shared_scatter_writer
                                                                              rows of the pairs == x's rows, exactly
    untilize of the rows in use   kernels/used_untilize_*.cpp on the op's BFP8 output (here: host-written values)
                                                           rows of the pairs == the stock untilize's, exactly
    weighted sum                  post_combine_reduce (row-indexed)       == a SAVED run's [S, 6144], bit for bit

    test_sliced_cell   one device session; for each token count S of HY4_PF_CELL_TOKENS (1024, 4096): host-made picks
                       (8 of 256 experts a token, skewed), weights, x and a stand-in for the routed op's output:
                         1. the four programs, eager: the checks above;
                         2. the four captured as ONE trace, HY4_PF_CELL_SAMPLES samples of HY4_PF_CELL_REPLAYS
                            replays behind one wait each: us a replay (HY4_PF_CELL_REPLAYS=0: one replay, no time);
                         3. the last replay's outputs: the checks again;
                         4. ANOTHER case written by the host into the same device tensors, one more replay, the
                            checks against that case.

    test_sliced_cell_overfull   ONE column that gets about 6 of a token's 8 picks (the chip's 64 experts: more pairs
                       than a buffer of 4 S + 2016 rows holds; no saved run), eager: the row index against the
                       host's (a pair at or past the buffer's end has the skip value), the rows of the pairs that
                       have a row gathered and untilized exactly, the weighted sum against the SAME programs run
                       once more with the weights of the pairs without a row set to zero (equal in every bit only
                       if such a pair is DROPPED), and that second run against the host's sum over the pairs that
                       have a row (torch, PCC > 0.999).

HY4_PF_CELL_CAPACITY: the dispatch buffer's capacity factor, rows = factor x S + 2016 (never more than the 8 picks a
token: tt/hy4/shared_experts.py buffer_rows). The cases of test_sliced_cell are the same at every factor (the
stand-in's rows past the buffer of factor 4 are drawn behind the others), so the saved runs hold.
    8 (the default, the sliced layers' own: the picks a token)   the column of test_sliced_cell_overfull FITS: no pair
                       is without a row, nothing may differ and the test PASSES (its lines say "OVERFULL at 4 x,
                       fits here" and "0 pairs of 0 tokens");
    4                  the column OVERFLOWS, and a pair without a row is not dropped (post_combine_reduce skips the
                       read of its row and still multiplies and adds what its core read last): the test ends as
                       XFAIL on the board and says how many tokens differ and how many of them hold the token's
                       previous local row once more (measured 2026-12-02: 609 of 1,024 and 3,543 of 4,096 tokens).
                       It would pass if such pairs were dropped.

Behind the ONE trace's time each program is timed alone as a trace of its own (``_parts``). With the trim xg the
row index is written by the gather program's writer (kernels/shared_scatter_writer.cpp), not by a program of its
own, so it is timed with the gather; the mock walks the same calls in the same order.

Each program's circular buffers (the sum of the descriptor's buffer sizes, bytes a core) are logged where the program
is handed to the device, on the mock too.
The saved runs (``<HY4_PF_CELL_GOLDEN>/sliced_cell_S<S>_<case>.pt``) are written only with HY4_PF_CELL_SAVE=1.
Lines start with HY4_PF_CELL; the last ones are, per sample, ``HY4_PF_CELL sample us=<sum over the token counts>``
and once ``HY4_PF_CELL sliced us=<the median sample>``. On the mock the programs are compiled and placed; nothing
runs, nothing is compared, no time is printed.
"""

from __future__ import annotations

import hashlib
import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.hy4.shared_experts import TtSlicedRoutedExperts, buffer_rows

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
TOKENS = [int(v) for v in os.environ.get("HY4_PF_CELL_TOKENS", "1024,4096").split(",") if v]
REPLAYS = int(os.environ.get("HY4_PF_CELL_REPLAYS", "50"))
SAMPLES = int(os.environ.get("HY4_PF_CELL_SAMPLES", "9"))
GOLDEN = os.environ.get("HY4_PF_CELL_GOLDEN", "")
SAVE = os.environ.get("HY4_PF_CELL_SAVE", "0") == "1"
CAPACITY = int(os.environ.get("HY4_PF_CELL_CAPACITY", "8"))  # the dispatch buffer's capacity factor
SP, E, LOCAL, K, H = 8, 256, 64, 8, 6144  # source chunks, experts, a chip's, picks a token, hidden
DRAM = ttnn.DRAM_MEMORY_CONFIG


def host_case(S, seed, overfull=False):
    """Picks, weights and x of S tokens; the chip's experts 0 .. 63: counts, region offsets, the offsets per source
    chunk (offset_cumsum's), every pair's row in the dispatch buffer (``cap`` = none); y: a stand-in for the routed
    op's output [cap, H] (BFP8 on the device). ``overfull``: the chip's experts get most of every token's picks, more
    pairs than a buffer of capacity factor 4 has rows: the counts and offsets are whole all the same (offset_cumsum
    knows no cap), a pair whose row would be at or past ``cap`` has none (shared_index.cpp). ``cap`` is the buffer of
    HY4_PF_CELL_CAPACITY; every random draw is the one of factor 4 (y's rows past that buffer are drawn last)."""
    g = torch.Generator().manual_seed(seed)
    chunk = S // SP
    cap4 = -(-(4 * S + 32 * (LOCAL - 1)) // 32) * 32
    cap = buffer_rows(S, CAPACITY, LOCAL, K)
    assert cap >= cap4 or CAPACITY < 4, (cap, cap4)
    weight = torch.rand(E, generator=g) ** 2 + 0.05
    if overfull:
        weight[LOCAL:] *= 0.1
    picks = torch.multinomial(weight.expand(S, E), K, replacement=False, generator=g)
    hist = torch.stack([torch.bincount(picks[r * chunk : (r + 1) * chunk].flatten(), minlength=E) for r in range(SP)])
    counts, regions = torch.zeros(E, dtype=torch.long), torch.zeros(E, dtype=torch.long)
    per_chunk = torch.zeros(SP, E, dtype=torch.long)
    in_use = torch.zeros(cap, dtype=torch.bool)
    at = 0
    for e in range(LOCAL):
        counts[e], regions[e] = hist[:, e].sum(), at
        per_chunk[:, e] = at + torch.cumsum(hist[:, e], 0) - hist[:, e]
        in_use[at : at + int(counts[e])] = True  # (a slice past the end selects nothing)
        at += -(-int(counts[e]) // 32) * 32
    assert (at > cap4) if overfull else (at <= min(cap, cap4)), (at, cap, cap4)
    index = torch.full((S, K), cap, dtype=torch.long)
    for r in range(SP):
        ctr = per_chunk[r].clone()
        for t in range(r * chunk, (r + 1) * chunk):
            for k in range(K):
                e = int(picks[t, k])
                if e < LOCAL and ctr[e] < cap:
                    index[t, k] = ctr[e]
                    ctr[e] += 1
    x = (torch.randn(S, H, generator=g) * torch.pow(10.0, torch.randint(-1, 2, (S, 1), generator=g).float())).to(
        torch.bfloat16
    )
    w = torch.rand(S, K, generator=g).to(torch.bfloat16)
    y = torch.randn(cap4, H, generator=g) * 0.5
    if cap > cap4:
        y = torch.cat([y, torch.randn(cap - cap4, H, generator=g) * 0.5])
    y = y[:cap]
    mask = torch.full((E + 1,), -1, dtype=torch.int32)
    mask[:LOCAL] = 0
    return dict(
        picks=picks, w=w, x=x, y=y, counts=counts, regions=regions, per_chunk=per_chunk, index=index, rows=in_use,
        cap=cap, used=at, pairs=int(counts.sum()), mask=mask,
    )  # fmt: skip


def _rm(t, dtype, device=None):
    return ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=None if device is None else DRAM
    )


def _tile(t, dtype, device=None):
    return ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=None if device is None else DRAM
    )


def _host_tensors(case):
    """The case as host tensors, in the order of ``_one_size``'s device tensors."""
    S = case["x"].shape[0]
    return (
        _rm(case["picks"].reshape(1, 1, S, K).to(torch.int32), ttnn.uint16),
        _rm(case["w"].float().reshape(1, 1, S, K), ttnn.bfloat16),
        _rm(case["per_chunk"].to(torch.int32), ttnn.uint32),
        _tile(case["x"].float().reshape(1, 1, S, H), ttnn.bfloat16),
        _tile(case["y"], ttnn.bfloat8_b),
        _rm(case["counts"].reshape(1, E).to(torch.int32), ttnn.uint32),
        _rm(case["regions"].reshape(1, E).to(torch.int32), ttnn.uint32),
    )


def _saved(label, name, got):
    """True when ``got`` (bf16) is the saved run's in every bit (or was saved now, with HY4_PF_CELL_SAVE=1)."""
    assert GOLDEN, "HY4_PF_CELL_GOLDEN is not set"
    path = os.path.join(GOLDEN, f"{name}.pt")
    sha = hashlib.sha256(got.view(torch.int16).numpy().tobytes()).hexdigest()
    if not os.path.exists(path):
        assert SAVE, f"{path}: no saved run (HY4_PF_CELL_SAVE=1 writes one)"
        os.makedirs(GOLDEN, exist_ok=True)
        torch.save({"part": got, "sha": sha}, path)
        logger.info(f"HY4_PF_CELL {label}: the weighted sum {tuple(got.shape)} saved to {path} (sha256 {sha[:16]})")
        return True
    ref = torch.load(path)
    differ = ref["part"].view(torch.int16) != got.view(torch.int16)
    logger.info(
        f"HY4_PF_CELL {label}: weighted sum: {int(differ.sum())} of {differ.numel()} values differ in a bit from the "
        f"saved run's ({int(differ.any(dim=1).sum())} of {differ.shape[0]} rows)"
    )
    return not bool(differ.any()) and sha == ref["sha"]


def _capture(device, fn):
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        try:
            out = fn()
        finally:
            ttnn.end_trace_capture(device, tid, cq_id=0)
    except BaseException:
        ttnn.release_trace(device, tid)
        raise
    return tid, out


def _log_buffers(op, label):
    """Every program the object hands to the device from now on: its circular buffers, bytes a core, logged once a
    kernel set (the unit program's limit, tt/hy4/shared_experts.py UNIT_L1_CAP, is not these programs')."""
    run, seen = op._run, set()

    def logged(io, program):
        names = "+".join(
            os.path.basename(str(getattr(k, "kernel_source", "?"))).replace(".cpp", "") for k in program.kernels
        )
        if names not in seen:
            seen.add(names)
            total = sum(int(cb.total_size) for cb in program.cbs)
            logger.info(f"HY4_PF_CELL {label} program [{names}]: circular buffers {total} B a core")
        return run(io, program)

    op._run = logged


def _overfull_size(device, S):
    """One overfull column at S tokens, eager: (the hard checks passed, tokens with a pair that has no row, tokens
    whose weighted sum differs from the run with those pairs' weights zeroed, of them the tokens that hold the
    token's previous local row once more, whether the column overflows the buffer of HY4_PF_CELL_CAPACITY)."""
    c = host_case(S, seed=7 * S + 5, overfull=True)
    cap = c["cap"]
    full = c["used"] > cap  # (with HY4_PF_CELL_CAPACITY = the picks a token the column fits)
    label = f"[1 chip, {S} tokens, buffer {cap} rows, OVERFULL{'' if full else ' at 4 x, fits here'}]"
    op = object.__new__(TtSlicedRoutedExperts)
    op.mesh_device, op.sp, op.local, op.topk, op.chunk, op.tokens, op.emb_dim = device, SP, LOCAL, K, S // SP, S, H
    op.num_routed_experts, op.cap = E, cap
    op.trims = frozenset({"out", "skip", "xg"})
    grid = device.compute_with_storage_grid_size()
    op.grid = (grid.x, grid.y)
    local = c["picks"] < LOCAL
    no_row = local & (c["index"] == cap)
    assert TtSlicedRoutedExperts.overflows(c["picks"], cap, LOCAL) == (
        [(0, c["used"])] if full else []
    ), "the host's check of the picks"
    assert bool(no_row.any()) == full, (int(no_row.sum()), c["used"], cap)
    logger.info(
        f"HY4_PF_CELL {label}: {c['pairs']} pairs local ({c['pairs'] / S:.2f} S), their regions need {c['used']} rows; "
        f"{int(no_row.sum())} pairs of {int(no_row.any(dim=1).sum())} tokens have no row"
    )
    w_zeroed = c["w"].clone()
    w_zeroed[no_row] = 0
    idx_rm, w_rm, offsets, x_tiles, y, counts, regions = [
        ttnn.to_device(t, device, memory_config=DRAM) for t in _host_tensors(c)
    ]
    mask = _rm(c["mask"], ttnn.int32, device)
    op.local_ids = _rm(torch.arange(LOCAL).to(torch.int32), ttnn.uint32, device)

    def site():
        row_index = op.row_index(idx_rm, offsets)
        buffer = op.untilize_gather_rows(x_tiles, row_index)
        y_rm = op.untilize_used(y, counts, regions)
        part = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            y_rm, w_rm, idx_rm, mask, expert_dim=3, combine_row_index=row_index, skip_row=cap, output_memory_config=DRAM
        )  # fmt: skip
        return row_index, buffer, y_rm, part

    outs = site()
    ttnn.synchronize_device(device)
    if MOCK:
        for t in outs + (idx_rm, w_rm, offsets, x_tiles, y, counts, regions, mask, op.local_ids):
            ttnn.deallocate(t)
        logger.info(f"HY4_PF_CELL {label}: the four programs compiled and placed on the mock")
        return True, 0, 0, 0, full
    row_index, buffer, y_rm, part = outs
    y_stock = ttnn.untilize(y, memory_config=DRAM)
    want_y = ttnn.to_torch(y_stock).float().reshape(cap, H)
    ttnn.deallocate(y_stock)
    wrong = int((ttnn.to_torch(row_index).reshape(S, K).long() != c["index"]).sum())
    has_row = c["index"] < cap
    tok = torch.arange(S)[:, None].expand(S, K)
    got_buffer = ttnn.to_torch(buffer).float().reshape(cap, H)
    bad_x = int((got_buffer[c["index"][has_row]] != c["x"].float()[tok[has_row]]).any(dim=1).sum())
    y_rows = ttnn.to_torch(y_rm).float().reshape(cap, H)
    bad_y = int((y_rows[c["rows"]] != want_y[c["rows"]]).any(dim=1).sum())
    got = ttnn.to_torch(part).float().reshape(S, H)
    for t in outs:
        ttnn.deallocate(t)
    # the same programs, the weights of the pairs without a row zeroed: what "dropped" is, by the device's arithmetic
    ttnn.copy_host_to_device_tensor(_rm(w_zeroed.float().reshape(1, 1, S, K), ttnn.bfloat16), w_rm)
    outs = site()
    ttnn.synchronize_device(device)
    dropped = ttnn.to_torch(outs[3]).float().reshape(S, H)
    for t in outs + (idx_rm, w_rm, offsets, x_tiles, y, counts, regions, mask, op.local_ids):
        ttnn.deallocate(t)
    # the second run against the host's sum over the pairs that have a row (torch, the device's untilized rows)
    want = torch.zeros(S, H)
    for k in range(K):
        sel = has_row[:, k]
        want[sel] += c["w"][sel, k].float()[:, None] * y_rows[c["index"][sel, k]]
    pcc = float(torch.corrcoef(torch.stack([dropped.flatten(), want.flatten()]))[0, 1])
    differ = (got != dropped).any(dim=1)
    outside = int((differ & ~no_row.any(dim=1)).sum())  # (a token whose pairs all have rows must not differ)
    # of the tokens that differ: the ones whose surplus is their previous local row once more for every pair without
    # a row (the core read that row last: only tokens in which a pair WITH a row comes before each pair without one)
    again = 0
    for t in torch.nonzero(differ & no_row.any(dim=1)).flatten().tolist():
        surplus, last, known = torch.zeros(H), None, True
        for k in range(K):
            if has_row[t, k]:
                last = int(c["index"][t, k])
            elif no_row[t, k]:
                known = known and last is not None
                if last is not None:
                    surplus += float(c["w"][t, k]) * y_rows[last]
        err = (got[t] - dropped[t] - surplus).abs().max() / surplus.abs().max().clamp_min(1e-6)
        again += int(known and float(err) < 0.05)
    logger.info(
        f"HY4_PF_CELL {label}: row index {wrong} of {S * K} entries differ from the host's; row gather {bad_x} of "
        f"{int(has_row.sum())} rows differ from x's; untilize {bad_y} of {int(c['rows'].sum())} rows differ from the "
        f"stock untilize's; weighted sum: {int(differ.sum())} of {S} tokens differ in a bit from the run with the "
        f"weights of the pairs without a row zeroed ({int(no_row.any(dim=1).sum())} tokens have such a pair; "
        f"{outside} of the differing tokens have none); {again} of them hold the token's previous local row once more "
        f"(within 5 %); largest difference {float((got - dropped).abs().max()):.4f}; the second run against the "
        f"host's sum over the pairs with a row: PCC {pcc:.6f}"
    )
    return (
        wrong == 0 and bad_x == 0 and bad_y == 0 and outside == 0 and pcc > 0.999,
        int(no_row.any(dim=1).sum()),
        int(differ.sum()),
        again,
        full,
    )


def _parts(op, idx_rm, w_rm, offsets, x_tiles, y, counts, regions, mask):
    """The site's programs one by one, for the time of each alone: ([(name, fn -> the tensors it made)], the
    tensors the parts share). With the trim xg the row index is NO program of its own: ``row_index()`` only hands its
    tensor to the next ``untilize_gather_rows``, whose writer computes and writes it, and ONE index may wait at a
    time (tt/hy4/shared_experts.py asserts it). So it is asked for once here, taken by the gather's part and timed
    with it; the weighted sum's part, behind the gather's, reads the index that part wrote."""
    deferred = "xg" in op.trims
    row_index = op.row_index(idx_rm, offsets)
    y_rm = op.untilize_used(y, counts, regions)
    parts = [] if deferred else [("row index", lambda: (op.row_index(idx_rm, offsets),))]
    parts += [
        (
            "untilize + row gather (xg)" + (", the row index written by it," if deferred else ""),
            lambda: (op.untilize_gather_rows(x_tiles, row_index),),
        ),
        ("untilize of the rows in use", lambda: (op.untilize_used(y, counts, regions),)),
        (
            "weighted sum",
            lambda: (
                ttnn.experimental.deepseek_prefill.post_combine_reduce(
                    y_rm, w_rm, idx_rm, mask, expert_dim=3, combine_row_index=row_index, skip_row=op.cap,
                    output_memory_config=DRAM,
                ),
            ),  # fmt: skip
        ),
    ]
    return parts, (row_index, y_rm)


def _one_size(device, S):
    """(us a replay per sample, every check passed)."""
    a, b = host_case(S, seed=S + 2), host_case(S, seed=5 * S + 3)
    assert a["cap"] == b["cap"]
    label = f"[1 chip, {S} tokens, buffer {a['cap']} rows]"
    op = object.__new__(TtSlicedRoutedExperts)
    op.mesh_device, op.sp, op.local, op.topk, op.chunk, op.tokens, op.emb_dim = device, SP, LOCAL, K, S // SP, S, H
    op.num_routed_experts, op.cap = E, a["cap"]
    op.trims = frozenset({"out", "skip", "xg"})
    grid = device.compute_with_storage_grid_size()
    op.grid = (grid.x, grid.y)
    _log_buffers(op, label)
    idx_rm, w_rm, offsets, x_tiles, y, counts, regions = [
        ttnn.to_device(t, device, memory_config=DRAM) for t in _host_tensors(a)
    ]
    mask = _rm(a["mask"], ttnn.int32, device)
    op.local_ids = _rm(torch.arange(LOCAL).to(torch.int32), ttnn.uint32, device)
    for tag, case in (("case A", a), ("case B", b)):
        logger.info(
            f"HY4_PF_CELL {label} {tag}: {case['pairs']} pairs local ({case['pairs'] / S:.2f} S), {case['used']} "
            f"buffer rows used, tokens with no local pick {int((case['index'] == case['cap']).all(dim=1).sum())}"
        )

    def site():
        row_index = op.row_index(idx_rm, offsets)
        buffer = op.untilize_gather_rows(x_tiles, row_index)
        y_rm = op.untilize_used(y, counts, regions)
        part = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            y_rm,
            w_rm,
            idx_rm,
            mask,
            expert_dim=3,
            combine_row_index=row_index,
            skip_row=op.cap,
            output_memory_config=DRAM,
        )
        return row_index, buffer, y_rm, part

    def free(outs):
        for t in outs:
            ttnn.deallocate(t)

    def checks(tag, case, name, outs):
        row_index, buffer, y_rm, part = outs
        y_stock = ttnn.untilize(y, memory_config=DRAM)  # (the stock untilize of what is in y NOW)
        want_y = ttnn.to_torch(y_stock).float().reshape(op.cap, H)[case["rows"]]
        ttnn.deallocate(y_stock)
        got_index = ttnn.to_torch(row_index).reshape(S, K).long()
        wrong = int((got_index != case["index"]).sum())
        local = case["index"] < op.cap
        tok = torch.arange(S)[:, None].expand(S, K)
        got_buffer = ttnn.to_torch(buffer).float().reshape(op.cap, H)
        bad_x = int((got_buffer[case["index"][local]] != case["x"].float()[tok[local]]).any(dim=1).sum())
        got_y = ttnn.to_torch(y_rm).float().reshape(op.cap, H)[case["rows"]]
        bad_y = int((got_y != want_y).any(dim=1).sum())
        got_part = ttnn.to_torch(part).float().reshape(S, H)
        as_bf16 = got_part.to(torch.bfloat16).contiguous()
        assert torch.equal(as_bf16.float(), got_part), "the weighted sum is not a bf16 tensor"
        logger.info(
            f"HY4_PF_CELL {label} {tag}: row index {wrong} of {S * K} entries differ from the host's; row gather "
            f"{bad_x} of {int(local.sum())} rows differ from x's; untilize {bad_y} of {int(case['rows'].sum())} rows "
            f"differ from the stock untilize's"
        )
        same = _saved(f"{label} {tag}", name, as_bf16)
        return wrong == 0 and bad_x == 0 and bad_y == 0 and same

    outs = site()
    ttnn.synchronize_device(device)
    if MOCK:
        free(outs)
        ttnn.deallocate(ttnn.untilize(y, memory_config=DRAM))
        # (the parts' calls too, in the order the board times them: what they hand each other is checked here)
        parts, shared = _parts(op, idx_rm, w_rm, offsets, x_tiles, y, counts, regions, mask)
        for _, fn in parts:
            free(fn())
        free(shared)
        logger.info(
            f"HY4_PF_CELL {label}: the four programs compiled and placed on the mock; the parts alone: "
            f"{[name for name, _ in parts]}"
        )
        return [], True
    ok = checks("eager, case A", a, f"sliced_cell_S{S}_a", outs)
    free(outs)

    tid, outs = _capture(device, site)
    try:
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        ttnn.synchronize_device(device)
        times = []
        for _ in range(SAMPLES if REPLAYS else 0):
            t0 = time.perf_counter()
            for _ in range(REPLAYS):
                ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)
            times.append(1e6 * (time.perf_counter() - t0) / REPLAYS)
        ok = checks(f"replay {1 + len(times) * REPLAYS}, case A", a, f"sliced_cell_S{S}_a", outs) and ok
        for host, dev in zip(_host_tensors(b), (idx_rm, w_rm, offsets, x_tiles, y, counts, regions)):
            ttnn.copy_host_to_device_tensor(host, dev)
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        ttnn.synchronize_device(device)
        ok = checks("one replay, case B", b, f"sliced_cell_S{S}_b", outs) and ok
    finally:
        ttnn.release_trace(device, tid)
        free(outs)
    if times:
        logger.info(
            f"HY4_PF_CELL {label} the four programs as ONE trace, us a replay ({SAMPLES} samples of {REPLAYS} "
            f"replays): min {min(times):.1f}, median {statistics.median(times):.1f}, max {max(times):.1f}"
        )
        parts, shared = _parts(op, idx_rm, w_rm, offsets, x_tiles, y, counts, regions, mask)
        for name, fn in parts:
            ptid, pouts = _capture(device, fn)
            try:
                ttnn.execute_trace(device, ptid, cq_id=0, blocking=True)
                ttnn.synchronize_device(device)
                pt = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    for _ in range(REPLAYS):
                        ttnn.execute_trace(device, ptid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(device)
                    pt.append(1e6 * (time.perf_counter() - t0) / REPLAYS)
            finally:
                ttnn.release_trace(device, ptid)
                free(pouts)
            logger.info(f"HY4_PF_CELL {label} {name} alone as a trace: {min(pt):.1f} us a replay (min of 3)")
        free(shared)
    free((idx_rm, w_rm, offsets, x_tiles, y, counts, regions, mask, op.local_ids))
    return times, ok


@pytest.mark.parametrize("device_params", [{"trace_region_size": 32 << 20}], indirect=True)
def test_sliced_cell(device):
    per_size, ok = [], True
    for S in TOKENS:
        times, same = _one_size(device, S)
        per_size.append(times)
        ok = ok and same
    if MOCK:
        return
    assert ok, "an output of the sliced path's chip-local programs is not the reference's in every bit"
    if not REPLAYS:
        return
    sums = [sum(sample) for sample in zip(*per_size)]
    for value in sums:
        logger.info(f"HY4_PF_CELL sample us={value:.2f}")
    logger.info(
        f"HY4_PF_CELL tokens {TOKENS}: " + ", ".join(f"{statistics.median(t):.1f}" for t in per_size) + " us a replay"
    )
    logger.info(f"HY4_PF_CELL sliced us={statistics.median(sums):.2f}")


def test_sliced_cell_overfull(device):
    """ONE column with more pairs than the dispatch buffer holds (the module docstring): pins what the sliced path's
    chip-local programs and the row-indexed post_combine_reduce do with the pairs past the buffer."""
    ok, differing, fits = True, 0, True
    for S in TOKENS:
        hard, affected, differ, _, full = _overfull_size(device, S)
        ok = ok and hard and (MOCK or (affected > 0) == full)
        fits = fits and (MOCK or full or differ == 0)
        differing += differ
    if MOCK:
        return
    assert ok, "an overfull column: the row index, the gathered rows or the untilized rows are not the reference's"
    # a buffer that holds every pair: the two runs are the same computation, nothing may differ
    assert fits, f"the column fits the buffer (capacity factor {CAPACITY}) and {differing} tokens' weighted sums differ"
    if differing:
        pytest.xfail(
            f"{differing} tokens with a pair past the dispatch buffer do not have that pair DROPPED: "
            "post_combine_reduce skips the read of its row and adds its weight times the row its core read last "
            "(known: a buffer of fewer rows than the picks a token is right only while no column overflows)"
        )
