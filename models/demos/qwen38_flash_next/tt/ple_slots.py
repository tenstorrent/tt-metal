# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The PLE conv of a speculative verify pass over all k + 1 inputs per user at once, with the users' conv histories in
prefix slots (QWEN38_SPEC_GDN_SCAN, the GDN's switch: one prefix-slot rule for every per-user state, tt/gdn_slots.py).

A PLE layer's decode keeps each user's last L = (kernel - 1) * dilation conv inputs (ple_history [users, 1, L, C] TILE
fp32, batch b = user b). Per token, tt/ple.py PLE._conv_users makes each user's window [history; x] [users, 1, L + 1, C],
multiplies it by the dilated tap mask, sums over the window and drops the oldest row. Over n inputs:

- ext = [history; the user's n inputs] [users, 1, L + n, C] holds every window: input t's is rows t .. t + L, so one
  slice per input and one concat give all n * users windows [n * users, 1, L + 1, C] (batch t * users + b: the verify
  rows' token-major order), each laid out as the per-token window, and the same multiply + sum + SiLU follow once
  (ple_conv_rows): bitwise the per-token outputs, one slice per extra input instead of the whole PLE forward.
- The history after input t is ext rows t + 1 .. t + L. After the pass the live history holds the one after input 0
  (slot 0) and the layer's ahead rows [users, 1, k, C] hold inputs 1 .. k, so [live; ahead] is ext rows 1 .. L + k and
  the history after input a is its rows a .. a + L - 1. The next pass (and the settle) takes each user's from there
  (ple_start_history): the history is fp32, which a one-hot matmul would round (its sources are unpacked to tf32), so
  the select is exact 0 / 1 masks (x * 1 + y * 0) made on device from the users' sel (GdnSlotSelection.ple_sel), one
  slice + mask + add per slot. At sel = 0 it is the live history itself.
- A held user (no input this step) keeps its start history in the live slot (keep.ple / ple_hold, as
  Qwen38FlashNextDecoderLayer._ple_decode_users) and gets sel = 0.

The 0 / 1 masks of a selection depend on it alone (sel == a per slot a), not on the layer: a verify pass makes them
once (slot_masks, model._verify_pass) and every layer's select takes them (masks=), the same ops on the same inputs.

Written against an `ops` namespace (ttnn on device) so tests/test_ple_verify_rows.py runs the same code on torch.
"""


def ple_conv_rows(ops, x, history, mask, n, users):
    """The PLE decode conv of n inputs per user in one go: x [1, 1, n * users, C] fp32 (token-major), history [users,
    1, L, C] fp32 (each user's start history), mask [1, 1, L + 1, C] (PLE.conv_window_mask) -> (SiLU(conv) [1, 1,
    n * users, C] fp32 token-major, ext [users, 1, L + n, C]: [history; inputs], for ple_write_slots)."""
    C, L = x.shape[-1], history.shape[-2]
    seq = ops.reshape(x, (n, users, C))
    by_user = ops.permute(seq, (1, 0, 2))  # [users, n, C]: user b's inputs in order
    by_user = ops.reshape(by_user, (users, 1, n, C))
    ext = ops.concat([history, by_user], dim=2)
    ops.deallocate(by_user)
    windows = [ops.slice(ext, (0, 0, t, 0), (users, 1, t + L + 1, C)) for t in range(n)]
    if n == 1:
        stacked = windows[0]
    else:
        stacked = ops.concat(windows, dim=0)  # batch t * users + b
        for w in windows:
            ops.deallocate(w)
    weighted = ops.mul(stacked, mask)
    ops.deallocate(stacked)
    reduced = ops.sum(weighted, dim=2, keepdim=True)  # [n * users, 1, 1, C]
    ops.deallocate(weighted)
    out = ops.silu(ops.reshape(reduced, (1, 1, n * users, C)))
    ops.deallocate(reduced)
    return out, ext


def slot_masks(ops, sel, slots, dtype):
    """The 0 / 1 mask of every slot of a selection: [sel == a for a in 0 .. slots - 1], each sel's shape in dtype (the
    states' dtype). New tensors: the caller frees them."""
    return [ops.eq(sel, float(a), dtype=dtype) for a in range(slots)]


def _slot_mask(ops, sel, a, dtype, masks):
    """Slot a's mask -> (mask, whether the caller frees it): masks[a] when given (slot_masks, shared), else made here."""
    if masks is not None:
        return masks[a], False
    return ops.eq(sel, float(a), dtype=dtype), True


def ple_start_history(ops, live, ahead, sel_users, slots, masks=None):
    """Each user's history at its slot: live [users, 1, L, C] (after input 0 of the last pass), ahead [users, 1, A, C]
    (its inputs 1 .. A), sel_users [users, 1, 1, 1] fp32 (sel per user), slots: 1 + A -> [users, 1, L, C]. Exact: one
    0 / 1 mask per slot, x * 1 + y * 0. masks: slot_masks(sel_users) made once per pass (kept), or None (made here)."""
    users, L, C = live.shape[0], live.shape[-2], live.shape[-1]
    source = ops.concat([live, ahead], dim=2)  # rows 1 .. L + A of the last pass's ext
    start = None
    for a in range(slots):
        part = ops.slice(source, (0, 0, a, 0), (users, 1, a + L, C))
        at_a, owns_mask = _slot_mask(ops, sel_users, a, live.dtype, masks)
        picked = ops.multiply(part, at_a)
        ops.deallocate(part)
        if owns_mask:
            ops.deallocate(at_a)
        if start is None:
            start = picked
        else:
            total = ops.add(start, picked)
            for t in (start, picked):
                ops.deallocate(t)
            start = total
    ops.deallocate(source)
    return start


def ple_write_slots(ops, ext, live, ahead, start, n, keep=None):
    """After ple_conv_rows: the history after input 0 (ext rows 1 .. L) into live (held users: their start history,
    keep.ple / ple_hold), inputs 1 .. n - 1 into the first rows of ahead (rows past them keep stale inputs no sel
    reaches), in place."""
    users, L, C = live.shape[0], live.shape[-2], live.shape[-1]
    after_first = ops.slice(ext, (0, 0, 1, 0), (users, 1, 1 + L, C))
    if keep is not None:
        new_part = ops.multiply(after_first, keep.ple)
        old_part = ops.multiply(start, keep.ple_hold)
        ops.deallocate(after_first)
        after_first = ops.add(new_part, old_part)
        ops.deallocate(new_part)
        ops.deallocate(old_part)
    ops.copy(after_first, live)
    ops.deallocate(after_first)
    if n > 1:
        A = ahead.shape[-2]
        assert n - 1 <= A, f"{n - 1} ahead inputs, {A} ahead slots"
        inputs = ops.slice(ext, (0, 0, L + 1, 0), (users, 1, L + n, C))
        if n - 1 < A:  # a shorter pass than the slots: the rows past its inputs stay as they are
            rest = ops.slice(ahead, (0, 0, n - 1, 0), (users, 1, A, C))
            padded = ops.concat([inputs, rest], dim=2)
            for t in (inputs, rest):
                ops.deallocate(t)
            inputs = padded
        ops.copy(inputs, ahead)
        ops.deallocate(inputs)


def ple_settle(ops, live, ahead, sel_users, slots):
    """Every user's history at its slot into the live history (before anything but a verify pass reads it)."""
    start = ple_start_history(ops, live, ahead, sel_users, slots)
    ops.copy(start, live)
    ops.deallocate(start)


# One-row prefix slots on dim 0 (the attention indexer's block sum: a [1, 1, 1, D] fp32 value per slot, slots that do
# not overlap). The live value is slot 0, ahead [A, 1, 1, D] holds slots 1 .. A: every slot is one tile-native slice of
# dim 0, where the history functions above (overlapping L-row windows on dim 2) cut tiles at row offsets, which ttnn
# runs through row-major (untilize, op, tilize) per op (2026-11-26, the verify pass's fixed cost).


def row_slot_start(ops, live, ahead, sel, slots, masks=None):
    """The value at each chip's slot: live [1, 1, 1, D] (slot 0), ahead [A, 1, 1, D] (slots 1 .. A), sel [1, 1, 1, 1]
    fp32, slots: 1 + A at most -> [1, 1, 1, D], a new tensor. Exact: one 0 / 1 mask per slot, x * 1 + y * 0. masks:
    slot_masks(sel) made once per pass (kept), or None (made here)."""
    D, A = live.shape[-1], ahead.shape[0]
    start = None
    for a in range(slots):
        # A whole-range slice shares its input's buffer (freeing it freed the input, 2026-11-26): one slot is ahead.
        part = live if a == 0 else ahead if A == 1 else ops.slice(ahead, (a - 1, 0, 0, 0), (a, 1, 1, D))
        at_a, owns_mask = _slot_mask(ops, sel, a, live.dtype, masks)
        picked = ops.multiply(part, at_a)
        if owns_mask:
            ops.deallocate(at_a)
        if part is not live and part is not ahead:
            ops.deallocate(part)
        if start is None:
            start = picked
        else:
            total = ops.add(start, picked)
            for t in (start, picked):
                ops.deallocate(t)
            start = total
    return start


def row_slot_write(ops, values, live, ahead, stacked=None):
    """values: the pass's value after inputs 0 .. n - 1 (each [1, 1, 1, D]; the caller keeps them) -> value 0 into live,
    values 1 .. n - 1 into ahead's first slots (slots past them keep stale values no sel reaches), in place. stacked:
    the same values as one [n, 1, 1, D] (the caller keeps it), or None: with it, a pass that fills every ahead slot
    writes them with one slice straight into ahead's buffer (not a concat and a copy)."""
    ops.copy(values[0], live)
    n = len(values)
    if n == 1:
        return
    A, D = ahead.shape[0], ahead.shape[-1]
    assert n - 1 <= A, f"{n - 1} ahead values, {A} ahead slots"
    if stacked is not None and n - 1 == A:
        ops.slice(stacked, (1, 0, 0, 0), (n, 1, 1, D), output_tensor=ahead)  # the result is ahead itself
        return
    parts = list(values[1:])
    rest = None
    if n - 1 < A:  # a shorter pass than the slots: the slots past its inputs stay as they are
        rest = ops.slice(ahead, (n - 1, 0, 0, 0), (A, 1, 1, D))
        parts.append(rest)
    new = parts[0] if len(parts) == 1 else ops.concat(parts, dim=0)
    ops.copy(new, ahead)
    if new is not parts[0]:
        ops.deallocate(new)
    if rest is not None:
        ops.deallocate(rest)


def row_slot_settle(ops, live, ahead, sel, slots):
    """The value at each chip's slot into live (before anything but a verify pass reads it)."""
    start = row_slot_start(ops, live, ahead, sel, slots)
    ops.copy(start, live)
    ops.deallocate(start)
