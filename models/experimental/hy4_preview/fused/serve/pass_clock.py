# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where a decode pass of the SERVING loop goes on the host: the calls of ``PrefillDecodeModel.decode_blocks`` /
``decode`` timed one by one while the server runs (model/tests/test_step_host_share.py's method on the serving
form). No file of the model is changed: the clock replaces attributes of the model's objects (and three module
functions) by timed ones; ``BoardEngine(model, clock=True)`` or ``HY4_PASS_CLOCK=1`` installs it, /stats shows it
as ``pass_clock`` (seconds and calls a name, cumulative: the difference of two snapshots is a run's).

The names (a pass's calls in order):
  tables rewrite     the frame tables written again after a prefill pass wrote over their L1 (dm.rewrite_tables)
  tables             the frame tables of a new binding (dm.set_tables; the engine's write_tables)
  bind rows          dm.bind_row for every row of every block (host only)
  draft forced       draft_block.set_forced
  starts page        the draft range's starts (dm._sync_starts: a write when a value changed)
  pack write         HY4_DM_PACK: the pass's ONE host write (the step page, the draft steps' pages, both forced-id
                     pages; the names below are then the host's bookkeeping only, and "ids read" is the ONE read)
  step page          the pass's positions / advance page to every chip (dm.sin.write)
  force ids          the forced tokens (ein.write_ids)
  id words written   every write of an id tensor (ends_fused.write_ids): the forced tokens above AND the clearing
                     writes; the clears are this less "force ids"
  draft step pages   the draft steps' pages (step["sin"].write)
  live rows          the MLP halves' row mask (dm._set_live_rows: a write when the set changed)
  replay call        ttnn.execute_trace (non-blocking: the call itself)
  synchronize        ttnn.synchronize_device inside a decode call: with DecodeModel.sync_before_read the wait for
                     the pass (the interpreter lock released); also the one inside a table write
  ids read           the blocking read of the pass's ids on the root: without sync_before_read it returns BEHIND
                     the pass, so it holds the device's whole pass less what the host did since the replay call
  drafts read        the fill's drafts (dm.read_drafts), device at rest
  draft steps read   the steps' drafts (dm.read_draft_steps), device at rest
  status read        dm.status() behind a pass (DecodeModel._check_pass: every check_every-th pass and every pass
                     slower than slow_pass_s), device at rest: its synchronizes are also under "synchronize"
  pass               the engine's whole decode call (BoardEngine.decode_blocks / decode_pass)
A read of 64 B with the device at rest ("drafts read") is what a read costs by itself; "ids read" less that is the
host's wait for the device.
"""

from __future__ import annotations

import time


class PassClock:
    def __init__(self):
        self.s, self.n = {}, {}
        self._undo = []
        self.in_decode = False  # (the engine sets it around a decode call: a replay outside one is the stack's)

    def timed(self, key, inner, outside=None):
        s, n = self.s, self.n

        def call(*a, **k):
            t0 = time.perf_counter()
            try:
                return inner(*a, **k)
            finally:
                name = key if self.in_decode or not outside else outside
                s[name] = s.get(name, 0.0) + time.perf_counter() - t0
                n[name] = n.get(name, 0) + 1

        return call

    def wrap(self, owner, name, key, outside=None) -> None:
        """outside: the name a call is counted under when no decode call is running (None: the same)."""
        inner = getattr(owner, name, None)
        if inner is None:
            return
        had = name in getattr(owner, "__dict__", {})
        self._undo.append((owner, name, inner, had))
        # (SAST: the name comes from a fixed list in this file; no outside input reaches it)
        # bearer:disable python_lang_code_injection
        setattr(owner, name, self.timed(key, inner, outside))

    def install(self, model) -> "PassClock":
        """model: a PrefillDecodeModel (its ``dm``: the DecodeModel). Call after the build (the draft form's objects
        exist) and before the first pass that is to be counted."""
        import ttnn
        from models.experimental.hy4_preview.fused.model import ends_fused as EF

        dm = self.dm = model.dm
        for owner, name, key, outside in (
            (dm, "rewrite_tables", "tables rewrite", None),
            (dm, "set_tables", "tables", None),
            (dm, "bind_row", "bind rows", None),
            (getattr(dm, "draft_block", None), "set_forced", "draft forced", None),
            (dm, "_sync_starts", "starts page", None),
            (getattr(dm, "wpack", None), "flush", "pack write", None),
            (getattr(dm, "sin", None), "write", "step page", None),
            (getattr(dm, "ein", None), "write_ids", "force ids", None),
            (EF, "write_ids", "id words written", "id words written (outside a pass)"),
            (dm, "_set_live_rows", "live rows", None),
            (ttnn, "execute_trace", "replay call", "replay call (outside a pass)"),
            (ttnn, "synchronize_device", "synchronize", "synchronize (outside a pass)"),
            (getattr(dm, "feed", None), "read", "ids read", None),
            (dm, "read_drafts", "drafts read", None),
            (dm, "read_draft_steps", "draft steps read", None),
            (dm, "status", "status read", "status read (outside a pass)"),
        ):
            if owner is not None:
                self.wrap(owner, name, key, outside)
        for step in getattr(dm, "draft_steps", None) or ():
            if step.get("sin") is not None:
                self.wrap(step["sin"], "write", "draft step pages")
        return self

    def remove(self) -> None:
        for owner, name, inner, had in reversed(self._undo):
            if had:
                setattr(owner, name, inner)
            else:
                try:
                    delattr(owner, name)
                except AttributeError:
                    setattr(owner, name, inner)
        self._undo = []

    def snapshot(self) -> dict:
        out = {k: [round(self.s[k], 6), self.n[k]] for k in sorted(self.s)}
        spin = getattr(getattr(self, "dm", None), "spin", None)
        if spin is not None:  # (serve/spin_wait.py: how much of the waits the host spent busy)
            out.update(spin.snapshot())
        return out


def split(before: dict, after: dict, passes: int) -> dict:
    """ms a pass and calls a pass of every name between two ``snapshot``s (``passes``: the decode passes between)."""
    out = {}
    for k, (s, n) in after.items():
        s0, n0 = before.get(k, (0.0, 0))
        if n - n0:
            out[k] = dict(
                ms_a_pass=1e3 * (s - s0) / max(1, passes),
                calls_a_pass=(n - n0) / max(1, passes),
                ms_a_call=1e3 * (s - s0) / (n - n0),
            )
    return out
