# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-738 (v3 window follow-up): tt-metal's trace-allocation tracker as a REPORT with owners, not a stop.

``TT_METAL_TRACE_ALLOC_TRACKING=1`` makes ``ttnn.execute_trace`` RAISE while any buffer allocated after the trace's capture is alive. The verify model has such buffers by design (its head stage's eager candidate row ``_cand``, its
capture's outputs ``R_head`` / ``_traces[key][1]`` are allocated after the capture of the stage variants captured before it, and are rewritten by the head replay before anything reads them: K-H's audit-2 F2 reports them as the
"pre-existing post-capture hazard"), so the first MODEL replay after such a capture killed the g2 v3 ``smoke_trace`` cell. This module patches ``TraceAllocationTracker.verify_before_replay`` so that nothing raises: every flagged replay is
classified from the tracker's own report (the allocating Python stack + the referrer names) and counted:

* **hazard**   a buffer allocated by drafter code (``ttnn/draft/``) or by the g2 loop glue that is alive at ANY replay; or ANY buffer alive at a replay of one of the DRAFTER's traces unless it is one of the model's by-design holders
               (``self._cand`` / ``self.R_head`` / ``self._traces[..]``): the drafter's replay may overwrite it, or the model's replay may overwrite the drafter's. ``summary()['hazard_replays']`` = the g2 verdict's ``trace_unsafe``.
* **known**    the model's by-design holders at a replay of a MODEL trace (and, as above, at a drafter replay): reported (``trace_known``) with their allocation site, never a failure.

The cheap path first: ``get_unsafe_tracked_ids`` (a dict lookup in the allocator) per replay; the full report (gc + stack + referrer scan, tens of ms) only when the set of live unsafe ids of that trace is new.
"""

from __future__ import annotations

import re

BENIGN_LOOP = {"<module>", "main", "run", "run_batches", "_round"}  # g2_run frames every model allocation sits under
MODEL_BY_DESIGN = re.compile(r"^self\.(_cand|R_head)$|^self\._traces\[")

_ALLOC = re.compile(r"^Buffer (\d+) \[op: ([^\]]*)\]", re.M)
_FRAME = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')
_REF_HEAD = re.compile(r"^Buffer (\d+): found in \d+ Python reference\(s\)\n((?:[ \t]+.*\n?)*)", re.M)
_REF_LINE = re.compile(r"^\s+'(.+)', shape=(.+?)\s*$", re.M)


def _owner(frames) -> str:
    """``draft`` = a frame in ``ttnn/draft/``; ``loop`` = g2_run glue other than the model-round wrapper (the drafter hook, taps feeds ...); ``model`` = everything else; ``unknown`` = no stack (TRACEBACKS=0)."""
    if not frames:
        return "unknown"
    if any("/ttnn/draft/" in p for p, _, _ in frames):
        return "draft"
    if any(p.endswith("g2_run.py") and fn not in BENIGN_LOOP for p, _, fn in frames):
        return "loop"
    return "model"


def _site(frames) -> str:
    """The innermost frame of the repo's model / drafter code: ``file.py:line func``."""
    mine = [f for f in frames if "qwen4_35b_a3b/" in f[0]]
    p, ln, fn = (mine or frames or [("?", "0", "?")])[-1]
    return f"{p.split('/')[-1]}:{ln} {fn}"


def parse(text: str) -> list[dict]:
    """The tracker's RuntimeError text -> one dict per flagged buffer: id, op, owner, site, refs ('name shape' of every Python holder)."""
    head, _, tail = text.partition("--- Python referrer analysis ---")
    refs = {int(m[1]): [f"{a} {b}" for a, b in _REF_LINE.findall(m[2])] for m in _REF_HEAD.finditer(tail)}
    out = []
    for block in re.split(r"(?m)^(?=Buffer \d+ \[op:)", head)[1:]:
        m = _ALLOC.match(block)
        frames = _FRAME.findall(block)
        out.append(dict(id=int(m[1]), op=m[2], owner=_owner(frames), site=_site(frames), refs=refs.get(int(m[1]), [])))
    return out


def hazard(kind: str, b: dict) -> bool:
    """``kind`` = which trace was replayed (``draft`` = one of the drafter's, ``model``); ``b`` = a parsed buffer."""
    if b["owner"] in ("draft", "loop", "unknown"):
        return True
    if kind == "model":
        return False  # the verify model's own allocation under the verify model's own trace: pre-existing (K-H), reported only
    names = [r.rsplit(" Shape(", 1)[0] for r in b["refs"]]
    return not (names and all(MODEL_BY_DESIGN.match(n) for n in names))


def fmt(kind: str, b: dict, n: int) -> str:
    return f"{kind}-replay x{n}: {b['owner']} {b['op']} @ {b['site']} held by {b['refs'] or '?'}"


class TrackerNotes:
    def __init__(self):
        self.mine: set = set()  # trace ids of the drafter (registered by ``TraceStage`` at capture)
        self.seen: dict = {}  # trace id -> {frozenset(live unsafe ids): [(kind, buffer dict)]} already classified
        self.flagged = {"draft": 0, "model": 0}  # replays with at least one live unsafe buffer
        self.hazard_replays = 0
        self.sigs: dict = {}  # (kind, owner, op, site, refs) -> [count, is_hazard, buffer]
        self.installed = False

    def kind(self, tid) -> str:
        return "draft" if tid in self.mine else "model"

    def note(self, tid, buffers: list[dict]):
        kind = self.kind(tid)
        self.flagged[kind] += 1
        bad = False
        for b in buffers:
            key = (kind, b["owner"], b["op"], b["site"], tuple(b["refs"]))
            e = self.sigs.setdefault(key, [0, hazard(kind, b), b])
            e[0] += 1
            bad = bad or e[1]
        self.hazard_replays += bad

    def _lines(self, want_hazard: bool, limit: int) -> list[str]:
        return [fmt(k[0], e[2], e[0]) for k, e in self.sigs.items() if e[1] == want_hazard][:limit]

    def hazards(self, limit: int = 3) -> list[str]:
        return self._lines(True, limit)

    def known(self, limit: int = 8) -> list[str]:
        return self._lines(False, limit)

    def summary(self) -> dict:
        return dict(
            hazard_replays=self.hazard_replays,
            flagged_replays=dict(self.flagged),
            hazards=self.hazards(6),
            known=self.known(),
        )


NOTES = TrackerNotes()


def install(notes: TrackerNotes = NOTES, T=None, ids_of=None) -> bool:
    """Patch the tracker class once (a process started with ``TT_METAL_TRACE_ALLOC_TRACKING=1``; else a no-op returning False). ``T`` / ``ids_of``: test seams."""
    if notes.installed:
        return False
    if T is None:
        from ttnn.tools import trace_allocation_tracker as mod

        if not mod.TRACE_ALLOC_TRACKING:
            return False
        T, ids_of = mod.TraceAllocationTracker, mod.get_unsafe_tracked_ids
    orig = T.verify_before_replay.__func__

    def patched(cls, mesh_device, trace_id):
        ids = frozenset(ids_of(mesh_device, trace_id))
        if not ids:
            return orig(cls, mesh_device, trace_id)
        seen = notes.seen.setdefault(trace_id, {})
        if ids not in seen:
            try:
                orig(cls, mesh_device, trace_id)  # (its gc may free some of them: then it returns)
                seen[ids] = []
            except RuntimeError as e:
                if "still alive before trace replay" not in str(e):
                    raise
                seen[ids] = parse(str(e))
        notes.note(trace_id, seen[ids])

    T.verify_before_replay = classmethod(patched)
    notes.installed = True
    return True
