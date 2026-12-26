# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone perf-trace (relpf/pone/audit_trace.md sections 2, 9): P's CHUNK TRACE SET (PONE_P_TRACE=1).

One device trace per key (chunk size, position class, block-select bucket, ring class), captured at boot and replayed
for every chunk of that key at ANY start: everything per-chunk is device data (tt/chunk_scalars.py words / scalars, the
load-time inputs), so the host half of a chunk is only h2d writes (``prepare``) and ``execute_trace``.

Keys (``key_of``):
  * chunk   the chunk size (each size has its own programs and buffers);
  * kind    "cold" (start 0: no history, no carry) or "cont" (a continued full chunk: start a multiple of the chunk);
            anything else (a partial last chunk, an APC resume at a non-chunk start) runs eager;
  * bsel    the indexers' block-select path (kv_len >= INDEXER_BLOCK_SELECT_MIN: a graph change, 2 buckets);
  * ring    start mod 192 for sizes whose window ring write is the legacy slice path (q_rows < 128 rows a chip: 1024,
            2048, 3072 on 4x8; relpf/pone/audit_trace.md section 9.2), else -1. Chunk-aligned starts give 3 classes at
            1024 / 2048 and one at 3072 (a multiple of 192).

Order (section 9): P's warm-up (every key eager, SETTLE runs) before rel7's first capture (F-S10: no P program built after
it); P's captures after rel7's last capture; ``freeze`` after them (no ChunkScalars allocation afterwards). A capture must
keep nothing allocated from inside it but the persistent outputs: ``capture`` graph-captures the span and reports
``kept`` (allocated, not freed). Default off: nothing here runs unless the driver calls it."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, replace

RING = 192
RING_ROWS_MIN = (
    128  # the fused window write's q_rows floor (attention.WindowTables: region format needs q_rows >= WINDOW)
)


@dataclass(frozen=True)
class TraceKey:
    chunk: int
    kind: str
    bsel: bool
    ring: int
    store: tuple = ()  # the store's write plan (tt/store_api.chunk_plan): no replay crosses a plan change (§11)
    win: tuple = ()  # the window caches' carry pattern (runners/adapter._win_sig): masked / kept layers (§11)


def ring_bucketed(chunk: int, n_chips: int) -> bool:
    """the window ring write is a graph bucket by start mod 192 (the legacy slice path, q_rows < 128)"""
    return int(chunk) // int(n_chips) < RING_ROWS_MIN


def trace_b_on() -> bool:
    """PONE_P_TRACE_B=1 (TEST ONLY until its device check and tail's items: audit_trace.md §15.3): zone / final chunks (``last`` None
    or True) at a chunk-aligned start get keys too, full ("zone") or partial ("zone_p": the pad masks are a graph change)
    """
    return os.environ.get("PONE_P_TRACE_B", "0") == "1"


def pfshort_trace_on() -> bool:
    """DSV41_PFSHORT_TRACE=1 (default off): a cold partial chunk whose served snapshot would start before position 0 (cap < 128) gets a key of
    its own per cap (kind suffix "+s<cap>"; cap in {0, 64} at KV_BLOCK_SIZE 64). Positions below 0 do not exist, so those snapshot blocks are
    zeros at every end of the class: what a capture bakes holds for every replay of the same cap. DSV41_PFSHORT_TRACE_FILE: a file holding
    0 / 1, read at every chunk (a live switch for in-boot A/B; the keys are captured only when the flag is on at boot).
    """
    if os.environ.get("DSV41_PFSHORT_TRACE", "0") != "1":
        return False
    f = os.environ.get("DSV41_PFSHORT_TRACE_FILE")
    if f:
        try:
            with open(f) as fh:
                return fh.read().strip() == "1"
        except OSError:
            return True
    return True


def start_class_on(chunk: int | None = None) -> bool:
    """PONE_P_TRACE_START_CLASS=1 (TEST ONLY until its device check: audit_trace.md §15.6; with PONE_P_TRACE_B): chunks at an OFF-grid start
    on the 512 grid get keys too, one per (start mod chunk, start mod 192): the server-order row (srv_row) and the stripe owners follow
    the first, the ring slots and wrap the second, so a replay at another start of the same class moves every position by a multiple of
    both. PONE_P_TRACE_START_CLASS_SIZES (comma list, default empty = every size): only chunks of these sizes (c8: "1024", the lane's
    APC hits; the 5120 path keeps its off-grid chunks eager)."""
    if os.environ.get("PONE_P_TRACE_START_CLASS", "0") != "1":
        return False
    sizes = [int(v) for v in os.environ.get("PONE_P_TRACE_START_CLASS_SIZES", "").split(",") if v.strip()]
    return not sizes or chunk is None or int(chunk) in sizes


def cut_trace_on() -> bool:
    """DSV41_PFINT_CUTTRACE=1 (default off, read per chunk; trace B): a partial chunk that is not in the zone (the piece the tail's split
    cuts in front of the zone, PONE_TAIL_STAIR=split) gets a key ("cont_p" / "cold_p"), so it replays instead of running eager. Its pad
    rows are handled as a partial zone chunk's (the chunk's real end is a chunk-scalar word, trace B).
    DSV41_PFINT_CUTTRACE_FILE (default unset): a file holding 0 / 1, read at every chunk, wins over the environment while it is readable (a live
    switch for in-boot A/B; the keys are captured only when the environment flag is on at boot, a chunk whose switch reads 0 runs eager).
    """
    f = os.environ.get("DSV41_PFINT_CUTTRACE_FILE")
    if f:
        try:
            with open(f) as fh:
                v = fh.read().strip()
            if v in ("0", "1"):
                return v == "1"
        except OSError:
            pass
    return os.environ.get("DSV41_PFINT_CUTTRACE", "0") == "1"


def key_of(start: int, end: int, chunk: int, n_chips: int, bsel: bool, last: bool | None = False) -> TraceKey | None:
    """the trace key of a chunk, or None (eager): a full chunk at 0 or at a multiple of the chunk, not the request's last
    (trace A: the decode-skip body); with ``trace_b_on`` also a zone / final chunk at 0 or a multiple of the chunk ending inside it
    (trace B; kinds zone / zone_p, "_cold" at 0: no carry)"""
    start, end, chunk = int(start), int(end), int(chunk)
    cls = start % chunk
    if cls and not (trace_b_on() and start_class_on(chunk) and start % 512 == 0):
        return None
    ring = start % RING if (cls or ring_bucketed(chunk, n_chips)) else -1
    tag = f"@{cls}" if cls else ""
    if last is False:
        if end != start + chunk:
            if not (cut_trace_on() and trace_b_on() and start < end < start + chunk):
                return None
            return TraceKey(chunk, ("cold_p" if start == 0 else "cont_p") + tag, bool(bsel), ring)
        return TraceKey(chunk, ("cold" if start == 0 else "cont") + tag, bool(bsel), ring)
    if not trace_b_on() or not start < end <= start + chunk:
        return None
    kind = ("zone" if end == start + chunk else "zone_p") + ("_cold" if start == 0 else "") + tag
    return TraceKey(chunk, kind, bool(bsel), ring)


# True while a P chunk's device half is being captured (PTraceSet.capture): code that must stay as captured (no h2d)
CAPTURING = [False]


def capturing() -> bool:
    return bool(CAPTURING[0])


def vis_rows(vision) -> bool:
    """P_VIS: does the chunk that ``VisionP.begin`` just set up carry image rows (its override, vl and Engram sentinel live: eager)?
    A text chunk under an installed VisionP is traceable: it reads only the persistent selector page (zeros for text, written by
    ``begin`` outside any trace) and its override / vl are no-ops. (The installed VisionP itself made every chunk eager before.)
    """
    return vision is not None and getattr(vision, "cur", None) is not None


def chunk_key(
    chunk: int,
    n_chips: int,
    start: int,
    run_end: int,
    last,
    bsel,
    *,
    acks: bool,
    vis: bool,
    gap_feed: bool,
    keep_last_out: bool,
    first_layer: int,
    host_ids: bool,
    dev_ids: bool,
    trace_safe: bool,
    engram_ok: bool,
    store_plan=(),
    win_sig=(),
    ring_carry=False,
    pin_write=False,
    snap_outside=False,
    short_cap=None,
):
    """(key, None) for a chunk the runtime replays from a trace (tt/runners/adapter.py ``_run``), else (None, reason):
    every per-chunk input of the traced path must be device data written by the host half (ChunkScalars, the load-time
    Engram inputs, the persistent ids input), and nothing of the chunk may outlive it (TRACE_SAFE's end_chunk inside).
    ``store_plan`` (tt/store_api.chunk_plan): the store's write plan for the chunk, part of the key (a capture bakes which
    store copies run into which slab); None = not traceable.
    ``win_sig`` (runners/adapter._win_sig): the window caches' carry pattern (masked / kept layers), part of the key (a
    resumed chunk need not match a normal continued one); None = not traceable.
    ``ring_carry`` (runners/adapter._ring_reads + _ring_carry_blocked, §14.2): a window layer reads its carry from the ring and
    the capture path's programs are not built (F-S10's eager fixed read): not traceable.
    ``pin_write`` (runners/adapter._pin_writes, §15.8): the chunk writes a window cache's snapshot pin (near max_seq - chunk), whose copies
    take host offsets: not traceable (full or partial), unless PONE_P_TRACE_PIN=1 (tt/pin_ind.py: indirect copies; kind "+pin").
    ``snap_outside`` (runners/adapter._snap_outside, §15.8): a partial chunk whose
    served snapshot starts before it (the snapshot send's codes are host-baked there): not traceable.
    ``short_cap`` (runners/adapter._short_cap, DSV41_PFSHORT_TRACE): a cold partial chunk whose snapshot starts below 0, its cap: the key
    gets kind suffix "+s<cap>" (the caller passes snap_outside False for it).
    """
    for bad, why in (
        (acks, "acks (per-layer sink / d2h)"),
        (vis, "vision chunk"),
        (gap_feed, "gapped bring-up subset"),
        (
            keep_last_out and (last is False or not trace_b_on()),
            "keep_last_out (the caller takes the last output)",
        ),
        (first_layer != 0, "not from layer 0"),
        (not host_ids, "no host ids (ENGRAM_DEVICE)"),
        (dev_ids, "POS_DYNAMIC device ids"),
        (not trace_safe, "TRACE_SAFE off"),
        (not engram_ok, "Engram rows not in load-time inputs"),
        (bsel is None, "block-select undecided"),
        (store_plan is None, "store writes not trace-ready (host-baked plan, e.g. PONE_STORE_KEY_IDS=static)"),
        (win_sig is None, "window cache state unknown"),
        (ring_carry, "window carry read from the ring (F-S10: the capture path's programs are not built)"),
        (
            pin_write and os.environ.get("PONE_P_TRACE_PIN", "0") != "1",
            "writes the snapshot pin (host-baked copies near max_seq - chunk)",
        ),
        (snap_outside, "partial chunk whose snapshot starts before it (host-baked snapshot codes)"),
    ):
        if bad:
            return None, why
    key = key_of(start, run_end, chunk, n_chips, bool(bsel), last=last)
    if key is None:
        return None, "not a full continued / cold chunk, or the tail zone"
    if keep_last_out:  # (trace B §15.5: the final chunk's last output as the trace's kept output: its own key)
        key = replace(key, kind=key.kind + "+out")
    if (
        pin_write
    ):  # (PONE_P_TRACE_PIN, tt/pin_ind.py: the pin's copies indirect; a chunk that writes the pin has its own trace)
        key = replace(key, kind=key.kind + "+pin")
    if short_cap is not None:  # (DSV41_PFSHORT_TRACE: the snapshot's zero blocks below 0 are baked per cap)
        key = replace(key, kind=key.kind + f"+s{int(short_cap)}")
    if store_plan and os.environ.get("PONE_P_TRACE_STORE_KEY", "1") != "0":  # (=0: TEST ONLY, the pre-§11 key)
        key = replace(key, store=tuple(store_plan))
    if win_sig and os.environ.get("PONE_P_TRACE_WIN_KEY", "1") != "0":  # (=0: TEST ONLY, the key without the pattern)
        key = replace(key, win=tuple(tuple(x) for x in win_sig))
    return key, None


def kept(graph) -> list:
    """graph-capture nodes -> [(type, address, size)] allocated inside the span and not freed in it"""
    live = {}
    for node in graph or ():
        kind = node.get("node_type") if isinstance(node, dict) else None
        if kind not in ("buffer_allocate", "buffer_deallocate"):
            continue
        p = node.get("params", {})
        k = (p.get("device_id"), int(p.get("address", 0)), p.get("type"))
        if kind == "buffer_allocate":
            live[k] = int(p.get("size", 0))
        else:
            live.pop(k, None)
    return sorted({(t, a, n) for (_, a, t), n in live.items()}, key=lambda x: (str(x[0]), x[1]))


class Rec:
    __slots__ = ("tid", "out", "kept", "capture_ms", "replays")

    def __init__(self, tid, out, kept_bufs, capture_ms):
        self.tid, self.out, self.kept, self.capture_ms, self.replays = tid, out, kept_bufs, capture_ms, 0


class PTraceSet:
    """The captured P traces of one mesh. ``capture(key, prepare, device_half)``: ``prepare()`` = the chunk's host half
    at a representative start of ``key`` (begin_chunk: Engram upload, ChunkScalars; the ids into the load-time input),
    ``device_half()`` = the device work (returns the output to keep, or None). ``run(key, prepare)``: the host half,
    then the replay (non-blocking). ``allowed_kept``: buffer addresses a capture may leave allocated (its outputs)."""

    def __init__(self, mesh, ttnn=None, cs=None, log=print):
        if ttnn is None:
            import ttnn as _t

            ttnn = _t
        self.mesh, self.ttnn, self.cs, self.log = mesh, ttnn, cs, log
        self.traces: dict = {}
        self.frozen = False
        self.stats = {"captured": 0, "replayed": 0, "eager": 0}

    def capture(self, key: TraceKey, prepare, device_half, graph_check: bool = True) -> Rec:
        if self.frozen:
            raise RuntimeError(f"P trace {key}: captured after freeze (no capture may follow rel7's / P's boot order)")
        if key in self.traces:
            raise ValueError(f"P trace {key}: captured twice")
        ttnn = self.ttnn
        prepare()
        g = getattr(ttnn, "graph", None) if graph_check else None
        t0 = time.perf_counter()
        if g is not None:
            g.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        CAPTURING[0] = True
        try:
            out = device_half()
        finally:
            CAPTURING[0] = False
            ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
            graph = g.end_graph_capture() if g is not None else None
        kb = kept(graph) if graph is not None else None
        outs = set()
        for t in out if isinstance(out, (list, tuple)) else ([out] if out is not None else []):
            try:
                outs.add(int(t.buffer_address()))
            except Exception:  # noqa: BLE001 (not a device tensor)
                pass
        extra = [b for b in (kb or []) if b[1] not in outs]
        rec = self.traces[key] = Rec(tid, out, extra, (time.perf_counter() - t0) * 1e3)
        self.stats["captured"] += 1
        self.log(
            f"PONE_PTRACE captured {key} in {rec.capture_ms:.1f} ms; kept beyond the outputs: "
            f"{'unchecked' if kb is None else len(extra)}"
        )
        return rec

    def run(self, key: TraceKey | None, prepare) -> bool:
        """True: the chunk was replayed here (host half + execute_trace); False: the caller runs it eager"""
        rec = self.traces.get(key) if key is not None else None
        if rec is None:
            self.stats["eager"] += 1
            return False
        prepare()
        self.ttnn.execute_trace(self.mesh, rec.tid, cq_id=0, blocking=False)
        rec.replays += 1
        self.stats["replayed"] += 1
        return True

    def freeze(self) -> None:
        """after the boot captures: no capture, no ChunkScalars allocation from here on"""
        self.frozen = True
        if self.cs is not None:
            self.cs.frozen = True

    def release_all(self) -> None:
        for rec in self.traces.values():
            try:
                self.ttnn.release_trace(self.mesh, rec.tid)
            except Exception:  # noqa: BLE001
                pass
        self.traces.clear()
