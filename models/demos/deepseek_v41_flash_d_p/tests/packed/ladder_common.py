# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PB.9C (OWNER 2026-11-21): the performance LADDER at real fixed histories, the parts the packed walls
(tests/packed/test_packed_walls.py, test_glued_walls.py) and the single-request ladder (tests/test_skip_positions.py)
share.

The ladder (results/agentx_ladder_20261119.md's method): at each history h of LADDER_POS (default the owner's
51200, 131072, 139264 (AgentX p50), 262144, 524288, 786432, 1024000) EVERY segment of the chunk sits at h, each in its
own slot; two kinds:
    steady    every segment a mid-request chunk: write_start = start
    resumed   every segment a request's first chunk after a prefix hit: write_start = start + 128 (encoder replay)
Every timed iteration first runs the REAL previous chunk (each segment at h - its length, untimed, synced), then the
timed chunk. The clock runs from the engine's device input (made before the clock: the engine's H2D) to the sync after
the last layer; ``time_kind``: testing/profile.warm_up (until no new program and the walls settled), WALL_RUNS timed
runs with program-cache misses refused, the median; one more run under the real-time profiler gives the device ms
(slowest chip); exposed host = wall - device.

No memoised history between repeats: every timed chunk makes its engine input anew (make_input / payload_tensor) and
gathers every segment's history again (TtDS41Model.begin_chunk -> history_gather.new_chunk() drops every prefetch
marker at each chunk start, FIX.39; the untimed previous chunk in between runs at other positions); the profiled run
counts the traced history gathers of the timed chunk (ladder_<path>_gathers_p<h>).

The serving wall (owner 2026-11-21): the same chunks through THE SERVING ENTRY (adapter.prefill_chunk /
prefill_packed) WITH the per-layer device-op ack tt-d-gen uses (``D2HAcks``: a metadata-only ttnn.D2HStreamService +
ttnn.LayerAckService draining it into a layer-completion ring this module pops; outbound_socket_service_sync once a
layer (a segment) on the same command queue, no host sync), the same warm-up / median.

``HostSplit``: the serving entry's host work item by item (wrapped callables, perf_counter ms per call).

Back to back (BB.1, OWNER 2026-12-05: the engine runs a request's chunks back to back): per rung also the steady chunks
measured BACK TO BACK (since RB.1 the only steady wall). One timed run: the real previous chunk (untimed, synced), then
LADDER_B2B_N (default 3) consecutive chunks of the same requests (each segment at its next position: chunk j at
base + j x its length, so every timed chunk is at a new position and carries its window / engram tail from the chunk
just before), every engine input made before the clock, NO sync between them but LS.1's metadata read before each
(below), one sync at the end; wall / N. base = h,
pulled back (32-aligned) only where h + N x the longest segment passes the slots' capacity (``b2b_base``). They run
through THE SERVING ENTRY without acks (adapter.prefill_packed / prefill_chunk, acks off: no per-layer host sync):
the harness's blocking ids readback would sync every chunk. Warm-up (``time_b2b``): at least B2B_WARM runs and until a
run adds no program-cache entry; then B2B_RUNS (21, MS.1) timed runs with program-cache misses refused (0 builds after
warm-up, recorded as <...>b2b_new_programs), the median; beside it (MS.1, DS41-530) the lower quartile
(<...>_wall_ms_q25_p<h>) and the stall rate (<...>_stall_rate_p<h>: the share of runs above the lower quartile +
STALL_MS, 5 ms: DS41-527's host stall cluster). LS.1 (OWNER 2026-12-07: time chunks as tt-d-gen runs them): every
timed chunk, steady or resumed, is preceded by the runner's blocking chunk-metadata read (``MetaRead``: one
ttnn.to_torch of a metadata-sized uint32 tensor on the mesh, as prefill_runner._socket_next -> _decode_metadata), so
each forward starts on an idle device (the read waits for the previous forward) and its host prologue is exposed; the
chunks still chain (positions, window / engram carry) and no other sync is added. Every "b2b" / "back to back" metric
below keeps its name and now means this runner pattern (synced by the metadata read), not chunks queued behind each
other. Metrics: ladder_<path>_b2b_wall_ms_p<h>, ladder_<path>_b2b_tok_s_p<h>
(packed); b2b_wall_ms_p<p>, b2b_tok_s_p<p> (test_skip_positions, the served entry). Timing only: no output read.

Steady = back to back only (RB.1, OWNER 2026-12-06): the synced steady timing is gone; the steady metric names
(ladder_<path>_steady_wall_ms_p<h>, ladder_<path>_tok_s_p<h>, ladder_<path>_host_exposed_ms_p<h>; test_skip_positions'
steady_wall_ms_p<p>, steady_tok_s_p<p>, steady_host_ms_p<p>) carry the back-to-back wall (source "back to back"); the
steady device ms / phases / gathers still come from one profiled synced chunk after the back-to-back runs (the
real-time profiler needs a synced window). serving_extra_ms = the serving wall (synced, D2H acks) - that wall.

Resumed back to back (RB.1, OWNER 2026-12-06: tt-d-gen runs a resumed chunk right behind another request's chunk, no
sync): two sets of requests, set 0 in slots [0, n) and set 1 ("the other request(s)") in slots [n, 2n) (segment k of
set 1 reads ``text`` from k x shift + shift / 2: a different stretch), each a chain of contiguous chunks whose kinds
alternate. One timed run = LADDER_B2B_N rounds; round j = [the steady chunk of set j % 2, then the resumed chunk
(write_start = start + 128: the bounded replay) of set 1 - j % 2], both at base + j x the segment's length; so every
steady chunk continues its set's chunk just before it (the real window / engram carry), every timed chunk sits in a
different slot set and at a new position than the chunk before it. Before the clock: set 0's real previous chunk
(synced) and every engine input. NO sync between the 2N chunks but LS.1's metadata read before each, one at the end: pair = wall / N (a steady + a resumed
chunk). MS.1: in the same run, after the pair's clock, N more rounds continue both chains with steady chunks only
(round N + j: both sets' steady chunks, the same set order), timed apart: the run's own steady chunk = that wall / 2N.
The resumed chunk's share = the median over the runs of the per-run difference pair - that run's steady chunk
(resumed_b2b_wall_ms, its runs and lower quartile; tok/s over its new rows, length - 128 a segment); the stall rate is
the pair runs'; the in-run steady chunk is resumed_b2b_steady_wall_ms (and _runs, _stall_rate). The chains need 2N
chunks: base = b2b_base(h, longest, 2N, capacity). Every timed run starts 64 x (run mod 16) rows lower (``resumed_b2b``): no
position of one timed run repeats in the next. Warm-up / timed runs / builds: ``time_b2b`` (0 builds after warm-up).
Metrics: ladder_<path>_resumed_b2b_{wall_ms,tok_s,pair_wall_ms,new_programs,...}_p<h> (packed);
resumed_b2b_{wall_ms,tok_s,pair_wall_ms,new_programs,...}_p<p> (test_skip_positions, the served entry, slot 0 and the
other request's slot). The synced resumed wall stays as a diagnostic (ladder_<path>_resumed_wall_ms_p<h>,
resumed_wall_ms_p<p>).
"""

from __future__ import annotations

import os
import time

LADDER_POS = (51200, 131072, 139264, 262144, 524288, 786432, 1024000)
CASES = {
    "4x2k": (2048, 2048, 2048, 2048),
    "5x1600": (1600, 1600, 1600, 1600, 1600),
    # PB.9G (chip-aligned lanes, 8x4: 256 rows a chip): four 1.6k requests (7 chips each, the last one padded) and the
    # 5th request's first 1024 rows (4 chips: the split piece; its rest continues in a later chunk)
    "4x1600s": (1600, 1600, 1600, 1600, 1024),
    # PB.LAD (OWNER 2026-11-22): four 1792-token requests (7 whole chips each, no pad row) + the 5th request's first
    # 1024 tokens (4 chips; its rest continues in a later chunk) = 8192 real tokens, no padding anywhere
    "4x1792s": (1792, 1792, 1792, 1792, 1024),
    # PK8.1 (OWNER 2026-12-01): eight 1024-token requests (4 whole chips each on the 8x4, no pad row): GLUED_MAX 8
    "8x1k": (1024,) * 8,
    # PK8.1 (OV-110: host time a chunk against the segment count, 8192 real tokens, whole chips each): 1 / 2 / 6
    "1x8k": (8192,),
    "2x4k": (4096, 4096),
    "6x1k3": (1536, 1536, 1280, 1280, 1280, 1280),
}
REPLAY = 128  # resumed: write_start = start + 128 (DeepSeek's Encoder SWA Bounded Replay)
SPLIT_POS = 139264  # the host split's history (AgentX p50)
ITEM_VARS = ("LADDER_POS", "LADDER_CASES", "LADDER_SERVING", "LADDER_B2B_N")
SERVING_RUNS = 5  # the serving wall: timed runs after its warm-up (median)
REST = "rest: host Python between the wrapped calls (wall - the items)"
B2B_N = 3  # BB.1: consecutive chunks a back-to-back timed run (LADDER_B2B_N)
B2B_WARM = 2  # BB.1: back-to-back warm-up runs at least (after the synced resumed walls: the programs are mostly built)
B2B_RUNS = 21  # MS.1: back-to-back timed runs (DS41-530: ~28 % of runs carry a +8..+50 ms host stall, DS41-527)
STALL_MS = 5.0  # MS.1: a timed run is a stall run when it is above the runs' lower quartile + STALL_MS
RB_SHIFTS = 16  # RB.1: the resumed back-to-back runs start 64 x (run mod RB_SHIFTS) rows lower (no position repeats)
# LS.1 / OV-133: tt-d-gen's prefill_runner sets this before its mesh opens (prefill_runner.py:274: no tt-smi memory
# stats: no global mutex and 32-chip shm update per buffer allocation / free); effective only where it is set before the
# process's MetalContext exists (a fresh process; the resident runner: its launch environment). ``shm_tracking``
# reports what this process really runs with.
os.environ.setdefault("TT_METAL_SHM_TRACKING_DISABLED", "1")


def shm_tracking() -> int:
    """LS.1 (OV-133): 1 when this process maps tt-metal's per-chip memory-stats shm (/dev/shm/tt_device_*_memory: the
    provider exists, i.e. TT_METAL_SHM_TRACKING_DISABLED was not set when the mesh opened), else 0."""
    try:
        with open("/proc/self/maps") as f:
            return int(any("/tt_device_" in line and line.rstrip().endswith("_memory") for line in f))
    except OSError:
        return -1


class MetaRead:
    """LS.1 (OWNER 2026-12-07): tt-d-gen's per-forward chunk-metadata read. prefill_runner._socket_next ->
    _decode_metadata does ONE blocking ``ttnn.to_torch(ttnn.get_device_tensors(metadata)[0])`` of a small uint32
    ROW_MAJOR DRAM tensor replicated on the mesh (the drained chunk metadata) before every forward, on CQ 0: it waits
    for all earlier CQ 0 work (the previous forward), so the device is idle while the host runs the next forward's
    prologue. The tensor here has the runner's metadata size for ``segments`` chunk records (prefill_chunk.
    metadata_size_bytes with DS41's PREFILL_TOKEN_WINDOW=3 / PREFILL_CACHED_PREFIX=1, DS41-458): 28 B single, 4 x (2 +
    7 x segments) B packed; made once (the runner's persistent buffer), read with the runner's code. The socket drain op
    the runner enqueues before the read is not reproduced (no H2D socket here)."""

    def __init__(self, mesh, segments: int = 1):
        import torch

        import ttnn
        from models.demos.common.prefill.prefill_chunk import metadata_size_bytes

        self.nbytes = metadata_size_bytes(segments, token_window=3, cached_prefix=True)
        self.t = ttnn.from_torch(
            torch.zeros(1, 1, 1, self.nbytes // 4, dtype=torch.int32),
            device=mesh,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.reads = 0

    def __call__(self) -> list:
        """The runner's read (blocking: returns when CQ 0 has finished everything enqueued before it)."""
        import torch

        import ttnn

        m = ttnn.to_torch(ttnn.get_device_tensors(self.t)[0]).view(torch.int32).flatten()
        self.reads += 1
        return m.tolist()

    def close(self) -> None:
        import ttnn

        if self.t.is_allocated():
            ttnn.deallocate(self.t)


def on() -> bool:
    return bool(os.environ.get("LADDER_POS", "").strip())


def positions() -> list:
    v = os.environ.get("LADDER_POS", "").strip()
    return [int(x) for x in v.split(",") if x.strip()] if v else list(LADDER_POS)


def cases(default: list) -> list:
    v = os.environ.get("LADDER_CASES", "").strip()
    return [c for c in v.split(",") if c.strip()] if v else list(default)


def serving_on() -> bool:
    """LADDER_SERVING=0 skips the serving-wall column (and the host split); default on."""
    return os.environ.get("LADDER_SERVING", "1").strip() not in ("0", "off", "")


def record(name: str, value, **extra) -> None:
    """A metric under its own name and without the text tag (the gate's threshold names carry none)."""
    from models.demos.common.bringup.core import metrics

    metrics.record(name, value, **extra)
    tok = os.environ.pop("BRINGUP_POS_TOKENS", None)
    try:
        metrics.record(name, value, **extra)
    finally:
        if tok is not None:
            os.environ["BRINGUP_POS_TOKENS"] = tok


def time_kind(mesh, one_run, runs: int | None = None) -> dict:
    """testing/profile's clean wall: warm_up, then ``runs`` (WALL_RUNS) timed runs with program-cache misses refused;
    {"wall": median, "runs": [...], "spread", "warm_runs", "settled"}."""
    from models.demos.common.bringup.testing.profile import WALL_RUNS, misses_allowed, settled, warm_up

    w = warm_up(mesh, one_run)
    assert w["warm"], f"not warm after {len(w['walls'])} runs"
    walls = []
    misses_allowed(mesh, False)
    try:
        for _ in range(runs or WALL_RUNS):
            walls.append(one_run())
    finally:
        misses_allowed(mesh, True)
    kept = sorted(walls)
    return {
        "wall": kept[len(kept) // 2],
        "runs": walls,
        "spread": round(kept[-1] - kept[0], 1),
        "warm_runs": len(w["walls"]),
        "settled": int(settled(w["walls"])),
    }


def b2b_n() -> int:
    """BB.1: the chunks of one back-to-back timed run (LADDER_B2B_N, default B2B_N)."""
    n = int(os.environ.get("LADDER_B2B_N", "").strip() or B2B_N)
    assert n >= 2, f"LADDER_B2B_N must be >= 2 (got {n})"
    return n


def b2b_base(h: int, span: int, n: int, top: int) -> int:
    """BB.1: the first timed chunk's start of a back-to-back run of ``n`` chunks of ``span`` rows (the longest
    segment) at history ``h``: h itself, pulled back (32-aligned) only as far as the slots' capacity ``top`` needs; the
    previous chunk still fits before it."""
    base = h if h + n * span <= top else (top - n * span) // 32 * 32
    assert base >= span, f"back to back at {h}: {n} x {span} rows do not fit under the capacity {top}"
    return base


def median(xs) -> float:
    """The median (the mean of the two middle values for an even count)."""
    k = sorted(xs)
    m = len(k) // 2
    return k[m] if len(k) % 2 else round((k[m - 1] + k[m]) / 2, 2)


def q25(xs) -> float:
    """The lower quartile (linear between the order statistics; 21 runs: the 6th smallest)."""
    k = sorted(xs)
    x = (len(k) - 1) / 4
    i = int(x)
    return round(k[i] + (k[min(i + 1, len(k) - 1)] - k[i]) * (x - i), 2)


def stall_rate(xs) -> float:
    """MS.1 (DS41-527 / DS41-530): the share of runs above the lower quartile + STALL_MS (the host stall cluster)."""
    lo = q25(xs)
    return round(sum(1 for x in xs if x > lo + STALL_MS) / len(xs), 3)


def time_b2b(mesh, one_run, runs: int | None = None) -> dict:
    """BB.1: the back-to-back wall. Warm-up: at least B2B_WARM runs and until a run adds no program-cache entry (at
    most testing/profile.WALL_MAX_WARM); then ``runs`` (B2B_RUNS, 21: MS.1) timed runs with program-cache misses
    refused; the median, the lower quartile and the stall rate (``stall_rate``) beside it. {"wall", "runs", "spread",
    "q25", "stall_rate", "warm_runs", "new_programs"} (new_programs: entries the timed runs added, 0; -1 when the mesh
    cannot tell). ``one_run`` returns the run's wall, or (wall, steady) where the run also timed its own steady chunks
    (MS.1, the resumed back to back): then also "steady_runs"."""
    from models.demos.common.bringup.testing.profile import WALL_MAX_WARM, cache_entries, misses_allowed

    def wall(r):
        return r[0] if isinstance(r, tuple) else r

    warm = []
    e = cache_entries(mesh)
    for _ in range(WALL_MAX_WARM):
        warm.append(one_run())
        e2 = cache_entries(mesh)
        print(f"B2B warm-up run {len(warm)}: {warm[-1]} ms a chunk, program cache {e2} entries", flush=True)
        if len(warm) >= B2B_WARM and (e2 is None or e2 == e):
            break
        e = e2
    else:
        raise AssertionError(f"back to back not warm after {len(warm)} runs")
    e0 = cache_entries(mesh)
    res = []
    misses_allowed(mesh, False)
    try:
        for _ in range(runs or B2B_RUNS):
            res.append(one_run())
    finally:
        misses_allowed(mesh, True)
    e1 = cache_entries(mesh)
    walls = [wall(r) for r in res]
    out = {
        "wall": median(walls),
        "runs": walls,
        "spread": round(max(walls) - min(walls), 1),
        "q25": q25(walls),
        "stall_rate": stall_rate(walls),
        "warm_runs": len(warm),
        "new_programs": -1 if e0 is None or e1 is None else e1 - e0,
    }
    if res and isinstance(res[0], tuple):
        out["steady_runs"] = [r[1] for r in res]
    return out


def resumed_share(t: dict, steady_wall: float, new: int) -> dict:
    """RB.1 / MS.1: a resumed back-to-back timing (``time_b2b`` whose runs time N rounds [steady chunk, resumed chunk]
    (pair = wall a round) and then, in the same run, 2N steady chunks of the same two sets (wall a chunk:
    "steady_runs")) -> the resumed chunk's share: the median of the per-run differences pair - that run's steady
    chunk (MS.1: not the difference of two medians, DS41-530); its lower quartile and tok/s over ``new`` rows (0 when
    the share is not positive: recorded, never hidden). ``steady_wall``: the rung's back-to-back steady wall (kept for
    reference). The stall rate is the pair runs'."""
    diffs = [round(a - b, 1) for a, b in zip(t["runs"], t["steady_runs"])]
    share = round(median(diffs), 1)
    return {
        **t,
        "pair": t["wall"],
        "pair_runs": t["runs"],
        "pair_q25": t["q25"],
        "wall": share,
        "runs": diffs,
        "q25": q25(diffs),
        "steady_inrun": median(t["steady_runs"]),
        "steady_inrun_stall_rate": stall_rate(t["steady_runs"]),
        "steady_wall": steady_wall,
        "new": new,
        "tok_s": round(new / (share / 1e3), 1) if share > 0 else 0.0,
    }


def record_b2b_stats(rec, pre: str, sfx: str, t: dict, **extra) -> None:
    """MS.1: the stall rate and the lower-quartile wall beside a back-to-back median: <pre>_stall_rate<sfx>,
    <pre>_wall_ms_q25<sfx> (``rec``: the module's record or metrics.record)."""
    rec(f"{pre}_stall_rate{sfx}", t["stall_rate"], stall_ms=STALL_MS, runs=len(t["runs"]), **extra)
    rec(f"{pre}_wall_ms_q25{sfx}", t["q25"], **extra)


def record_resumed_stats(rec, pre: str, sfx: str, t: dict) -> None:
    """MS.1: a resumed back-to-back timing's extra metrics (``resumed_share``'s): stall rate (pair runs), the share's
    lower quartile and per-run values, the pair's lower quartile, the in-run steady chunk (median, runs, stall rate)."""
    rec(f"{pre}_stall_rate{sfx}", t["stall_rate"], stall_ms=STALL_MS, runs=len(t["pair_runs"]), of="pair runs")
    rec(f"{pre}_wall_ms_q25{sfx}", t["q25"], of="the per-run resumed shares")
    rec(f"{pre}_wall_ms_runs{sfx}", t["runs"])
    rec(f"{pre}_pair_wall_ms_q25{sfx}", t["pair_q25"])
    rec(f"{pre}_steady_wall_ms{sfx}", t["steady_inrun"], source="the timed runs' own steady chunks")
    rec(f"{pre}_steady_wall_ms_runs{sfx}", t["steady_runs"])
    rec(f"{pre}_steady_stall_rate{sfx}", t["steady_inrun_stall_rate"], stall_ms=STALL_MS)


def rb_bases(base: int, span: int) -> int:
    """RB.1: how many different starts (64 rows apart, downwards from ``base``) the resumed back-to-back runs cycle
    through: RB_SHIFTS, fewer only where the previous chunk would leave the history (base - 64 (k - 1) >= span)."""
    return max(1, min(RB_SHIFTS, (base - span) // 64 + 1))


def alloc_failure(e: BaseException) -> str | None:
    """tests/test_skip_positions._alloc_failure (FIX.36): the reason line of a device allocation failure, else None."""
    from models.demos.deepseek_v41_flash_d_p.tests.test_skip_positions import _alloc_failure

    return _alloc_failure(e)


# ------------------------------------------------------------------------------------------------------- D2H acks
class D2HAcks:
    """tt-d-gen's per-layer device-op ack (prefill_runner, PREFILL_LAYER_ACK_D2H=1): a metadata-only D2HStreamService
    (persistent reader on a claimed dispatch-column service core, slow-dispatched; the ack op
    outbound_socket_service_sync on worker core (0, 0) of the command queue) and a LayerAckService that drains it into
    a layer-completion ring (created here; ``drain`` pops it). One record a "chunk" (record_count 1): every ack is its
    own message, so any number of acks a chunk (21 layers x segments) decodes without a desync. ``record`` is the
    12-byte {slot, start, end} metadata tensor every ack sends."""

    RECORD_BYTES = 12

    def __init__(self, mesh, fifo_bytes: int = 4096):
        import torch
        from ttnn._experimental.layer_completion import LayerCompletionQueue

        import ttnn

        self.mesh = mesh
        self.name = f"/tt_lcq_ladder_{os.getpid()}_{int(time.time() * 1e3) % 100000}"
        self._unlink()
        self.ring = LayerCompletionQueue.create(self.name, 1)
        self.d2h = ttnn.D2HStreamService(
            mesh,
            global_spec=None,
            fifo_size_bytes=fifo_bytes,
            worker_cores=ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0)),
            metadata_size_bytes=self.RECORD_BYTES,
            metadata_ring=True,
        )
        self.svc = ttnn.LayerAckService(self.d2h, self.name, first_record=0, record_count=1, layer_ids=[0])
        self.svc.start()
        self.record = ttnn.from_torch(
            torch.tensor([0, 0, 1], dtype=torch.int64).reshape(1, 1, 1, 3),
            device=mesh,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        ttnn.synchronize_device(mesh)
        self.sent = 0  # acks enqueued (counted at the op: ``count``)
        self.popped = 0
        self._op = None

    def _unlink(self) -> None:
        try:
            os.remove(f"/dev/shm/{self.name.lstrip('/')}")
        except FileNotFoundError:
            pass

    def __enter__(self):
        """Count the ack ops enqueued inside (the module attribute the adapter calls)."""
        import ttnn

        mod = ttnn.experimental.deepseek_prefill
        f = self._op = mod.outbound_socket_service_sync
        me = self

        def g(*a, **k):
            me.sent += 1
            return f(*a, **k)

        g.__doc__ = getattr(f, "__doc__", None)
        mod.outbound_socket_service_sync = g
        return self

    def __exit__(self, *exc):
        import ttnn

        if self._op is not None:
            ttnn.experimental.deepseek_prefill.outbound_socket_service_sync = self._op
            self._op = None
        return False

    def drain(self, timeout_s: float = 30.0) -> int:
        """Pop the ring until every ack sent so far arrived (after a device sync: the records are on their way);
        returns the number still missing (0 = every ack seen; never blocks past ``timeout_s``)."""
        deadline = time.monotonic() + timeout_s
        while self.popped < self.sent and time.monotonic() < deadline:
            m = self.ring.try_pop()
            if m is None:
                time.sleep(0.0005)
                continue
            self.popped += 1
        return self.sent - self.popped

    def close(self) -> str | None:
        """Stop the reader (raises its stored failure once: returned as text), shut the ring, free the record."""
        import ttnn

        err = None
        try:
            self.drain(5.0)
            self.svc.stop()
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
        try:
            self.ring.shutdown()
        except Exception:  # noqa: BLE001
            pass
        self._unlink()
        if self.record.is_allocated():
            ttnn.deallocate(self.record)
        del self.svc
        del self.d2h
        return err


# ------------------------------------------------------------------------------------------------------ host split
class HostSplit:
    """The host ms of named callables while installed (perf_counter around each call; nested wrapped calls are
    charged to the inner item and taken out of the outer one, so the items add up). ``wrap(obj, attr, item)``: an
    instance / module attribute; ``sub(item, outer)``: report ``item`` (e.g. the readbacks) also as a part of
    ``outer``. ``begin()`` / ``end()`` per chunk; ``items()`` -> {item: [ms a chunk]}."""

    def __init__(self):
        self.undo = []
        self.cur = {}
        self.per = {}
        self.stack = []
        self.calls = {}
        self.ncur = {}
        self.active = False  # (only calls between begin() and end() count: the untimed previous chunk does not)

    def wrap(self, obj, attr: str, item: str, instance: bool = False) -> None:
        f = getattr(obj, attr)
        me = self

        def g(*a, **k):
            me.stack.append(0.0)
            t0 = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                dt = (time.perf_counter() - t0) * 1e3
                inner = me.stack.pop()
                if me.active:
                    me.cur[item] = me.cur.get(item, 0.0) + dt - inner
                    me.ncur[item] = me.ncur.get(item, 0) + 1
                if me.stack:
                    me.stack[-1] += dt

        g.__doc__ = getattr(f, "__doc__", None)
        had = instance and attr in getattr(obj, "__dict__", {})
        setattr(obj, attr, g)
        self.undo.append((obj, attr, f, instance, had))

    def add(self, item: str, ms: float) -> None:
        self.cur[item] = self.cur.get(item, 0.0) + ms

    def begin(self) -> None:
        self.cur, self.ncur, self.active = {}, {}, True

    def end(self, wall: float | None = None) -> None:
        """Close the chunk; ``wall`` (its wall ms) adds the item REST = wall - every item (the host Python between the
        wrapped calls), per chunk."""
        self.active = False
        if wall is not None:
            self.cur[REST] = wall - sum(self.cur.values())
        for k, v in self.cur.items():
            self.per.setdefault(k, []).append(v)
        for k, v in self.ncur.items():
            self.calls[k] = v  # (calls in one timed chunk)
        self.cur, self.ncur = {}, {}

    def items(self) -> dict:
        """{item: median ms a chunk}."""
        return {k: sorted(v)[len(v) // 2] for k, v in self.per.items()}

    def restore(self) -> None:
        for obj, attr, f, instance, had in reversed(self.undo):
            if instance and not had:
                try:
                    delattr(obj, attr)
                except AttributeError:
                    setattr(obj, attr, f)
            else:
                setattr(obj, attr, f)
        self.undo.clear()


def split_table(title: str, rows: list) -> str:
    """rows: [(item, serving ms, harness ms or None, note)] -> a markdown table."""
    lines = [
        f"### {title}",
        "",
        "| item | serving entry ms | harness ms | serving - harness ms | what |",
        "|---|---|---|---|---|",
    ]
    for item, s, h, note in rows:
        hs = "-" if h is None else f"{h:.2f}"
        d = "-" if (s is None or h is None) else f"{s - h:+.2f}"
        ss = "-" if s is None else f"{s:.2f}"
        lines.append(f"| {item} | {ss} | {hs} | {d} | {note} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- the packed ladder
def _device(prof: dict) -> float:
    """The slowest chip's device ms of one real-time profiled run."""
    from collections import defaultdict

    per_chip = defaultdict(float)
    for d in prof["kernel_ns_dev"].values():
        for c, ns in d.items():
            per_chip[c] += ns
    return max(per_chip.values()) / 1e6 if per_chip else 0.0


def _phases(prof: dict) -> dict:
    """{phase: ms} of one real-time profiled run (testing/profiler.phase_of over its sections, the slowest chip a
    section), as test_skip_positions' device_ms_<phase>."""
    import re
    from collections import defaultdict

    from models.demos.common.bringup.testing import profiler

    out = defaultdict(float)
    for sec, ns in prof["kernel_ns"].items():
        out[re.sub(r"[^A-Za-z0-9]+", "_", profiler.phase_of(sec))] += ns / 1e6
    return dict(out)


def packed_ladder(
    runtime, kv, mesh, layers, path: str, lens, make_desc, text, shift: int, cap: int, split=False, dram=None
):
    """One packed path's ladder (module docstring). ``lens``: the segments' new tokens; ``make_desc(segs)``: the chunk
    of those Segments in chunk order (ChunkDescriptor.packed for the fixed lanes, GluedChunk for the glued path);
    segment k reads ``text`` from k x ``shift`` (different stretches of the session) and sits in serving slot k of
    ``kv`` (runtime.state: the same slot states for the harness and the serving entry); the segments' order in the
    chunk rotates by one every iteration (no lane / row keeps a slot). ``split``: the serving entry's host split at
    SPLIT_POS. ``dram`` (PK8.1): ``dram(path, h, n, run)`` after each rung's steady walls, ``run(on_layer)`` one steady
    chunk at h (its previous chunk already run) for the allocator's peak; returns a dict for the row (``row["dram"]``).
    Returns the table rows [(h, row dict or None, reason)]."""
    import ttnn
    from models.demos.common.bringup.testing import profiler
    from models.demos.deepseek_v41_flash_d_p.tt import history_gather
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

    model = runtime.model
    n = len(lens)
    states = [runtime.state(kv, k) for k in range(n)]
    top = min(cap, model.max_seq)
    acks = None
    if serving_on():
        try:
            acks = D2HAcks(mesh)
        except Exception as e:  # noqa: BLE001 (recorded: the serving column then says why it is missing)
            print(f"LADDER {path}: D2H ack service not available: {type(e).__name__}: {e}", flush=True)
            record(f"ladder_{path}_serving_error", f"{type(e).__name__}: {e}"[:300])
    rows = []
    it = [0]

    def chunk(h: int, prev: bool, ws: bool, back=None, group: int = 0):
        """``group`` (RB.1): 0 = the ladder's requests (slots [0, n)), 1 = the other requests (slots [n, 2n), text
        from k x shift + shift / 2)."""
        order = [(k + it[0]) % n for k in range(n)]  # chunk position j holds segment order[j]
        segs, ids, sts = [], [], []
        for k in order:
            s = h - (0 if back is None else back[k]) - (lens[k] if prev else 0)
            w = s + REPLAY if (ws and not prev) else None
            slot = group * n + k
            segs.append(Segment(slot, s, s + lens[k], w))
            o = k * shift + group * (shift // 2) + s
            assert o + lens[k] <= len(text), f"the text ({len(text)}) is too short for segment {k} at {s} (set {group})"
            ids.append(text[o : o + lens[k]].long())
            sts.append(states[k] if group == 0 else runtime.state(kv, slot))
        return make_desc(segs), ids, sts

    def harness(
        h: int, prev: bool, ws: bool, prof: bool = False, hs: HostSplit | None = None, back=None, on_layer=None
    ):
        desc, ids, sts = chunk(h, prev, ws, back)
        inp = PD.make_input(mesh, desc, ids)  # (the engine's H2D: before the clock)
        model.sync()
        if hs is not None:
            hs.begin()
        if prof:
            profiler.enable(mesh, rt=True)
            history_gather.TRACE = []
            profiler.set_layer(None)
        t0 = time.time()
        res = None
        try:
            nat = PD.ids_from_input(mesh, inp, desc)  # (module attributes: HostSplit wraps them)
            PD.run_chunk(model, desc, nat, sts, layers, last=False, inp=inp, on_layer=on_layer)
            t1 = time.time()
            model.sync()
            wall = (time.time() - t0) * 1e3
            if hs is not None:
                hs.add("device tail (sync after the last enqueue)", (time.time() - t1) * 1e3)
                hs.end(wall)
            if prof:
                profiler.signpost("end")
                profiler.finish_rt()
                gathers = sum(1 for k, *_ in (history_gather.TRACE or []) if k in ("gather", "tail"))
                pr = profiler.result()
                res = (_device(pr), gathers, _phases(pr))
        finally:
            if prof:
                history_gather.TRACE = None
                profiler.disable()
            ttnn.deallocate(inp)
        return wall, res

    def serving(h: int, prev: bool, ws: bool, hs: HostSplit | None = None, ack: bool = True, back=None):
        desc, ids, _ = chunk(h, prev, ws, back)
        inp = runtime.make_packed_input(desc, ids)  # (the engine's H2D: before the clock)
        model.sync()
        if hs is not None:
            hs.begin()
        t0 = time.time()
        try:
            if ack:
                with acks:
                    runtime.prefill_packed(inp, kv, desc, d2h_service=acks.d2h, metadata_msg=acks.record)
            else:  # (the serving entry without any ack: the walls' "no ack at all")
                runtime.prefill_packed(inp, kv, desc)
            t1 = time.time()
            model.sync()
            wall = (time.time() - t0) * 1e3
            if hs is not None:
                hs.add("device tail (sync after the last enqueue)", (time.time() - t1) * 1e3)
                hs.end(wall)
        finally:
            ttnn.deallocate(inp)
        missing = acks.drain()
        assert missing == 0, f"{missing} D2H acks not seen after the chunk ({acks.sent} sent)"
        return wall

    try:
        for h in positions():
            why = None
            if h % 32 or h < max(lens):
                why = f"history {h}: needs a 32-aligned history >= a segment ({max(lens)}) for the previous chunk"
            elif h + max(lens) > top:
                why = f"history {h} + {max(lens)} > the slots' capacity {top}"
            if why is not None:
                record(f"fits_{path}_p{h}", 0, reason=why)
                print(f"LADDER {path} p{h} NOT RUN: {why}", flush=True)
                rows.append((h, None, why))
                continue
            try:
                row = {}
                for kind, ws in (("resumed", True),):  # (the synced resumed wall: RB.1's diagnostic)

                    def one_run():
                        harness(h, True, ws)  # the real previous chunk, untimed
                        w, _ = harness(h, False, ws)
                        it[0] += 1
                        return round(w, 1)

                    t = time_kind(mesh, one_run)
                    harness(h, True, ws)
                    _, (dev, gathers, phases) = harness(h, False, ws, prof=True)
                    it[0] += 1
                    new = sum(lens) - (n * REPLAY if ws else 0)
                    row[kind] = {**t, "device": dev, "gathers": gathers, "new": new, "phases": phases}
                    pre = f"ladder_{path}_{kind}"
                    record(f"{pre}_wall_ms_p{h}", t["wall"])
                    record(f"{pre}_wall_ms_runs_p{h}", t["runs"])
                    record(f"{pre}_wall_ms_spread_p{h}", t["spread"])
                    record(f"{pre}_wall_settled_p{h}", t["settled"])
                    record(f"{pre}_device_ms_p{h}", round(dev, 2))
                    record(f"{pre}_tok_s_p{h}", round(new / (t["wall"] / 1e3), 1))
                    for ph, ms in phases.items():
                        record(f"{pre}_device_ms_{ph}_p{h}", round(ms, 2))
                    print(
                        f"LADDER {path} p{h} {kind} (synced, diagnostic): wall {t['wall']} ms (runs {t['runs']}, "
                        f"spread {t['spread']}, warm-up {t['warm_runs']}), device {dev:.2f} ms, "
                        f"{new / (t['wall'] / 1e3):.0f} new tok/s, {gathers} history gathers traced in the timed "
                        "chunk; phases (sections' slowest chip) "
                        + ", ".join(f"{k} {v:.2f}" for k, v in sorted(phases.items(), key=lambda x: -x[1])),
                        flush=True,
                    )
                row["b2b"] = b2b = packed_b2b(runtime, kv, mesh, chunk, h, lens, top, it)
                pre = f"ladder_{path}_b2b"
                record(f"{pre}_wall_ms_p{h}", b2b["wall"])
                record(f"{pre}_wall_ms_runs_p{h}", b2b["runs"])
                record(f"{pre}_wall_ms_spread_p{h}", b2b["spread"])
                record(f"{pre}_warm_runs_p{h}", b2b["warm_runs"])
                record(f"{pre}_new_programs_p{h}", b2b["new_programs"])
                record(f"{pre}_chunks", b2b["chunks"])
                record(f"{pre}_first_start_p{h}", b2b["base"])
                record(f"{pre}_tok_s_p{h}", round(sum(lens) / (b2b["wall"] / 1e3), 1))
                record_b2b_stats(record, pre, f"_p{h}", b2b)
                print(
                    f"LADDER {path} p{h} back to back ({b2b['chunks']} chunks from {b2b['base']}, serving entry, the "
                    f"runner's {b2b['meta_bytes']} B metadata read before each): {b2b['wall']} ms a chunk (q25 {b2b['q25']}, stall rate {b2b['stall_rate']}; "
                    f"runs {b2b['runs']}, spread {b2b['spread']}, warm-up "
                    f"{b2b['warm_runs']}, timed runs built {b2b['new_programs']} programs), "
                    f"{sum(lens) / (b2b['wall'] / 1e3):.0f} new tok/s",
                    flush=True,
                )
                # steady = back to back only (RB.1): the device ms / phases / gathers of one profiled synced chunk
                harness(h, True, False)
                _, (dev, gathers, phases) = harness(h, False, False, prof=True)
                it[0] += 1
                row["steady"] = st = {
                    "wall": b2b["wall"],
                    "runs": b2b["runs"],
                    "spread": b2b["spread"],
                    "warm_runs": b2b["warm_runs"],
                    "device": dev,
                    "gathers": gathers,
                    "new": sum(lens),
                    "phases": phases,
                    "source": "back to back",
                }
                pre = f"ladder_{path}_steady"
                record(f"{pre}_wall_ms_p{h}", st["wall"], source="back to back")
                record(f"{pre}_wall_ms_runs_p{h}", st["runs"], source="back to back")
                record(f"{pre}_wall_ms_spread_p{h}", st["spread"], source="back to back")
                record(f"{pre}_device_ms_p{h}", round(dev, 2))
                record(f"{pre}_tok_s_p{h}", round(st["new"] / (st["wall"] / 1e3), 1), source="back to back")
                record_b2b_stats(record, pre, f"_p{h}", b2b, source="back to back")
                for ph, ms in phases.items():
                    record(f"{pre}_device_ms_{ph}_p{h}", round(ms, 2))
                print(
                    f"LADDER {path} p{h} steady: profiled synced chunk device {dev:.2f} ms, {gathers} history gathers "
                    "traced; phases (sections' slowest chip) "
                    + ", ".join(f"{k} {v:.2f}" for k, v in sorted(phases.items(), key=lambda x: -x[1])),
                    flush=True,
                )
                row["resumed_b2b"] = rb = packed_resumed_b2b(runtime, kv, mesh, chunk, h, lens, top, it, b2b["wall"])
                pre = f"ladder_{path}_resumed_b2b"
                record(f"{pre}_wall_ms_p{h}", rb["wall"], steady_b2b=rb["steady_wall"], pair=rb["pair"])
                record(f"{pre}_tok_s_p{h}", rb["tok_s"], new=rb["new"])
                record(f"{pre}_pair_wall_ms_p{h}", rb["pair"])
                record(f"{pre}_pair_wall_ms_runs_p{h}", rb["pair_runs"])
                record(f"{pre}_pair_wall_ms_spread_p{h}", rb["spread"])
                record(f"{pre}_warm_runs_p{h}", rb["warm_runs"])
                record(f"{pre}_new_programs_p{h}", rb["new_programs"])
                record(f"{pre}_rounds", rb["rounds"])
                record(f"{pre}_first_start_p{h}", rb["base"])
                record_resumed_stats(record, pre, f"_p{h}", rb)
                print(
                    f"LADDER {path} p{h} resumed back to back ({rb['rounds']} rounds [steady of the other set, resumed]"
                    f" from {rb['base']} (- 64 x run mod {rb['bases']}), then {rb['rounds']} rounds of steady chunks "
                    f"timed apart, serving entry, the runner's metadata read before each): {rb['pair']} ms a round (q25 {rb['pair_q25']}, "
                    f"stall rate {rb['stall_rate']}; runs {rb['pair_runs']}, spread {rb['spread']}, warm-up "
                    f"{rb['warm_runs']}, timed runs built {rb['new_programs']} programs); in-run steady "
                    f"{rb['steady_inrun']} ms a chunk (stall rate {rb['steady_inrun_stall_rate']}); resumed share "
                    f"{rb['wall']} ms (median of per-run differences, q25 {rb['q25']}; runs {rb['runs']}; steady b2b "
                    f"{rb['steady_wall']}), {rb['tok_s']:.0f} new tok/s; synced resumed {row['resumed']['wall']} ms",
                    flush=True,
                )
                record(f"ladder_{path}_tok_s_p{h}", round(st["new"] / (st["wall"] / 1e3), 1))
                record(f"ladder_{path}_device_ms_p{h}", round(st["device"], 2))
                record(f"ladder_{path}_host_exposed_ms_p{h}", round(st["wall"] - st["device"], 1))
                record(f"ladder_{path}_gathers_p{h}", st["gathers"])
                if dram is not None:  # PK8.1: the allocator's DRAM a chip at this rung (every segment's slot held)
                    harness(h, True, False)
                    row["dram"] = dram(path, h, n, lambda on_layer: harness(h, False, False, on_layer=on_layer))
                    it[0] += 1
                if acks is not None:

                    def one_serving():
                        serving(h, True, False)
                        w = serving(h, False, False)
                        it[0] += 1
                        return round(w, 1)

                    sv = time_kind(mesh, one_serving, runs=SERVING_RUNS)
                    row["serving"] = sv
                    record(f"ladder_{path}_serving_wall_ms_p{h}", sv["wall"])
                    record(f"ladder_{path}_serving_wall_ms_runs_p{h}", sv["runs"])
                    record(f"ladder_{path}_serving_extra_ms_p{h}", round(sv["wall"] - st["wall"], 1))
                    record(f"ladder_{path}_serving_acks_per_chunk", len(layers) * n)
                    print(
                        f"LADDER {path} p{h} serving entry (prefill_packed + D2H ack a layer and segment): wall "
                        f"{sv['wall']} ms (runs {sv['runs']}), {sv['wall'] - st['wall']:+.1f} ms over the harness",
                        flush=True,
                    )
                    if split and h == SPLIT_POS:
                        row["split"] = packed_split(runtime, kv, mesh, layers, harness, serving, h, it)
                        record(f"ladder_{path}_host_split_p{h}", row["split"])
                        print_split(path, h, row["split"])
                record(f"fits_{path}_p{h}", 1)
                rows.append((h, row, None))
            except RuntimeError as e:
                why = alloc_failure(e)
                if why is None:  # (a hang or any other error fails the test, FIX.36)
                    raise
                record(f"fits_{path}_p{h}", 0, reason=why[:300])
                print(f"LADDER {path} p{h} DOES NOT FIT: {why[:300]}", flush=True)
                rows.append((h, None, why[:300]))
    finally:
        if acks is not None:
            err = acks.close()
            if err:
                record(f"ladder_{path}_serving_error", err)
                print(f"LADDER {path}: D2H ack service: {err}", flush=True)
    return rows


def packed_b2b(runtime, kv, mesh, chunk, h: int, lens, top: int, it) -> dict:
    """BB.1 / LS.1: the packed steady chunks back to back at history ``h`` (module docstring): ``chunk(h, prev, ws,
    back)`` the ladder's chunk maker (``back[k]`` < 0 moves segment k forward). Each timed run: the previous chunk
    through the serving entry (synced), then N chunks (segment k of chunk j at base + j x lens[k]) through
    prefill_packed (acks off), each behind the runner's blocking metadata read (LS.1, ``MetaRead``), no other sync, one
    at the end; wall / N."""
    import ttnn

    model = runtime.model
    n, nseg = b2b_n(), len(lens)
    base = b2b_base(h, max(lens), n, top)

    meta = MetaRead(mesh, nseg)

    def one_run():
        desc, ids, _ = chunk(base, True, False)
        inp = runtime.make_packed_input(desc, ids)
        try:
            runtime.prefill_packed(inp, kv, desc, acks=False)  # the real previous chunk, untimed
            model.sync()
        finally:
            ttnn.deallocate(inp)
        work = []
        try:
            for j in range(n):
                it[0] += 1  # (every chunk its own lane order, as the synced runs)
                desc, ids, _ = chunk(base, False, False, [-j * lens[k] for k in range(nseg)])
                assert sorted(len(x) for x in ids) == sorted(lens), "the text is too short for the back-to-back chunks"
                work.append((runtime.make_packed_input(desc, ids), desc))  # (the engine's H2D: before the clock)
            model.sync()
            t0 = time.time()
            for inp, desc in work:
                meta()  # LS.1: the runner's blocking metadata read before every forward
                runtime.prefill_packed(inp, kv, desc, acks=False)
            model.sync()
            return round((time.time() - t0) * 1e3 / n, 1)
        finally:
            for inp, _ in work:
                ttnn.deallocate(inp)

    try:
        t = time_b2b(mesh, one_run)
    finally:
        meta.close()
    return {**t, "chunks": n, "base": base, "new": sum(lens), "meta_bytes": meta.nbytes}


def packed_resumed_b2b(runtime, kv, mesh, chunk, h: int, lens, top: int, it, steady_wall: float) -> dict:
    """RB.1: the packed resumed chunk back to back at history ``h`` (module docstring): ``chunk(h, prev, ws, back,
    group)`` the ladder's chunk maker (group 1: the other requests' slots). Each timed run: set 0's previous chunk
    through the serving entry (synced), then N rounds [steady chunk of set j % 2, resumed chunk of set 1 - j % 2]
    through prefill_packed (acks off), each behind the runner's blocking metadata read (LS.1, ``MetaRead``), no other
    sync, one at the end; pair = wall / N. MS.1: then, timed apart in
    the same run, N more rounds continuing both chains (round N + j: both sets' steady chunks, the same set order),
    steady = wall / 2N; the resumed share = the median over runs of pair - that run's steady (``resumed_share``).
    ``steady_wall`` (the rung's back-to-back steady wall) is kept for reference."""
    import ttnn

    model = runtime.model
    n, nseg = b2b_n(), len(lens)
    base0 = b2b_base(h, max(lens), 2 * n, top)  # (MS.1: 2N chunks a chain: the resumed rounds, then the steady ones)
    nb = rb_bases(base0, max(lens))
    run = [0]
    meta = MetaRead(mesh, nseg)

    def one_run():
        base = base0 - 64 * (run[0] % nb)  # (every timed run at new positions)
        run[0] += 1
        desc, ids, _ = chunk(base, True, False)
        inp = runtime.make_packed_input(desc, ids)
        try:
            runtime.prefill_packed(inp, kv, desc, acks=False)  # set 0's real previous chunk, untimed
            model.sync()
        finally:
            ttnn.deallocate(inp)
        work = []
        try:
            for j in range(2 * n):  # rounds [0, n): steady + resumed (timed: pair); [n, 2n): steady + steady (timed)
                back = [-j * lens[k] for k in range(nseg)]
                for group, ws in ((j % 2, False), (1 - j % 2, j < n)):  # the other set's steady, then the resumed
                    it[0] += 1  # (every chunk its own lane order)
                    desc, ids, _ = chunk(base, False, ws, back, group)
                    work.append((runtime.make_packed_input(desc, ids), desc))  # (the engine's H2D: before the clock)
            walls = []
            for part in (work[: 2 * n], work[2 * n :]):
                model.sync()
                t0 = time.time()
                for inp, desc in part:
                    meta()  # LS.1: the runner's blocking metadata read before every forward
                    runtime.prefill_packed(inp, kv, desc, acks=False)
                model.sync()
                walls.append((time.time() - t0) * 1e3)
            return round(walls[0] / n, 1), round(walls[1] / (2 * n), 1)
        finally:
            for inp, _ in work:
                ttnn.deallocate(inp)

    try:
        t = time_b2b(mesh, one_run)
    finally:
        meta.close()
    return {**resumed_share(t, steady_wall, sum(lens) - nseg * REPLAY), "rounds": n, "base": base0, "bases": nb}


SPLIT_RUNS = 7  # the host split: chunks measured (median per item), after the walls' warm-up


def _packed_split_wraps(hs: HostSplit, runtime, model, harness_side: bool) -> None:
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device

    hs.wrap(ttnn, "from_device", "ids readback (from_device / to_torch, mesh column 0's SP rows)")
    hs.wrap(ttnn, "to_torch", "ids readback (from_device / to_torch, mesh column 0's SP rows)")
    if harness_side:
        hs.wrap(packed_device, "ids_from_input", "ids un-shuffle (engine rows -> model rows, host)")
    else:
        hs.wrap(runtime, "_host_ids_packed", "ids un-shuffle (engine rows -> model rows, host)", instance=True)
    hs.wrap(model, "begin_packed", "begin_packed (per segment note_tokens + begin_chunk fields, engram jobs)", True)
    hs.wrap(packed_device, "glued_dev_ids", "glued_dev_ids (embedding ids reordered on the device: enqueue)")
    hs.wrap(model, "embed", "embed (enqueue)", True)
    hs.wrap(model, "layer", "layers 0-20 (host enqueue, engram waits included)", True)
    hs.wrap(model, "end_packed", "end_packed", True)
    if not harness_side:
        hs.wrap(ttnn.experimental.deepseek_prefill, "outbound_socket_service_sync", "D2H ack ops (enqueue)")


def packed_split(runtime, kv, mesh, layers, harness, serving, h: int, it) -> dict:
    """The serving entry's host work item by item for one packed path at history ``h`` vs the harness's same chunk:
    SPLIT_RUNS chunks a side (each after its real previous chunk), the median of every item. The device tail (the
    sync after the last enqueue) is measured; the rest of the wall (host Python between the wrapped calls: the
    adapter's asserts, descriptor routing, slot-state lookups, ack bookkeeping) is REST. Sides: harness, serving (D2H
    ack), serving_noack, and harness_freshpos / serving_freshpos (every chunk at histories not run before: the
    fresh-traffic host cost, the same slots)."""
    model = runtime.model
    out = {}
    for side in ("harness", "serving", "serving_noack", "harness_freshpos", "serving_freshpos"):
        hs = HostSplit()
        walls = []
        try:
            _packed_split_wraps(hs, runtime, model, side.startswith("harness"))
            for j in range(SPLIT_RUNS):
                # (_freshpos: every chunk at new histories, h - 64 (j n + k + 1) for segment k: no position repeats)
                sh = None if not side.endswith("freshpos") else [64 * (j * 8 + k + 1) for k in range(8)]
                if side.startswith("harness"):
                    harness(h, True, False, back=sh)
                    walls.append(harness(h, False, False, hs=hs, back=sh)[0])
                else:
                    ack = side != "serving_noack"
                    serving(h, True, False, ack=ack, back=sh)
                    walls.append(serving(h, False, False, hs, ack=ack, back=sh))
                it[0] += 1
        finally:
            hs.restore()
        out[side] = {
            "wall": sorted(walls)[len(walls) // 2],
            "walls": [round(w, 2) for w in walls],
            "items": hs.items(),
            "calls": dict(hs.calls),
            "engram": _engram_ms(model),
        }
    return out


def _engram_ms(model) -> dict:
    """The last chunk's engram jobs (worker threads): {"job": host ms summed over layers, "wait": the main thread's
    exposed wait summed (inside the layer calls)}. HS.3: the C++ chain's times (key "ids") hold non-numeric entries
    (chain_t: steady-clock stamps, a tuple), which are skipped; "ids" may be the same dict as the layer job that waited
    for it, which is counted once. "layers": the engram layers (the "ids" entry is not one)."""
    t = getattr(model, "engram_times", {}) or {}
    seen, dicts = set(), []
    for v in t.values():
        if isinstance(v, dict) and id(v) not in seen:
            seen.add(id(v))
            dicts.append(v)

    def num(x) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    job = sum(float(x) for v in dicts for k, x in v.items() if k != "wait" and num(x))
    wait = sum(float(v["wait"]) for v in dicts if num(v.get("wait")))
    return {"job": round(job, 2), "wait": round(wait, 2), "layers": sum(1 for k in t if k != "ids")}


def print_split(path: str, h: int, sp: dict) -> None:
    for side, v in sp.items():
        items = ", ".join(f"{k} {ms:.2f}" for k, ms in sorted(v["items"].items(), key=lambda x: -x[1]))
        print(
            f"SPLIT {path} p{h} {side}: wall {v['wall']:.2f} ms (runs {v['walls']}); {items}; calls a chunk "
            f"{v['calls']}; engram {v['engram']}",
            flush=True,
        )


def ladder_table(path: str, title: str, rows: list) -> str:
    """The path's ladder table (markdown): the metric ladder_<path>_table (and printed)."""
    head = [
        "history",
        "steady wall ms a chunk, back to back (spread)",
        "steady new tok/s",
        "resumed wall ms a chunk, back to back (round: steady + resumed, spread)",
        "resumed new tok/s, back to back",
        "resumed synced wall ms (diagnostic)",
        "steady device ms",
        "exposed host ms",
        "serving wall ms (prefill entry + D2H ack)",
        "gathers traced",
        "DRAM a chip GiB: peak measured / serving model / free (PK8.1)",
    ]
    lines = [f"# Ladder {path}: {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for h, r, why in rows:
        if r is None:
            lines.append(f"| {h} | does not fit / not run: {why} |" + " |" * (len(head) - 2))
            continue
        st, rs, sv = r["steady"], r["resumed"], r.get("serving")
        sw = "-" if sv is None else f"{sv['wall']:.1f}"
        d = r.get("dram")
        dr = "-" if d is None else f"{d['peak_gib']} / {d['serving_gib']} / {d['free_gib']}"
        rb = r.get("resumed_b2b")
        rw = "-" if rb is None else f"{rb['wall']:.1f} ({rb['pair']:.1f}, {rb['spread']:.1f})"
        rt = "-" if rb is None else f"{rb['tok_s']:.0f}"
        lines.append(
            f"| {h} | {st['wall']:.1f} ({st['spread']:.1f}) | {st['new'] / (st['wall'] / 1e3):.0f} | {rw} | {rt} | "
            f"{rs['wall']:.1f} | "
            f"{st['device']:.1f} | {st['wall'] - st['device']:.1f} | {sw} | {st['gathers']} | {dr} |"
        )
    table = "\n".join(lines)
    record(f"ladder_{path}_table", table)  # (the metric only: the owner's report is written from the metrics)
    print("\n" + table, flush=True)
    return table
