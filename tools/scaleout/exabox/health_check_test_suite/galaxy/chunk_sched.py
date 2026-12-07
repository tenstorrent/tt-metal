#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""chunk_sched.py: the chunk scheduler, quiet gate and rows parser of the
chunked sustained stage (chunk_load.py). Standard library only, so it is unit-tested without a device
(tests/test_chunk_sched.py).

Schedule (the one place it is kept): RAMP_MIN, load chunks of 1, 2, 3, 4 and 15 min (25 min), each followed by its
chunk-end verify (readback) and QUIET_S s of forced quiet: the device is synchronized, nothing is enqueued, no data
moves. Override for tests and short runs: FLEET_CHUNK_MIN="1,2,3" (minutes, decimals allowed), FLEET_GAP_S (s).
Every chip restarts at once after a quiet (one process drives the whole mesh), so each restart is a whole-galaxy di/dt
step. Every window's epochs go to rows.jsonl (k counts chunks from 0; lines for people say chunk k+1 of N):
  {"event": "start", "k": K, "start": E, "chunk_s": S}                    written as chunk K starts
  {"event": "chunk", "k": K, "start": E, "end": E, "chunk_s": S, "launches": N, "blocks": B, "util": {...}}
  {"event": "verify", "k": K, "start": E, "end": E, "chips": {...}}       chunk-end per-chip numeric readback
  {"event": "quiet", "k": K, "start": E, "end": E}                       K = the chunk it follows (-1: a lead quiet)
  {"event": "preramp", "k": -1, "start": E, "pre_s": S, "warm_s": W}      the pre-ramp starts
  {"event": "preramp_end", "k": -1, "start": E, "end": E, "measured": [E, E], "launches": N}
Pre-ramp: with pre_s, full load runs right before chunk 1 and is not counted in the
chunks: pre_s s of load, then warm_s s more; chunk 1 follows with no sync and no quiet, so it starts at full power. Its launches are chunk 1's (step(0, i)): chunk 1's verify reads their counters too.

  chunk_sched.py report <rows.jsonl>               the stage's lines (CHUNK, LOAD, QUIET, NUMERIC FAIL/PASS)
  chunk_sched.py sched                             "<chunks> <load s> <quiet s> <chunk minutes, comma-separated>"
"""
import json
import math
import os
import re
import sys

# the sibling programs, also when run or imported through a link
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
import time

RAMP_MIN = (1, 2, 3, 4, 15)  # quiets after 1 min of load, then 2, 3, 4, 15 (25 min of load)
QUIET_S = 10.0  # everything forced quiet for 10 s after each chunk

BUS_TO_TRAY = {0x00: 1, 0x40: 2, 0xC0: 3, 0x80: 4}  # PCI bus & 0xF0 -> tray 1-4 (BMC name UBB<tray-1>)


def tray_of(bdf):
    """Tray 1-4 of a BDF ('c4:00.0' or '0000:c4:00.0') from bus & 0xF0; None if it has no bus
    byte."""
    try:
        return BUS_TO_TRAY.get(int(str(bdf).split(":")[-2], 16) & 0xF0)
    except (IndexError, ValueError):
        return None


def short(bdf):
    return bdf[5:] if bdf and bdf.count(":") == 2 else (bdf or "?")


def schedule(env=None):
    """([chunk seconds], quiet seconds): the ramp, or FLEET_CHUNK_MIN / FLEET_GAP_S from env."""
    env = os.environ if env is None else env
    raw = (env.get("FLEET_CHUNK_MIN") or "").replace(" ", ",")
    mins = [float(x) for x in raw.split(",") if x] if raw.strip(",") else list(RAMP_MIN)
    gap = float(env.get("FLEET_GAP_S") or QUIET_S)
    chunks = [m * 60.0 for m in mins]
    plan(chunks, gap)
    return chunks, gap


def mins(seconds):
    return f"{seconds / 60:g}"


def plan(chunks_s, gap_s, lead_s=0.0):
    """The nominal timeline from t=0: [(kind, k, start, end)]: an optional lead quiet (k -1), then each chunk k and the
    quiet k after it."""
    if not chunks_s or any(c <= 0 for c in chunks_s) or gap_s < 0 or lead_s < 0:
        raise ValueError(f"bad schedule: chunks {list(chunks_s)} s, gap {gap_s} s, lead {lead_s} s")
    out, t = [], 0.0
    if lead_s:
        out.append(("quiet", -1, t, t + lead_s))
        t += lead_s
    for k, c in enumerate(chunks_s):
        out.append(("chunk", k, t, t + c))
        t += c
        if gap_s:
            out.append(("quiet", k, t, t + gap_s))
            t += gap_s
    return out


class QuietViolation(RuntimeError):
    pass


class Gate:
    """Load parts call enqueue() before they put work on the device; inside a quiet window that raises."""

    def __init__(self):
        self.quiet = False

    def enqueue(self, what=""):
        if self.quiet:
            raise QuietViolation(f"enqueue during a quiet window: {what}")


def hold_quiet(gate, sync, seconds, clock=time.time, sleep=time.sleep, qc=None, label="quiet"):
    """Drain the device (sync), then keep the gate shut for `seconds` measured from the drain's end, or with qc (a
    quiet_clock.QuietClock) from the moment every chip reads <= 800 MHz (its settle(), capped at 5 min;
    qc.log[-1] is that record). Returns (start, end) epochs of the idle window."""
    sync()
    gate.quiet = True
    try:
        if qc is not None:
            qc.settle(label)
        start = clock()
        end = start + seconds
        while True:
            left = end - clock()
            if left <= 0:
                break
            sleep(min(left, 0.5))
        return start, clock()
    finally:
        gate.quiet = False


def quiet_row(qc):
    """The clock check's fields for a quiet row: seconds to idle clock and the chips that never got there."""
    if qc is None or not qc.log:
        return {}
    r = qc.log[-1]
    return dict(settle_s=r["settle_s"], never=r["never"], cap_s=r["cap_s"])


class FastPoll:
    """A short fast window at each chunk start, so the PEAK line sees the first bursts' spikes that the 5 s
    C8 sample misses. A thread reads every chip's hwmon power1_input and curr1_input from sysfs every `every` s for `window_s` s
    and appends "<epoch> <bdf> - <uW> <MHz> <mA> - <mA max>" rows (c8_telemetry.txt's format). Read-only: no device open, no
    write, no sync or readback in the burst; never a power limit. A power1_input or curr1_input over UNREAD (all ones
    while the ARC is not ready, 4294967296) is unreadable: written as "-", counted per BDF in unread."""

    UNREAD = 1e9  # uW or mA: over it a read is unreadable, never a chip's power or current

    def __init__(self, out, sysroot="/sys", window_s=4.0, every=0.1, clock=time.time, sleep=time.sleep):
        self.out, self.root, self.window_s, self.every, self.clock, self.sleep = (
            out,
            sysroot,
            window_s,
            every,
            clock,
            sleep,
        )
        self.threads = []
        self.samples = 0
        self.unread = {}

    def chips(self):
        import glob

        r = []
        for d in sorted(glob.glob(os.path.join(self.root, "class/tenstorrent/tenstorrent!*"))):
            h = sorted(glob.glob(os.path.join(d, "device/hwmon/hwmon*")))
            if h:
                r.append((os.path.basename(os.path.realpath(os.path.join(d, "device"))), h[0], d))
        return r

    @staticmethod
    def _rd(path):
        try:
            with open(path) as f:
                return f.read().strip() or "-"
        except OSError:
            return "-"

    def _ok(self, v):
        """v, or None when it is unreadable"""
        try:
            return v if float(v) <= self.UNREAD else None
        except ValueError:
            return v

    def unread_lines(self):
        return [f"telemetry: {n} unreadable samples on {b}" for b, n in sorted(self.unread.items())]

    def poll(self, start):
        cs = self.chips()
        end = start + self.window_s
        with open(self.out, "a") as f:
            while self.clock() < end:
                t0 = self.clock()
                for b, h, d in cs:
                    p, a = self._ok(self._rd(h + "/power1_input")), self._ok(self._rd(h + "/curr1_input"))
                    if p is None or a is None:
                        self.unread[b] = self.unread.get(b, 0) + 1
                    f.write(
                        f"{t0:.3f} {b} - {p or '-'} {self._rd(d + '/tt_aiclk')} {a or '-'} - "
                        f"{self._rd(h + '/curr1_max')}\n"
                    )
                    self.samples += 1
                f.flush()
                self.sleep(max(0.0, self.every - (self.clock() - t0)))

    def start(self, k, start):
        import threading

        t = threading.Thread(target=self.poll, args=(start,), daemon=True)
        t.start()
        self.threads.append(t)

    def join(self):
        for t in self.threads:
            t.join(self.window_s + 2)


class HangStop(Exception):
    def __init__(self, k, chips):
        self.k, self.chips = k, chips
        super().__init__(
            "device timeout in chunk %d verify: %s"
            % (k, ", ".join("%s (tray %s)" % (c.get("pci"), c.get("tray")) for c in chips))
        )


def timeout_chips(chips):
    """Chips of a verify row whose errors carry a device timeout."""
    return [c for c in chips.values() if re.search(r"timeout|timed out", c.get("error") or "", re.I)]


def run(
    chunks_s,
    gap_s,
    step,
    sync,
    verify,
    row,
    beat=lambda s: None,
    lead_s=0.0,
    clock=time.time,
    sleep=time.sleep,
    gate=None,
    util=lambda k, launches, blocks, secs: {},
    stop=lambda: False,
    extra=None,
    qc=None,
    pre_s=0.0,
    warm_s=0.0,
    pre_done=None,
    after=None,
    fast=None,
    hang_stop=False,
):
    """Drive the schedule: each chunk k of chunks_s[k] s of load, its chunk-end verify, then gap_s s of quiet. step(k, i)
    runs one launch (chunk_load.py: enqueued, bounded run-ahead, no wait) and returns its block count; verify(k) does the chunk-end readback and returns its
    per-chip dict; row(**kw) writes a row; extra(k), if given, is the chunk row's "load" (chunk_load.py: heavy op,
    run-ahead, checks, fallbacks). qc, if given (quiet_clock.QuietClock): each quiet counts from every chip
    at <= 800 MHz, and each chunk after a quiet starts with every chip asked for its busy clock, its clocks in the start
    row. pre_s: the pre-ramp before chunk 1 (module doc); pre_done(start, end)'s dict goes in its end row as
    "topup". after(k), if given, runs after chunk k's verify row and before its quiet, never inside a burst (for
    chunk_load.py's G3 readback). fast, if given (FastPoll), starts its window with each chunk's start row. Returns launches done.
    """
    gate = gate or Gate()
    i = 1
    if lead_s:
        beat(f"done {i - 1} quiet -1")
        s, e = hold_quiet(gate, sync, lead_s, clock, sleep, qc, "sustained lead quiet")
        row(event="quiet", k=-1, start=round(s, 3), end=round(e, 3), lead=True, **quiet_row(qc))
    quieted = bool(lead_s)
    if pre_s > 0:  # full load before chunk 1, not counted in its chunk_s; no sync and no quiet after it
        p0 = clock()
        p1 = None
        n = 0
        top = None
        row(event="preramp", k=-1, start=round(p0, 3), pre_s=pre_s, warm_s=warm_s)
        for lap, secs in enumerate((pre_s, warm_s)):
            if lap:
                p1 = clock()
                top = pre_done(p0, p1) if pre_done else None
            end = clock() + secs
            while clock() < end and not stop():
                beat(f"launch {i}")
                step(0, i)
                beat(f"done {i}")
                i += 1
                n += 1
        row(
            event="preramp_end",
            k=-1,
            start=round(p0, 3),
            end=round(clock(), 3),
            measured=[round(p0, 3), round(p1 if p1 is not None else clock(), 3)],
            launches=n,
            **({"topup": top} if top is not None else {}),
        )
        quieted = False
    for k, chunk_s in enumerate(chunks_s):
        aic = {"aiclk": qc.busy(f"chunk {k + 1}")} if qc is not None and quieted else {}
        start = clock()
        end = start + chunk_s
        n = blocks = 0
        row(event="start", k=k, start=round(start, 3), chunk_s=chunk_s, n=len(chunks_s), **aic)
        if fast is not None:
            fast.start(k, start)
        while clock() < end and not stop():
            beat(f"launch {i}")
            blocks += step(k, i)
            beat(f"done {i}")
            i += 1
            n += 1
        sync()
        t_end = clock()
        row(
            event="chunk",
            k=k,
            start=round(start, 3),
            end=round(t_end, 3),
            chunk_s=chunk_s,
            launches=n,
            blocks=blocks,
            util=util(k, n, blocks, t_end - start),
            **({"load": extra(k)} if extra else {}),
        )
        beat(f"verify {k}")
        v0 = clock()
        chips = verify(k)
        row(event="verify", k=k, start=round(v0, 3), end=round(clock(), 3), chips=chips)
        if hang_stop and timeout_chips(chips):  # a device timeout ends the run at once (never in --hold)
            raise HangStop(k, timeout_chips(chips))
        if after is not None:
            after(k)
        beat(f"done {i - 1}")
        if stop():
            break
        if gap_s:
            beat(f"done {i - 1} quiet {k}")
            s, e = hold_quiet(gate, sync, gap_s, clock, sleep, qc, f"sustained quiet after chunk {k + 1}")
            row(event="quiet", k=k, start=round(s, 3), end=round(e, 3), **quiet_row(qc))
            quieted = True
    return i - 1


def load(path):
    rows = []
    if not os.path.isfile(path):  # a hang before chunk 1 wrote no rows
        return rows
    with open(path, errors="replace") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


CCL_PARTS = {"h3", "h3-ref"}  # chunk_load parts whose output mixes every chip's data (h3-ref: its launch-0 reference)


BF16_COUNTER_MAX = 256


def mismatch_count(x, launches):
    """A chip's chunk-end counter max (launches whose output differed from the reference) as (count, saturated).
    A non-finite or out-of-range counter (inf, NaN, 2^127, below 0: seen on one chip in testing) is that chip
    mismatched with its count saturated at its launches; int() of inf raised and failed all 32 chips."""
    x = float(x)
    # a bf16 counter stops at 256 (+1 no longer changes it): 256 with more launches after it is saturated, not exact and holds integers only: above 256 or a fraction is corrupt
    if (
        not math.isfinite(x)
        or x < 0
        or x > launches
        or x > BF16_COUNTER_MAX
        or x != int(x)
        or (x == BF16_COUNTER_MAX and launches > x)
    ):
        return max(int(launches), 1), True
    return int(x), False


FIRST_BAD_PROBE_S = 30.0  # the heavy counters are read at most this often, in a burst gap


class FirstBad:
    """When each chip's first wrong heavy output happened, not only that its chunk-end verify mismatched.
    chunk_load.py reads the on-device heavy counters at a burst gap, when the device is already
    synchronized and idle, at most every every_s s. The chunk has a fixed length in seconds, so no seconds are added.
    The first read that shows a chip's counter above 0 bounds that chip's first wrong output between the read
    before it and this one. A chip first seen at the chunk-end verify is bounded by the last read and the verify.
    Each record: s0/s1 s after the chunk start, launches l0/l1, t the epoch of the read that saw it, seen 'probe' or
    'verify', op (the --heavy op, when there are several)."""

    def __init__(self, every_s=FIRST_BAD_PROBE_S, clock=time.time):
        self.every_s, self.clock = every_s, clock
        self.k = None
        self.t0 = self.last_t = 0.0
        self.last_l = 0
        self.found, self.n, self.spent, self.error = {}, 0, 0.0, None

    def start(self, k, t):
        """Chunk k's first launch at epoch t: its own reads and records."""
        self.k, self.t0, self.last_t, self.last_l, self.found = k, t, t, 0, {}

    def due(self, now):
        return self.k is not None and self.error is None and self.every_s > 0 and now - self.last_t >= self.every_s

    def _rec(self, now, launches, seen, op=None):
        r = dict(
            s0=round(self.last_t - self.t0, 1),
            s1=round(now - self.t0, 1),
            l0=self.last_l,
            l1=int(launches),
            t=round(now, 3),
            seen=seen,
        )
        if op:
            r["op"] = op
        return r

    def saw(self, now, launches, bad, spent=0.0):
        """One read at epoch now after launches launches: bad = {chip id: op or None} with a counter above 0.
        Returns the chip ids first seen by this read."""
        new = [i for i in bad if i not in self.found]
        for i in new:
            self.found[i] = self._rec(now, launches, "probe", bad[i])
        self.last_t, self.last_l = now, int(launches)
        self.n += 1
        self.spent += spent
        return new

    def fail(self, err):
        """A read that raised: no more reads (the chunk-end verify still bounds every chip)."""
        self.error = err

    def at_verify(self, k, now, launches, bad_ids):
        """Chunk k's verify at epoch now: {chip id: record} for each mismatching chip; a chip no read saw gets the
        window from the last read to the verify. {} when chunk k never started here."""
        if self.k != k:
            return {}
        out = {i: self.found.get(i) or self._rec(now, launches, "verify") for i in bad_ids}
        self.k = None
        return out

    def desc(self):
        return (
            f"heavy counters read every {self.every_s:g} s in burst gaps for the first wrong output: {self.n} reads, "
            f"{self.spent:.2f} s" + (f", reads off: {self.error}" if self.error else "")
        )


def first_bad_text(c):
    """', first wrong output 30-60 s (0.5-1.0 min) into chunk 1 (launches 41-82, read 12:34:56)' for a chip's numeric()
    entry with a first_bad record, '' without one."""
    f = c.get("first_bad")
    if not f:
        return ""
    return (
        f", first wrong output {f['s0']:.0f}-{f['s1']:.0f} s ({f['s0'] / 60:.1f}-{f['s1'] / 60:.1f} min) into chunk "
        f"{f.get('k', 0) + 1} (launches {f['l0']}-{f['l1']}"
        + (f", {f['op']}" if f.get("op") else "")
        + (", chunk-end read" if f.get("seen") == "verify" else ", read")
        + f" {hms(f['t'])})"
    )


def err_stats_torch(out, ref):
    """err_stats on two torch tensors of one shape, with torch ops (no per-element Python loop): same result."""
    import torch

    out, ref = out.float().flatten(), ref.float().flatten()
    bad = out != ref
    wrong = int(bad.sum())
    if not wrong:
        return 0.0, 0, False
    o, r = out[bad], ref[bad]
    fo, fr = torch.isfinite(o), torch.isfinite(r)
    if not bool(fo.all()) or not bool(fr.all()):
        return math.inf, wrong, not bool(fo.all())
    return float((o - r).abs().max()), wrong, False


POS_MAX = 8  # bound on the logged wrong-element positions per chip (rest only in the per-core counts)


def core_of(r, c, H, W, grid, eltwise=False):
    """The logical worker core that computes output element (r, c) of an H x W matmul output on a gx x gy core grid
    The output is 32x32 tiles, Mt = ceil(H/32) rows by Nt = ceil(W/32)
    columns; each core owns a block of pm = ceil(Mt/gy) tile rows by pn = ceil(Nt/gx) tile columns, x along columns and
    y along rows (minimal_matmul's and ttnn.matmul's per-core work split). Returns core [x, y], tile [row, col], the
    tile's place in its core's block, the element in its tile [row, col] (0-31), its 16x16 face [row, col] and the
    element in that face. Pure arithmetic; no DRAM bank: an output tile index says nothing about DRAM."""
    gx, gy = int(grid[0]), int(grid[1])
    mt, nt = -(-H // 32), -(-W // 32)
    pm, pn = -(-mt // gy), -(-nt // gx)
    tr, tc, er, ec = r // 32, c // 32, r % 32, c % 32
    x, y = tc // pn, tr // pm
    if eltwise:  # 8k_int32_eltwise: tiles split in order over the cores, row-major (x fastest), as
        # tt-metal's split_work_to_cores does for binary_ng (work_split.cpp): the first tiles % cores cores get
        # tiles // cores + 1 tiles, the rest tiles // cores. The op chain's typecast may split its own way.
        q, nbig = divmod(mt * nt, gx * gy)
        t, edge = tr * nt + tc, nbig * (q + 1)
        i = t // (q + 1) if t < edge else nbig + (t - edge) // q
        per = q + 1 if i < nbig else q
        first = i * (q + 1) if i < nbig else edge + (i - nbig) * q
        return dict(
            core=[i % gx, i // gx],
            tile=[tr, tc],
            block_tile=[t - first, 0],
            element=[er, ec],
            face=[er // 16, ec // 16],
            in_face=[er % 16, ec % 16],
            per_core=[per, 1],
            grid=[gx, gy],
        )
    return dict(
        core=[x, y],
        tile=[tr, tc],
        block_tile=[tr - y * pm, tc - x * pn],
        element=[er, ec],
        face=[er // 16, ec // 16],
        in_face=[er % 16, ec % 16],
        per_core=[pm, pn],
        grid=[gx, gy],
    )


HEAVY_COLS_MAX = 512  # ub0_repro.HEAVY_COLS: the 16k heavy matmul's full output width in tile columns


def cols_rotation(spec, default=HEAVY_COLS_MAX):
    """chunk_load.py --heavy-cols-rotate (FLEET_HEAVY_COLS_ROTATE, default '512,511'): the heavy
    matmul's output tile columns per mix chunk, a comma list of 1-512; None or '' = [default] (every chunk the same)."""
    if spec is None or not str(spec).strip():
        return [int(default)]
    out = []
    for x in str(spec).split(","):
        x = x.strip()
        if not x.isdigit() or not 1 <= int(x) <= HEAVY_COLS_MAX:
            raise ValueError(f"heavy_cols_rotate takes a comma list of 1-{HEAVY_COLS_MAX} tile columns (got '{spec}')")
        out.append(int(x))
    return out


def chunk_cols(rot, k):
    """Chunk k's (0-based) heavy tile columns: entry k mod n, so with 512,511 chunks 1 and 3 run 512, chunks 2 and 4 run
    511."""
    return rot[k % len(rot)]


BANK_TILES_MIN = (
    4  # a one-bank claim needs this many wrong tiles: 4 tiles spread at random land in one bank 0.2% of the time
)
BANK_CONC = 0.8  # one bank holding this share of the wrong tiles is the fault's bank


def one_bank(l):
    """A loc_summary() with per-bank counts (a tile-column count not a multiple of 8, the 511 shape: decoupled from the
    banks) -> (bank, wrong tiles there, wrong tiles) when one bank holds BANK_CONC of at least BANK_TILES_MIN wrong
    tiles, else None. A 512-column output has no per-bank count, so it never names a bank."""
    b = (l or {}).get("banks")
    tot = sum(b or [])
    if not b or tot < BANK_TILES_MIN:
        return None
    i = max(range(len(b)), key=lambda x: b[x])
    return (i, b[i], tot) if b[i] >= BANK_CONC * tot else None


def loc_summary(rows, cols, H, W, grid, eltwise=False):
    """Where wrong elements sit in an H x W matmul output computed on a gx x gy core grid (owning
    core as in core_of()). rows/cols: element indices of the mismatches. Returns {first, tiles, cores, positions, wrong,
    grid}: first = core_of() of the first wrong element plus its row and col, cores = [[x, y, n]] most hit first,
    elements = [[row, col, n]] in-tile positions most hit first, positions = the first POS_MAX wrong elements as
    [row, col, tile row, tile col, core x, core y, element row, element col], tile_cols = [[tile col, wrong tiles]] most
    hit first; only when the output's tile-column count Nt is not a multiple of 8 (the 511-column heavy shape)
    banks = wrong tiles per interleaved DRAM page bank, (tile row * Nt + tile col) mod 8: with Nt a multiple of 8 a tile
    column is one bank, so a bank count says nothing. Pure arithmetic on results already read.
    """
    rows, cols = list(rows), list(cols)
    if not rows:
        return None
    cores, elems, tiles, pos = {}, {}, set(), []
    for r, c in zip(rows, cols):
        o = core_of(r, c, H, W, grid, eltwise)
        tiles.add(tuple(o["tile"]))
        k, e = tuple(o["core"]), tuple(o["element"])
        cores[k] = cores.get(k, 0) + 1
        elems[e] = elems.get(e, 0) + 1
        if len(pos) < POS_MAX:
            pos.append([r, c] + o["tile"] + o["core"] + o["element"])
    first = dict(core_of(rows[0], cols[0], H, W, grid, eltwise), row=rows[0], col=cols[0])
    top = lambda d: sorted(([a, b, n] for (a, b), n in d.items()), key=lambda t: -t[2])[:8]
    tcols = {}
    for _, tc in tiles:
        tcols[tc] = tcols.get(tc, 0) + 1
    out = dict(
        first=first,
        tiles=len(tiles),
        positions=pos,
        wrong=len(rows),
        cores=top(cores),
        elements=top(elems),
        grid=first["grid"],
        shape=[H, W],
        **({"layout": "eltwise tile split"} if eltwise else {}),
        tile_cols=sorted(([c, n] for c, n in tcols.items()), key=lambda t: (-t[1], t[0]))[:8],
    )
    nt = -(-int(W) // 32)
    if nt % 8:
        out["banks"] = [0] * 8
        for tr, tc in tiles:
            out["banks"][(tr * nt + tc) % 8] += 1
    return out


def add_phys(l, fn):
    """The translated worker core next to each logical core of a loc_summary() dict,
    fn(x, y) -> (px, py) (chunk_load: the mesh device's worker_core_from_logical_core: a translated coordinate, the same on every chip, not the die location).
    Sets l["first"]["phys"] and
    l["phys"] = {"x,y": [px, py]} for the most-hit cores. Never fails: a core fn cannot map gets no entry."""
    if not l:
        return l
    ph = {}
    for c in [l["first"]["core"]] + [[a, b] for a, b, _ in l.get("cores") or []]:
        k = "%d,%d" % (c[0], c[1])
        if k in ph:
            continue
        try:
            px, py = fn(int(c[0]), int(c[1]))
            ph[k] = [int(px), int(py)]
        except Exception:  # noqa: BLE001
            continue
    if ph:
        l["phys"] = ph
        k = "%d,%d" % tuple(l["first"]["core"])
        if k in ph:
            l["first"]["phys"] = ph[k]
    return l


def loc_where(f):
    """'compute core (X,Y) of the GXxGY grid, element (ER,EC) of tile TR,TC (face F, element FR,FC of that face)' for a
    core_of() dict: the class a numeric fault gets unless a DRAM readback check failed."""
    ph = f" (translated worker core {f['phys'][0]},{f['phys'][1]})" if f.get("phys") else ""  # not the die location
    return (
        f"compute core ({f['core'][0]},{f['core'][1]}){ph} of the {f['grid'][0]}x{f['grid'][1]} grid, "
        f"element ({f['element'][0]},{f['element'][1]}) of tile {f['tile'][0]},{f['tile'][1]} "
        f"(16x16 face {f['face'][0]},{f['face'][1]}, element {f['in_face'][0]},{f['in_face'][1]} of that face; "
        f"tile {f['block_tile'][0]},{f['block_tile'][1]} of the core's {f['per_core'][0]}x{f['per_core'][1]} tile block)"
    )


def loc_text(c):
    """', first wrong element row R col C in compute core (X,Y) ..., N bad tiles, compute cores x,y,n [...], ...'"""
    l = c.get("loc")
    if not l:
        return ""
    f = l["first"]
    return (
        f", first wrong element row {f['row']} col {f['col']} in {loc_where(f)}, {l['tiles']} bad tiles, "
        f"compute cores x,y,n {l['cores']}, in-tile elements row,col,n {l['elements']}"
        + (f", top wrong tile columns col,n {l['tile_cols']}" if l.get("tile_cols") else "")
        + (
            f", wrong tiles per interleaved DRAM page bank 0-7: {'/'.join(map(str, l['banks']))} "
            f"({-(-l['shape'][1] // 32)} tile columns, not a multiple of 8)"
            if l.get("banks")
            else ""
        )
        + (
            f", wrong tiles concentrated in DRAM bank {ob[0]} ({ob[1]}/{ob[2]} tiles; columns decoupled from banks)"
            if (ob := one_bank(l))
            else ""
        )
        + (
            f", first {len(l['positions'])} of {l['wrong']} positions (row,col,tile row,tile col,core x,core y,"
            f"element row,element col) {l['positions']}"
            if l.get("positions")
            else ""
        )
    )


def sfpu_text(c):
    """', SFPU vote core x,y X,Y (<op>, N elems); ...' for a chip whose heavy SFPU vote mismatched: the cores
    that computed the wrong rows of the height-sharded SFPU output, most wrong elements first; '' when none."""
    items = sorted(
        ((n, op, xy) for op, cs_ in (c.get("sfpu") or {}).items() for xy, n in cs_.items()),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    return (", SFPU vote " + "; ".join(f"core x,y {xy} ({op}, {n} elems)" for n, op, xy in items[:8])) if items else ""


def sfpu_count(c):
    """'k/N SFPU checks mismatched (<op> k/N, ...)' for a chip whose heavy SFPU vote mismatched, '' when it did not: counted
    against the SFPU checks per op (the verify rows' sfpu_n), never the heavy part's launches or checks."""
    mis, n = c.get("sfpu_mis") or {}, c.get("sfpu_n") or {}
    if not mis:
        return ""
    ops = sorted(set(mis) | set(n))
    return (
        f"{sum(mis.values())}/{sum(n.get(o, 0) for o in ops) or '?'} SFPU checks mismatched ("
        + ", ".join(f"{o} {mis.get(o, 0)}/{n.get(o, '?')}" for o in ops)
        + ")"
    )


def err_text(c):
    """', max abs err E, wrong elements N[, non-finite]' for a chip's numeric() entry, '' when no error stats were taken."""
    return _err_text(c) + sfpu_text(c)


def _err_text(c):
    if c.get("wrong_elems") is None:
        return loc_text(c)
    e = c["max_abs_err"]
    return (
        f", max abs err {'inf' if e == math.inf else format(e, '.3g')}, wrong elements {c['wrong_elems']}, "
        f"{'non-finite values present' if c['nonfinite_seen'] else 'all finite'} (a re-launch after the first mismatch)"
        + loc_text(c)
    )


def numeric(rows):
    """Per chip over all chunk-end verifies: {bdf: {dev, tray, launches, mismatched, parts, first_chunk, nonfinite}}."""
    out = {}
    hc = heavy_cols_by_chunk(rows)
    for r in rows:
        if r.get("event") != "verify":
            continue
        end = r.get("k", -1) >= 0  # k=-1: the pre-load reference readback: its faults count, it never counts as checked
        for cid, c in (r.get("chips") or {}).items():
            key = c.get("pci") or f"metal{c.get('metal', cid)}"
            a = out.setdefault(
                key,
                dict(
                    dev=c.get("dev", cid),
                    tray=c.get("tray"),
                    launches=0,
                    mismatched=0,
                    parts=set(),
                    first_chunk=None,
                    nonfinite=0,
                    errors=set(),
                    saturated=False,
                    by_chunk={},
                    chunks=set(),
                    bad_chunks=set(),
                    sat_chunks=set(),
                ),
            )
            if end:
                a["chunks"].add(r["k"])
                if c.get("mismatched") or c.get("bad_parts"):
                    a["bad_chunks"].add(r["k"])
                if r["k"] in hc:  # the heavy tile columns of each chunk checked, and of each that mismatched
                    n = hc[r["k"]]
                    cc = a.setdefault("cols", {}).setdefault(n, [0, 0])
                    cc[0] += 1
                    cc[1] += bool("heavy" in (c.get("bad_parts") or []))
                if c.get("saturated"):
                    a["sat_chunks"].add(r["k"])
            if end:
                a["launches"] += c.get("launches", 0)
                for op, k in (c.get("sfpu_n") or {}).items():  # heavy SFPU vote: checks per op
                    a.setdefault("sfpu_n", {})[op] = a.get("sfpu_n", {}).get(op, 0) + k
                if c.get("heavy_checks") is not None:  # --heavy-check-each: checked outputs per heavy op
                    a["heavy_checks"] = a.get("heavy_checks", 0) + c["heavy_checks"]
            a["mismatched"] += c.get("mismatched", 0)
            a["by_chunk"][r.get("k", -1)] = a["by_chunk"].get(r.get("k", -1), 0) + c.get("mismatched", 0)
            a["nonfinite"] += c.get("nonfinite", 0)
            if c.get("wrong_elems") is not None and a.get("wrong_elems") is None:  # the first verify that measured it
                a.update(
                    max_abs_err=c.get("max_abs_err", 0.0),
                    wrong_elems=c["wrong_elems"],
                    nonfinite_seen=bool(c.get("nonfinite_seen")),
                )
            if c.get("loc") and (not a.get("loc") or (c["loc"].get("banks") and not a["loc"].get("banks"))):
                a["loc"] = c["loc"]  # the first, or the first decoupled one: only it can name a bank
            for op, k in (c.get("sfpu_mis") or {}).items():  # heavy SFPU vote: mismatching checks per op
                a.setdefault("sfpu_mis", {})[op] = a.get("sfpu_mis", {}).get(op, 0) + k
            for op, cs_ in (c.get("sfpu") or {}).items():  # heavy SFPU vote: wrong elements per core x,y
                d = a.setdefault("sfpu", {}).setdefault(op, {})
                for xy, n in cs_.items():
                    d[xy] = max(d.get(xy, 0), n)
            a["saturated"] = a["saturated"] or bool(c.get("saturated"))
            for p in c.get("bad_parts") or []:
                a["parts"].add(p)
            for e in c.get("errors") or ([c["error"]] if c.get("error") else []):  # "<part>: <exception>"
                a["errors"].add(e)
            if (c.get("mismatched") or c.get("bad_parts")) and a["first_chunk"] is None:
                a["first_chunk"] = r["k"]
            if c.get("first_bad") and not a.get("first_bad"):  # the first chunk's
                a["first_bad"] = dict(c["first_bad"], k=r.get("k", 0))
    return out


def heavy_cols_by_chunk(rows):
    """{k: heavy tile columns} from the chunk rows' load (chunk_load.py); {} when no chunk row names them or
    every chunk ran the same width (no rotation: the FAIL line stays as it was)."""
    hc = {
        r["k"]: r["load"]["heavy_cols"]
        for r in rows
        if r.get("event") == "chunk" and isinstance(r.get("load"), dict) and r["load"].get("heavy_cols")
    }
    return hc if len(set(hc.values())) > 1 else {}


def cols_text(c):
    """', heavy matmul output tile columns: mismatching chunks 2/2 at 511, 0/2 at 512' when the chip's chunks rotated
    the heavy matmul's width, else ''."""
    cc = c.get("cols")
    if not cc or "heavy" not in c.get("parts", ()):
        return ""
    return ", heavy matmul output tile columns: mismatching chunks " + ", ".join(
        f"{b}/{n} at {w}" for w, (n, b) in sorted(cc.items(), key=lambda kv: (-kv[1][1], kv[0]))
    )


def ccl_groups(rows, chips, skip=()):
    """CCL groups of the h3 all-gather whose every chip has the same nonzero CCL-only mismatch count in every chunk: one
    bad result spread by the group's all-gather, not a fault on each chip. Groups from the setup row's mesh [rows, cols]
    and mesh_ids (metal id per mesh position, row-major): the whole mesh, then each column, then each row; a chip goes
    in one group only. [(label, [bdf in mesh order])]; [] when the rows carry no mesh."""
    st = next((r for r in rows if r.get("event") == "setup" and r.get("mesh") and r.get("mesh_ids")), None)
    try:
        nr, nc = (int(x) for x in st["mesh"])
        pci = {c["metal"]: c["pci"] for c in st.get("chips") or []}
        pos = [pci.get(m) for m in st["mesh_ids"]]
    except (TypeError, ValueError, KeyError):
        return []
    if len(pos) != nr * nc:
        return []
    out, used = [], set()
    for label, ks in (
        [("the whole mesh", pos)]
        + [(f"mesh column {j} (of 0-{nc - 1})", pos[j::nc]) for j in range(nc)]
        + [(f"mesh row {i} (of 0-{nr - 1})", pos[i * nc : (i + 1) * nc]) for i in range(nr)]
    ):
        if len(ks) < 2 or used & set(ks) or any(k not in chips or k in skip for k in ks):
            continue
        cs_ = [chips[k] for k in ks]
        if (
            all(c["mismatched"] and c["parts"] and c["parts"] <= CCL_PARTS for c in cs_)
            and len({tuple(sorted(c["by_chunk"].items())) for c in cs_}) == 1
        ):
            out.append((label, ks))
            used |= set(ks)
    return out


def hms(epoch):
    return time.strftime("%H:%M:%S", time.localtime(epoch))


def timing_text(t):
    """The measured bursts (ub0_repro.BurstGap.timing()): mean and min-max on-time and pause in s,
    from the load's own timestamps, not the configured burst steps and gap."""
    if not isinstance(t, dict) or not (t.get("on") or t.get("pause")):
        return "burst on-time and pause not measured"

    def side(name, v, what):
        return (
            f"{name} mean {v['mean']:.3f} s (min {v['min']:.3f}, max {v['max']:.3f}; {v['n']} {what}{'s' if v['n'] != 1 else ''})"
            if v
            else f"{name} not measured"
        )

    pz = t.get("pause")
    return (
        "measured burst "
        + side("on-time", t.get("on"), "burst")
        + ", "
        + (side("pause", pz, "pause") if pz else "no pause (back to back)")
    )


def topup_text(t):
    """The pre-ramp's top-up (chunk_load.py's TopUp.info()): which chips got more heavy ops per burst, and why."""
    if not isinstance(t, dict):
        return "top-up not run"
    if t.get("why"):
        return f"top-up off: {t['why']}"
    if not t.get("chips"):
        return f"top-up: none needed ({t.get('at_limit', '?')}/{t.get('measured', '?')} chips at their power or current limit)"
    f = lambda v: "?" if v is None else f"{v:.0f}"  # noqa: E731
    return (
        f"top-up on {len(t['chips'])} chip(s) below their limit ({t.get('at_limit', '?')}/{t.get('measured', '?')} at it), "
        f"{t.get('op', 'heavy matmul')} per {t.get('steps', '?')}-op burst: "
        + ", ".join(
            f"{c['bdf']} (tray {c.get('tray') or '?'}) +{c['extra']} at {f(c.get('power_w'))}/{f(c.get('tdp_w'))} W"
            for c in t["chips"]
        )
    )


def load_line(r, n):
    """One LOAD line per chunk row: TFLOP/s per chip from the launch rate; the heavy op, run-ahead and checks from the
    row's "load"; the heavy ops on smaller minimal_matmul blocks ('heavy blocks:'); and every fallback.
    """
    u, ld = r.get("util") or {}, r.get("load")
    ln = f" ({mins(r['chunk_s'])} min)" if r.get("chunk_s") else ""
    s = f"LOAD chunk {r['k'] + 1}/{n}{ln}: box power not read (0 polls in the chunk), "
    s += f"{u['tflops_chip']:g} TFLOP/s per chip" if u.get("tflops_chip") is not None else "TFLOP/s not reported"
    if isinstance(ld, dict) and ld.get("heavy"):  # the heavy part's bursts as they ran, next to TFLOP/s
        s += f", {timing_text(ld.get('timing'))}"
    if r.get("chunk_s"):
        s += f", ends {r['end'] - r['start'] - r['chunk_s']:+.1f} s after plan"
    if not isinstance(ld, dict):
        return s + "; fallback: load not reported (no per-launch-sync-free chunk_load)"
    if ld.get("heavy"):
        s += f", {ld['heavy']}"
    if ld.get("gap"):  # the heavy part's bursts and the gap after each
        s += f", {ld['gap']}"
    if ld.get("run_ahead"):
        s += f", {ld['run_ahead']}"
    if ld.get("concurrent"):
        s += f", {ld['concurrent']}"
    if ld.get("topup"):  # more heavy ops on the chips the pre-ramp found below their limit
        s += f", {ld['topup']}"
    if ld.get("checks") is not None:
        s += f", {ld['checks']} numeric checks ({ld.get('checks_per_launch', '?')} per launch)"
    if ld.get("heavy_blocks"):  # minimal_matmul on smaller blocks that fit L1: still minimal_matmul, no fallback
        s += "; heavy blocks: " + ", ".join(ld["heavy_blocks"])
    return s + "; fallback: " + ("; ".join(ld.get("fallback") or []) or "none")


def nchunks(rows):
    for r in rows:
        if r.get("event") == "setup" and isinstance(r.get("chunks"), (list, int)):
            return len(r["chunks"]) if isinstance(r["chunks"], list) else r["chunks"]
    return next(
        (r["n"] for r in rows if r.get("event") == "start" and isinstance(r.get("n"), int)), None
    )  # run()'s own rows


def report(rows):
    """The stage's lines. NUMERIC FAIL keeps numeric_report.py's shape, naming the tray."""
    out = []
    n = nchunks(rows) or "?"
    legacy = not any(r.get("event") == "start" for r in rows)  # older rows: quiet k came before chunk k
    st = next((r for r in rows if r.get("event") == "setup" and r.get("chips")), None)  # part_off rows come before it
    by_tray = {}
    for c in (st or {}).get("chips") or []:
        by_tray.setdefault(c.get("tray") or tray_of(c.get("pci")), []).append(short(c.get("pci")))
    trays = [
        (f"tray {t or '?'}", " ".join(sorted(bs)))
        for t, bs in sorted(by_tray.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))
    ]  # BDFs under their tray
    for r in rows:
        if r.get("event") == "chunk":
            u = r.get("util") or {}
            ln = f" ({mins(r['chunk_s'])} min)" if r.get("chunk_s") else ""
            out.append(
                f"CHUNK {r['k'] + 1}/{n}{ln}: {hms(r['start'])}-{hms(r['end'])}, {r['end'] - r['start']:.0f} s, "
                f"{r['launches']} launches, {r['blocks']} blocks"
                + "".join(f", {k} {v}" for k, v in sorted(u.items()) if not isinstance(v, (dict, list)))
            )
            out.append(load_line(r, n))
        elif r.get("event") == "quiet":
            at = (
                f"before chunk {r['k'] + 1}/{n}"
                if legacy
                else "before chunk 1"
                if r["k"] < 0
                else f"after chunk {r['k'] + 1}/{n}"
            )
            st = f", {r['settle_s']:.1f} s to idle clock before it" if r.get("settle_s") is not None else ""
            out.append(f"QUIET {at}: {hms(r['start'])}-{hms(r['end'])}, {r['end'] - r['start']:.1f} s idle{st}")
            if r.get("never"):  # a chip above 800 MHz after the 5 min cap is a finding
                out.append(
                    f"QUIET FAIL {at}: chip(s) not at idle clock (<= 800 MHz) after {r['settle_s']:.0f} s (cap "
                    f"{r.get('cap_s', 300):.0f} s): "
                    + ", ".join(
                        f"{x.get('pci')} (tray {x.get('tray') or '?'}) chip {x.get('chip')} at {x.get('mhz')} MHz"
                        for x in r["never"]
                    )
                    + "; the quiet went on without them"
                )
        elif r.get("event") == "start" and r.get("aiclk"):
            from quiet_clock import grouped

            out.append(f"AICLK chunk {r['k'] + 1}/{n} start: " + grouped({int(c): v for c, v in r["aiclk"].items()}))
        elif r.get("event") == "part_off":  # name the chips that ran without it; h3 off = no CCL mix
            p = r.get("part")
            what = (
                " (the CCL mix: no all-gather or reduce-scatter on the ETH links, the load went on without it)"
                if p in CCL_PARTS
                else ""
            )
            head = f"CHUNK WARN part {p} off{what}: {str(r.get('error', ''))[:160]}"
            line = f"{head}; chips: " + (
                "; ".join(f"{t}: {b}" for t, b in trays) or "not named (no setup row with chips)"
            )
            if len(line) <= 600 or not trays:
                out.append(line)
            else:  # too long for one line (4x8): the head, then one line per tray
                out.append(head + "; chips by tray:")
                out += [f"CHUNK WARN part {p} off, {t}: {b}" for t, b in trays]
        elif r.get("event") == "preramp_end":  # the uncounted full-load pre-ramp and the top-up it chose
            out.append(
                f"PRERAMP before chunk 1/{n} (not counted): {hms(r['start'])}-{hms(r['end'])}, "
                f"{r['end'] - r['start']:.0f} s, {r.get('launches', 0)} launches" + "; " + topup_text(r.get("topup"))
            )
    chips = numeric(rows)
    checked = {t: 0 for t in (1, 2, 3, 4)}
    # a CCL part mixes every chip's data (all-gather, reduce-scatter): a chip that fails a chip-local part spreads its
    # bad data to the others, so their CCL-only mismatch is not their fault
    local_bad = sorted(
        (k for k, c in chips.items() if c["parts"] - CCL_PARTS),
        key=lambda k: (chips[k]["tray"] is None, chips[k]["tray"] or 0, k),
    )
    spread = {k for k, c in chips.items() if local_bad and c["parts"] and c["parts"] <= CCL_PARTS}
    groups = ccl_groups(rows, chips, spread)
    grouped = {k for _, ks in groups for k in ks}
    for key, c in sorted(chips.items(), key=lambda kv: (kv[1]["tray"] is None, kv[1]["tray"] or 0, kv[0])):
        if c["tray"] in checked and c["launches"]:
            checked[c["tray"]] += 1
        if key in grouped:  # its counts stay in the log; the CCL group's one finding follows
            out.append(
                f"NUMERIC CCL member {short(key)} (tray {c['tray'] or '?'}) chip {c['dev']} "
                f"[{','.join(sorted(c['parts']))}]: {c['mismatched']}/{c['launches']} launches mismatched, per chunk "
                f"{per_chunk(c)}, first in chunk {c['first_chunk'] + 1}, non-finite elements {c['nonfinite']}{err_text(c)}{first_bad_text(c)}; "
                f"counted in the CCL group fault of {next(g for g, ks in groups if key in ks)}"
            )
        elif (c["mismatched"] or c["parts"]) and key not in spread:
            out.append(
                f"NUMERIC FAIL {short(key)} (tray {c['tray'] if c['tray'] else '?'}) chip {c['dev']} "
                f"[{','.join(sorted(c['parts'])) or 'acc'}]: "
                + (
                    f"{len(c['bad_chunks'])} mismatching chunks of {len(c['chunks'])}, counter saturated in chunks "
                    f"{','.join(str(k + 1) for k in sorted(c['sat_chunks'])) or '?'} (launch counts not summed)"
                    if c["saturated"]
                    else f"{sfpu_count(c)} ({c['launches']} launches; heavy outputs all matched)"
                    if c.get("sfpu_mis") and not c["mismatched"]
                    else (
                        f"{c['mismatched']}/{c['heavy_checks']} checked outputs mismatched "
                        f"({c['launches']} launches, every heavy output checked)"
                        if c.get("heavy_checks")
                        else f"{c['mismatched']}/{c['launches']} launches mismatched"
                    )
                    + (f", SFPU vote {sfpu_count(c)}" if c.get("sfpu_mis") else "")
                )
                + f", "
                f"first in chunk {c['first_chunk'] + 1}{cols_text(c)}, non-finite elements {c['nonfinite']}{err_text(c)}{first_bad_text(c)}"
            )
    order = lambda k: (chips[k]["tray"] is None, chips[k]["tray"] or 0, k)  # noqa: E731
    errs = {}
    for k, c in chips.items():
        for e in c["errors"]:
            errs.setdefault(e, []).append(k)
    # the part is the error's '<part>: ' prefix only when it names a part that ran (the setup row's parts); an error with
    # no prefix ('RuntimeError: ...') names the one part that ran, else says so, never the exception type
    ran = next((r.get("parts") for r in rows if r.get("event") == "setup" and r.get("parts")), None)
    ran = ran.split(",") if isinstance(ran, str) else list(ran or [])
    for e, ks in sorted(errs.items()):
        p, _, msg = e.partition(": ")
        if msg and p.startswith("sfpu-vote:") and ("heavy" in ran if ran else True):  # 'sfpu-vote:<op>: '
            pass
        elif not (
            msg and (p in ran or p.removesuffix("-ref") in ran if ran else re.fullmatch(r"[a-z][a-z0-9]*(-ref)?", p))
        ):
            p, msg = (ran[0] if len(ran) == 1 else "part not named"), e
        why = f"[{p}]: NUMERIC NOT CHECKED, the chunk-end readback failed: {msg[:200]}"
        if len(ks) > 1 and len(ks) == len(chips) and re.search(r"timeout|timed out", msg, re.I):
            # a device timeout on every chip together is a box-wide hang: no chip or tray named, no hardware
            # verdict (INCOMPLETE); a timeout on some chips, or any other error on all, names its chips and trays below
            out.append(
                f"HANG INCOMPLETE whole box: all {len(ks)} chips [{p}]: NUMERIC NOT CHECKED, the chunk-end readback "
                f"hit a device timeout on every chip together; no chip named, no hardware verdict: {msg[:200]}"
            )
        elif len(ks) > 1 and len(ks) == len(chips):
            out.append(
                f"CHUNK FAIL all {len(ks)} chips ("
                + ", ".join(f"tray {t}" for t in sorted({chips[k]["tray"] or "?" for k in ks}, key=str))
                + f") {why}"
            )
        else:
            out += [
                f"CHUNK FAIL {short(k)} (tray {chips[k]['tray'] or '?'}) chip {chips[k]['dev']} {why}"
                for k in sorted(ks, key=order)
            ]
    if spread:
        out.append(
            f"NUMERIC WARN [{','.join(sorted(set().union(*(chips[k]['parts'] for k in spread))))}] mismatch on "
            f"{len(spread)} other chip(s) follows from "
            + ", ".join(f"{short(k)} (tray {chips[k]['tray'] or '?'})" for k in local_bad)
            + " through the CCL (all-gather/reduce-scatter); not counted as their fault"
        )
    out += group_lines(rows, chips, groups, n)
    caps = [r for r in rows if r.get("event") == "capture"]
    if caps:  # the in-run capture's events (numeric_capture.py), one NUMERIC-CAPTURE line each
        import numeric_capture as nc

        for r in caps:
            out.append(
                nc.line(r, r.get("pci") or "?", r.get("tray") or "?", r.get("op_name") or "heavy")
                if r.get("pci")
                else f"NUMERIC-CAPTURE off: {r.get('error', '?')}"
            )
    lost = lost_chunks(rows)
    if lost:
        ref = {}  # chips the pre-load verify saw: what the lost chunk should have read back
        for r in rows:
            if r.get("event") == "verify" and r.get("k", -1) < 0:
                for cid, c in (r.get("chips") or {}).items():
                    ref[c.get("pci") or f"metal{c.get('metal', cid)}"] = c.get("tray")
        for k, st in lost:
            out.append(
                f"CHUNK FAIL chunk {k + 1}/{n} (started {hms(st)}): no chunk-end readback, the load died or hung; "
                "numeric not checked on "
                + (
                    "; ".join(
                        f"tray {t}: " + ",".join(short(b) for b in sorted(ref) if ref[b] == t)
                        for t in sorted({v for v in ref.values() if v})
                    )
                    or "any chip"
                )
            )
    ld, ld_bad = linkdata_lines(rows)
    out += ld
    bad_trays = {
        c["tray"] for k, c in chips.items() if (c["mismatched"] or c["parts"]) and k not in spread or c["errors"]
    } | ld_bad
    for t in (1, 2, 3, 4):
        if t in bad_trays:
            continue
        if lost:
            out.append(
                f"NUMERIC NOT CHECKED tray {t} (chunk {lost[0][0] + 1}/{n} never reached its chunk-end readback)"
            )
            continue
        out.append(
            f"NUMERIC PASS tray {t} ({checked[t]} chips)"
            if checked[t]
            else f"NUMERIC NOT CHECKED tray {t} (no chip of it in a chunk-end verify)"
        )
    out += launch_lines(rows, chips)
    if not chips and not lost:
        out.append("NUMERIC: not checked (no chunk-end verify ran)")
    return out


def launch_lines(rows, chips):
    """The DIDT numeric step's launch counts, so the odds of catching a
    rare fault (81:00.0, tray 4: bf8 ~1 in 2700) can be computed. One "NUMERIC LAUNCHES <op>" line per --heavy op (dtype):
    its runs and checked outputs per chip over the checked chunks (each launch runs every op heavy_n times, back to back;
    under --heavy-check-each every run's output is checked, else the last of each launch) and its checked outputs/s over
    those chunks' wall time. Then one "NUMERIC RATE" line per chip: BDF, tray 1-4, launches, seconds of its
    checked chunks, launches/s and checked outputs/s per op. Only when the setup row names the ops (chunk_load.py's
    heavy_ops); else nothing."""
    st = next((r for r in rows if r.get("event") == "setup" and r.get("heavy_ops")), None)
    if st is None:
        return []
    n, hc = int(st.get("heavy_n") or 1), int(st.get("heavy_checks") or 1)
    ops = st["heavy_ops"]
    dur = {r["k"]: r["end"] - r["start"] for r in rows if r.get("event") == "chunk" and r.get("k", -1) >= 0}
    secs = sum(dur.values())
    ls = [c["launches"] for c in chips.values() if c.get("launches")]
    if not ls:
        return [f"NUMERIC LAUNCHES {op}: 0 per chip (no chip reached a chunk-end verify)" for op in ops]
    lo, hi = min(ls), max(ls)
    span = lambda x, y: f"{x}" if x == y else f"{x}-{y}"
    what = "every run's output checked" if hc > 1 else "the last run of each launch checked"
    rate = (lambda x, s: f"{x / s:.2f}/s over {s:.0f} s") if secs > 0 else (lambda x, s: "rate unknown (no chunk time)")
    out = [
        f"NUMERIC LAUNCHES {op}: {span(lo * n, hi * n)} runs, {span(lo * hc, hi * hc)} checked per chip ({len(ls)} chips; "
        f"{span(lo, hi)} launches x heavy_n {n}, {what}), {rate(hi * hc, secs)} checked"
        for op in ops
    ]
    order = lambda k: (chips[k]["tray"] is None, chips[k]["tray"] or 0, k)  # noqa: E731
    for k in sorted(chips, key=order):
        c = chips[k]
        s = sum(dur.get(x, 0) for x in c.get("chunks") or ())
        lr = f"{c['launches'] / s:.3f} launches/s" if s > 0 else "launches/s unknown (no chunk time)"
        per = ", ".join(
            f"{op} {c['launches'] * hc}" + (f" ({c['launches'] * hc / s:.2f}/s)" if s > 0 else "") for op in ops
        )
        out.append(
            f"NUMERIC RATE {short(k)} (tray {c['tray'] or '?'}): {c['launches']} launches in {s:.0f} s, {lr}; "
            f"checked outputs {per}"
        )
    return out


def linkdata_lines(rows):
    """chunk_load's linkdata rows: one LINK-DATA FAIL per receiving chip, sender and all-gather, naming both
    chips by BDF and tray, the words wrong and the flipped bits with their place in a 32 B chunk. A link-data check, never
    numeric or bus-bar. Returns (lines, bad trays)."""
    import link_pattern as lp

    acc, bad = {}, set()
    for r in rows:
        if r.get("event") != "linkdata":
            continue
        key = (
            r.get("recv_bdf") or f"chip {r.get('recv')}",
            r.get("send_bdf") or f"chip {r.get('send')}",
            r.get("op") or "?",
            bool(r.get("link", True)),
        )
        a = acc.setdefault(key, {"words": 0, "f10": {}, "f01": {}, "first": r.get("first")})
        a["words"] += int(r.get("words") or 0)
        for f in ("f10", "f01"):
            for q, n in (r.get(f) or {}).items():
                a[f][q] = a[f].get(q, 0) + int(n)
    out = []
    for (rv, sd, op, link), a in sorted(acc.items()):
        tr, ts = tray_of(rv), tray_of(sd)
        bad.add(tr)
        src = f"<- {short(sd)} (tray {ts or '?'})" if link else "local copy"
        out.append(f"LINK-DATA FAIL {short(rv)} (tray {tr or '?'}) {src} [{op}, link-data check]: {lp.fmt(a)}")
    return out, bad - {None}


def per_chunk(c):
    """A chip's mismatch count per chunk-end verify, "0/2/2/2" (the pre-load reference readback first as "ref N", if any)."""
    b = c.get("by_chunk") or {}
    return (f"ref {b[-1]}, " if b.get(-1) else "") + "/".join(str(v) for k, v in sorted(b.items()) if k >= 0)


def group_lines(rows, chips, groups, n):
    """One NUMERIC FAIL per CCL group from ccl_groups(), in the ledger shape: its lead chip is the
    likely source, a member that also failed outside the CCL (a G3 [rw] mismatch, a chip-local part), else the group's
    first chip with 'source not isolated'. The line lists every member by BDF and tray 1-4."""
    nonccl = {}
    for k, c in chips.items():
        if c["parts"] - CCL_PARTS:
            nonccl.setdefault(k, []).append(f"[{','.join(sorted(c['parts'] - CCL_PARTS))}] mismatch")
    name = lambda k: f"{short(k)} (tray {chips[k]['tray'] or '?'}) chip {chips[k]['dev']}"  # noqa: E731
    out = []
    for label, ks in groups:
        src = [k for k in ks if k in nonccl]
        lead = chips[src[0] if src else ks[0]]
        c0 = chips[ks[0]]
        out.append(
            f"NUMERIC FAIL {name(src[0] if src else ks[0])} [{','.join(sorted(set().union(*(chips[k]['parts'] for k in ks))))}]: "
            f"{lead['mismatched']}/{lead['launches']} launches mismatched, CCL group fault: the same count in every "
            f"chunk ({per_chunk(c0)}, first in chunk {c0['first_chunk'] + 1}) on all {len(ks)} chips of {label}: "
            + ", ".join(name(k) for k in ks)
            + "; one bad result spread by the all-gather, "
            + (
                f"likely source{'s' if len(src) > 1 else ''} "
                + ", ".join(f"{name(k)} ({'; '.join(nonccl[k])})" for k in src)
                if src
                else "source not isolated (no chip of the group failed a check outside the CCL)"
            )
        )
    return out


def lost_chunks(rows):
    """Started chunks whose chunk-end verify never came (chunk_load died, a tray dropped): [(k, started)]."""
    done = {r["k"] for r in rows if r.get("event") == "verify" and r.get("k", -1) >= 0}
    return [(r["k"], r["start"]) for r in rows if r.get("event") == "start" and r["k"] not in done]


def main(argv):
    if not argv or argv[0] not in ("report", "sched") or (argv[0] == "report" and len(argv) < 2):
        print(__doc__, file=sys.stderr)
        return 2
    if argv[0] == "sched":
        chunks, gap = schedule()
        print(len(chunks), f"{sum(chunks):g}", f"{gap:g}", ",".join(mins(c) for c in chunks))
        return 0
    for line in report(load(argv[1])):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
