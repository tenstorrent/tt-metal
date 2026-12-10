# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MODEL's side of the serving loop: the engine on the device. The loop itself (which pass is next, for whom,
on which rows) is the plugin's (``vllm_tt_plugin.hy4``; ``_plugin.py``), and this class is what it drives: the steps
of the plugin's docs/HY4_SERVING_INTERFACE.md (``engine.Engine`` there) on
``fused/model/prefill_decode_model.py`` ``PrefillDecodeModel(pool_frames=)`` (the prefill stack in a workbench, the
fused decode model on a pool of frames through frame tables).

    engine = BoardEngine.open(layers=78, max_positions=262144, pool_frames="auto", ...)   # on the thread that owns the device
    sched = Scheduler(cfg, engine, eos_id=...)       # the store's size and the longest context come from the engine
    ...
    engine.close()                                   # the same thread

Every operation returns after the device has finished it. Nothing here imports ttnn before ``open`` (the serving
loop's modules stay importable without it).
"""

from __future__ import annotations

import math
import os
import time
from typing import Sequence


def serving_loop_revision() -> str:
    """Where the serving loop that is driving this process was imported from, and its commit: the plugin's package
    as it is in ``sys.modules`` (nothing is imported here), ``git rev-parse`` of the checkout it lies in ("+": its
    ``src`` has uncommitted changes). One line for the server's log, so that a run's figures name the plugin's
    commit as they name this tree's."""
    import subprocess
    import sys
    from pathlib import Path

    plugin = sys.modules.get("vllm_tt_plugin")
    if plugin is None or not getattr(plugin, "__file__", None):
        return "vllm_tt_plugin is not imported in this process"
    src = Path(plugin.__file__).resolve().parents[1]

    def git(*args):
        # (SAST: the command is git with fixed arguments in the plugin's own directory; no outside input reaches it)
        # bearer:disable python_lang_os_command_injection
        run = subprocess.run(["git", "-C", str(src), *args], capture_output=True, text=True, timeout=10)
        return run.stdout.strip() if run.returncode == 0 else None

    try:
        commit = git("rev-parse", "--short=12", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no", "--", ".") if commit else None
    except (OSError, subprocess.SubprocessError):
        commit = dirty = None
    if commit is None:
        return f"vllm_tt_plugin from {src} (not a git checkout: no commit to name)"
    return f"vllm_tt_plugin from {src} at commit {commit}{'+ (uncommitted changes in src)' if dirty else ''}"


def _pass_plane(pass_base_ms, pass_row_ms) -> tuple[float, float] | None:
    """Validate optional measured pass-time plane (ms) and return (base_s, row_s), or None when neither is given."""
    if pass_base_ms is None and pass_row_ms is None:
        return None
    assert pass_base_ms is not None and pass_row_ms is not None, (
        f"pass_base_ms and pass_row_ms must both be given or neither "
        f"(pass_base_ms={pass_base_ms!r}, pass_row_ms={pass_row_ms!r})"
    )
    assert not isinstance(pass_base_ms, bool) and not isinstance(pass_row_ms, bool), (
        f"pass_base_ms and pass_row_ms must be numbers " f"(pass_base_ms={pass_base_ms!r}, pass_row_ms={pass_row_ms!r})"
    )
    base_s, row_s = float(pass_base_ms) / 1e3, float(pass_row_ms) / 1e3
    assert math.isfinite(base_s) and math.isfinite(row_s) and base_s > 0.0 and row_s >= 0.0, (
        f"pass_base_ms must be finite > 0 and pass_row_ms finite >= 0 "
        f"(pass_base_ms={pass_base_ms!r}, pass_row_ms={pass_row_ms!r})"
    )
    return (base_s, row_s)


class BoardEngine:
    def __init__(self, model, clock=None, pass_base_ms=None, pass_row_ms=None):
        """model: a PrefillDecodeModel in the workbench + pool form. clock: the host calls of a decode pass timed
        one by one (pass_clock.PassClock, shown by /stats as ``pass_clock``); None: HY4_PASS_CLOCK=1.
        pass_base_ms, pass_row_ms: optional measured decode pass plane (ms), T(rows) = pass_base_ms + pass_row_ms * rows
        (both given or neither; neither uses ServeConfig's calibrated pass_rows curve)."""
        assert getattr(model, "pooled", False), "PrefillDecodeModel(pool_frames=): the workbench + pool form"
        # a decode model with a FOREIGN latent eps (DecodeModel(latent_eps=) other than its checkpoint's: a bare
        # model for the eps-site tests) serves nothing (hy4_backbone_decode_spec.md 3.3); PrefillDecodeModel refuses
        # one already, this holds for any model handed in
        stamp = getattr(getattr(model, "dm", None), "stamp", None) or {}
        assert not stamp.get("latent_eps_foreign"), (
            f"the decode model runs at a latent eps foreign to its checkpoint ({stamp.get('latent_eps')}, "
            f"{(stamp.get('model') or {}).get('name')}): a serving engine takes the checkpoint's eps only"
        )
        self.model = model
        self._checkpoint = None  # (the checkpoint whose vision tokens a request may not carry: text_only)
        if clock is None:
            clock = os.environ.get("HY4_PASS_CLOCK", "0") == "1"
        self.clock = getattr(model, "_pass_clock", None)  # (one clock a model: a second engine on it shares it)
        if clock and self.clock is None:
            from models.experimental.hy4_preview.fused.serve.pass_clock import PassClock

            self.clock = model._pass_clock = PassClock().install(model)
        self.rows, self.chunk = model.rows, model.prefill_chunk
        self.grid = int(model.prefill_grid)  # a prefill pass starts at a multiple of it (the scheduler's restart grid)
        self.pool_frames = model.pool_frames  # frames of 8,192 positions the store manages
        self.bench_frames = model.bench_frames
        self.max_context = model.max_positions  # prompt + output of one conversation
        self.busy_s = {"prefill": 0.0, "decode": 0.0, "copy": 0.0, "tables": 0.0}
        self.count = {
            "prefill": 0, "decode": 0, "copy_in": 0, "copy_out": 0, "copy_pool": 0, "tables": 0, "tables_skipped": 0,
        }  # fmt: skip
        self.frames_copied = 0
        self.late_s = 0.0
        self.last = {}  # operation -> seconds of its last call
        self._written = [[] for _ in range(self.rows)]  # the rows' frames as the device's tables hold them
        self.tables_written = None
        self.rows_in_passes = 0
        self.block_rows, self.accepted = {}, {}  # blocks by their rows; by (drafts, drafts accepted)
        self._cost = None
        self._pass_plane = _pass_plane(pass_base_ms, pass_row_ms)
        # PROBES (probe_every > 0; POST /admin/model?probe_every=N[&probe_replays=R]): behind every Nth pass of
        # blocks the SAME pass again R times back to back behind one synchronize (DecodeModel.time_pass: the same
        # rows, tokens and positions; idempotent), next to what the host waited for that pass in the loop: the
        # device's pass for exactly this layout and these contexts against its wait in the loop. Not counted as
        # decode time. Samples: (conversations, rows in use, the longest position of a row, the wait ms, the replay ms)
        self.probe_every, self.probe_replays, self.probes, self.probe_s = 0, 10, [], 0.0
        # The model walks the blocks on the device (HY4_DM_WALK=1; fused/model/walk.py): ``decode_blocks(blocks,
        # ahead=True)`` queues the NEXT decode pass behind this one's read; ``in_flight`` then says that the next
        # device call must be decode_blocks again (or drop_flight). ahead_refused: why the last call did not queue
        # ahead although it was asked to (None: it did, or was not asked).
        self.walk = bool(getattr(model, "walk", False))
        self.ahead_refused = None
        # The DFly2 drafter on the device (WP8; PrefillDecodeModel(dfly=True, drafter=, attach_drafter=)): every pass
        # makes its blocks' drafts itself; a block carries no drafts, its rows behind the first are DRAFT rows and
        # ``Block.src`` names the source row (fused/model/walk.py DflyWalkDriver). The loop sees ``drafts_on_device``;
        # ``block_max`` caps the blocks (the drafter's 7; the card's N = 5: 6). R3 is asserted here, by conversation
        # (the first pool frame of a block's first row as the tables hold it): a block wider than one row drafts from the
        # source row its conversation had in the immediately preceding decode pass whose results were used.
        dm = getattr(model, "dm", None)
        dr = getattr(dm, "drafter", None)
        self.drafts_on_device = bool(dr is not None and dr.d_in is not None and getattr(dr, "per_pass", False))
        self.block_max = None
        self.validity = None
        if self.drafts_on_device:
            from models.experimental.hy4_preview.fused.dfly2.state import Validity

            assert self.walk, "the drafter on the device: the walk (HY4_DM_WALK=1)"
            self.validity = Validity()

    def set_grid(self, grid: int) -> None:
        """A prefill pass may start at a multiple of ``grid`` from now on: PrefillDecodeModel.prefill_grid (the
        stack's ONE trace takes a chunk from any 32-row tile; the grid is the host's rule) and this engine's. On the
        thread that owns the device (the scheduler calls it there, on a cleared store)."""
        grid = int(grid)
        assert grid >= 32 and grid % 32 == 0 and self.chunk % grid == 0, f"prefill_grid {grid}"
        self.model.prefill_grid = grid
        self.grid = grid

    @classmethod
    def open(cls, **kwargs) -> "BoardEngine":
        """Open the mesh and build the model (PrefillDecodeModel.open's arguments; pool_frames defaults to "auto")."""
        from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel
        from models.experimental.hy4_preview.fused.serve import prepare_on_start

        # (the expert files, checked before the mesh is opened; never built here, where the launch script already
        # holds the Galaxy lock: serve_engine_board.sh builds what is missing before it takes the lock)
        prepare_on_start.ensure(kwargs, check_only=True)
        return cls._built(PrefillDecodeModel.open, kwargs)

    @classmethod
    def on_mesh(cls, mesh_device, factory=None, **kwargs) -> "BoardEngine":
        """``open`` on a mesh SOMEONE ELSE opened and will close (a vLLM worker's): the same arguments, the model
        built by ``factory(mesh_device, **arguments)`` (default: PrefillDecodeModel)."""
        if factory is None:
            from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel as factory

        return cls._built(lambda **kw: factory(mesh_device, **kw), kwargs)

    @classmethod
    def _built(cls, build, kwargs) -> "BoardEngine":
        kwargs = dict(kwargs)
        print(f"HY4_BE the serving loop that drives this engine: {serving_loop_revision()}", flush=True)
        kwargs.setdefault("pool_frames", "auto")
        clock = kwargs.pop("pass_clock", None)
        sync = kwargs.pop("sync_before_read", None)  # (DecodeModel.sync_before_read: the wait releases the lock)
        spin = kwargs.pop("spin_wait", None)  # (serve/spin_wait.py: the host busy for most of a pass's wait)
        pass_base_ms = kwargs.pop("pass_base_ms", None)
        pass_row_ms = kwargs.pop("pass_row_ms", None)
        _pass_plane(pass_base_ms, pass_row_ms)  # (validate before the model is built: both given or neither)
        # (WP8: dfly2="bf16" | "bfp8": the DFly2 drafter on the device with that step head; it SERVES: the drafter's
        # stamp must be the Hy4 configuration unless dfly2_mechanical (the preview backbone with Hy4's drafter: the
        # lead's board tests); block_max: the widest block the loop may ask for)
        dfly2 = kwargs.pop("dfly2", None)
        mechanical = bool(kwargs.pop("dfly2_mechanical", False))
        block_max = kwargs.pop("block_max", None)
        if dfly2:
            from models.experimental.hy4_preview.fused.dfly2 import section as SE
            from models.experimental.hy4_preview.fused.dfly2 import weights as WT

            # (spec 3.4 R6, decision 1: the ring the serving mesh opens is PrefillDecodeModel.open's, the DEFAULT one
            # unless HY4_RING_EXTRA; the drafter's L1 budget was checked on the default ring only (test_pass_board
            # E2's LB.report: 16,320 B of margin at 6 and 78 + 5 layers on the mock, below the longer ring's 16,384))
            ring = int(os.environ.get("HY4_RING_EXTRA", "0") or 0)
            assert ring == 0, f"dfly2: the drafter's L1 budget holds on the default ring only (HY4_RING_EXTRA={ring})"
            drafter = SE.Drafter()
            if not mechanical:
                WT.refuse_mechanical(drafter._want())
            kwargs.update(dfly=True, drafter=drafter, attach_drafter="bfp8" if dfly2 == "bfp8" else "bf16")
            kwargs.setdefault("shard_tables", True)
        engine = cls(build(**kwargs), clock=clock, pass_base_ms=pass_base_ms, pass_row_ms=pass_row_ms)
        # (what the engine serves, as the decode model names it: form, RoPE pairing, latent eps, slots, checkpoint)
        print(f"HY4_BE the model: {getattr(getattr(engine.model, 'dm', None), 'stamp', None)}", flush=True)
        if block_max is not None:
            engine.block_max = int(block_max)
        if sync is not None:
            engine.model.dm.sync_before_read = bool(sync)
        if spin:
            from models.experimental.hy4_preview.fused.serve.spin_wait import SpinWait

            engine.model.dm.spin = SpinWait()
        return engine

    def close(self) -> None:
        self.model.close()

    @property
    def work_area_built(self):
        """What the model's build found (PrefillDecodeModel.work_area_books("build")); None on a model without it."""
        return getattr(self.model, "work_area_built", None)

    def work_area(self, when: str = "asked") -> dict:
        """The host's allocator books against the build's captures (PrefillDecodeModel.work_area_books): DRAM buffers
        allocated since the stack's capture that lie where its replay writes, and the same for the decode side's
        captures. No device program; call it in the thread that owns the device, between two passes."""
        books = self.model.work_area_books(when)
        if when == "shutdown":  # (said by the loop at its end: PrefillDecodeModel.close does not say it again)
            self.model._work_area_at_close = True
        return books

    def model_switch(self, query) -> dict | None:
        """The switches of the model on the device, from its next pass on (the loop's ``POST /admin/model`` hands
        the query's fields it does not own itself here; a mapping of strings): sync_before_read=0|1; probe_every=N
        [probe_replays=R] (the probes above); spin_wait=0|1 with spin_share, spin_margin_ms, spin_probe_every,
        spin_at_once_ms, spin_track, spin_aim_ms (serve/spin_wait.py; a new estimate from its first pass on).
        Returns what is in force, for the answer; None: this model has no decode model on a device."""
        dm = getattr(self.model, "dm", None)
        if dm is None:
            return None
        out = {}
        for name in ("sync_before_read",):
            if name in query:
                setattr(dm, name, query[name] not in ("0", "false", ""))
            out[name] = getattr(dm, name, None)
        if "probe_every" in query:  # (the probes: the pass replayed behind every Nth pass)
            self.probe_every = int(query["probe_every"])
            self.probe_replays = int(query.get("probe_replays", self.probe_replays))
        out["probe_every"] = self.probe_every
        if "spin_wait" in query:
            from models.experimental.hy4_preview.fused.serve.spin_wait import SpinWait

            if query["spin_wait"] in ("0", "false", ""):
                dm.spin = None
            else:  # (spin_share, spin_margin_ms, spin_probe_every, spin_at_once_ms: SpinWait's arguments)
                q, kw = query, {}
                if "spin_share" in q:
                    kw["share"] = float(q["spin_share"])
                if "spin_margin_ms" in q:
                    kw["margin_s"] = float(q["spin_margin_ms"]) / 1e3
                if "spin_probe_every" in q:
                    kw["probe_every"] = int(q["spin_probe_every"])
                if "spin_at_once_ms" in q:
                    kw["at_once_s"] = float(q["spin_at_once_ms"]) / 1e3
                if "spin_track" in q:  # (the spin follows the pass: SpinWait(track=True, aim_s=))
                    kw["track"] = q["spin_track"] not in ("0", "false", "")
                if "spin_aim_ms" in q:
                    kw["aim_s"] = float(q["spin_aim_ms"]) / 1e3
                dm.spin = SpinWait(**kw)
        out["spin_wait"] = dm.spin is not None
        if dm.spin is not None:
            out["spin"] = dict(share=dm.spin.share, margin_ms=1e3 * dm.spin.margin_s, probe_every=dm.spin.probe_every, at_once_ms=1e3 * dm.spin.AT_ONCE_S,
                               track=dm.spin.track, aim_ms=1e3 * dm.spin.aim_s)  # fmt: skip
        return out

    def _spent(self, kind: str, name: str, t0: float) -> None:
        seconds = time.perf_counter() - t0
        self.busy_s[kind] += seconds
        self.count[name] += 1
        self.last[name] = seconds
        if self.clock is not None and name == "decode":
            self.clock.in_decode = False
            self.clock.s["pass"] = self.clock.s.get("pass", 0.0) + seconds
            self.clock.n["pass"] = self.clock.n.get("pass", 0) + 1

    # ---- the six operations --------------------------------------------------------------------------------------
    def copy_in(self, pairs: Sequence[tuple]) -> None:
        t0 = time.perf_counter()
        self.model.copy_in(pairs)
        self.frames_copied += len(pairs)
        self._spent("copy", "copy_in", t0)

    def copy_out(self, pairs: Sequence[tuple]) -> None:
        t0 = time.perf_counter()
        self.model.copy_out(pairs)
        self.frames_copied += len(pairs)
        self._spent("copy", "copy_out", t0)

    def copy_pool(self, pairs: Sequence[tuple]) -> None:
        t0 = time.perf_counter()
        self.model.copy_pool(pairs)
        self.frames_copied += len(pairs)
        self._spent("copy", "copy_pool", t0)

    def text_only(self, ids, where: str = "", start: int = 0) -> None:
        """Refuse PROMPT token ids that are vision tokens of the checkpoint (checkpoint.py assert_text_only): the
        decode engine runs text only (no image / video embedding; the RoPE delta stays 0). The checkpoint is the
        model's (PrefillDecodeModel.checkpoint), else the process's; none (a stand-in without HY4_HF_MODEL): no
        vision tokens. ``start``: the conversation position of ids[0], so that the error names the position in the
        conversation; ``where``: the call it came through.

        Which tokens are covered: every prompt token the engine is handed, i.e. the tokens of a prefill pass
        (prefill_pass) and of a prompt-forced block (decode_blocks: its first row's ``token`` and ``forced``). NOT
        covered: the tokens of decode_pass and of a block without ``forced`` (the model's own output fed back; a
        prompt that reaches the device only that way, by a driver other than the plugin's loop, is that driver's to
        check with checkpoint.assert_text_only on the whole prompt, as section 8's driver does)."""
        from models.experimental.hy4_preview.checkpoint import assert_text_only, checkpoint_or_none

        if self._checkpoint is None:
            self._checkpoint = getattr(self.model, "checkpoint", None) or checkpoint_or_none() or False
        if not self._checkpoint:
            return
        try:
            assert_text_only(ids, self._checkpoint)
        except ValueError as error:  # (the position as the conversation counts it, and the call)
            text = str(error)
            pos = text.split(" at position ", 1)[-1].split(" ", 1)[0]
            if pos.isdigit():  # (ids of one dimension, as both callers hand in)
                text = text.replace(f" at position {pos} ", f" at position {start + int(pos)} of the conversation ", 1)
            raise ValueError(text + (f" ({where})" if where else "")) from None

    def prefill_pass(self, start: int, end: int, ids) -> None:
        # (a request's prompt reaches the device here: the pass's tokens ids[start:end] only, so that a long prompt is
        # not converted again at every pass)
        self.text_only(ids[start:end], "prefill_pass", start)
        t0 = time.perf_counter()
        self.model.prefill_bench(ids, start, end)
        self._spent("prefill", "prefill", t0)

    def write_tables(self, tables: dict) -> None:
        """``KvStore.tables()``: its "frames" (per decode row the conversation's pool frames) become the device's
        tables. A row that lost its conversation keeps its old table on the device until the next write that binds
        a row: it idles, and an idle row neither reads nor appends."""
        # (with verify blocks the scheduler also gives the frames by ROW of the pass: every row of a block has its
        # conversation's frames; without them a row is a binding slot)
        frames = [list(f) for f in tables.get("frames_by_row", tables["frames"])]
        assert len(frames) == self.rows
        self.tables_written = tables
        if all(not new or new == old for new, old in zip(frames, self._written)):
            self.count["tables_skipped"] += 1
            return
        t0 = time.perf_counter()
        self.model.set_tables(frames)
        self._written = frames
        self._spent("tables", "tables", t0)

    def decode_pass(self, steps: Sequence[tuple]) -> list:
        assert 0 < len(steps) <= self.rows
        if self.clock is not None:
            self.clock.in_decode = True
        t0 = time.perf_counter()
        out = self.model.decode(steps)
        self._spent("decode", "decode", t0)
        self.rows_in_passes += len(steps)
        if self.validity is not None:  # (a plain pass rewrites every row's draft state: each row its own source)
            self.validity.decode_pass([(self._conversation(row), row, 1, 0) for row, _, _ in steps])
        return out

    def _conversation(self, row: int):
        """The conversation of a decode row: the first pool frame of its table as the device holds it (R3's key; a
        conversation's frames are reserved at its admission, and no two conversations share a frame)."""
        frames = self._written[int(row)]
        return int(frames[0]) if frames else None

    # ---- verify blocks (a model built with draft_steps=) -----------------------------------------------------------
    @property
    def max_block(self) -> int:
        """The widest verify block: the model's (the DFly2 form: 7), at most ``block_max`` when set."""
        top = self.model.max_block
        return top if self.block_max is None else max(1, min(top, int(self.block_max)))

    @property
    def in_flight(self) -> bool:
        return self.walk and self.model.in_flight

    def drop_flight(self) -> int:
        """walk: the pass queued ahead runs for nobody: wait for it, read nothing (its rows are stale rows)."""
        t0 = time.perf_counter()
        rows = self.model.drop_flight()
        self.busy_s["decode"] += time.perf_counter() - t0
        if self.validity is not None and rows:  # (it ran: it rewrote every row's draft state, R3)
            self.validity.dropped_pass()
        return rows

    def walk_stats(self) -> dict:
        """walk: the driver's counters (passes host-written / the device's own / queued ahead, mismatches,
        fallbacks, stale rows and passes)."""
        return self.model.dm.walk_stats() if self.walk else {}

    def decode_blocks(self, blocks, ahead=False) -> list:
        """One pass of verify blocks: the model's draft inside the pass (fused/model DecodeModel.decode_blocks).
        ahead (walk only; True, or a function the model asks behind the read): the next decode pass is queued
        behind this one's read (not when this pass is a probe's: the replays must find the device at rest)."""
        from models.experimental.hy4_preview.fused.serve.engine import BlockResult

        live = sum(len(b.rows) for b in blocks)
        assert 0 < live <= self.rows
        for b in blocks:  # (a prompt-forced block feeds a request's prompt tokens through decode: token at P, forced)
            if getattr(b, "forced", ()):
                self.text_only((b.token,) + tuple(b.forced), "decode_blocks, a prompt-forced block", b.position)
        if self.validity is not None:  # (R3: a block wider than one row drafts from its conversation's source row)
            assert all(len(b.rows) <= self.max_block for b in blocks), ([len(b.rows) for b in blocks], self.max_block)
            self.validity.check(
                [
                    (self._conversation(b.rows[0]), getattr(b, "src", -1), len(b.rows))
                    for b in blocks
                    if not getattr(b, "forced", ())
                ]
            )
        if self.clock is not None:
            self.clock.in_decode = True
        t0 = time.perf_counter()
        if self.walk:
            self.ahead_refused = None
            if ahead and self.probe_every and (self.count["decode"] + 1) % self.probe_every == 0:
                ahead, self.ahead_refused = False, "probe"
            out = [BlockResult(*r) for r in self.model.decode_blocks(blocks, ahead=ahead)]
        else:
            out = [BlockResult(*r) for r in self.model.decode_blocks(blocks)]
        self._spent("decode", "decode", t0)
        self.rows_in_passes += live
        if self.probe_every and self.count["decode"] % self.probe_every == 0 and len(self.probes) < 5000:
            dm, t1 = self.model.dm, time.perf_counter()
            wait = dm.last_wait_s
            r4 = getattr(dm, "_r4", False) and dm._r4_ready()  # (WP8: the pass as traces)
            if wait is not None and (dm._trace_id is not None or r4):
                replay = dm.time_pass(self.probe_replays)
                self.probes.append(
                    (
                        len(blocks),
                        live,
                        max(b.position + len(b.rows) for b in blocks),
                        round(1e3 * wait, 3),
                        round(replay, 3),
                    )
                )
                self.probe_s += time.perf_counter() - t1
        if self.validity is not None:  # (the results are used: each conversation's source row for the next pass)
            self.validity.decode_pass(
                [(self._conversation(b.rows[0]), b.rows[0], len(b.rows), r.accepted) for b, r in zip(blocks, out)]
            )
        for b, r in zip(blocks, out):  # (the scheduler's statistics: blocks by rows, by (drafts, accepted))
            self.block_rows[len(b.rows)] = self.block_rows.get(len(b.rows), 0) + 1
            key = (len(b.rows) - 1 if self.drafts_on_device else len(b.drafts), r.accepted)
            self.accepted[key] = self.accepted.get(key, 0) + 1
        return out

    def probe_summary(self) -> dict:
        """The probes by rows in use and by the longest context of the pass: [samples, the wait in the loop ms, the
        same pass replayed back to back ms] (means), and the samples themselves."""

        def mean(v):
            return round(sum(v) / len(v), 3)

        by_rows, by_ctx = {}, {}
        for users, rows, top, wait, replay in self.probes:
            by_rows.setdefault(rows, []).append((wait, replay))
            edge = next(e for e in (8192, 65536, 131072, 262144, 1 << 40) if top <= e)
            by_ctx.setdefault(f"<= {edge}" if edge < 1 << 40 else "> 262144", []).append((wait, replay))
        fold = lambda d: {
            str(k): [len(v), mean([a for a, _ in v]), mean([b for _, b in v])]
            for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))
        }
        return dict(
            samples=len(self.probes),
            seconds=round(self.probe_s, 2),
            by_rows=fold(by_rows),
            by_longest_context=fold(by_ctx),
            last=self.probes[-600:],
        )

    def pass_cost(self, live_rows: int) -> float:
        """Seconds of a pass with that many rows in use: when ``pass_base_ms`` and ``pass_row_ms`` were given, the
        measured plane ``(pass_base_ms + pass_row_ms * live_rows) / 1e3``; otherwise the calibrated pass by live rows
        (serve/config.py: the 8-row program's MLP half by live rows, the rest of the loop's pass), what the scheduler
        weighs a row against."""
        if self._pass_plane is not None:
            base_s, row_s = self._pass_plane
            return base_s + row_s * live_rows
        from models.experimental.hy4_preview.fused.serve.config import ServeConfig

        if self._cost is None:
            self._cost = ServeConfig(rows=self.rows, pass_rows=True)
        return self._cost.decode_cost(live_rows)
