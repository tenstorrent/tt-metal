# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The per-row inputs of a decode pass made on the device (fused/model/ends_fused.py StepInputs, StepFeed;
kernels/step_in.cpp) in place of the host's per-pass writes.

    HY4_MOCK=1 pytest <this file>
    pytest <this file> -x -k "kernel and one"        the kernel alone on the root chip (first board run)
    pytest <this file> -x -k kernel                  one chip, then 32, at 8 and at 16 rows
    HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 pytest <this file> -x -k model     (78 for the figure of record)

test_kernel   the kernel alone on targets of the test's own (the tensors the attention half and the scan make): after
              a host write of the step page and after passes without one, every chip's positions, contexts, RoPE row
              tiles and cos / sin tiles are, bit for bit, what AttnLayer.set_positions / set_rope and
              Scan.set_contexts would have written for those positions; the scan's multiplier words, the tiles' other
              rows and an idle row's position are untouched; the page advances by each row's increment.
test_model    DecodeModel with the inputs made on the device (FedDecodeModel below: the lines asked of
              decode_model.py) against the same model driven from the host, in one process: teacher-forced rows with
              a late start, an idle row, a reset; then free-running greedy rows. Ids and logits of every live row
              bit for bit; the host writes counted; a step()'s host time in both forms and each trace replayed alone.

Lines start with HY4_SI.
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.model import ends_fused as EF
from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.model.tests.test_mock import galaxy

TABLE = 4096  # positions of the kernel test's RoPE table
RUNGS = {"one": [(0, 0)], "galaxy": None}


def targets_of(mesh, rows, g):
    """The tensors the kernel writes, made as the pieces make them, with contents the kernel must leave alone: the
    scan's step pages random (bytes 64..127 are P1's multipliers), the cos / sin tiles' other rows a pattern."""
    dram = lambda value, dtype, layout: ttnn.from_torch(
        value, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    cs = torch.zeros(1, 1, 32, 128)
    cs[0, 0, rows:] = torch.arange(128).float()[None] / 128 + torch.arange(32 - rows).float()[:, None]
    step = torch.randint(0, 1 << 30, (1, 1, 8, 32), generator=g, dtype=torch.int32)
    targets = dict(
        rope=tp.core_buffer(mesh, [A.QUERY_HUB], 2 * 2 * 32 * rows),
        positions=dram(torch.full((1, 1, 1, 16), 7, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
        cs=dram(cs, ttnn.bfloat16, ttnn.TILE_LAYOUT),
        step=dram(step, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT) if rows == ROWS else None,
    )
    bits = lambda t: t.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    return targets, step.reshape(8, 32).to(torch.int64), bits(cs[0, 0, rows:])


@galaxy
@pytest.mark.parametrize("rows", [ROWS, 2 * ROWS], ids=["r8", "r16"])
@pytest.mark.parametrize("rung", list(RUNGS))
def test_kernel(mesh_device, rung, rows):
    g = torch.Generator().manual_seed(3)
    targets, step0, rest0 = targets_of(mesh_device, rows, g)
    sin = EF.StepInputs(mesh_device, A.QUERY_HUB, targets, TABLE, rows=rows, chips=RUNGS[rung])
    ttnn.synchronize_device(mesh_device)
    label = f"step inputs, the kernel alone [{rung}, {rows} rows, table of {TABLE} positions]"
    io, desc = sin.program()
    if is_mock():
        sin.write([0] * rows)
        ttnn.experimental.prepare_generic_op(io, desc)
        logger.info(f"HY4_SI {label}: compiled on the mock; scratch {sin.scratch_bytes()} B on core {sin.core}")
        return
    chips = [sin._all_chips().index(c) for c in sin.chips]
    # (None: idle; 5000: beyond the table: the tiles of its last position, the position kept; 128: the first of chip 1)
    first = [0, 1, 127, 128, TABLE - 1, None, 5000, 77] + [9, None, 2047, 2048, 3, 1000, 4000, 31][: rows - ROWS]
    steps = [1, 1, 2, 1, 0, 1, 1, 3] + [1] * (rows - ROWS)
    passes, failed = 0, []

    def check(positions, what):
        want = sin.expected(positions)
        for chip in chips:
            got = sin.read_targets(chip)
            for name in ("positions", "rope", "cs") + (("contexts",) if sin.step is not None else ()):
                same = got[name].flatten() == want[name].flatten()
                if not bool(same.all()):
                    failed.append(f"{what}, chip {chip}, {name}: {int((~same).sum())} of {same.numel()} differ")
            if not bool((got["cs_rest"] == rest0).all()):
                failed.append(f"{what}, chip {chip}: rows of the cos / sin tiles that are no token rows changed")
            if sin.step is not None:
                first_half = got["step"][:, [w for w in range(16) if w != 4]]
                if not bool((got["step"][:, 16:] == step0[:, 16:]).all()):
                    failed.append(f"{what}, chip {chip}: the scan's multiplier words changed")
                if bool(first_half.any()):
                    failed.append(f"{what}, chip {chip}: words 0..15 of a step page are not zero beside the context")
            page = sin.read_page(chip)
            held = torch.tensor(sin.held)
            if not bool((page[:rows] == held).all()) or int(page[EF.W_PASSES]) != passes:
                failed.append(
                    f"{what}, chip {chip}: the page holds {page[:rows].tolist()} after {int(page[EF.W_PASSES])} "
                    f"passes, the host's copy {sin.held} after {passes}"
                )

    def run(what):
        nonlocal passes
        at = [None if p >= EF.IDLE_FROM else p for p in sin.held]
        ttnn.generic_op(io, desc)
        ttnn.synchronize_device(mesh_device)
        sin.queued()
        passes += 1
        check(at, what)
        return at

    sin.write(first)
    t0 = time.perf_counter()
    at = run("a pass after a host write")
    logger.info(f"HY4_SI {label}: first pass {1e3 * (time.perf_counter() - t0):.1f} ms with its compile; rows at {at}")
    for n in range(3):
        at = run(f"pass {n + 2} without a host write")
    sin.write([p if p is None else (p * 7 + 11) % TABLE for p in first], steps=steps)
    for n in range(3):
        at = run(f"pass {n + 1} with increments {steps}")
    assert not failed, f"{label}: {failed[:6]}"
    # the kernel's time: the program alone as a trace, 20 replays behind one synchronize
    sin.write([n * 100 for n in range(rows)], steps=[1] * rows)
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    ttnn.generic_op(io, desc)
    ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    times = []
    for _ in range(3):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(20):
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        times.append(1e6 * (time.perf_counter() - t0) / 20)
        for _ in range(20):
            sin.queued()
            passes += 1
    check([p - 1 for p in sin.held], "after 60 replays")
    ttnn.release_trace(mesh_device, trace)
    assert not failed, f"{label}: {failed[:6]}"
    logger.info(
        f"HY4_SI {label}: positions, contexts, RoPE row tiles and cos / sin tiles bit-equal to the host's own "
        f"per-pass calls on {len(chips)} chip(s) after a host write, after passes without one, with increments "
        f"{steps} and after 60 replays ({passes} passes); the scan's multiplier words and the tiles' other rows "
        f"untouched; the program alone {[round(t, 1) for t in times]} us a replay"
    )


# ------------------------------------------------------------------------------------------ the model
class FedDecodeModel(DecodeModel):
    """DecodeModel with the pass's inputs made on the device: the change asked of decode_model.py, as a subclass
    (``fed`` False: the model as it is, with its own trace). What differs is marked "<-"."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("feed", False)  # (the base model in its host form: this class adds the device form itself)
        super().__init__(*args, **kwargs)
        self.sin = EF.StepInputs.of_stack(self.st, self.max_positions)  # <- __init__
        clears = os.environ.get("HY4_SI_HEAD_CLEARS", "1") == "1"  # (0: the host clears the forced ids)
        self.feed = EF.StepFeed(self.ein, self.sin, self.ids_out, root_chip=self.root, head_clears=clears)  # <-
        ttnn.synchronize_device(self.mesh)
        self.fed, self.fed_trace, self.fed_passes, self.sync = False, None, 0, True

    def use(self, fed: bool):
        ttnn.synchronize_device(self.mesh)
        self.fed = bool(fed)
        self.feed.fed = [None] * ROWS  # (the other form's passes wrote ids the feed has not seen)

    def _inputs(self, tokens, positions):
        if not self.fed:
            return super()._inputs(tokens, positions)
        assert len(tokens) == len(positions) == ROWS
        active = [t is not None for t in tokens]
        for r in range(ROWS):
            if active[r]:
                p = int(positions[r])
                assert p == self._next[r], (r, p, self._next[r])
                assert p < self.max_positions and 0 <= int(tokens[r]) < self.vocab
        # <- in place of ein.write_ids, st.set_positions, rope_cos_sin + st.set_rope, st.set_contexts:
        self.feed.inputs(
            [int(tokens[r]) if active[r] else None for r in range(ROWS)],
            [int(positions[r]) if active[r] else None for r in range(ROWS)],
        )
        self._set_live_rows(active)
        return active

    def _launch(self, after=None):
        if not self.fed:
            return super()._launch(after)
        assert after is None
        if self.programs is None:
            self.programs = self.st.step_programs(first_post=True, last_post=False)
        self.ein.launch(self.ids_out, self.feed.force, step=self.sin)  # <- (was: self.ein.launch(self.ids_in))
        type(self.st).launch(self.programs)
        # <- (was: self.head.launch(self.ids_out, self.kept))
        self.head.launch(self.ids_out, self.kept, force=self.feed.force if self.feed.head_clears else None)

    def _step(self, tokens, positions, after=None):
        if not self.fed:
            return super()._step(tokens, positions, after)
        active = self._inputs(tokens, positions)
        if not self.traced or self.fed_passes == 0 or is_mock():
            self._launch()
        elif self.fed_trace is None:
            self.fed_trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                self._launch()
            finally:
                ttnn.end_trace_capture(self.mesh, self.fed_trace, cq_id=0)
            ttnn.execute_trace(self.mesh, self.fed_trace, cq_id=0, blocking=False)
        else:
            ttnn.execute_trace(self.mesh, self.fed_trace, cq_id=0, blocking=False)
        self.feed.queued()  # <- behind the launch / the replay
        self.steps += 1
        self.fed_passes += 1
        if is_mock():
            out = [0] * ROWS
        else:
            if self.sync:
                ttnn.synchronize_device(self.mesh)
            out = self.feed.read()  # <- (was: EF.read_ids(self.ids_out, chip=self.root))
            bad = [r for r in range(ROWS) if active[r] and not 0 <= out[r] < self.vocab]
            assert not bad, (bad, out)
        for r in range(ROWS):
            if active[r]:
                self._next[r] += 1
        self._last = [out[r] if active[r] else None for r in range(ROWS)]
        return list(self._last)

    def release_trace(self):
        if self.fed_trace is not None:
            ttnn.release_trace(self.mesh, self.fed_trace)
            self.fed_trace = None
        super().release_trace()


FORCED, FREE, TIMED = 28, 20, 40


def schedule(feeds, s):
    """Teacher-forced pass s of the first phase: (tokens, positions); row 5 starts at pass 6, row 6 never runs, row 2
    starts again from position 0 with row 3's text at pass 14."""
    tokens, positions = [None] * ROWS, [None] * ROWS
    for r in range(ROWS):
        if r == 6 or (r == 5 and s < 6):
            continue
        if r == 2 and s >= 14:
            tokens[r], positions[r] = feeds[3][s - 14], s - 14
        elif r == 5:
            tokens[r], positions[r] = feeds[r][s - 6], s - 6
        else:
            tokens[r], positions[r] = feeds[r][s], s
    return tokens, positions


class Clock:
    def __init__(self):
        self.s, self.n = {}, {}

    def wrap(self, owner, name, key):
        inner = getattr(owner, name)

        def timed(*a, **k):
            t0 = time.perf_counter()
            try:
                return inner(*a, **k)
            finally:
                self.s[key] = self.s.get(key, 0.0) + time.perf_counter() - t0
                self.n[key] = self.n.get(key, 0) + 1

        return timed

    def reset(self):
        self.s, self.n = {}, {}


@pytest.mark.timeout(0)
def test_model(monkeypatch):
    texts = [TD.golden_of(p) for p in (31, 1000, 1022, 3000)]
    feeds = []
    for r in range(ROWS):
        ids = [int(t) for t in texts[r % 4]["input_ids"]]
        feeds.append(ids[7 * (r // 4) :])
    label = f"step inputs on the device [{TD.LAYERS} layers, experts {TD.SPLIT}]"
    model = FedDecodeModel.open(
        layers=TD.LAYERS, max_positions=16_384, check_every=0, mlp_split=TD.SPLIT, keep_logits=not is_mock()
    )
    try:
        model.step([0] * ROWS, [0] * ROWS)
        model.step([0] * ROWS, [1] * ROWS)

        def conversation(fed):
            """The two phases in one form: [(ids, logits of the live rows)] per pass, and the host writes made."""
            model.use(fed)
            for r in range(ROWS):
                model.reset_row(r)
            before = dict(model.feed.writes)
            out, counts = [], {}
            for s in range(FORCED):
                tokens, positions = schedule(feeds, s)
                if s == 14:
                    model.reset_row(2)
                ids = model.step(tokens, positions)
                out.append((ids, None if is_mock() else model.read_logits().clone()))
            counts["forced"] = {k: model.feed.writes[k] - before[k] for k in before}
            # free-running greedy: every live row feeds the id it got
            before = dict(model.feed.writes)
            live = [r for r in range(ROWS) if out[-1][0][r] is not None]
            tokens = list(out[-1][0])
            for s in range(FREE):
                ids = model.step(tokens, [model.next_position(r) if r in live else None for r in range(ROWS)])
                out.append((ids, None if is_mock() else model.read_logits().clone()))
                tokens = list(ids)
            counts["free"] = {k: model.feed.writes[k] - before[k] for k in before}
            return out, counts

        host, _ = conversation(False)
        dev, counts = conversation(True)
        if is_mock():
            logger.info(f"HY4_SI {label}: both forms compiled and stepped on the mock; writes {counts}")
            return
        wrong, rows_checked = [], 0
        for s, ((ids_h, log_h), (ids_d, log_d)) in enumerate(zip(host, dev)):
            for r in range(ROWS):
                if (ids_h[r] is None) != (ids_d[r] is None):
                    wrong.append((s, r, "live in one form only"))
                elif ids_h[r] is not None:
                    rows_checked += 1
                    if ids_h[r] != ids_d[r]:
                        wrong.append((s, r, f"id {ids_h[r]} / {ids_d[r]}"))
                    elif not bool((log_h[r].view(torch.int32) == log_d[r].view(torch.int32)).all()):
                        n = int((log_h[r].view(torch.int32) != log_d[r].view(torch.int32)).sum())
                        wrong.append((s, r, f"{n} logits differ, max {float((log_h[r] - log_d[r]).abs().max()):.3e}"))
        status = model.status()
        logger.info(
            f"HY4_SI {label}: {len(host)} passes ({FORCED} teacher-forced with a late row, an idle row and a reset, "
            f"{FREE} free-running): {rows_checked} live rows, ids and logits bit-equal to the host-driven model on "
            f"{rows_checked - len(wrong)}; host writes in the device form: teacher-forced {counts['forced']}, "
            f"free-running {counts['free']}; status {status or 'at rest'}"
        )
        assert not wrong, wrong[:8]
        assert not status, status
        assert counts["free"] == {"page": 0, "force": 0, "clear": 0}, counts

        # the host's share: free-running passes of all 8 rows in both forms, then each trace alone
        clock = Clock()
        monkeypatch.setattr(ttnn, "execute_trace", clock.wrap(ttnn, "execute_trace", "replay call"))
        monkeypatch.setattr(ttnn, "synchronize_device", clock.wrap(ttnn, "synchronize_device", "synchronize"))
        monkeypatch.setattr(EF, "read_ids", clock.wrap(EF, "read_ids", "ids read"))
        monkeypatch.setattr(model.feed, "read", clock.wrap(model.feed, "read", "ids read"))
        monkeypatch.setattr(model.ein, "write_ids", clock.wrap(model.ein, "write_ids", "ids write"))
        monkeypatch.setattr(model.st, "set_positions", clock.wrap(model.st, "set_positions", "positions"))
        monkeypatch.setattr(model.st, "set_rope", clock.wrap(model.st, "set_rope", "rope write"))
        monkeypatch.setattr(model.st, "set_contexts", clock.wrap(model.st, "set_contexts", "contexts"))
        monkeypatch.setattr(model.sin, "write", clock.wrap(model.sin, "write", "page write"))
        lines, runs = [], {}
        for name, fed, sync in (("host", False, True), ("device", True, True), ("device, no synchronize", True, False)):
            model.use(fed)
            model.sync = sync
            for r in range(ROWS):
                model.reset_row(r)
            tokens, whole, ids_run = [feeds[r][0] for r in range(ROWS)], [], []
            for s in range(8 + TIMED):
                if s == 8:
                    clock.reset()
                    whole = []
                t0 = time.perf_counter()
                tokens = model.step(tokens, [s] * ROWS)
                whole.append(time.perf_counter() - t0)
                ids_run.append(list(tokens))
            ttnn.synchronize_device(model.mesh)
            runs[name] = ids_run
            parts = {k: round(1e3 * v / TIMED, 3) for k, v in sorted(clock.s.items(), key=lambda kv: -kv[1])}
            step_ms = 1e3 * sum(whole) / TIMED
            lines.append((name, step_ms, 1e3 * min(whole), parts, step_ms - sum(parts.values())))
        model.sync = True
        monkeypatch.undo()
        alone = {}
        for name, trace in (("host", model.trace_id), ("device", model.fed_trace)):
            alone[name] = []
            for _ in range(3):
                ttnn.synchronize_device(model.mesh)
                t0 = time.perf_counter()
                for _ in range(20):
                    ttnn.execute_trace(model.mesh, trace, cq_id=0, blocking=False)
                ttnn.synchronize_device(model.mesh)
                alone[name].append(1e3 * (time.perf_counter() - t0) / 20)
        model.sin.held = None  # (60 replays advanced the chips' pages)
        status = model.status()
        for name, step_ms, low, parts, rest in lines:
            base = min(alone["host" if name == "host" else "device"])
            logger.info(
                f"HY4_SI {label}: form '{name}': a free-running step() of 8 rows {step_ms:.3f} ms on the host (mean "
                f"of {TIMED}, min {low:.3f}); its calls, ms a step: {parts}; not in these calls {rest:.3f} ms; the "
                f"host's share over its trace alone ({base:.3f} ms): {step_ms - base:.3f} ms"
            )
        logger.info(
            f"HY4_SI {label}: the traces alone (20 replays behind one synchronize, three times), ms: host form "
            f"{[round(v, 3) for v in alone['host']]}, device form {[round(v, 3) for v in alone['device']]}; ids of "
            f"the timed free runs: device form = host form on "
            f"{sum(a == b for a, b in zip(runs['host'], runs['device']))} of {len(runs['host'])} passes, without "
            f"the synchronize on {sum(a == b for a, b in zip(runs['host'], runs['device, no synchronize']))}; "
            f"status {status or 'at rest'}"
        )
        assert runs["host"] == runs["device"]
        assert not status, status
    finally:
        model.close()
