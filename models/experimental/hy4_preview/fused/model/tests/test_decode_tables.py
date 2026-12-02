# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""model/decode_model.py DecodeModel(tables=True): the stores as pools of frames, rows bound to conversations by
``set_tables``; against the same conversations IN PLACE (the identity tables the model starts with).

    HY4_MOCK=1 pytest <this file>
    HY4_DM_TRACE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest <this file> -x

Env: HY4_DM_LAYERS (6), HY4_DM_TRACE, HY4_DM_SPLIT as tests/test_decode_model.py; HY4_DT_STORE "slots" (the model's
own stores: 8 slots of 4 frames, the default) | "frames" (stores handed in: the latent store a frame-major pool of
HY4_DT_FRAMES frames, the key store 8 slots of 4 frames); HY4_DT_STEPS (80), HY4_DT_MORE (12).

Every row runs a conversation of its own (random token ids, a seed a row) that starts HY4_DT_STEPS / 2 positions below
the end of its first frame, so its steps append into two frames and read rows of both; the positions below the start
are the zeros the stores are filled with (in every binding: fresh frames).

  A   in place: row r on the frames of slot r, the tables the model was built with (nothing written by the test)
  B   the same conversations, row r on two frames from elsewhere in the pool, the second BELOW the first for half of
      the rows: tokens and logits of every step against A
  C0  A's conversations continued in place (identity tables written back by set_tables), HY4_DT_MORE steps
  C   B's conversations continued, every one on ANOTHER row (row r takes the frames row r + 1 wrote in B): tokens and
      logits against C0 of the conversation
  D   two rows unbound (no table, idle), the others one more step in place: against the same step with all rows

With HY4_DT_STORE=frames there is no "in place": A is "row r on pool frames 4 r, 4 r + 1"; A's logits are also
compared with the file the slots form saved (generated/hy4_preview/logs/g50e_tables_L<n>.pt) when it exists.
Lines start with HY4_DT.
"""

import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.kv_store import device as kv_device
from models.experimental.hy4_preview.fused.kv_store import frames as fr
from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel, zero_fill
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.projections import prepare as PP

STORE = os.environ.get("HY4_DT_STORE", "slots")
FRAMES = int(os.environ.get("HY4_DT_FRAMES", "32"))
STEPS = int(os.environ.get("HY4_DT_STEPS", "80"))
MORE = int(os.environ.get("HY4_DT_MORE", "12"))
# "shared": every MoE layer's gate | up and down streams in the shared order (DecodeModel(expert_order="shared"),
# tp8g4); its logits must be those of the present order, bit for bit (the saved file)
ORDER = os.environ.get("HY4_DT_ORDER", "present")
# "0": the model WITHOUT frame tables (today's readers: the slot arithmetic), phases A, C0 and D only: its A is saved as
# the reference every form with tables is held against (HY4_DT_REF), bit for bit
TABLES = os.environ.get("HY4_DT_TABLES", "1") != "0"
REF = Path(os.environ.get("HY4_DT_REF", f"generated/hy4_preview/logs/g50e_notables_L{TD.LAYERS}.pt"))
CAP = 4  # frames a slot: max_positions 32,768
SAVED = Path(os.environ.get("HY4_DT_SAVED", f"generated/hy4_preview/logs/g50e_tables_L{TD.LAYERS}.pt"))


def build(mesh):
    kw = dict(
        layers=TD.LAYERS,
        max_positions=CAP * fr.FRAME_TOKENS,
        trace=TD.TRACE,
        keep_logits=True,
        check_every=TD.CHECK_EVERY,
        mlp_split=TD.SPLIT,
        tables=TABLES,
        **({"expert_order": "shared"} if ORDER == "shared" else {}),
    )
    if STORE == "slots":
        return DecodeModel(mesh, **kw)
    n = TD.LAYERS
    full = sum(PP.is_full(k) for k in range(n))
    lat = fr.Kind("latent", n, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
    idx = fr.Kind("index", full, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
    latent = kv_device.allocate(mesh, fr.Store(lat, FRAMES, 1).geometry, FRAMES)
    keys = kv_device.allocate(mesh, fr.Store(idx, ROWS, CAP).geometry, ROWS)
    zero_fill(latent)
    zero_fill(keys)
    return DecodeModel(mesh, stores=(latent, keys), **kw)


def run(model, tokens_of, start, count, first, rows=range(ROWS)):
    """``count`` passes: row r feeds tokens_of[r][first + j] at position start + first + j. Returns (ids [count][8],
    logits [count, 8, vocab] or None on the mock)."""
    ids, logits = [], []
    for j in range(count):
        tokens = [int(tokens_of[r][first + j]) if r in rows else None for r in range(ROWS)]
        positions = [start + first + j if r in rows else 0 for r in range(ROWS)]
        ids.append(model.step(tokens, positions))
        if not is_mock():
            logits.append(model.read_logits().clone())
    return ids, (torch.stack(logits) if logits else None)


def same(label, what, a, b, rows_a=range(ROWS), rows_b=range(ROWS)):
    """Tokens and logits of two runs, row rows_a[i] of the first against row rows_b[i] of the second."""
    ids_a, log_a = a
    ids_b, log_b = b
    wrong, worst = [], 0.0
    for ra, rb in zip(rows_a, rows_b):
        for j, (x, y) in enumerate(zip(ids_a, ids_b)):
            if x[ra] != y[rb]:
                wrong.append((ra, rb, j, x[ra], y[rb]))
        if log_a is not None:
            worst = max(worst, float((log_a[:, ra] - log_b[:, rb]).abs().max()))
    bits = log_a is None or all(torch.equal(log_a[:, ra], log_b[:, rb]) for ra, rb in zip(rows_a, rows_b))
    logger.info(
        f"HY4_DT {label} {what}: {len(ids_a)} passes x {len(list(rows_a))} rows: tokens that differ {len(wrong)} "
        f"{wrong[:4]}; logits equal in every bit {bits} (largest difference {worst})"
    )
    return not wrong and bits


@TD.galaxy
@pytest.mark.timeout(0)
def test_tables(mesh_device):
    mesh = mesh_device
    label = f"DecodeModel(tables={TABLES}) [{TD.LAYERS} layers, store {STORE}, {'ONE trace a step' if TD.TRACE else 'untraced'}, experts {TD.SPLIT}, expert order {ORDER}]"
    t0 = time.perf_counter()
    model = build(mesh)
    lat, key = model.lat_store, model.key_store
    logger.info(
        f"HY4_DT {label}: built in {time.perf_counter() - t0:.0f} s; latent store {lat.slots} slots of {lat.cap} frames, "
        f"key store {key.slots} x {key.cap}; pool {model.pool_frames} frames"
    )
    assert model.pool_frames >= 32
    try:
        gen = torch.Generator().manual_seed(7)
        tokens_of = [torch.randint(0, model.vocab, (STEPS + MORE + 1,), generator=gen).tolist() for _ in range(ROWS)]
        start = fr.FRAME_TOKENS - STEPS // 2
        ok = []

        def bind(frames_of, position):
            if not TABLES:  # (no table: a row is its slot; only the in-place binding, its position set directly)
                assert all(f is None or f == in_place[r] for r, f in enumerate(frames_of))
                for r in range(ROWS):
                    model._next[r] = position
                return 0.0
            seconds = model.set_tables(frames_of)
            for r in range(ROWS):
                if frames_of[r]:
                    model.bind_row(r, position)
            return seconds

        def live_rows_ms(rows, position, replays=40):
            """ms a pass, the passes queued back to back by step(): the same token at the same position again and
            again (a rewind a pass; what a pass costs with these rows live and the others idle)."""
            if is_mock() or not TD.TRACE:
                return None
            tokens = [int(tokens_of[r][0]) if r in rows else None for r in range(ROWS)]
            for r in rows:
                model._next[r] = position
            model.step(tokens, [position if r in rows else 0 for r in range(ROWS)])  # (the mask written, if it changes)
            every, model.check_every = model.check_every, 0  # (a status() read is 0.4 s: none inside the timed passes)
            t0 = time.perf_counter()
            for _ in range(replays):
                for r in rows:
                    model._next[r] = position
                model.step(tokens, [position if r in rows else 0 for r in range(ROWS)])
            model.check_every = every
            return round(1e3 * (time.perf_counter() - t0) / replays, 3)

        # A: in place
        in_place = [[CAP * r, CAP * r + 1] for r in range(ROWS)]
        if not TABLES:
            bind(in_place, start)
        elif STORE == "slots":
            assert all(model.identity_frames(r)[:2] == in_place[r] for r in range(ROWS))
            for r in range(ROWS):  # (the tables the pieces wrote at their start: nothing written here)
                model.bind_row(r, start)
        else:
            bind(in_place, start)
        t0 = time.perf_counter()
        a = run(model, tokens_of, start, STEPS, 0)
        pass_ms = 1e3 * (time.perf_counter() - t0) / STEPS
        assert is_mock() or not model.status(), model.status()
        write_s = []
        if TABLES:
            # B: frames from elsewhere, the second below the first for the odd rows
            scattered = []
            for r in range(ROWS):
                first, second = CAP * ((r + 3) % ROWS) + 3, CAP * ((5 * r + 1) % ROWS) + 2
                scattered.append([first, second] if r % 2 == 0 else [second, first])
            assert len({f for row in scattered for f in row}) == 2 * ROWS
            assert not {f for row in scattered for f in row} & {f for row in in_place for f in row}
            write_s.append(bind(scattered, start))
            b = run(model, tokens_of, start, STEPS, 0)
            assert is_mock() or not model.status(), model.status()
            ok.append(
                (
                    "B frames elsewhere against A",
                    same(label, "B (frames elsewhere in the pool) against A (in place)", a, b),
                )
            )
        # C0: A continued in place
        write_s.append(bind(in_place, start + STEPS))
        c0 = run(model, tokens_of, start, MORE, STEPS)
        if TABLES:
            # C: B continued, every conversation on another row
            moved = [scattered[(r + 1) % ROWS] for r in range(ROWS)]
            write_s.append(bind(moved, start + STEPS))
            c = run(model, [tokens_of[(r + 1) % ROWS] for r in range(ROWS)], start, MORE, STEPS)
            assert is_mock() or not model.status(), model.status()
            ok.append(
                (
                    "C on another row against C0",
                    same(
                        label,
                        "C (B's conversations continued on other rows) against C0 (A's continued in place)",
                        c0,
                        c,
                        rows_a=[(r + 1) % ROWS for r in range(ROWS)],
                        rows_b=range(ROWS),
                    ),
                )
            )
        # D: two rows without a table, idle
        write_s.append(bind(in_place, start + STEPS + MORE))
        d0 = run(model, tokens_of, start, 1, STEPS + MORE)
        some = [r for r in range(ROWS) if r not in (2, 5)]
        bind([in_place[r] if r in some else None for r in range(ROWS)], start + STEPS + MORE)
        d = run(model, tokens_of, start, 1, STEPS + MORE, rows=some)
        assert is_mock() or not model.status(), model.status()
        ok.append(
            ("D two rows unbound", same(label, "D (rows 2 and 5 unbound and idle) against all rows", d0, d, some, some))
        )
        # the MLP half is told the live rows (DecodeModel._set_live_rows): a pass of 8 live rows against one of 4
        bind(in_place, start + STEPS + MORE)
        ms8 = live_rows_ms(list(range(ROWS)), start + STEPS + MORE)
        ms4 = live_rows_ms([0, 2, 4, 6], start + STEPS + MORE)
        ms8b = live_rows_ms(list(range(ROWS)), start + STEPS + MORE)
        logger.info(
            f"HY4_DT {label}: a traced pass on the host, 40 back to back: 8 live rows {ms8} ms, 4 live rows {ms4} ms, 8 "
            f"again {ms8b} ms; the MLP half's live-row word on the device: {model._rows_mask:#04x}"
        )
        if not is_mock():
            if not TABLES:
                REF.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"tokens": tokens_of, "ids": a[0], "logits": a[1], "start": start}, REF)
            elif REF.exists():
                ref = torch.load(REF)
                if ref["tokens"] == tokens_of and ref["start"] == start:
                    ok.append(
                        (
                            "A against the model WITHOUT tables",
                            same(
                                label,
                                f"A against the model without frame tables ({REF})",
                                (ref["ids"], ref["logits"]),
                                a,
                            ),
                        )
                    )
            if not TABLES:
                pass
            elif STORE == "slots" and ORDER == "present":
                SAVED.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"tokens": tokens_of, "ids": a[0], "logits": a[1], "start": start}, SAVED)
            elif SAVED.exists():
                saved = torch.load(SAVED)
                if saved["tokens"] == tokens_of and saved["start"] == start:
                    ok.append(
                        (
                            "A against the saved A (slots, present order)",
                            same(label, f"A against {SAVED}", (saved["ids"], saved["logits"]), a),
                        )
                    )
        logger.info(
            f"HY4_DT {label}: a pass {pass_ms:.1f} ms on the host; set_tables (4 L1 tensors, 32 chips) "
            f"{[round(1e3 * s, 2) for s in write_s]} ms; checks {ok}"
        )
        assert all(v for _, v in ok), ok
    finally:
        model.close()


@TD.galaxy
@pytest.mark.timeout(0)
def test_live_rows_word(mesh_device):
    """DecodeModel._set_live_rows: the MLP half's live-row word exists as a tensor the host writes, it is written
    when the set of active rows changes (not for the first step nor the step that is captured), and the rows that
    stay active get the tokens and logits they get with every row live."""
    model = DecodeModel(
        mesh_device,
        layers=TD.LAYERS,
        max_positions=fr.FRAME_TOKENS,
        trace=TD.TRACE,
        keep_logits=True,
        mlp_split=TD.SPLIT,
    )
    try:
        words = model.live_row_tensors()
        assert words, "the MoE layers' MlpLayer has no row-mask word of its own (row_mask off, or the caller's buffer)"
        every = (1 << ROWS) - 1
        gen = torch.Generator().manual_seed(5)
        toks = torch.randint(0, model.vocab, (6, ROWS), generator=gen).tolist()
        seen = []
        for j in range(3):  # (the first step, the captured step, a replay: all rows)
            model.step([toks[j][r] if j else toks[j][r] for r in range(ROWS)], [j] * ROWS)
            seen.append(model._rows_mask)
        assert seen == [every] * 3, seen
        full = model.step(toks[3], [3] * ROWS)
        full_logits = None if is_mock() else model.read_logits().clone()
        live = [0, 2, 5]
        for r in range(ROWS):
            model.reset_row(r, keep=3)
        part = model.step([toks[3][r] if r in live else None for r in range(ROWS)], [3] * ROWS)
        assert model._rows_mask == sum(1 << r for r in live), hex(model._rows_mask)
        ok = True
        if not is_mock():
            part_logits = model.read_logits()
            ok = all(part[r] == full[r] and torch.equal(part_logits[r], full_logits[r]) for r in live)
            assert not model.status(), model.status()
        model.step(
            [toks[4][r] if r in live else None for r in range(ROWS)], [4 if r in live else 0 for r in range(ROWS)]
        )
        assert model._rows_mask == sum(1 << r for r in live)  # (the same set: no write)
        # the pass on the DEVICE (the step's trace replayed 20 times back to back, one synchronize; the inputs as the
        # last step left them): 8 live rows, 4, 8 again
        device_ms = {}
        if not is_mock() and model.trace_id is not None:
            from models.experimental.hy4_preview.fused.common import tracing

            for name, rows in (("8 rows", range(ROWS)), ("4 rows", (0, 2, 4, 6)), ("8 rows again", range(ROWS))):
                for r in range(ROWS):
                    model.reset_row(r, keep=min(model.next_position(r), 5))
                    model._next[r] = 5
                model.step(
                    [toks[5][r] if r in rows else None for r in range(ROWS)],
                    [5 if r in rows else 0 for r in range(ROWS)],
                )
                device_ms[name] = round(min(tracing.replay_ms(mesh_device, model.trace_id, 20) for _ in range(3)), 3)
            assert not model.status(), model.status()
        logger.info(
            f"HY4_DT live rows [{TD.LAYERS} layers]: {len(words)} mask word(s); all rows for the first three steps; rows {live} "
            f"live: word {model._rows_mask:#04x}, their tokens and logits equal to the pass with every row live: {ok}; the step "
            f"on the device, ms a replay (20 back to back, the best of 3): {device_ms or 'not measured'}"
        )
        assert ok
    finally:
        model.close()
