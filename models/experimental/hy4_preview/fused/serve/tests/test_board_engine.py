# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""serve/board_engine.py BoardEngine (the six operations of the serving loop on the device: the prefill stack in a
workbench, the fused decode model on a pool of frames) on the 8x4 mesh.

    HY4_MOCK=1 pytest <this file>                      (the decode side and the copies compiled; no stack, nothing runs)
    TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest <this file> -x

Env: HY4_DM_LAYERS (6 | 78), HY4_DM_SPLIT (tp8g4), HY4_BE_MAX_SEQ (32768: the workbench and the longest conversation),
HY4_BE_POOL (16 frames: 12 the store's, 4 for the references), HY4_BE_STAGES ("conv,sched"; "none": build and close),
HY4_PDM_SHARED (layers with one copy of the experts), HY4_BE_STEPS (6 decode steps a check), HY4_BE_TRACE_MB (the
trace region; default the model's 256).

conv   conversations of random tokens through the store (kv_store KvStore) and the ONE workbench, as the loop does
       it (begin, copy_in, passes, copy_out, bind, write_tables, decode passes, unbind, end with trim):
         first turns of A (5,000 tokens), B (9,500: two frames), C (20,000: three), D (300)
         second turns: A + 700 (the passes restart at 4,096 over one frame copied in), B + 3,000 (restart at 8,192)
         C evicted by hand, E (12,000) takes its frames, C again (prefilled again, into other frames)
         G (30,000: four frames, more than is free): the store evicts the least recently used
         F: a fork of B (its first 8,192 tokens copied inside the pool, then 600 tokens of its own)
       Every decode is free-running greedy from the last prompt token, ALONE in its pass, tokens and logits kept.
       Then every prompt is prefilled ALONE from position 0 in the workbench, copied out to frames in order that the
       store never had, and decoded alone: tokens and logits against the store's run of the same prompt, bit for bit.
       C before its eviction against C after it likewise. At the end the conversations the store still holds decode
       TOGETHER in the same passes, each against its run alone; and once more with a prefill of ANOTHER conversation
       (two passes in the workbench, the restore, a copy into the pool) between two of their passes.
golden (HY4_BE_STAGES=golden,...; HY4_GOLDEN_DIR's 31-token and 3,000-token decode goldens of the depth): the first
       two parts of fused/model/tests/test_prefill_decode_model.py on the engine (prompt -> workbench -> pool ->
       decode, teacher-forced): tokens and logits against the goldens, next to that test's in-place figures; then
       prompts of 1,000 to 12,000 tokens against the IN-PLACE model's first token and logits of the same prompts
       (fused/model/tests/test_inplace_ref.py writes them).
retrieval (HY4_BE_STAGES=...,retrieval; HY4_BE_RETRIEVE: prompt sizes): a measurement of the model through the
       engine: "the access code of record k?" over documents of 1,200 to 60,000 tokens; logged, nothing asserted.
fresh  (HY4_BE_STAGES=fresh, ALONE and first: it needs frames nothing wrote since the build; HY4_BE_MAX_SEQ=16384
       HY4_BE_POOL=16) a decode pass must not depend on what a frame held before the conversation's own rows: a
       prompt of 8,192 - 24 tokens through the stack, 64 tokens decoded across the frame boundary (its 26th pass)
       into a frame that was NEVER written since the build (the store's own hand-out, and frames by hand) against
       the same into a frame that holds rows; and a conversation decoded from position 0 on a frame never written
       against one on a frame that holds rows. Before any of it the pool is read back: with the model's zero_pool
       (the default) every byte is zero. HY4_BE_ZERO_POOL=0 builds the model WITHOUT the fill (the fault: raw DRAM
       in the frames; the stage then fails where the DRAM held non-finite rows).
grid   (HY4_BE_STAGES=grid HY4_BE_GRID=32; a workbench that holds HY4_BE_CTX + HY4_BE_DELTA tokens and a pool of three
       times its frames) a second turn that keeps CTX (95,000) tokens and adds DELTA (1,600): the passes from the
       period below, from the fine grid below, and the prompt fresh, each decoded alone: tokens and logits against
       the fresh one; then the pass times of record (a full pass, the period's last pass, the fine pass) in one sitting.
keyslots (HY4_BE_STAGES=...,keyslots; with HY4_KEY_SLOTS=auto | K: PrefillDecodeModel(key_slots=), the pool's key
       store K slots of the longest conversation, read through tables only) ONE prompt whose answer crosses a frame
       boundary, prefilled once in the workbench and copied out to frames of EVERY key slot in turn (the second frame
       below the first) and to frames of different slots, each binding decoded alone on another row with the same
       forced tokens: tokens, logits and the last full layer's selection of every step against the binding in slot 0.
million (HY4_BE_STAGES=million HY4_BE_MAX_SEQ=1048576 and a pool of at least 140 frames; HY4_BE_MILLION: the prompt's
       tokens at least, default 1,000,000; HY4_BE_MILLION_LADDER: shorter prompts of the same kind first) ONE
       conversation of a million tokens beside a short one: a document of numbered records
       (serve/engine_requests.py document) with a notice planted behind record 40 and one 40 records before the end,
       and a question that needs both, prefilled in passes of 4,096 (its frames in two key slots when the store has
       them), decoded greedily next to a short conversation on another row, which must give the tokens it gives
       alone; the picks of the last full layer by where they lie; the pass at that context (probes: the same pass
       replayed back to back) against the short conversation's alone; the time to the first token.
       HY4_BE_MILLION_AGAIN="4096,1024": the prompt's passes of that many tokens once more at equal starts, five
       times each (the long stack's pass and the short stack's by where they start).
host   (HY4_BE_STAGES=host HY4_BE_HOST=71: PrefillDecodeModel(host_frames=), host memory behind the pool; needs
       one free 1 GiB huge page a chip: 71 frames are one region in both forms, 72 would be two with the draft
       slot) the store with a host tier, as the loop drives it (begin, the store's device
       jobs, pushes and pulls, run whole, copy_in, passes, copy_out, decode): seven conversations through a pool
       that holds half of them, so that an allocation parks the least recently used ones in host memory, then
       second turns of the parked ones: A and B continued (the pulled prefix copied into the workbench, the new
       tokens' passes), C with the same prompt (its last period prefilled again over the pulled frames), H with
       the same prompt of exactly one frame (no pass at all: every row it attends to came back from host memory).
       Every turn is decoded ALONE, tokens and logits kept, and compared bit for bit with the same prompt prefilled
       alone from position 0 into frames the store never had; C and H also against their own first turns. Nothing
       is evicted and nothing is prefilled again.
tiers  (HY4_BE_STAGES=tiers HY4_BE_HOST=71 HY4_BE_DISK=64 [HY4_BE_DISK_DIR, default /mnt/data/zni/hy4/kv_disk]:
       PrefillDecodeModel(host_frames=, disk_frames=, disk_dir=); board check B3 of the KV tiers) the store with a
       host tier of 8 frames and the disk tier behind it, as the loop drives them: pushes and pulls in slices of ONE
       frame, spills and loads on host threads (spill-behind, release to disk, loads on request). Stage host's
       first turns, then: new conversations until D, H and E have left the pool, so that backed ones are released
       to disk; one of them returns from disk (loaded, pulled, continued); C returns with its own prompt, which
       leaves its first frame clean in the host tier, and its next eviction pushes only the two frames after it;
       a fork F of C while C is parked (its first frame pulled from C's host frames); a restore of a parked
       conversation of four frames cancelled after one slice (its host copy untouched) and then served. Every turn
       is decoded alone and compared bit for bit with the same prompt prefilled alone; C and the cancelled one
       also against their first turns. Nothing is evicted, overflows or is prefilled again. A disk job the store
       aborts (its conversation returned while it ran) ends with error "aborted", which is expected. On the mock
       the disk jobs touch nothing and end HY4_BE_MOCK_DISK_DELAY polls (15, about a 78-layer frame) after their
       start, so that aborts of running jobs happen: the programs compile and the books run.
sched  tests/test_scheduler.py's contract (the prefix of a pass is in the workbench; a request joins decode only
       after its copy-out; first step = last prompt token at position N - 1, then consecutive positions; never more
       steps than rows; tables written before the first pass after a binding change) asserted on the real engine
       under the real Scheduler: first turns, second turns, a fork, a prompt cached whole, more requests than rows,
       a pool too small (waits, evictions, a re-prefill).
Lines start with HY4_BE.
"""

import os
import threading
import time

import numpy as np
import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.kv_store import device as kv_device
from models.experimental.hy4_preview.fused.kv_store import frames as fr
from models.experimental.hy4_preview.fused.kv_store.manager import KvStore
from models.experimental.hy4_preview.fused.model.prefill_decode_model import TRACE_REGION, PrefillDecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock, worker_l1_size
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.projections import prepare as PP
from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine
from models.experimental.hy4_preview.fused.serve.config import ServeConfig
from models.experimental.hy4_preview.fused.serve.scheduler import Request, Scheduler
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MAX_SEQ = int(os.environ.get("HY4_BE_MAX_SEQ", "32768"))
POOL = os.environ.get("HY4_BE_POOL", "16")
POOL = POOL if POOL == "auto" else int(POOL)  # ("auto": what the DRAM has, the server's; stage soak only)
STAGES = os.environ.get("HY4_BE_STAGES", "conv,sched").split(",")
SHARED = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]
STEPS = int(os.environ.get("HY4_BE_STEPS", "6"))
SPLIT = os.environ.get("HY4_DM_SPLIT", "tp8g4")
# HY4_BE_DRAFT: unset: no drafts; 0, 1, 2: the draft form with that many draft steps (verify blocks of up to 2 + steps
# rows; stage "blocks": the scheduler with blocks on the real engine, its committed tokens against the same requests
# without blocks)
DRAFT = os.environ.get("HY4_BE_DRAFT", "")
DRAFT = int(DRAFT) if DRAFT else None
# HY4_BE_GRID: unset: a prefill pass starts on the 4,096 period; 32 .. 2048: PrefillDecodeModel(prefill_grid=), and the
# stores of the stages restart on that grid (stage conv: A's second turn from 4,992 in ONE pass of 708 tokens, B's from
# 9,472; stage sched: the scheduler takes the engine's grid)
GRID = int(os.environ.get("HY4_BE_GRID", "0")) or None
CHUNK, FRAME = fr.PERIOD, fr.FRAME_TOKENS
REF = 4  # pool frames the store does not manage: the references'

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [
        (
            dict(
                pb.device_params(),
                trace_region_size=int(os.environ.get("HY4_BE_TRACE_MB", TRACE_REGION >> 20)) << 20,
                # (HY4_RING_EXTRA=16384: the longer kernel config ring; the default ring unless set, as
                # PrefillDecodeModel.open)
                worker_l1_size=worker_l1_size(int(os.environ.get("HY4_RING_EXTRA", "0"))),
            ),
            TD.MESH,
        )
    ],
    indirect=True,
    ids=["8x4"],
)


def mock_bench(mesh, layers):
    # (HY4_PROMPT_ENTRIES=1 with the draft form: the stack's caches carry its MTP level's slots, a layer slot and an
    # index slot: PrefillDecodeModel(prompt_entries=))
    level = int(os.environ.get("HY4_PROMPT_ENTRIES", "0") == "1" and DRAFT is not None)
    full = sum(PP.is_full(n) for n in range(layers))
    lat = fr.Kind("latent", layers + level, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
    idx = fr.Kind("index", full + level, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
    return tuple(kv_device.allocate(mesh, fr.Store(kind, 1, MAX_SEQ // FRAME).geometry, 1) for kind in (lat, idx))


class Timed(BoardEngine):
    """Every call's seconds, by operation, with its size."""

    def __init__(self, model):
        super().__init__(model)
        self.calls = {}

    def _spent(self, kind, name, t0):
        super()._spent(kind, name, t0)
        self.calls.setdefault(name, []).append(self.last[name])

    def summary(self):
        out = {}
        for name, v in self.calls.items():
            v = sorted(v)
            out[name] = f"{len(v)} x, median {1e3 * v[len(v) // 2]:.2f} ms, max {1e3 * v[-1]:.2f} ms"
        return out


# ----------------------------------------------------------------------------------------------------------- fresh
def pool_content(model):
    """What the pool's two tensors hold, read back from every chip. Returns (latent bytes that are not zero by pool
    frame, of those the ones outside the build's warm-up rows, latent bytes 0x7f | 0xff (an fp8_e4m3 NaN where the
    byte is a latent's) by frame, key values not zero, key values not finite, the key's largest finite magnitude).
    The warm-up: the build runs the decode step at positions 0 and 1 of its 8 rows before any table is written, which
    appends those two rows to the frames 0 .. 7 (a row's slot); position p is on chip (p >> 7) % 32 at stripe row
    p % 128 of its frame: chip 0, rows 0 and 1."""
    import ttnn

    whole = ttnn.ConcatMeshToTensor(model.mesh, dim=0)  # (fp8_e4m3 reads back through a mesh composer only)
    (lat_t, lat), (key_t, _) = model.pool
    raw = ttnn.to_torch(lat_t, mesh_composer=whole).contiguous().view(torch.uint8)
    raw = raw.reshape(-1, lat.slots, lat.kind.layers, fr.FRAME_ROWS, lat.kind.width)
    not_zero = raw != 0
    outside = not_zero.clone()
    outside[0, :ROWS, :, :2] = False
    nan = (raw & 0x7F) == 0x7F
    keys = ttnn.to_torch(key_t, mesh_composer=whole).float()
    finite = torch.isfinite(keys)
    return (
        not_zero.sum(dim=(0, 2, 3, 4)).tolist(),
        outside.sum(dim=(0, 2, 3, 4)).tolist(),
        nan.sum(dim=(0, 2, 3, 4)).tolist(),
        int((keys != 0).sum()),
        int((~finite).sum()),
        float(keys[finite].abs().max()) if bool(finite.any()) else 0.0,
        raw[:, 0].numel(),
        keys.numel(),
    )


def fresh(eng, label):
    """Stage "fresh" (the module docstring). Frames: the store manages 0 .. POOL - REF - 1 and hands out what it
    hands out; 12 and 13 are the arm that holds rows; 14 | 15 and 10 | 11 the arms by hand; 9 and 8 the conversations
    from position 0."""
    from models.experimental.hy4_preview.fused.serve.engine import Block

    model, gen_n = eng.model, int(os.environ.get("HY4_BE_FRESH_TOKENS", "64"))
    assert POOL == 16 and MAX_SEQ >= 2 * FRAME, "stage fresh: HY4_BE_POOL=16, a workbench of two frames or more"
    N = FRAME - 24
    gen = torch.Generator().manual_seed(23)
    prompt = torch.randint(0, model.dm.vocab, (N,), generator=gen).tolist()
    if not is_mock():
        nz, outside, nan, knz, kbad, kmax, n_frame, n_key = pool_content(model)
        logger.info(
            f"HY4_BE {label} fresh: the pool as the build left it ("
            + (f"zeroed by the chips in {model.zero_pool_s:.1f} s" if model.zero_pool else "NOT zeroed: raw DRAM")
            + f"), read back from 32 chips, {n_frame} latent bytes a frame: bytes not zero by frame {nz}; of those outside "
            f"the warm-up's two rows (positions 0 and 1 of frames 0 .. 7) {outside}; bytes 0x7f | 0xff by frame {nan}; "
            f"keys: {knz} of {n_key} values not zero, {kbad} not finite, the largest finite magnitude {kmax:.3g}"
        )
        if model.zero_pool:
            assert not any(outside), f"latent bytes that are not zero outside the warm-up's rows, by frame: {outside}"
            assert kbad == 0 and knz <= 2 * ROWS * model.pool[1][1].kind.layers * fr.INDEX.width, (knz, kbad)

    def run(frames, token, position, n):
        """n tokens, free-running greedy, row 0 alone, one row a pass; the conversation's first decode position is
        ``position`` (the drafter has entries from there)."""
        model.set_tables([list(frames) if r == 0 else None for r in range(ROWS)])
        out = []
        for q in range(position, position + n):
            if model.draft_steps is None:
                token = model.decode([(0, token, q)])[0]
            else:
                token = model.decode_blocks([Block((0,), token, q, (), model.max_block - 1, position)])[0][1][0]
            token = int(token)
            out.append(token)
        return out

    for start in range(0, N, CHUNK):
        eng.prefill_pass(start, min(start + CHUNK, N), prompt)
    # the store's own hand-out, as the loop does it: frames for the prompt and the answer, the prompt's copied out
    store = KvStore(POOL - REF, rows=ROWS)
    assert store.begin("X", N + gen_n) is not None
    pairs = store.copy_out("X", 0, N)
    eng.copy_out(pairs)
    held = list(store.conversation("X").frames)
    assert len(held) == 2 and [b for _, b in pairs] == held[:1], (held, pairs)
    assert not set(held) & {8, 9, 10, 11}, f"the store handed out {held}: the arms by hand need 8 .. 11 unwritten"
    runs = {f"the store's frames {held}: the second never written": run(held, prompt[-1], N - 1, gen_n)}
    model.copy_out([(0, 12), (0, 13)])
    ref = runs["frames [12, 13]: both hold rows"] = run([12, 13], prompt[-1], N - 1, gen_n)
    for a, b in ((14, 15), (10, 11)):
        model.copy_out([(0, a)])
        runs[f"frames [{a}, {b}]: {b} never written"] = run([a, b], prompt[-1], N - 1, gen_n)
    zero_ref = run([13], prompt[0], 0, gen_n)
    zero = {f"frame {f}: never written": run([f], prompt[0], 0, gen_n) for f in (9, 8)}
    status = {} if is_mock() else model.status()
    bad = []
    for case, out in runs.items():
        same = [x == y for x, y in zip(out, ref)]
        first = next((i for i, v in enumerate(same) if not v), None)
        bad += [case] if first is not None else []
        logger.info(
            f"HY4_BE {label} fresh ACROSS [{case}]: {gen_n} tokens from position {N - 1} (the boundary at {FRAME} is "
            f"pass {FRAME - N + 2}): {sum(same)} of {gen_n} are the tokens of the arm whose frames both hold rows"
            + (
                ""
                if first is None
                else f"; the first that differs at position {N + first} (here {out[first]}, there {ref[first]})"
            )
        )
    for case, out in zero.items():
        same = [x == y for x, y in zip(out, zero_ref)]
        bad += [case] if not all(same) else []
        logger.info(
            f"HY4_BE {label} fresh FROM 0 [{case}]: {gen_n} tokens from position 0: {sum(same)} of {gen_n} are the "
            f"tokens of the same conversation on a frame that holds rows (frame 13)"
        )
    # the arm that holds rows against the STACK's rows above the boundary: the prompt and the arm's first 40 tokens
    # through the stack (its third pass writes 8,192 .. 8,207), copied out, decoded on from there
    k = min(40, gen_n - 1)
    longer = prompt + ref[:k]
    for start in range(0, len(longer), CHUNK):
        eng.prefill_pass(start, min(start + CHUNK, len(longer)), longer)
    model.copy_out([(0, 12), (1, 13)])
    again = run([12, 13], longer[-1], len(longer) - 1, gen_n - k)
    agree = sum(x == y for x, y in zip(again, ref[k:]))
    logger.info(
        f"HY4_BE {label} fresh AGAINST THE STACK: the prompt and the arm's first {k} tokens through the stack (the rows "
        f"above the boundary are the stack's), then {gen_n - k} tokens decoded: {agree} of {gen_n - k} are the arm's own "
        f"(two paths to the same rows: not asserted); status {status or 'at rest'}"
    )
    assert not status, status
    assert is_mock() or not bad, f"tokens depend on what a frame held before the conversation's rows: {bad}"
    logger.info(f"HY4_BE {label} fresh: PASSED; {eng.summary()}")


# ------------------------------------------------------------------------------------------------------------ conv
def conversations(eng, label):
    model = eng.model
    store = KvStore(POOL - REF, rows=ROWS, grid=model.prefill_grid)
    gen = torch.Generator().manual_seed(11)
    rand = lambda n: torch.randint(0, model.dm.vocab, (n,), generator=gen).tolist()
    max_new = STEPS + 2
    runs, prompts, notes = {}, {}, []

    def request(key, prompt, shared=None):
        """A request's way to "ready", as scheduler.Scheduler does it."""
        n = len(prompt)
        grant = store.begin(key, n + max_new, shared_prefix=shared)
        assert grant is not None, f"{key}: no room in the pool"
        passes = 0
        if n > grant.restart:
            pairs = store.copy_in(key, grant.restart)
            if pairs:
                eng.copy_in(pairs)
            for start in range(grant.restart, n, CHUNK):
                eng.prefill_pass(start, min(start + CHUNK, n), prompt)
                passes += 1
            eng.copy_out(store.copy_out(key, grant.restart, n))
        notes.append(
            f"{key}: {n} tokens, restart {grant.restart}, {passes} passes, frames {store.conversation(key).frames}"
            + (f", prefilled again {grant.reprefill}" if grant.reprefill else "")
        )
        prompts[key] = list(prompt)
        return grant

    def decode(steps_of, tables, between=None):
        """Free-running greedy, STEPS passes: steps_of {row: prompt}. Returns {row: (ids, logits [STEPS, vocab])}.
        between: called after half of the passes (something else uses the device in the middle of the rows' turns)."""
        eng.write_tables(tables)
        state = {row: (int(p[-1]), len(p) - 1) for row, p in steps_of.items()}
        out = {row: ([], []) for row in steps_of}
        for j in range(STEPS):
            if between is not None and j == STEPS // 2:
                between()
            steps = [(row, tok, pos) for row, (tok, pos) in state.items()]
            t0 = time.perf_counter()
            ids, logits = (model.decode(steps), None) if is_mock() else model.decode(steps, want_logits=True)
            eng._spent("decode", "decode", t0)
            for (row, _, pos), tok in zip(steps, ids):
                out[row][0].append(tok)
                if logits is not None:
                    out[row][1].append(logits[row].clone())
                state[row] = (tok, pos + 1)
        return {row: (ids, torch.stack(lg) if lg else None) for row, (ids, lg) in out.items()}

    def decode_alone(key, row):
        store.bind(row, key)
        got = decode({row: prompts[key]}, store.tables())[row]
        store.unbind(row)
        store.end(key, cached=len(prompts[key]), trim=True)
        return got

    def turn(key, prompt, row, shared=None, name=None):
        request(key, prompt, shared)
        runs[name or key] = (list(prompt), decode_alone(key, row))

    A, B, C, D = rand(5000), rand(9500), rand(20000), rand(300)
    turn("A", A, 0, name="A1")
    turn("B", B, 1, name="B1")
    turn("C", C, 2, name="C1")
    turn("D", D, 3, name="D1")
    A2, B2 = A + rand(700), B + rand(3000)
    turn("A", A2, 4, shared=len(A), name="A2")
    turn("B", B2, 5, shared=len(B), name="B2")
    store.evict("C")
    turn("E", rand(12000), 6, name="E1")
    turn("C", C, 7, shared=len(C), name="C2")  # (nothing of it is cached: prefilled again from 0)
    assert store.stats.reprefill_tokens >= len(C) // CHUNK * CHUNK or is_mock()
    before = store.stats.evictions
    turn("G", rand(30000), 0, name="G1")
    assert store.stats.evictions > before, "G fits without an eviction: the pool is larger than the script assumes"
    # a fork of B: the first frame copied inside the pool, then tokens of its own
    Fp = B2[: FRAME + 100] + rand(500)
    src = store.conversation("B")
    assert src is not None and src.frames, "B was evicted: the script's order of use changed"
    src.pins += 1
    pairs = store.fork("B", "F", FRAME + 100)
    src.pins -= 1
    assert pairs, "the fork got no frames"
    eng.copy_pool(pairs)
    notes.append(f"F: fork of B, pool pairs {pairs}")
    turn("F", Fp, 1, name="F1")
    store.check()
    logger.info(f"HY4_BE {label} conv: " + "; ".join(notes))

    # every prompt alone from position 0, into frames in order that the store never had
    ok = []

    def same(what, a, b):
        ids = a[0] == b[0]
        bits = a[1] is None or torch.equal(a[1], b[1])
        worst = 0.0 if a[1] is None else float((a[1] - b[1]).abs().max())
        ok.append((what, ids and bits))
        logger.info(
            f"HY4_BE {label} conv {what}: tokens equal {ids} ({a[0]} / {b[0]}); logits equal in every bit {bits} "
            f"(largest difference {worst})"
        )

    ref_frames = list(range(POOL - REF, POOL))
    for name, (prompt, got) in runs.items():
        n = len(prompt)
        for start in range(0, n, CHUNK):
            eng.prefill_pass(start, min(start + CHUNK, n), prompt)
        frames = ref_frames[: fr.frames_for(n + max_new)]
        eng.copy_out([(k, f) for k, f in enumerate(frames[: fr.frames_for(n)])])
        ref = decode({ROWS - 1: prompt}, {"frames": [[]] * (ROWS - 1) + [frames]})[ROWS - 1]
        same(
            f"{name} ({n} tokens) through the store against prefilled alone into frames {frames[: fr.frames_for(n)]}",
            got,
            ref,
        )
    same("C after its eviction (other frames) against C before", runs["C1"][1], runs["C2"][1])
    # the conversations the store still holds, together in the same passes
    held = [
        k for k in ("A", "B", "C", "E", "G", "F") if store.conversation(k) is not None and store.conversation(k).frames
    ]
    latest = {"A": "A2", "B": "B2", "C": "C2", "E": "E1", "G": "G1", "F": "F1"}
    for row, key in enumerate(held):
        assert store.begin(key, len(prompts[key]) + max_new) is not None
        store.bind(row, key)
    together = decode({row: prompts[key] for row, key in enumerate(held)}, store.tables())
    for row, key in enumerate(held):
        same(f"{key} among {len(held)} rows of one pass against {key} alone", runs[latest[key]][1], together[row])

    # the same rows again, and in the middle of their turns a prefill of ANOTHER conversation in the workbench (two
    # passes: the stack's programs write over the step's L1 and the tables; then the restore) and a copy into the pool
    other = rand(CHUNK + 500)

    def a_prefill():
        for start in range(0, len(other), CHUNK):
            eng.prefill_pass(start, min(start + CHUNK, len(other)), other)
        eng.copy_out([(0, ref_frames[0])])

    broken = decode({row: prompts[key] for row, key in enumerate(held)}, store.tables(), between=a_prefill)
    for row, key in enumerate(held):
        same(
            f"{key} with a prefill of another conversation between its passes against {key} alone",
            runs[latest[key]][1],
            broken[row],
        )
        store.unbind(row)
        store.end(key, cached=len(prompts[key]), trim=True)
    store.check()
    status = {} if is_mock() else model.status()
    logger.info(
        f"HY4_BE {label} conv: store {vars(store.stats)}; operations {eng.summary()}; passes {model.passes}, the stack's part "
        f"{1e3 * model.prefill_s / max(model.passes, 1):.1f} ms a pass, the restore {1e3 * model.restore_s / max(model.passes, 1):.2f} ms; "
        f"status {'at rest' if not status else status}; checks failed: {[w for w, v in ok if not v]}"
    )
    assert not status, status
    assert all(v for _, v in ok), [w for w, v in ok if not v]


# ------------------------------------------------------------------------------------------------------------ host
def host_tier(eng, label):
    """Stage "host" (the module docstring)."""
    model = eng.model
    assert POOL == 16 and MAX_SEQ >= 4 * FRAME, "stage host: HY4_BE_POOL=16, a workbench of four frames or more"
    assert eng.host_frames >= 12, f"stage host: HY4_BE_HOST=71 (the model has {eng.host_frames} host frames)"
    store = KvStore(POOL - REF, rows=ROWS, grid=model.prefill_grid, host_frames=eng.host_frames)
    gen = torch.Generator().manual_seed(17)
    rand = lambda n: torch.randint(0, model.dm.vocab, (n,), generator=gen).tolist()
    max_new = STEPS + 2
    runs, prompts, notes = {}, {}, []

    def request(key, prompt, shared=None):
        n = len(prompt)
        moves = []

        def run_jobs():
            # (the loop: Scheduler._tier_step between passes; here every job whole, before any other device operation)
            for job in store.device_jobs():
                pairs = job.pairs[job.done :]
                (eng.host_push if job.kind == "push" else eng.host_pull)(pairs)
                store.job_progress(job, len(pairs))
                moves.append((job.kind, pairs))

        grant = store.begin(key, n + max_new, shared_prefix=shared)
        while grant is None and store.device_jobs():  # (its victims' pushes first: their frames are freed when done)
            run_jobs()
            grant = store.begin(key, n + max_new, shared_prefix=shared)
        assert grant is not None, f"{key}: no room in the pool"
        run_jobs()  # (its own pull)
        assert grant.job is None or grant.job.state == "done", grant.job
        passes = 0
        if n > grant.restart:
            pairs = store.copy_in(key, grant.restart)
            if pairs:
                eng.copy_in(pairs)
            for start in range(grant.restart, n, CHUNK):
                eng.prefill_pass(start, min(start + CHUNK, n), prompt)
                passes += 1
            eng.copy_out(store.copy_out(key, grant.restart, n))
        notes.append(
            f"{key}: {n} tokens, restart {grant.restart}, {passes} passes, frames {store.conversation(key).frames}, "
            f"moves {[(w, p) for w, p in moves] or 'none'}"
        )
        assert grant.reprefill == 0, (key, grant)
        prompts[key] = list(prompt)
        return grant

    def decode(row, prompt, tables):
        """Free-running greedy, STEPS passes, the row alone. Returns (ids, logits [STEPS, vocab])."""
        eng.write_tables(tables)
        tok, pos, ids, kept = int(prompt[-1]), len(prompt) - 1, [], []
        for _ in range(STEPS):
            t0 = time.perf_counter()
            out, logits = (
                (model.decode([(row, tok, pos)]), None)
                if is_mock()
                else model.decode([(row, tok, pos)], want_logits=True)
            )
            eng._spent("decode", "decode", t0)
            tok, pos = out[0], pos + 1
            ids.append(tok)
            if logits is not None:
                kept.append(logits[row].clone())
        return ids, (torch.stack(kept) if kept else None)

    def turn(key, prompt, row, shared=None, name=None):
        grant = request(key, prompt, shared)
        store.bind(row, key)
        runs[name or key] = (list(prompt), decode(row, prompt, store.tables()))
        store.unbind(row)
        store.end(key, cached=len(prompt), trim=True)
        store.check()
        return grant

    A, B, C, D, H = rand(5000), rand(9500), rand(20000), rand(300), rand(FRAME)
    turn("A", A, 0, name="A1")
    turn("B", B, 1, name="B1")
    turn("C", C, 2, name="C1")
    turn("D", D, 3, name="D1")
    turn("H", H, 4, name="H1")
    turn("E", rand(30000), 5, name="E1")  # the pool is full: 1 + 2 + 3 + 1 + 1 + 4 frames
    assert store.stats.host_parks == 0 and store.pool.free == 0, (vars(store.stats), store.pool.free)
    turn("G", rand(25000), 6, name="G1")  # four frames: A, B and C are parked
    assert [bool(store.conversation(k).host) for k in "ABCDHE"] == [True, True, True, False, False, False]
    grant = turn("A", A + rand(700), 7, shared=len(A), name="A2")
    assert (grant.keep, grant.restart, grant.restored) == (len(A), len(A) // model.prefill_grid * model.prefill_grid, 1)
    grant = turn("B", B + rand(3000), 0, shared=len(B), name="B2")
    assert grant.keep == len(B) and grant.restored == 2
    grant = turn("C", C, 1, shared=len(C), name="C2")  # the same prompt: its last period over the pulled frames
    assert grant.keep == len(C) and grant.restored == 3
    grant = turn("H", H, 2, shared=len(H), name="H2")  # the same prompt, a frame exactly: no pass at all
    assert (grant.keep, grant.restart, grant.restored) == (FRAME, FRAME, 1) or model.prefill_grid != CHUNK
    s = store.stats
    assert s.evictions == 0 and s.host_drops == 0 and s.reprefill_tokens == 0, vars(s)
    assert s.host_parks >= 5 and s.host_restores == 4 and s.host_restored_frames == 7, vars(s)
    logger.info(f"HY4_BE {label} host: " + "; ".join(notes))

    ok = []

    def same(what, a, b):
        ids = a[0] == b[0]
        bits = a[1] is None or torch.equal(a[1], b[1])
        worst = 0.0 if a[1] is None else float((a[1] - b[1]).abs().max())
        ok.append((what, ids and bits))
        logger.info(
            f"HY4_BE {label} host {what}: tokens equal {ids} ({a[0]} / {b[0]}); logits equal in every bit {bits} "
            f"(largest difference {worst})"
        )

    ref_frames = list(range(POOL - REF, POOL))
    for name, (prompt, got) in runs.items():
        n = len(prompt)
        for start in range(0, n, CHUNK):
            eng.prefill_pass(start, min(start + CHUNK, n), prompt)
        frames = ref_frames[: fr.frames_for(n + max_new)]
        eng.copy_out([(k, f) for k, f in enumerate(frames[: fr.frames_for(n)])])
        ref = decode(ROWS - 1, prompt, {"frames": [[]] * (ROWS - 1) + [frames]})
        same(f"{name} ({n} tokens) through the store and its host tier against prefilled alone", got, ref)
    same("C pulled back from host memory against C before it was parked", runs["C1"][1], runs["C2"][1])
    same(
        "H pulled back from host memory, no prefill pass, against H before it was parked", runs["H1"][1], runs["H2"][1]
    )
    status = {} if is_mock() else model.status()
    logger.info(
        f"HY4_BE {label} host: store {vars(store.stats)}; operations {eng.summary()}; {model.park_frames} frames moved "
        f"to or from host memory in {1e3 * model.park_s:.1f} ms ({1e3 * model.park_s / max(model.park_frames, 1):.2f} ms a "
        f"frame); {model.park_summary}; status {'at rest' if not status else status}; checks failed: "
        f"{[w for w, v in ok if not v]}"
    )
    assert not status, status
    assert all(v for _, v in ok), [w for w, v in ok if not v]


# ----------------------------------------------------------------------------------------------------------- tiers
TIER_HOST = 8  # the store's host tier: host frames 0 .. 7 of the model's (small, so that conversations reach disk)


def tiered(eng, label):
    """Stage "tiers" (the module docstring)."""
    model = eng.model
    assert POOL == 16 and MAX_SEQ >= 4 * FRAME, "stage tiers: HY4_BE_POOL=16, a workbench of four frames or more"
    assert eng.host_frames >= TIER_HOST, f"stage tiers: HY4_BE_HOST=71 (the model has {eng.host_frames} host frames)"
    assert eng.disk_frames >= 32, f"stage tiers: HY4_BE_DISK=64 (the model has {eng.disk_frames} disk frames)"
    cleaned = []  # (pool frame, host frame) pairs the store freed while their rows stay in a clean prefix
    store = KvStore(
        POOL - REF,
        rows=ROWS,
        grid=model.prefill_grid,
        host_frames=TIER_HOST,
        disk_frames=eng.disk_frames,
        host_low_frames=TIER_HOST // 2,
        on_clean=cleaned.extend,
    )
    gen = torch.Generator().manual_seed(23)
    rand = lambda n: torch.randint(0, model.dm.vocab, (n,), generator=gen).tolist()
    max_new = STEPS + 2
    runs, prompts, notes = {}, {}, []
    tickets = {}  # disk ticket -> store job id
    aborted = set()  # store job ids of running disk jobs the store aborted (they end with error "aborted")
    if is_mock():  # (the mock's disk jobs last a while, as on the board, so that a request can abort a running one)
        from models.experimental.hy4_preview.fused.kv_store import disk as kv_disk

        model.disk = kv_disk._NoDisk(model.disk.frames, delay=int(os.environ.get("HY4_BE_MOCK_DISK_DELAY", "15")))
    slices = {"push": 0, "pull": 0}
    pushes = {}  # conversation -> the pairs of each push job it had

    def disk_io():
        # (the loop: Scheduler._tier_io: no device call; finished jobs into the books, spills planned, jobs started)
        for ticket, error in eng.disk_poll():
            job_id = tickets.pop(ticket)
            # (a spill or load the store aborted, its conversation back, ends "aborted" on the board: by design)
            assert error is None or (error == "aborted" and job_id in aborted), f"disk job {job_id}: {error}"
            aborted.discard(job_id)
            store.io_done(job_id, error)
        store.plan_spills()
        for job in store.take_io():
            ticket = eng.disk_start(job.kind, job.pairs)
            store.io_started(job)
            tickets[ticket] = job.id
        now = set(store.take_aborted())
        aborted.update(now)
        for ticket, job_id in list(tickets.items()):
            if job_id in now:
                eng.disk_abort(ticket)

    def one_slice():
        # (the loop: Scheduler._tier_step with host_slice_s of one frame: every queued push and pull one frame on)
        for job in store.device_jobs():
            if job.kind == "push" and job.done == 0:
                pushes.setdefault(job.key, []).append(len(job.pairs))
            pair = job.pairs[job.done : job.done + 1]
            (eng.host_push if job.kind == "push" else eng.host_pull)(pair)
            slices[job.kind] += 1
            store.job_progress(job, 1)

    def pump():
        disk_io()
        one_slice()
        if tickets and not store.device_jobs():
            time.sleep(0.002)  # (only host threads work: the disk jobs in flight)

    def settle():
        for _ in range(100000):
            if not tickets and not store.device_jobs() and not store.take_io():
                return
            pump()
        raise AssertionError(f"the tiers did not settle: {len(tickets)} disk jobs, {store.device_jobs()}")

    def until(what, ready):
        for _ in range(100000):
            got = ready()
            if got is not None:
                return got
            pump()
        raise AssertionError(f"{what}: no room after the tiers moved: {vars(store.stats)}")

    def bring_in(key, prompt, grant, before):
        """The request's own pull in one-frame slices, then the prefill from the grant's restart."""
        n = len(prompt)
        until(f"{key}: its pull", lambda: True if grant.job is None or grant.job.state == "done" else None)
        passes = 0
        if n > grant.restart:
            pairs = store.copy_in(key, grant.restart)
            if pairs:
                eng.copy_in(pairs)
            for start in range(grant.restart, n, CHUNK):
                eng.prefill_pass(start, min(start + CHUNK, n), prompt)
                passes += 1
            eng.copy_out(store.copy_out(key, grant.restart, n))
        notes.append(
            f"{key}: {n} tokens, keep {grant.keep}, restart {grant.restart}, pulled {grant.restored}, {passes} passes, "
            f"state before {before}, frames {store.conversation(key).frames}"
        )
        assert grant.reprefill == 0, (key, grant)
        prompts[key] = list(prompt)

    def request(key, prompt, shared=None):
        before = store.state(key) if store.conversation(key) is not None else "new"
        grant = until(key, lambda: store.begin(key, len(prompt) + max_new, shared_prefix=shared))
        bring_in(key, prompt, grant, before)
        return grant, before

    def decode(row, prompt, tables):
        eng.write_tables(tables)
        tok, pos, ids, kept = int(prompt[-1]), len(prompt) - 1, [], []
        for _ in range(STEPS):
            t0 = time.perf_counter()
            out, logits = (
                (model.decode([(row, tok, pos)]), None)
                if is_mock()
                else model.decode([(row, tok, pos)], want_logits=True)
            )
            eng._spent("decode", "decode", t0)
            tok, pos = out[0], pos + 1
            ids.append(tok)
            if logits is not None:
                kept.append(logits[row].clone())
        return ids, (torch.stack(kept) if kept else None)

    def served(key, prompt, row, name):
        store.bind(row, key)
        runs[name] = (list(prompt), decode(row, prompt, store.tables()))
        store.unbind(row)
        store.end(key, cached=len(prompt), trim=True)
        store.check()

    def turn(key, prompt, row, shared=None, name=None):
        grant, before = request(key, prompt, shared)
        served(key, prompt, row, name or key)
        return grant, before

    fresh = iter("KLMNOPQRSTUVWXYZ")
    made = []

    def out_of_the_pool(key, row):
        """New conversations of four frames until ``key`` has left the pool (pushed, the tiers settled)."""
        for _ in range(4):
            if store.state(key) != "pool":
                return
            name = next(fresh)
            made.append(name)
            turn(name, rand(30000), row, name=f"{name}1")
            settle()
        assert store.state(key) != "pool", f"{key} stayed in the pool"

    A, B, C, D, H = rand(5000), rand(9500), rand(20000), rand(300), rand(FRAME)
    turn("A", A, 0, name="A1")
    turn("B", B, 1, name="B1")
    turn("C", C, 2, name="C1")
    turn("D", D, 3, name="D1")
    turn("H", H, 4, name="H1")
    turn("E", rand(30000), 5, name="E1")  # the pool is full: 1 + 2 + 3 + 1 + 1 + 4 frames
    assert store.pool.free == 0, store.pool.free
    turn("G", rand(25000), 6, name="G1")  # four frames: A, B and C are pushed to the host tier
    settle()  # (spill-behind: the least recently used parked ones are copied to disk)
    assert [store.state(k) for k in "ABC"] == ["host", "host", "host"], [store.state(k) for k in "ABC"]
    assert store.stats.disk_spills >= 1, vars(store.stats)
    for key in "DHE":  # (four frames more each: D, H, E pushed, backed ones released to disk only)
        out_of_the_pool(key, 7)
    on_disk = [k for k in "ABCDHE" if store.state(k) == "disk"]
    assert on_disk, ("nothing went to disk only", {k: store.state(k) for k in "ABCDHE"}, vars(store.stats))
    # 1. a conversation on disk only comes back: loaded into host frames, pulled, continued
    back = on_disk[0]
    first = {"A": A, "B": B, "C": C, "D": D, "H": H}.get(back)
    if first is None:  # (E: its first prompt is the one it was served with)
        first = runs["E1"][0]
    grant, before = turn(back, first + rand(700), 0, shared=len(first), name=f"{back}2 (from disk)")
    assert before == "disk" and grant.keep == len(first) and grant.restored >= 1, (before, grant)
    # 2. C again, the same prompt (from the host tier, or from disk through it): its pull leaves frame 0 clean in
    # the host tier (the turn writes from its last period on); its next eviction frees that frame without a push
    # and pushes only the two frames after it
    settle()
    assert store.state("C") in ("host", "disk"), store.state("C")
    grant, before = turn("C", C, 1, shared=len(C), name="C2")
    assert grant.keep == len(C), grant
    c = store.conversation("C")
    assert c.host_clean == max(grant.restart - 1, 0) // FRAME == 1 and c.host_cached == FRAME, (
        c.host_clean,
        c.host_cached,
    )
    seen, pushed = len(cleaned), len(pushes.get("C", []))
    for key, conv in list(store.conversations.items()):  # (C the least recently used: the next eviction's first
        if key != "C" and conv.frames:  # victim, its own prefix protected from a reclaim for the others' pushes)
            store.touch(key)
    out_of_the_pool("C", 2)
    assert store.state("C") in ("host", "spilling"), store.state("C")
    assert pushes["C"][pushed:] == [2] and len(cleaned) - seen >= 1, (pushes["C"], cleaned[seen:])
    notes.append(f"C's second eviction: a push of {pushes['C'][-1]} frames, the clean prefix freed without one")
    grant, before = turn("C", C, 3, shared=len(C), name="C3 (clean prefix kept, tail pushed again)")
    assert grant.keep == len(C), grant
    # 3. a fork from a parked conversation: its first frame pulled from C's host frames into F's pool frames (a C
    # on disk only is loaded into the host tier first: the fork waits for it)
    out_of_the_pool("C", 4)
    Fp = C[: FRAME + 100] + rand(500)
    pairs = until("F's fork", lambda: store.fork("C", "F", FRAME + 100, total=len(Fp) + max_new))
    assert pairs == [], f"a fork from a parked source pulls: {pairs}"
    grant = store.begin("F", len(Fp) + max_new)
    assert grant is not None and grant.job is not None and grant.keep == FRAME, grant
    bring_in("F", Fp, grant, "fork of a parked C")
    served("F", Fp, 5, "F1 (fork of a parked C)")
    assert store.conversation("C").host_pins == 0 and store.state("C") in ("host", "spilling"), store.state("C")
    # 4. a cancelled restore: a parked conversation of four frames begins, one frame of its pull runs, the request
    # is cancelled (A1: its host copy untouched); its next request pulls it whole and finds every row
    settle()
    four = ["E", "G"] + made
    parked = [k for k in four if store.state(k) == "host"]
    assert parked, {k: store.state(k) for k in four}
    x = parked[0]
    xp = runs[f"{x}1"][0]
    cut = until(
        f"{x}: room for the cancelled restore", lambda: store.begin(x, len(xp) + max_new, shared_prefix=len(xp))
    )
    assert cut.job is not None and len(cut.job.pairs) >= 2, cut
    until(f"{x}: one slice of its pull", lambda: True if cut.job.done >= 1 else None)
    assert cut.job.state != "done", cut.job
    store.abort(x)
    store.check()
    assert store.state(x) == "host" and store.stats.host_restores_aborted == 1, (store.state(x), vars(store.stats))
    turn(x, xp, 6, shared=len(xp), name=f"{x}2 (after a cancelled restore)")
    settle()
    store.check()
    s = store.stats
    assert s.evictions == 0 and s.reprefill_tokens == 0 and s.host_overflow == 0 and s.host_drops == 0, vars(s)
    assert s.disk_loads >= 1 and s.disk_spills >= 1 and s.fork_pulls == 1, vars(s)
    logger.info(f"HY4_BE {label} tiers: " + "; ".join(notes))

    ok = []

    def same(what, a, b):
        ids = a[0] == b[0]
        bits = a[1] is None or torch.equal(a[1], b[1])
        worst = 0.0 if a[1] is None else float((a[1] - b[1]).abs().max())
        ok.append((what, ids and bits))
        logger.info(
            f"HY4_BE {label} tiers {what}: tokens equal {ids} ({a[0]} / {b[0]}); logits equal in every bit {bits} "
            f"(largest difference {worst})"
        )

    ref_frames = list(range(POOL - REF, POOL))
    for name, (prompt, got) in runs.items():
        n = len(prompt)
        for start in range(0, n, CHUNK):
            eng.prefill_pass(start, min(start + CHUNK, n), prompt)
        frames = ref_frames[: fr.frames_for(n + max_new)]
        eng.copy_out([(k, f) for k, f in enumerate(frames[: fr.frames_for(n)])])
        ref = decode(ROWS - 1, prompt, {"frames": [[]] * (ROWS - 1) + [frames]})
        same(f"{name} ({n} tokens) through the store and its tiers against prefilled alone", got, ref)
    same("C pulled back with its clean prefix against C before it was parked", runs["C1"][1], runs["C2"][1])
    same(
        "C after its tail alone was pushed again against C before",
        runs["C1"][1],
        runs["C3 (clean prefix kept, tail pushed again)"][1],
    )
    same(
        f"{x} after a cancelled restore against {x} before",
        runs[f"{x}1"][1],
        runs[f"{x}2 (after a cancelled restore)"][1],
    )
    status = {} if is_mock() else model.status()
    pushes, pulls = eng.calls.get("host_push", []), eng.calls.get("host_pull", [])
    one = sorted(pushes + pulls)
    logger.info(
        f"HY4_BE {label} tiers: store {vars(s)}; {slices['push']} push and {slices['pull']} pull slices of one frame, "
        f"median {1e3 * one[len(one) // 2] if one else 0:.2f} ms, max {1e3 * one[-1] if one else 0:.2f} ms; disk "
        f"{eng.disk_stats()}; operations {eng.summary()}; {model.park_summary}; {model.disk_summary}; status "
        f"{'at rest' if not status else status}; checks failed: {[w for w, v in ok if not v]}"
    )
    assert not status, status
    assert all(v for _, v in ok), [w for w, v in ok if not v]


# ------------------------------------------------------------------------------------------------------------ grid
def fine_grid(eng, label):
    """Stage "grid" (HY4_BE_GRID=32; HY4_BE_CTX 95,000: the tokens the second turn keeps; HY4_BE_DELTA 1,600: its new
    tokens; HY4_BE_REPS 5): one conversation as the loop brings it in, three ways, each copied out to frames of its
    own and decoded alone (STEPS free-running greedy passes, tokens and logits kept):
      fresh    the second turn's prompt from position 0 (passes on the period)
      period   the workbench holds the first turn; the passes restart at CTX // 4096 * 4096
      fine     the same, the passes restart at CTX // grid * grid: ONE pass of DELTA + CTX % grid tokens
    period and fine against fresh: tokens, logits (equal in every bit, largest difference, pcc). Then the pass times of
    record, REPS each, back to back in this one sitting (the workbench holds the prompt; a pass rewrites its rows): a
    full pass of 4,096 tokens below the restart, the period's last pass, the fine pass."""
    from models.experimental.hy4_preview.fused.serve.engine import Block
    from models.experimental.hy4_preview.tests.common import pcc

    model = eng.model
    grid = model.prefill_grid
    ctx, delta = int(os.environ.get("HY4_BE_CTX", "95000")), int(os.environ.get("HY4_BE_DELTA", "1600"))
    reps = int(os.environ.get("HY4_BE_REPS", "5"))
    gen = torch.Generator().manual_seed(29)
    rand = lambda n: torch.randint(0, model.dm.vocab, (n,), generator=gen).tolist()
    first = rand(ctx)
    second = first + rand(delta)
    n = len(second)
    per = fr.frames_for(n + STEPS + 2)
    assert n + STEPS + 2 <= model.max_positions and 3 * per <= model.pool_frames, (n, per, model.pool_frames)
    sets = {name: list(range(i * per, (i + 1) * per)) for i, name in enumerate(("fresh", "period", "fine"))}
    times = {}
    want = not is_mock() and model.supports_logits and model.draft_steps is None

    def passes(prompt, start, name):
        times[name] = []
        for s in range(start, len(prompt), CHUNK):
            t0 = time.perf_counter()
            eng.prefill_pass(s, min(s + CHUNK, len(prompt)), prompt)
            times[name].append(time.perf_counter() - t0)

    def out_and_decode(name):
        """The workbench's frames of the prompt into the set's pool frames; then the conversation alone on row 0."""
        frames = sets[name]
        eng.copy_out([(k, f) for k, f in enumerate(frames[: fr.frames_for(n)])])
        eng.write_tables({"frames": [frames] + [[]] * (ROWS - 1)})
        token, ids, lg = int(second[-1]), [], []
        for j in range(STEPS):
            step = [(0, token, n - 1 + j)]
            if model.draft_steps is not None:  # (the draft form, as stage fresh decodes it: a block of one row)
                got, logits = [
                    model.decode_blocks([Block((0,), token, n - 1 + j, (), model.max_block - 1, n - 1)])[0][1][0]
                ], None
            else:  # (a model built without the logits, as the server's: HY4_BE_KEEP_LOGITS=0: tokens only)
                got, logits = model.decode(step, want_logits=True) if want else (model.decode(step), None)
            token = int(got[0])
            ids.append(token)
            if logits is not None:
                lg.append(logits[0].clone())
        return ids, (torch.stack(lg) if lg else None)

    runs = {}
    passes(second, 0, "fresh: the second turn from 0")
    runs["fresh"] = out_and_decode("fresh")
    # (the workbench holds the second turn's rows; below CTX they are the first turn's: the state a second turn finds)
    on_period, on_grid = ctx // CHUNK * CHUNK, ctx // grid * grid
    passes(second, on_period, f"period: from {on_period}")
    runs["period"] = out_and_decode("period")
    passes(second, on_grid, f"fine: from {on_grid}")
    runs["fine"] = out_and_decode("fine")
    report = {}
    for name in ("period", "fine"):
        ids, lg = runs[name]
        rid, rlg = runs["fresh"]
        report[name] = dict(tokens_equal=ids == rid, tokens=ids)
        if lg is not None:
            report[name].update(
                bits=bool(torch.equal(lg, rlg)),
                worst=float((lg.float() - rlg.float()).abs().max()),
                pcc_min=min(float(pcc(rlg[j].float(), lg[j].float())) for j in range(lg.shape[0])),
            )
    # the pass times of record, in one sitting
    full_start = max(on_period - CHUNK, 0)
    record = {}
    on_tile = ctx // 32 * 32
    cases = [
        (f"a full pass [{full_start}, {full_start + CHUNK})", full_start, min(full_start + CHUNK, n)),
        (f"the period's last pass [{on_period}, {n}): {n - on_period} tokens", on_period, min(on_period + CHUNK, n)),
        (f"the fine pass [{on_grid}, {n}): {n - on_grid} tokens", on_grid, min(on_grid + CHUNK, n)),
    ]
    if (
        on_tile != on_grid
    ):  # (timing only, last: what a pass of the delta alone would take; it leaves rows of a grid of 32)
        cases.append((f"timing only, a start on the 32-row tile [{on_tile}, {n}): {n - on_tile} tokens", on_tile, n))
    for name, start, end in cases:
        ts = []
        model.prefill_grid = 32 if start % grid else grid
        try:
            for _ in range(reps):
                t0 = time.perf_counter()
                eng.prefill_pass(start, end, second)
                ts.append(time.perf_counter() - t0)
        finally:
            model.prefill_grid = grid
        record[name] = f"min {1e3 * min(ts):.1f} median {1e3 * sorted(ts)[len(ts) // 2]:.1f} max {1e3 * max(ts):.1f} ms"
    status = {} if is_mock() else model.status()
    logger.info(
        f"HY4_BE {label} grid: a second turn of {n} tokens that keeps {ctx} (grid {grid}): fresh tokens {runs['fresh'][0]}; "
        f"period (from {on_period}, {len(times[f'period: from {on_period}'])} passes) against fresh {report['period']}; fine (from "
        f"{on_grid}, {len(times[f'fine: from {on_grid}'])} passes) against fresh {report['fine']}; status {status or 'at rest'}"
    )
    logger.info(
        f"HY4_BE {label} grid: pass times with the restore, {reps} each back to back: {record}; the turns' own passes, ms: "
        f"{ {k: [round(1e3 * v, 1) for v in (ts if len(ts) <= 4 else ts[:2] + ts[-2:])] for k, ts in times.items()} }; "
        f"{model.passes} passes, the stack's part {1e3 * model.prefill_s / max(model.passes, 1):.1f} ms a pass, the restore "
        f"{1e3 * model.restore_s / max(model.passes, 1):.2f} ms"
    )
    assert not status, status
    if not is_mock():
        assert report["fine"]["tokens"][0] == runs["fresh"][0][0], f"the fine restart's first token: {report['fine']}"
        assert (
            report["period"]["tokens"][0] == runs["fresh"][0][0]
        ), f"the period restart's first token: {report['period']}"
        assert not want or report["fine"]["pcc_min"] > 0.999, report["fine"]


# ---------------------------------------------------------------------------------------------------------- golden
def goldens(eng, label):
    """tests/test_prefill_decode_model.py's first two parts on the engine: the 31-token golden's prompt by one prefill
    pass in the workbench, copied out, on row 0; after half of its golden steps the 3,000-token golden's prompt the
    same way on row 1 (a prefill between row 0's passes); then both rows in the same passes. Teacher-forced (the
    golden's own input ids); tokens and logits against the goldens."""
    from models.experimental.hy4_preview.tests.common import pcc

    model = eng.model
    short, long = TD.golden_of(31), TD.golden_of(3000)
    ids_s, N_s, T_s = [int(t) for t in short["input_ids"]], short["meta"]["prompt_len"], short["meta"]["steps"]
    ids_l, N_l, T_l = [int(t) for t in long["input_ids"]], long["meta"]["prompt_len"], long["meta"]["steps"]
    want_s = [int(v) for v in short["cached_logits_argmax"][:T_s]]
    want_l = [int(v) for v in long["cached_logits_argmax"][:T_l]]
    store = KvStore(POOL - REF, rows=ROWS)

    def bring(key, row, prompt, steps):
        assert store.begin(key, len(prompt) + steps) is not None
        chunk = int(model.prefill_chunk)  # (4,096; the short stack alone: its rows)
        for start in range(0, len(prompt), chunk):
            eng.prefill_pass(start, min(start + chunk, len(prompt)), prompt)
        eng.copy_out(store.copy_out(key, 0, len(prompt)))
        store.bind(row, key)
        eng.write_tables(store.tables())

    def one(feed):
        steps = [(row, tok, pos) for row, (tok, pos) in feed.items()]
        if is_mock():
            return dict(zip(feed, model.decode(steps))), None
        ids, logits = model.decode(steps, want_logits=True)
        return dict(zip(feed, ids)), logits.clone()

    bring("short", 0, ids_s[:N_s], T_s)
    got_s, pcc_s, got_l, pcc_l, half = [], [], [], [], T_s // 2
    # HY4_BE_KEEP_GOLDEN=<file>: every pass's ids and logits of this stage, to compare two jobs bit for bit (a switch
    # off against on: fused/serve/tests/cmp_keep.py)
    keep_path, kept = os.environ.get("HY4_BE_KEEP_GOLDEN", ""), {"row0": [], "row1": [], "multi": {}}
    for j in range(half):
        got, logits = one({0: (ids_s[N_s - 1 + j], N_s - 1 + j)})
        got_s.append(got[0])
        if logits is not None:
            pcc_s.append(pcc(short["logits"][j].float(), logits[0]))
            kept["row0"].append((got[0], logits[0].clone()))
    bring("long", 1, ids_l[:N_l], T_l)
    for j in range(half, T_s):
        k = j - half
        feed = {0: (ids_s[N_s - 1 + j], N_s - 1 + j)}
        if k < T_l:
            feed[1] = (ids_l[N_l - 1 + k], N_l - 1 + k)
        got, logits = one(feed)
        got_s.append(got[0])
        if k < T_l:
            got_l.append(got[1])
        if logits is not None:
            pcc_s.append(pcc(short["logits"][j].float(), logits[0]))
            kept["row0"].append((got[0], logits[0].clone()))
            if k < T_l:
                pcc_l.append(pcc(long["logits"][k].float(), logits[1]))
                kept["row1"].append((got[1], logits[1].clone()))
    # prompts of several lengths (prefixes of the long golden's prompt repeated), each fresh through the workbench and
    # decoded one step alone: the first token and the logits against the IN-PLACE model's of the same prompts
    # (fused/model/tests/test_inplace_ref.py's file, HY4_BE_INPLACE_FILE: the stack's caches read by the slot, no table)
    store.unbind(0)
    store.unbind(1)
    multi, ref = {}, None
    path = os.environ.get("HY4_BE_INPLACE_FILE", f"generated/hy4_preview/logs/g50e_inplace_L{TD.LAYERS}.pt")
    if not is_mock() and os.path.exists(path):
        ref = torch.load(path)
    lengths = sorted(ref["rows"]) if ref is not None else [9000]
    base = ids_l[:N_l] * (max(lengths) // N_l + 1)
    for i, length in enumerate(lengths):
        prompt, row = base[:length], 2 + i % (ROWS - 2)
        if store.binding[row] is not None:
            old = store.binding[row]
            store.unbind(row)
            store.end(old, cached=0)
            store.evict(old)
        bring(("len", length), row, prompt, 4)
        got, logits = one({row: (prompt[-1], length - 1)})
        multi[length] = (got[row], None if logits is None else logits[row].clone())
    if is_mock():
        return
    if keep_path:
        kept["multi"] = {length: (tok, lg) for length, (tok, lg) in multi.items()}
        os.makedirs(os.path.dirname(keep_path) or ".", exist_ok=True)
        torch.save(kept, keep_path)
        logger.info(
            f"HY4_BE {label} golden: ids and logits of {len(kept['row0'])} + {len(kept['row1'])} + {len(multi)} row passes kept in {keep_path}"
        )
    lost = [j for j in range(T_s) if got_s[j] != want_s[j]]
    same_l = sum(a == b for a, b in zip(got_l, want_l))
    status = model.status()
    inplace = []
    if ref is not None:
        for length in lengths:
            r, (tok, lg) = ref["rows"][length], multi[length]
            inplace.append(
                (
                    length,
                    tok,
                    r["token"],
                    bool(torch.equal(lg, r["logits"])),
                    round(float(pcc(r["logits"].float(), lg.float())), 6),
                )
            )
    logger.info(
        f"HY4_BE {label} golden: prompts fresh through workbench and pool against the in-place model ({path}: "
        f"{'not there' if ref is None else {k: ref[k] for k in ('layers', 'shared', 'max_seq')}}): (length, first token, the "
        f"in-place model's, logits equal in every bit, pcc) {inplace or {k: v[0] for k, v in multi.items()}}"
    )
    logger.info(
        f"HY4_BE {label} golden: ROW 0 (31-token prompt, workbench -> pool; row 1 prefilled after its step {half - 1}): token = "
        f"the golden's on {T_s - len(lost)} of {T_s} steps (lost {lost}); logits pcc min {min(pcc_s):.6f} mean "
        f"{sum(pcc_s) / len(pcc_s):.6f}. ROW 1 (3,000-token prompt): token = the golden's on {same_l} of {len(got_l)} steps; "
        f"logits pcc min {min(pcc_l):.6f} mean {sum(pcc_l) / len(pcc_l):.6f}; status {status or 'at rest'}"
    )
    assert not status, status
    assert same_l >= len(got_l) - 1 and len(lost) <= T_s // 4, (lost, same_l)
    assert all(tok == want for _, tok, want, _, _ in inplace), [v[:3] for v in inplace]


# ------------------------------------------------------------------------------------------------------- retrieval
def retrieval(eng, label):
    """A measurement of the MODEL through the engine, not a check of the engine: documents of numbered records of
    several lengths (serve/engine_requests.py document), "the access code of record k?", the checkpoint's chat template
    with reasoning off; each prompt fresh through the workbench and the pool, greedy decode. Logged: is the code in
    the answer. (A 6-layer model's answers have no meaning.)"""
    from models.experimental.hy4_preview.fused.serve import engine_requests as ER
    from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder

    model = eng.model
    enc = PromptEncoder(os.environ.get("HY4_HF_MODEL", "/path/to/Hy4-preview"))
    store = KvStore(POOL - REF, rows=ROWS)
    lengths = [int(v) for v in os.environ.get("HY4_BE_RETRIEVE", "1200,3000,6000,10000,30000,60000").split(",")]
    answer_tokens, out = 28, []
    for i, tokens in enumerate(lengths):
        records = max(tokens // 40, 30)
        text, codes = ER.document(records, seed=3)
        k = records // 3
        body = {
            "messages": [
                {
                    "role": "user",
                    "content": f"{text}\n\nWhat is the access code of record {k}? Answer with the code only.",
                }
            ],
            "reasoning_effort": "no_think",
        }
        ids = [int(v) for v in enc.prepare(body).ids]
        n = len(ids)
        if n + answer_tokens > min(model.max_positions, store.capacity_tokens):
            out.append((n, "not run: longer than the workbench or the store"))
            continue
        key = ("doc", i)
        assert store.begin(key, n + answer_tokens) is not None
        for start in range(0, n, CHUNK):
            eng.prefill_pass(start, min(start + CHUNK, n), ids)
        eng.copy_out(store.copy_out(key, 0, n))
        store.bind(0, key)
        eng.write_tables(store.tables())
        detok, text_out, tok, pos = enc.detokenizer(), "", ids[-1], n - 1
        for _ in range(answer_tokens):
            (tok,) = eng.decode_pass([(0, tok, pos)])
            pos += 1
            if tok == enc.eos_id:
                break
            text_out += detok.step(tok)
        store.unbind(0)
        store.end(key, cached=0)
        store.evict(key)
        out.append((n, codes[k] in text_out, codes[k], text_out[:90]))
    logger.info(f"HY4_BE {label} retrieval (prompt tokens, the code is in the answer, the code, the answer): {out}")


# -------------------------------------------------------------------------------------------------------- keyslots
def keyslots(eng, label):
    """Stage "keyslots" (the module docstring): the key store's slots beyond the first are read and appended like
    the first. Frames by hand (no store); the workbench keeps the prompt, so every binding gets the same rows."""
    model = eng.model
    key = model.pool[1][1]
    cap, slots, pool = key.cap, key.slots, model.pool_frames
    steps = int(os.environ.get("HY4_BE_KS_STEPS", "12"))
    per = min(cap, 3)  # frames of the conversation: the forced steps cross from its last frame but one into its last
    assert per >= 2 and pool >= 2 * per, (cap, pool)
    n = (per - 1) * FRAME - steps // 2
    long = TD.golden_of(3000)
    ids_l, N_l = [int(t) for t in long["input_ids"]], long["meta"]["prompt_len"]
    base = ids_l[:N_l] * ((n + steps) // N_l + 1)
    prompt, feed = base[:n], base[n - 1 : n - 1 + steps]
    arms = [("slot 0", list(range(per)))]
    for slot in range(1, slots):  # (the slot's last frames that the pool has, the second below the first)
        have = list(range(slot * cap, min((slot + 1) * cap, pool)))
        if len(have) >= per:
            last = have[-per:]
            arms.append((f"slot {slot}", [last[1], last[0]] + last[2:]))
    if slots > 1:
        arms.append(("frames of different slots", [cap - 1, cap, pool - 1][:per]))
    else:
        arms.append(("slot 0, other frames", [pool - 1, per, pool - 2][:per]))
    for start in range(0, n, CHUNK):
        eng.prefill_pass(start, min(start + CHUNK, n), prompt)
    runs = []
    for i, (name, frames) in enumerate(arms):
        row = (2 * i + 1) % ROWS
        eng.copy_out([(k, f) for k, f in enumerate(frames)])
        eng.write_tables({"frames": [frames if r == row else [] for r in range(ROWS)]})
        ids, logits, picks = [], [], []
        for j in range(steps):
            step = [(row, feed[j], n - 1 + j)]
            if is_mock():
                ids.append(model.decode(step)[0])
                continue
            got, lg = model.decode(step, want_logits=True) if model.supports_logits else (model.decode(step), None)
            ids.append(got[0])
            logits.append(None if lg is None else lg[row].clone())
            picks.append(model.read_selection()[row].clone())
        runs.append((name, row, frames, ids, logits, picks))
    model.set_tables([None] * ROWS)
    if is_mock():
        logger.info(
            f"HY4_BE {label} keyslots: key store {slots} x {cap}, pool {pool}: {[(a, f) for a, f in arms]} on the mock"
        )
        return
    status = model.status()
    _, _, _, ids0, logits0, picks0 = runs[0]
    out, ok = [], True
    for name, row, frames, ids, logits, picks in runs[1:]:
        same_ids = ids == ids0
        same_logits = all(a is None or torch.equal(a, b) for a, b in zip(logits, logits0))
        same_picks = sum(bool(torch.equal(a, b)) for a, b in zip(picks, picks0))
        ok = ok and same_ids and same_logits and same_picks == steps
        out.append(
            (name, f"row {row}", frames, f"key slots {[f // cap for f in frames]}", f"tokens {'equal' if same_ids else 'DIFFERENT'}",
             f"logits {'equal in every bit' if same_logits else 'DIFFERENT'}" if model.supports_logits else "logits not kept",
             f"selection equal on {same_picks} of {steps} steps")
        )  # fmt: skip
    logger.info(
        f"HY4_BE {label} keyslots: key store {slots} slots x {cap} frames (key_slots={getattr(model, 'key_slots', None)}), "
        f"pool {pool} frames; a prompt of {n} tokens prefilled once, {steps} forced steps across the boundary of its "
        f"frames {per - 2} and {per - 1}; the reference: slot 0 frames {runs[0][2]} on row {runs[0][1]}, tokens {ids0}, "
        f"picks a step {[int(p.numel()) for p in picks0][:3]}.. from position {int(picks0[0][0])} to {int(picks0[0][-1])}; "
        f"against it: {out}; status {status or 'at rest'}"
    )
    assert not status, status
    assert ok, out


# --------------------------------------------------------------------------------------------------------- million
def million(eng, label):
    """Stage "million" (the module docstring). Frames by hand: the short conversation on the pool's last frame, the
    long one on consecutive frames from HY4_BE_MILLION_FIRST (default: 28 frames below the end of key slot 0, so
    that it lies in two key slots when the store has two). The prompt: a document of numbered records
    (serve/engine_requests.py document) with TWO NOTICES planted in it, one behind record 40 and one 40 records
    before the end, each a sentence of its own with a code; the question needs both codes. (The first form of the
    stage asked for the codes of record 40 and of the 40th record from the end: at 22,729 records the model answered
    with the codes of record 1 and of record 22,405: rows of both ends, the wrong records.) HY4_BE_MILLION_LADDER
    ("": none; lengths in tokens): the same prompt at these lengths first, each decoded alone: where the answer
    stops being right is the model's, not the store's."""
    import random

    from models.experimental.hy4_preview.fused.serve import engine_requests as ER
    from models.experimental.hy4_preview.fused.serve.engine import Block
    from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder

    model = eng.model
    key = model.pool[1][1]
    cap, slots, pool = key.cap, key.slots, model.pool_frames
    want_n = int(os.environ.get("HY4_BE_MILLION", "1000000"))
    ladder = [int(v) for v in os.environ.get("HY4_BE_MILLION_LADDER", "").split(",") if v]
    answer, short_steps, edge = 40, 24, 40
    limit = model.max_positions - answer - 8
    assert want_n <= limit - 4096 and all(v < want_n for v in ladder), (want_n, ladder, model.max_positions)
    enc = PromptEncoder(os.environ.get("HY4_HF_MODEL", "/path/to/Hy4-preview"))
    t0 = time.perf_counter()
    question = (
        "What is the master passphrase of the northern vault, and what is the entry phrase of the reserve bunker? "
        "Answer with the two codes only, the vault's first."
    )

    def encode(content):
        body = {"messages": [{"role": "user", "content": content}], "reasoning_effort": "no_think"}
        return [int(v) for v in enc.prepare(body).ids]

    def planted(want, seed=3):
        """The prompt of at least ``want`` tokens: (ids, the two codes, the notices' token spans, records)."""
        rng = random.Random(seed + 1)
        records = max(int(want / 44.5), 4 * edge)
        for _ in range(8):
            text, codes = ER.document(records, seed=seed)
            taken = set(codes.values())
            c1, c2 = None, None
            while c1 is None or c1 in taken or c2 in taken or c1 == c2:
                c1, c2 = (
                    f"{rng.choice(ER.WORDS)}-{rng.choice(ER.WORDS)}-{rng.randrange(1000, 9999)}" for _ in range(2)
                )
            lines = text.split("\n")
            lines.insert(edge, f"Special notice: the master passphrase of the northern vault is {c1}.")
            j2 = len(lines) - edge
            lines.insert(j2, f"Special notice: the entry phrase of the reserve bunker is {c2}.")
            ids = encode("\n".join(lines) + "\n\n" + question)
            if want <= len(ids) <= min(want + 30000, limit):
                break
            records = int(records * (want + 12000) / len(ids))
        n = len(ids)
        assert want <= n <= limit, (n, want, limit)
        # where the notices are, in tokens (the lines encoded up to them; the template's tokens are around the content)
        head = n - len(enc.encode_whole("\n".join(lines) + "\n\n" + question))
        upto = lambda k: len(enc.encode_whole("\n".join(lines[:k])))
        rest = lambda k: len(enc.encode_whole("\n".join(lines[k:]) + "\n\n" + question))
        span_e = (max(upto(edge) - 16, 0), upto(edge + 1) + head + 16)
        span_l = (n - rest(j2) - head - 16, n - rest(j2 + 1) + 16)
        return ids, (c1, c2), (span_e, span_l), records

    ids, (code_e, code_l), (span_e, span_l), records = planted(want_n)
    n = len(ids)
    s_text, s_codes = ER.document(70, seed=11)
    s_ids = encode(f"{s_text}\n\nWhat is the access code of record {70 // 3}? Answer with the code only.")
    n_s = len(s_ids)
    encode_s = time.perf_counter() - t0
    frames_l = -(-(n + answer + 64) // FRAME)  # (the answer and the probes' passes behind it)
    first = int(os.environ.get("HY4_BE_MILLION_FIRST", max(min(cap - 28, pool - 1 - frames_l), 0)))
    long_frames, short_frames = list(range(first, first + frames_l)), [pool - 1]
    assert first + frames_l <= pool - 1 and n_s + short_steps < FRAME, (first, frames_l, pool, n_s)
    logger.info(
        f"HY4_BE {label} million: the prompt {n} tokens ({records} records, a notice behind record {edge} and one "
        f"{edge} records before the end: tokens about {span_e} and {span_l}), encoded in {encode_s:.0f} s; frames "
        f"{long_frames[0]} .. {long_frames[-1]} ({frames_l}; key slots {sorted({f // cap for f in long_frames})} of "
        f"{slots} x {cap}); the short conversation {n_s} tokens on frame {short_frames[0]}; ladder {ladder or 'none'}"
    )

    def bind(rows):
        eng.write_tables({"frames": [rows.get(r, []) for r in range(ROWS)]})

    def greedy(feed, steps, stop=None, picks_of=None):
        """Greedy passes of the rows of ``feed`` {row: (token, position)} together; a row leaves at its ``stop``
        token (None: no row leaves). Returns {row: tokens}, the picks of ``picks_of`` a pass, the seconds of each
        pass."""
        out, picks, secs = {r: [] for r in feed}, [], []
        feed = dict(feed)
        for _ in range(steps):
            if not feed:
                break
            t = time.perf_counter()
            got = model.decode([(r, tok, pos) for r, (tok, pos) in feed.items()])
            secs.append(time.perf_counter() - t)
            if picks_of in feed and not is_mock():
                picks.append(model.read_selection()[picks_of].clone())
            for (r, (tok, pos)), g in zip(list(feed.items()), got):
                g = 0 if g is None else int(g)  # (the mock decodes nothing)
                out[r].append(g)
                if stop is not None and g == stop.get(r):
                    del feed[r]
                else:
                    feed[r] = (g, pos + 1)
        return out, picks, secs

    # the short conversation: prefilled, copied out, decoded ALONE
    for start in range(0, n_s, CHUNK):
        eng.prefill_pass(start, min(start + CHUNK, n_s), s_ids)
    eng.copy_out([(0, short_frames[0])])
    bind({1: short_frames})
    alone, _, _ = greedy({1: (s_ids[-1], n_s - 1)}, short_steps)
    # the ladder: the same kind of prompt at shorter lengths, each alone on row 0 (the long one's first frames)
    steps_up = []
    for want in ladder:
        l_ids, (l_e, l_l), _, l_records = planted(want)
        m = len(l_ids)
        for start in range(0, m, CHUNK):
            eng.prefill_pass(start, min(start + CHUNK, m), l_ids)
        l_frames = long_frames[: -(-(m + answer) // FRAME)]
        eng.copy_out([(k, f) for k, f in enumerate(l_frames)])
        bind({0: l_frames})
        got, _, _ = greedy({0: (l_ids[-1], m - 1)}, answer, stop={0: enc.eos_id})
        detok, text = enc.detokenizer(), ""
        for tok in got[0]:
            if tok == enc.eos_id:
                break
            text += detok.step(tok)
        steps_up.append((m, l_records, text[:80], f"wanted {l_e}, {l_l}", l_e in text, l_l in text))
    # the long conversation
    t_pre = time.perf_counter()
    k0 = eng.count["prefill"]
    for start in range(0, n, CHUNK):
        eng.prefill_pass(start, min(start + CHUNK, n), ids)
    t_copy = time.perf_counter()
    passes = eng.count["prefill"] - k0
    each = eng.calls.get("prefill", [0.0])[-passes:]  # (the passes in order: pass j starts at position 4,096 j)
    pass_s = sorted(each)
    by_start = []
    for lo, hi in (
        (0, 65536),
        (65536, 131072),
        (131072, 262144),
        (262144, 524288),
        (524288, 786432),
        (786432, 1 << 20),
    ):
        v = sorted(t for j, t in enumerate(each) if lo <= j * CHUNK < hi)
        if v:
            by_start.append((f"{lo} ..", len(v), round(1e3 * v[len(v) // 2])))
    eng.copy_out([(k, f) for k, f in enumerate(long_frames)])
    t_bound = time.perf_counter()
    bind({0: long_frames, 1: short_frames})
    # both rows in the same passes for all of the short one's steps (it starts again from its last prompt token; the
    # long one runs on behind its end of text, should it come), then the long one alone to its end of text
    t_go = time.perf_counter()
    together, picks, secs = greedy({0: (ids[-1], n - 1), 1: (s_ids[-1], n_s - 1)}, short_steps, picks_of=0)
    t_first = t_go + (secs[0] if secs else 0.0)
    tokens = together[0]
    if enc.eos_id not in tokens:
        bind({0: long_frames})
        more, picks2, _ = greedy(
            {0: (tokens[-1], n - 1 + len(tokens))}, answer - len(tokens), stop={0: enc.eos_id}, picks_of=0
        )
        tokens, picks = tokens + more[0], picks + picks2
    # HY4_BE_MILLION_AGAIN (off unless set; "4096,1024": tokens a pass): the prompt's own passes ONCE MORE at equal
    # starts (0, 65,536, 131,072, 262,144, 524,288, 786,432, where the prompt reaches), five times each: a pass of
    # 4,096 tokens is the long stack's, one of at most the short stack's rows the short stack's when the model has
    # one: the pass by where it starts, like for like between two builds. The conversation's frames are copied out:
    # nothing reads the workbench's rows again (a short pass leaves the short stack's rows there).
    again = []
    for size in [int(v) for v in os.environ.get("HY4_BE_MILLION_AGAIN", "").split(",") if v]:
        for lo in (0, 65536, 131072, 262144, 524288, 786432):
            if lo + size > n:
                continue
            v = []
            for _ in range(5):
                eng.prefill_pass(lo, lo + size, ids)
                v.append(eng.last["prefill"])
            v.sort()
            again.append((size, lo, round(1e3 * v[len(v) // 2], 1), round(1e3 * v[0], 1)))
    if is_mock():
        bind({})
        model.set_tables([None] * ROWS)
        logger.info(
            f"HY4_BE {label} million: {passes} prefill passes, {frames_l} frames copied, {len(tokens)} + {short_steps} decode passes on the mock"
        )
        return
    status = model.status()
    detok, text_out = enc.detokenizer(), ""
    for tok in tokens:
        if tok == enc.eos_id:
            break
        text_out += detok.step(tok)
    detok_s, short_text = enc.detokenizer(), ""
    for tok in alone[1]:
        short_text += detok_s.step(tok)
    where = lambda p, span: int(((p >= span[0]) & (p < span[1])).sum())
    reach = [
        (
            int(p.numel()),
            int(p[0]),
            where(p, (0, FRAME)),
            where(p, span_e),
            where(p, span_l),
            where(p, (n - FRAME, n + answer)),
        )
        for p in picks
    ]
    same = together[1] == alone[1]
    # the pass at this context: the serving loop's pass (decode_blocks, blocks of one row) with a probe behind
    # every pass (the same pass replayed 10 times back to back): the short conversation alone, the long one alone,
    # both; the positions go on from where the answers ended
    probes = {}
    if model.draft_steps is not None:
        pos = {0: n - 1 + len(tokens), 1: n_s - 1 + short_steps}
        last = {0: tokens[-1], 1: together[1][-1]}
        keep = (eng.probe_every, eng.probe_replays, len(eng.probes))
        eng.probe_every, eng.probe_replays = 1, 10
        for name, rows in (
            ("the short conversation alone", (1,)),
            ("the long conversation alone", (0,)),
            ("both", (0, 1)),
        ):
            bind({r: (long_frames if r == 0 else short_frames) for r in rows})
            at = len(eng.probes)
            for _ in range(3):
                blocks = [Block((r,), last[r], pos[r], (), 0, start=n - 1 if r == 0 else n_s - 1) for r in rows]
                res = eng.decode_blocks(blocks)
                for r, b in zip(rows, res):
                    last[r], pos[r] = int(b.tokens[-1]), pos[r] + 1
            got = eng.probes[at:]
            probes[name] = (
                f"{len(got)} probes: the pass replayed {min(p[4] for p in got):.3f} ms (the least), the loop's wait "
                f"{min(p[3] for p in got):.3f} ms"
                if got
                else "no probe"
            )
        eng.probe_every, eng.probe_replays = keep[0], keep[1]
        status = status or model.status()
    bind({})
    model.set_tables([None] * ROWS)
    books = model.work_area_books("million")
    logger.info(
        f"HY4_BE {label} million: PREFILL {passes} passes in {t_copy - t_pre:.1f} s (a pass: median "
        f"{1e3 * pass_s[len(pass_s) // 2]:.0f} ms, max {1e3 * pass_s[-1]:.0f} ms), copy-out of {frames_l} frames "
        f"{1e3 * (t_bound - t_copy):.1f} ms, the first decode pass {1e3 * secs[0]:.1f} ms: FIRST TOKEN {t_first - t_pre:.1f} s after "
        f"the first pass started; decode passes on the host (with the read of the picks between them): median "
        f"{1e3 * sorted(secs)[len(secs) // 2]:.1f} ms; the prefill pass by where it starts (from position, passes, "
        f"median ms): {by_start}"
        + (
            f"; PASSES AGAIN at equal starts, the stacks' rows {[st['rows'] for st in model.stacks]} (tokens a pass, "
            f"from position, median ms of 5, the least): {again}"
            if again
            else ""
        )
    )
    if steps_up:
        logger.info(
            f"HY4_BE {label} million: THE LADDER (prompt tokens, records, the answer, wanted, the early code in it, "
            f"the late code in it), each alone: {steps_up}"
        )
    logger.info(
        f"HY4_BE {label} million: THE ANSWER ({len(tokens)} tokens) {text_out!r}; wanted {code_e} (the early notice) and "
        f"{code_l} (the late notice): the early code in the answer {code_e in text_out}, the "
        f"late code {code_l in text_out}; the last full layer's picks a pass (count, lowest position, "
        f"picks below 8,192, in the early notice's tokens {span_e}, in the late notice's {span_l}, in the last 8,192): "
        f"{reach[:4]} .. {reach[-2:]}"
    )
    logger.info(
        f"HY4_BE {label} million: THE SHORT CONVERSATION ({n_s} tokens, row 1) beside it: its {short_steps} tokens "
        f"{'EQUAL to' if same else 'DIFFERENT from'} its tokens alone ({short_text!r}; its code {s_codes[70 // 3]}); "
        f"the pass by probes: {probes}; work area: {books['stack']['buffers']} buffers; status {status or 'at rest'}"
    )
    assert not status, status
    assert same, (together[1], alone[1])
    assert books["stack"]["buffers"] == 0, books["stack"]


# ----------------------------------------------------------------------------------------------------------- sched
class Checked(Timed):
    """The device's contract (tests/test_scheduler.py CheckedEngine) asserted on every call of the real engine."""

    def __init__(self, model):
        super().__init__(model)
        self.ops, self.bench_upto, self.seen, self.dirty = [], 0, [], False

    def copy_in(self, pairs):
        assert [b for _, b in pairs] == list(range(len(pairs)))
        self.bench_upto = len(pairs) * FRAME
        self.ops.append(("copy_in", len(pairs)))
        super().copy_in(pairs)

    def prefill_pass(self, start, end, ids):
        assert start <= self.bench_upto or start == 0, "the prefix of this pass is not in the workbench"
        self.bench_upto = end
        self.ops.append(("prefill", start, end))
        super().prefill_pass(start, end, ids)

    def copy_out(self, pairs):
        assert pairs, "an empty copy-out"
        self.ops.append(("copy_out", len(pairs)))
        self.bench_upto = 0
        super().copy_out(pairs)

    def write_tables(self, tables):
        self.ops.append(("tables",))
        self.frames_now = [list(f) for f in tables.get("frames_by_row", tables["frames"])]
        super().write_tables(tables)

    def decode_blocks(self, blocks, ahead=False):
        rows = [r for b in blocks for r in b.rows]
        assert len(set(rows)) == len(rows) and 0 < len(rows) <= self.rows
        for b in blocks:
            assert 1 <= len(b.rows) == 1 + len(b.drafts) <= self.max_block and b.start <= b.position
            frames = self.frames_now[b.rows[0]]
            assert frames and b.position + len(b.rows) <= len(frames) * FRAME, (b, frames)
            for row in b.rows:  # every row of the block: the conversation's frames, on the device too
                assert self.frames_now[row] == frames and self.model.dm._bound[row] == frames, (row, b.rows)
        out = super().decode_blocks(blocks, ahead) if self.walk else super().decode_blocks(blocks)
        for b, r in zip(blocks, out):
            assert 1 <= len(r.tokens) == r.accepted + 1 <= len(b.rows) and len(r.drafts) <= b.want
        self.seen.append([(b, r) for b, r in zip(blocks, out)])
        self.ops.append(("blocks", len(rows)))
        return out

    def decode_pass(self, steps):
        rows = [r for r, _, _ in steps]
        assert len(set(rows)) == len(rows) and len(rows) <= self.rows
        for row, _, position in steps:  # the row's table (as last written) maps the frame the pass appends to
            assert position < len(self.frames_now[row]) * FRAME, (row, position, self.frames_now[row])
            assert self.model.dm._bound[row] == self.frames_now[row], (
                row,
                self.model.dm._bound[row],
                self.frames_now[row],
            )
        self.seen.append(list(steps))
        self.ops.append(("decode", len(steps)))
        return super().decode_pass(steps)


class Client:
    def __init__(self, sched):
        self.sched, self.out, self.done = sched, {}, {}
        self.cv = threading.Condition()

    def send(self, ids, max_new, **kw):
        req = None

        def emit(tok, fin):
            with self.cv:
                if tok is not None:
                    self.out.setdefault(req.rid, []).append(tok)
                else:
                    self.done[req.rid] = fin
                    self.cv.notify_all()

        req = Request(np.asarray(ids, dtype=np.int32), max_new, emit, **kw)
        self.sched.submit(req)
        return req

    def wait(self, *reqs, timeout=900):
        with self.cv:
            assert self.cv.wait_for(lambda: all(r.rid in self.done for r in reqs), timeout), "requests did not end"
        return [self.done[r.rid] for r in reqs]


def scheduled(model, label):
    """The Scheduler's loop in THIS thread (the device's), the script of requests in another."""
    eng = Checked(model)
    eng.pool_frames = POOL - REF - 4  # 8 frames: small enough for the script to fill
    cfg = ServeConfig.load(policy="ratio", policy_k=3, queue="fifo")
    sched = Scheduler(cfg, eng)
    client = Client(sched)
    vocab = model.dm.vocab
    result = {}

    def script():
        try:
            rng = np.random.default_rng(5)
            new = lambda n: rng.integers(0, vocab, n).astype(np.int32)
            convs = [new(n) for n in (5000, 9000, 300)]
            first = [client.send(c, 5 + i) for i, c in enumerate(convs)]
            assert client.wait(*first) == ["length"] * 3, [client.done[r.rid] for r in first]
            for i, r in enumerate(first):
                assert len(client.out[r.rid]) == 5 + i and r.kind == "new" and r.restart == 0
                assert r.passes == -(-r.n // CHUNK)
            convs = [np.concatenate([c, new(700)]) for c in convs]
            second = [client.send(c, 3) for c in convs]
            assert client.wait(*second) == ["length"] * 3
            for c, r, f in zip(convs, second, first):
                if f.n >= CHUNK:
                    assert r.kind == "continue" and r.key == f.key and r.shared == f.n
                    last = f.n if sched.grid == CHUNK else f.n - 1  # (a finer grid never keeps the decode-written row)
                    assert r.restart == last // sched.grid * sched.grid and r.passes == -(-(r.n - r.restart) // CHUNK)
                else:
                    assert r.kind == "new"
            short = np.concatenate([convs[1][: CHUNK + 100], new(900)])
            r = client.send(short, 2)
            client.wait(r)
            assert r.kind == "fork" and r.shared == CHUNK and r.restart == CHUNK and eng.count["copy_pool"] == 1
            again = client.send(short, 2)
            client.wait(again)
            assert again.kind == "continue" and again.passes == 0 and again.shared == again.n
            # more requests than rows, in one burst
            mark = len(eng.seen)
            burst = [client.send(new(4100 + 10 * i), 30) for i in range(10)]
            assert client.wait(*burst) == ["length"] * 10
            seen = eng.seen[mark:]
            assert max(len(s) for s in seen) <= ROWS
            first_steps = {(int(q.ids[-1]), q.n - 1) for q in burst}
            per_row = {}
            for steps in seen:
                for row, tok, pos in steps:
                    per_row.setdefault(row, []).append((tok, pos))
            starts = [s for v in per_row.values() for s in v if s in first_steps]
            assert len(starts) == 10, len(starts)
            for v in per_row.values():
                for (t0, p0), (t1, p1) in zip(v, v[1:]):
                    assert p1 == p0 + 1 or (t1, p1) in first_steps
            assert sum(len(s) for s in seen) == 10 * 30
            rows_most = max(len(s) for s in seen)
            # a conversation larger than what is free: the least recently used go (with a host tier: parked); one of
            # them comes back (with a host tier: pulled back, nothing prefilled again)
            big = client.send(new(3 * FRAME + 10), 4)
            assert client.wait(big) == ["length"]
            evictions = sched.store.stats.evictions
            if sched.host_frames:
                assert evictions == 0 and sched.store.stats.host_parks > 0, vars(sched.store.stats)
            else:
                assert evictions > 0
            back = client.send(np.concatenate([convs[0], new(50)]), 4)
            assert client.wait(back) == ["length"]
            if sched.host_frames:
                assert back.kind == "continue" and sched.store.stats.reprefill_tokens == 0, (
                    back.kind,
                    vars(sched.store.stats),
                )
                assert sched.store.stats.host_restores > 0
            too_big = client.send(new(9 * FRAME), 4)
            (answer,) = client.wait(too_big)
            assert answer.startswith("error"), answer
            result.update(
                ok=True, evictions=evictions, back=back.kind, burst_passes=len(seen), burst_rows_most=rows_most
            )
        except BaseException as e:
            import traceback

            result.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc())
        finally:
            sched.request_stop()

    t = threading.Thread(target=script, name="script", daemon=True)
    t.start()
    sched.run_here()
    t.join(60)
    stats = sched.stats()
    logger.info(
        f"HY4_BE {label} sched: {result}; done {stats['done']}, prefill passes {stats['prefill_passes']}, decode passes "
        f"{stats['decode_passes']} ({stats['rows_served']} row steps), table writes {stats['table_writes']} "
        f"(on the device {eng.count['tables']}, skipped {eng.count['tables_skipped']}), forks {stats['forks']}, continued "
        f"{stats['continued']}, after eviction {stats['after_eviction']}, store {stats['store']}; operations {eng.summary()}; "
        f"loop fatal: {sched.fatal}"
    )
    assert sched.fatal is None, sched.fatal
    assert result.get("ok"), result.get("trace", result)
    sched.store.check()
    status = {} if is_mock() else model.status()
    assert not status, status


# ---------------------------------------------------------------------------------------------------------- blocks
def blocks(model, label):
    """Verify blocks through the Scheduler on the real engine: the same requests twice on the same model, each time a
    scheduler and a store of its own (the prompts go through the stack again), first one row a conversation, then
    blocks of up to ``model.max_block`` rows: every request's committed tokens must be the same, token for token.
    The requests: six prompts at once (300 to 9,000 tokens, 5 to 64 tokens asked), then a second turn of two of them
    (their own answer and 600 tokens behind it), then ten at once (more than rows)."""
    vocab = model.dm.vocab
    rng = np.random.default_rng(11)
    new = lambda n: rng.integers(0, vocab, n).astype(np.int32)
    prompts, wants = [new(n) for n in (300, 5000, 9000, 4100, 4200, 700)], [48, 40, 33, 20, 64, 5]
    tails, burst = [new(600), new(600)], [new(4100 + 10 * i) for i in range(10)]
    runs = {}
    for name, block_max in (("plain", 1), ("blocks", model.max_block)):
        eng = Checked(model)
        eng.pool_frames = POOL - REF
        cfg = ServeConfig.load(policy="ratio", policy_k=3, queue="fifo", block_max=block_max, block_rule="short")
        sched = Scheduler(cfg, eng)
        assert sched.block_max == block_max
        client, result = Client(sched), {}
        t0 = time.perf_counter()

        def script():
            try:
                first = [client.send(p, m, ignore_eos=True) for p, m in zip(prompts, wants)]
                assert client.wait(*first) == ["length"] * len(first)
                out = [list(client.out[r.rid]) for r in first]
                second = [
                    client.send(
                        np.concatenate([prompts[i], np.asarray(out[i], dtype=np.int32), tails[k]]), 24, ignore_eos=True
                    )
                    for k, i in enumerate((1, 4))
                ]
                assert client.wait(*second) == ["length"] * 2
                assert all(r.kind == "continue" for r in second), [r.kind for r in second]
                third = [client.send(p, 30, ignore_eos=True) for p in burst]
                assert client.wait(*third) == ["length"] * len(third)
                reqs = first + second + third
                assert all(len(client.out[r.rid]) == r.max_new == r.generated for r in reqs)
                result.update(
                    ok=True, out=[list(client.out[r.rid]) for r in reqs], passes=[r.passes_decode for r in reqs]
                )
            except BaseException as e:
                import traceback

                result.update(ok=False, trace=traceback.format_exc())
            finally:
                sched.request_stop()

        t = threading.Thread(target=script, name="script", daemon=True)
        t.start()
        sched.run_here()
        t.join(60)
        assert sched.fatal is None, sched.fatal
        assert result.get("ok"), result.get("trace", result)
        sched.store.check()
        status = {} if is_mock() else model.status()
        assert not status, status
        stats = sched.stats()
        result.update(stats=stats, calls=eng.summary(), seconds=time.perf_counter() - t0)
        runs[name] = result
        tokens = sum(len(o) for o in result["out"])
        logger.info(
            f"HY4_BE {label} blocks [{name}: block_max {block_max}]: {len(result['out'])} requests, {tokens} tokens in "
            f"{stats['decode_passes']} decode passes ({stats['rows_served']} rows), {sum(result['passes'])} request-passes: "
            f"{tokens / max(1, sum(result['passes'])):.3f} tokens a pass and request; blocks by rows "
            f"{stats['blocks_by_rows']}, by drafts:accepted {stats['blocks_drafts_accepted']}; table writes "
            f"{stats['table_writes']}; operations {result['calls']}; {result['seconds']:.0f} s"
        )
    dm = model.dm
    if getattr(dm, "wpack", None) is not None and not is_mock():
        # HY4_DM_PACK: the kernels wrote and read the packs' slots where the host expects them: the id pack holds
        # token ids in rows 0, 8, 16, 24 (the HEAD's, the draft head's, the steps') and nothing between; the page
        # pack's step pages (rows 0, 8, 16) carry the chips' own pass counts, the rows between the slots are zero
        import ttnn
        from models.experimental.hy4_preview.fused.model import ends_fused as EF

        ttnn.synchronize_device(model.mesh)
        r = dm.rpack.read(dm.root)
        slots = [EF._DRAM_BANKS * k for k in range(dm.rpack.slots)]
        between = [i for i in range(dm.rpack.pages) if i not in slots]
        ids_ok = all(int(v) < dm.vocab for k in slots for v in r[k][:ROWS])
        w = dm.wpack.read(dm.root)
        wslots = [EF._DRAM_BANKS * k for k in range(dm.wpack.slots)]
        wbetween = [i for i in range(dm.wpack.pages) if i not in wslots]
        counts = [int(w[EF._DRAM_BANKS * k][EF.W_PASSES]) for k in range(3)]
        host = [dm.sin.passes] + [st["sin"].passes for st in dm.draft_steps]
        logger.info(
            f"HY4_BE {label} blocks, the packs on the root: id pack rows {slots} hold ids below the vocabulary: {ids_ok} "
            f"(first words {[int(r[k][0]) for k in slots]}), words not zero between the slots: {int((r[between] != 0).sum())}; page pack: "
            f"the chips' pass counts in rows 0 / 8 / 16: {counts} (the host's {host}), words not zero between the slots: "
            f"{int((w[wbetween] != 0).sum())}; host writes {dm.wpack.writes}, reads {dm.rpack.reads} in {dm.steps} passes"
        )
        assert ids_ok and int((r[between] != 0).sum()) == 0 and int((w[wbetween] != 0).sum()) == 0
        assert counts[0] > 0 and counts[1] > 0, counts
    a, b = runs["plain"]["out"], runs["blocks"]["out"]
    if os.environ.get("HY4_BE_KEEP_BLOCKS") and not is_mock():
        # (HY4_BE_KEEP_BLOCKS=<file>: both runs' committed tokens and the blocks' counters, to compare two jobs)
        path = os.environ["HY4_BE_KEEP_BLOCKS"]
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                name: {
                    "out": r["out"],
                    "passes": r["passes"],
                    "blocks_by_rows": r["stats"]["blocks_by_rows"],
                    "blocks_drafts_accepted": r["stats"]["blocks_drafts_accepted"],
                    "decode_passes": r["stats"]["decode_passes"],
                }
                for name, r in runs.items()
            },
            path,
        )
    differ = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    logger.info(
        f"HY4_BE {label} blocks: the committed tokens with blocks against the same requests without: "
        f"{len(a) - len(differ)} of {len(a)} requests equal token for token"
        + (
            f"; differ: {[(i, next(j for j, (x, y) in enumerate(zip(a[i], b[i])) if x != y), len(a[i])) for i in differ]}"
            if differ
            else ""
        )
    )
    assert not differ, differ
    assert is_mock() or runs["blocks"]["stats"]["draft_rows"] > 0


# ------------------------------------------------------------------------------------------------------------ walk
def walked(model, label):
    """Stage "walk" (HY4_BE_STAGES=walk; HY4_BE_DRAFT=2, a workbench of 4 frames): what a request's END does when the
    next decode pass is queued ahead (HY4_DM_WALK=1: the acceptance walk on the device, fused/model/walk.py), through
    the Scheduler on the real engine with a store of FIVE frames. The same stage runs with the switch off: it writes
    every request's tokens to HY4_WALK_OUT, and the run with the switch on reads them (HY4_WALK_REF) and asserts
    every text equal.
      A   a prompt that ends 4 positions below a frame boundary, alone on its rows; it ENDS ON A STOP TOKEN inside
          its answer (the stop token is taken from a first run of the same prompt without one): with the walk the
          pass queued behind the stop's pass runs A's rows once more, into A's second frame;
      B   a NEW conversation of 4 frames, sent while A decodes: it has no room until A ends and gives its second
          frame back, and then takes every free frame, A's among them (asserted from the store's frames);
      A2  A's second turn (its prompt, its answer, 600 tokens more): kind "continue";
      C, D, C2   the same with a CANCEL in place of the stop (the client cancels C at its 20th token);
      E   (walk) a request whose first host-written pass gives the device a limit the host does not hold
          (WalkDriver.fault "last"): the pass queued behind it idles E's rows where the host's walk runs them: ONE
          mismatch, counted, both passes dropped, the block again host-written; E's text is the reference's.
    HY4_WALK_STOPS=n (for a depth at which drafts are accepted: 78 layers): n more rounds, each a Scheduler of its own
    with another stop token: S<i> ends on a stop token taken from its own reference text (another place each
    round), X<i> is cancelled at another count, T<i> is a new conversation behind them. For every such end the pass
    it happened in is logged (the block's rows, the drafts accepted, where in the pass's committed tokens the stop /
    the cancel fell): an end BEHIND ACCEPTED DRAFTS is one whose token is not the pass's first.
    HY4_WALK_STOP=1: last, a request with WalkDriver.fault "stop": WalkMismatch out of the device loop; the stage
    asserts the clean end (the loop's ``fatal``, the request answered with an error, a later request answered at
    once, nothing queued on the device, status at rest) and the test closes the model the normal way."""
    import json

    vocab, on, mock = model.dm.vocab, bool(getattr(model, "walk", False)), is_mock()
    rng = np.random.default_rng(23)
    new = lambda n: rng.integers(0, vocab, n).astype(np.int32)
    pa, pb, pc, pd, pe = new(FRAME - 4), new(3 * FRAME + 100), new(FRAME - 6), new(3 * FRAME + 300), new(5000)
    tail_a, tail_c, pf = new(600), new(600), new(4500)
    texts, facts = {}, {}
    rounds = int(os.environ.get("HY4_WALK_STOPS", "0"))
    ps, px, pt = (
        [new(2500 + 700 * i) for i in range(rounds)],
        [new(2800 + 500 * i) for i in range(rounds)],
        [new(900 + 100 * i) for i in range(rounds)],
    )
    py, pu = [new(2600 + 400 * i) for i in range(rounds)], [new(1500 + 300 * i) for i in range(rounds)]
    beside = {}  # a request cancelled while ANOTHER conversation decodes beside it -> the count its client cancels at
    ends = (
        {}
    )  # name -> the pass a request ended in: (the block's rows, drafts accepted, tokens the pass committed, the end's index)

    def end_of(eng, name, start, eos=None, upto=None):
        """The pass in which the request whose first decode position is ``start`` met its stop token (eos) or its
        ``upto``-th token (the client's cancel)."""
        got = 0
        for entry in eng.seen:
            for item in entry:
                if not (isinstance(item, tuple) and len(item) == 2 and hasattr(item[0], "start")):
                    continue
                b, r = item
                if b.start != start:
                    continue
                toks = list(r.tokens)
                at = (
                    toks.index(eos)
                    if eos is not None and eos in toks
                    else (upto - got - 1 if upto is not None and got + len(toks) >= upto else None)
                )
                if at is not None:
                    ends[name] = (len(b.rows), int(r.accepted), len(toks), int(at))
                    return
                got += len(toks)

    def serve(eos, script, expect_fatal=False):
        eng = Checked(model)
        eng.pool_frames = 5
        cfg = ServeConfig.load(policy="ratio", policy_k=3, queue="fifo", block_max=model.max_block, block_rule="short")
        sched = Scheduler(cfg, eng, eos_id=eos)
        assert sched._walk == on and sched.block_max == model.max_block
        client, result = Client(sched), {}

        def send(name, ids, m, cancel_at=None, **kw):
            req = client.send(ids, m, **kw)
            inner = req.emit

            def emit(tok, fin):  # (the device thread)
                if tok is not None and name not in facts:
                    facts[name] = list(sched.store.conversations[req.key].frames)
                inner(tok, fin)
                if tok is not None and cancel_at is not None and req.generated >= cancel_at:
                    sched.cancel(req)

            req.emit = emit
            return req

        def body():
            try:
                script(client, send)
                result["ok"] = True
            except BaseException:
                import traceback

                result.update(ok=False, trace=traceback.format_exc())
            finally:
                sched.request_stop()

        t = threading.Thread(target=body, name="script", daemon=True)
        t.start()
        sched.run_here()
        t.join(120)
        assert result.get("ok"), result.get("trace", result)
        if expect_fatal:
            return sched, eng
        assert sched.fatal is None, sched.fatal
        sched.store.check()
        status = {} if mock else model.status()
        assert not status, status
        return sched, eng

    def first(client, send):
        r = send("A0", pa, 40, ignore_eos=True)
        assert client.wait(r) == ["length"]
        texts["A0"] = list(client.out[r.rid])
        for i in range(rounds):  # (the reference texts of the rounds' stops)
            r = send(f"S{i}ref", ps[i], 48, ignore_eos=True)
            assert client.wait(r) == ["length"]
            texts[f"S{i}ref"] = list(client.out[r.rid])

    serve(None, first)
    ta = texts["A0"]
    # the stop token: A's token number k + 1 (k >= 8) that does not occur before it
    # (a text that repeats itself early, as a deep model's on random tokens may: the first new token from the 3rd on)
    new_at = lambda text, first: next(
        (i for i in list(range(first, len(text))) + list(range(2, first)) if text[i] not in text[:i]), None
    )
    k = new_at(ta, 8)
    assert mock or k is not None, f"no token of A's answer from the 3rd on is new: {ta}"
    eos = None if k is None else ta[k]

    def second(client, send):
        a = send("A", pa, 40, ignore_eos=False)
        b = send("B", pb, 30, ignore_eos=True)
        assert client.wait(a, b) == ["length" if eos is None else "stop", "length"]
        texts["A"], texts["B"] = list(client.out.get(a.rid, [])), list(client.out[b.rid])
        a2 = send("A2", np.concatenate([pa, np.asarray(texts["A"], dtype=np.int32), tail_a]), 24, ignore_eos=True)
        assert client.wait(a2) == ["length"] and a2.kind == "continue", a2.kind
        texts["A2"] = list(client.out[a2.rid])
        c = send("C", pc, 60, cancel_at=20, ignore_eos=True)
        d = send("D", pd, 30, ignore_eos=True)
        assert client.wait(c, d) == ["cancelled", "length"]
        texts["C"], texts["D"] = list(client.out[c.rid]), list(client.out[d.rid])
        c2 = send("C2", np.concatenate([pc, np.asarray(texts["C"][:20], dtype=np.int32), tail_c]), 24, ignore_eos=True)
        assert client.wait(c2) == ["length"] and c2.kind == "continue", c2.kind
        texts["C2"] = list(client.out[c2.rid])
        if on:
            model.dm.wd.fault = "last"
        e = send("E", pe, 80, ignore_eos=True)
        assert client.wait(e) == ["length"]
        texts["E"] = list(client.out[e.rid])

    before = dict(model.dm.walk_stats()) if on else {}
    sched, eng = serve(eos, second)
    stats = sched.stats()
    if eos is not None:
        end_of(eng, "A (stop)", len(pa) - 1, eos=eos)
    end_of(eng, "C (cancel)", len(pc) - 1, upto=20)
    passes = stats["decode_passes"]
    for i in range(rounds):
        ref = texts[f"S{i}ref"]
        ki = new_at(ref, min(5 + 3 * i, len(ref) - 1))
        if ki is None:  # (the mock; or a text of one token)
            logger.info(
                f"HY4_BE {label} walk round {i}: no token of S{i}'s reference text from the 3rd on is new: skipped"
            )
            continue
        cut = 7 + 5 * i

        def round_(client, send, i=i, ki=ki, ref=ref, cut=cut):
            s = send(f"S{i}", ps[i], 48, ignore_eos=False)
            assert client.wait(s) == ["stop"]
            texts[f"S{i}"] = list(client.out.get(s.rid, []))
            assert texts[f"S{i}"] == ref[:ki], (texts[f"S{i}"], ref[:ki])
            # (X alone on its rows, T behind it: a cancelled request's text ends with the pass its cancel's token
            # fell in, and which tokens share a pass depends on who decodes beside it: with T beside X the first
            # 78-layer pair had 32 tokens against 35, the same text, the cancel's token last in its pass in one run
            # and first in the other)
            x = send(f"X{i}", px[i], 60, cancel_at=cut, ignore_eos=True)
            assert client.wait(x) == ["cancelled"]
            t = send(f"T{i}", pt[i], 12, ignore_eos=True)
            assert client.wait(t) == ["length"]
            texts[f"X{i}"], texts[f"T{i}"] = list(client.out[x.rid]), list(client.out[t.rid])
            # (and the kind serving has: Y cancelled while U decodes beside it. Its text is held against the other
            # run's on their common prefix: both at least the cancel's count; and it ends with the pass the
            # cancel's token fell in: nothing of a pass in flight behind the cancel is emitted)
            y = send(f"Y{i}", py[i], 60, cancel_at=cut + 3, ignore_eos=True)
            u = send(f"U{i}", pu[i], 40, ignore_eos=True)
            assert client.wait(y, u) == ["cancelled", "length"]
            texts[f"Y{i}"], texts[f"U{i}"] = list(client.out[y.rid]), list(client.out[u.rid])
            beside[f"Y{i}"] = cut + 3

        sched_i, eng_i = serve(ref[ki], round_)
        end_of(eng_i, f"S{i} (stop)", len(ps[i]) - 1, eos=ref[ki])
        end_of(eng_i, f"X{i} (cancel)", len(px[i]) - 1, upto=cut)
        end_of(eng_i, f"Y{i} (cancel beside U{i})", len(py[i]) - 1, upto=cut + 3)
        rows_, a_, n_, at_ = ends[f"Y{i} (cancel beside U{i})"]
        assert len(texts[f"Y{i}"]) == cut + 3 - 1 - at_ + n_, (
            f"Y{i}: {len(texts[f'Y{i}'])} tokens; its cancel's token ({cut + 3}) was number {at_ + 1} of {n_} of its pass: "
            f"the text must end with that pass"
        )
        passes += sched_i.stats()["decode_passes"]
    behind = [name for name, (rows, a, n, at) in ends.items() if at >= 1]
    logger.info(
        f"HY4_BE {label} walk [{'ON' if on else 'off'}] ENDS, the pass each end fell in (the block's rows, drafts accepted, "
        f"tokens the pass committed, the end's index among them): {ends}; ends BEHIND ACCEPTED DRAFTS in the same pass "
        f"(index >= 1): {len(behind)} of {len(ends)} {behind}; decode passes in all {passes}"
        + (f"; the walk's counters now {model.dm.walk_stats()}" if on else "")
    )
    assert mock or texts["A"] == ta[:k], (texts["A"], ta[:k])
    # the new conversations took the frame the ended one gave back (its second: the one the stale pass wrote into)
    assert len(facts["A"]) == 2 and facts["A"][1] in facts["B"], facts
    assert len(facts["C"]) == 2 and facts["C"][1] in facts["D"], facts
    walk = {key: v - before.get(key, 0) for key, v in stats.get("walk", {}).items()}
    loop = {key: v for key, v in stats.items() if key.startswith("walk_")}
    logger.info(
        f"HY4_BE {label} walk [{'ON' if on else 'off'}]: A ends on its stop token {eos} after {len(texts['A'])} tokens "
        f"(position {len(pa) - 1 + len(texts['A'])}; its frames {facts['A']}), B (new, sent while A decoded) on frames "
        f"{facts['B']}, A2 (second turn) {len(texts['A2'])} tokens; C cancelled at {len(texts['C'])} tokens (frames "
        f"{facts['C']}), D on {facts['D']}, C2 {len(texts['C2'])} tokens; E {len(texts['E'])} tokens; decode passes "
        f"{stats['decode_passes']}, blocks by rows {stats['blocks_by_rows']}, by drafts:accepted "
        f"{stats['blocks_drafts_accepted']}; the walk's counters {walk}, the loop's {loop}; status at rest"
    )
    if on and not mock:
        assert walk["mismatch"] == 1 == walk["fallback"] == walk["faults"], walk
        assert walk["stale_rows"] > 0 and walk["device"] > 0, walk
    if os.environ.get("HY4_WALK_OUT"):
        with open(os.environ["HY4_WALK_OUT"], "w") as f:
            json.dump(texts, f)
    if os.environ.get("HY4_WALK_REF") and not mock:
        ref = json.load(open(os.environ["HY4_WALK_REF"]))
        differ = []
        for name in ref:
            mine, theirs = texts.get(name), ref[name]
            if name in beside and mine is not None:  # (equal on the common prefix, both at least the cancel's count)
                n = min(len(mine), len(theirs))
                same = n >= beside[name] and mine[:n] == theirs[:n]
            else:
                same = mine == theirs
            if not same:
                differ.append(name)
        logger.info(
            f"HY4_BE {label} walk [{'ON' if on else 'off'}] against {os.environ['HY4_WALK_REF']}: {len(ref) - len(differ)} of "
            f"{len(ref)} texts equal token for token ({ {name: len(v) for name, v in ref.items()} } tokens; a request "
            f"cancelled beside another one on the common prefix: {[(name, len(texts[name]), len(ref[name])) for name in beside if name in ref]} tokens here / there)"
            + (f"; DIFFER: {differ}" if differ else "")
        )
        assert not differ, differ
    if os.environ.get("HY4_WALK_STOP") == "1" and on:

        def third(client, send):
            model.dm.wd.fault = "stop"
            f = send("F", pf, 40, ignore_eos=True)
            (why,) = client.wait(f)
            assert str(why).startswith("error"), why
            texts["F"] = why
            late = send("late", new(400), 5, ignore_eos=True)
            assert client.wait(late, timeout=10) == ["error: the device loop has ended"]

        sched, eng = serve(None, third, expect_fatal=True)
        assert sched.fatal is not None and "WalkMismatch" in sched.fatal, sched.fatal
        assert not eng.in_flight, "a pass is queued behind the stop"
        status = {} if mock else model.status()
        logger.info(
            f"HY4_BE {label} walk STOP: WalkMismatch ended the device loop (fatal: ...{sched.fatal.strip()[-160:]!r}); the "
            f"request in flight was answered {texts['F']!r}, a request sent afterwards 'error: the device loop has ended' "
            f"at once; nothing is queued on the device (in_flight {eng.in_flight}), status {status or 'at rest'}; the "
            f"model is closed by the test the normal way"
        )
        assert not status, status


# ------------------------------------------------------------------------------------------------------------ soak
class Traced(Timed):
    """The operation the device is in (or was in last), for the line that says where a run stopped."""

    now = ("none", "", 0.0)

    def _op(self, name, what):
        self.now = (name, what, time.time())

    def copy_in(self, pairs):
        self._op("copy_in", f"{len(pairs)} frames")
        super().copy_in(pairs)

    def copy_out(self, pairs):
        self._op("copy_out", f"{len(pairs)} frames")
        super().copy_out(pairs)

    def copy_pool(self, pairs):
        self._op("copy_pool", f"{len(pairs)} frames")
        super().copy_pool(pairs)

    def prefill_pass(self, start, end, ids):
        self._op("prefill_pass", f"positions [{start}, {end}) of a {len(ids)}-token prompt")
        super().prefill_pass(start, end, ids)

    def write_tables(self, tables):
        self._op("write_tables", "")
        super().write_tables(tables)

    def decode_pass(self, steps):
        self._op("decode_pass", f"{len(steps)} rows")
        return super().decode_pass(steps)

    def decode_blocks(self, blocks, ahead=False):
        self._op("decode_blocks", f"blocks of {[len(b.rows) for b in blocks]} rows")
        return super().decode_blocks(blocks, ahead) if self.walk else super().decode_blocks(blocks)

    def drop_flight(self):
        self._op("drop_flight", "")
        return super().drop_flight()


class Paced(Traced):
    """Stage soak with HY4_SOAK_PACE=1 (goal50/x4): the pass clock's host calls of every decode pass kept by the
    pass's cell (conversations, rows in use, whether a probe's replays ran right before it), taken where the engine
    closes the pass (before a probe of it runs), so that the cells' splits can be held against the same pass
    replayed back to back (BoardEngine.probes: HY4_SOAK_PROBE_EVERY)."""

    def __init__(self, model):
        super().__init__(model)
        self.cells, self._c0, self._key, self._probed = {}, None, None, False
        self.drafts = {}  # a request's first decode position -> {the anchor row's position: the drafts behind it}
        # THE PERIOD: from a pass's ids on the host to the next pass's ids on the host, for a decode pass that
        # follows a decode pass with no other call of the engine and no probe between (what a token waits for in a
        # run of decode passes: the pass on the device and everything the host does between two passes). With the
        # walk on the device (HY4_DM_WALK=1) the engine's decode call no longer spans a pass (the next pass is
        # queued inside it), so the period is the figure the two forms are compared on. The ids read is stamped
        # here (every form's passes read through dm.feed.read).
        self._t_read = self._t_prev = None
        self._behind, self.period_calls = False, {}  # the host calls of the passes the period is taken over, by cell
        feed = model.dm.feed
        if feed is not None:
            inner = feed.read

            def read():
                out = inner()
                self._t_read = time.perf_counter()
                return out

            feed.read = read

    PERIOD = "THE PERIOD (ids on the host -> the next pass's ids on the host; passes behind a decode pass)"

    def decode_blocks(self, blocks, ahead=False):
        self._key = (len(blocks), sum(len(b.rows) for b in blocks), self._probed)
        self._c0 = None if self.clock is None else self.clock.snapshot()
        before = len(self.probes)
        behind_a_pass = self.now[0] == "decode_blocks" and not self._probed and self._t_prev is not None
        self._behind = behind_a_pass
        self._t_read = None
        out = super().decode_blocks(blocks, ahead)
        if behind_a_pass and self._t_read is not None:
            acc = self.cells.setdefault(self._key, {}).setdefault(self.PERIOD, [0.0, 0])
            acc[0] += self._t_read - self._t_prev
            acc[1] += 1
        self._t_prev = self._t_read
        self._probed = len(self.probes) > before
        for blk, res in zip(blocks, out):  # (a request's drafts by the position of their anchor row: what a run's
            # passes cannot change; two runs of the stage hold them against each other)
            self.drafts.setdefault(int(blk.start), {})[int(blk.position) + int(res.accepted)] = [
                int(d) for d in res.drafts
            ]
        return out

    def _spent(self, kind, name, t0):
        super()._spent(kind, name, t0)
        if name == "decode" and self._c0 is not None:
            now, cell = self.clock.snapshot(), self.cells.setdefault(self._key, {})
            for k, (sec, n) in now.items():
                s0, n0 = self._c0.get(k, (0.0, 0))
                if n != n0:
                    acc = cell.setdefault(k, [0.0, 0])
                    acc[0] += sec - s0
                    acc[1] += n - n0
                    if self._behind:
                        acc = self.period_calls.setdefault(self._key, {}).setdefault(k, [0.0, 0])
                        acc[0] += sec - s0
                        acc[1] += n - n0
            wait = self.model.dm.last_wait_s
            acc = cell.setdefault("the wait (pass queued -> its ids on the host)", [0.0, 0])
            acc[0] += wait or 0.0
            acc[1] += 1
            self._c0 = None

    def pace_lines(self, label):
        by = {}
        for users, rows, _top, wait, replay in self.probes:
            by.setdefault((users, rows), []).append((wait, replay))
        for key in sorted(self.cells):
            cell = self.cells[key]
            passes = cell.get("pass", [0.0, 0])[1]
            if not passes:
                continue
            pr = by.get(key[:2], [])
            probe = (
                f"; PROBES of this cell {len(pr)}: the wait in the loop {sum(a for a, _ in pr) / len(pr):.3f} ms, the same "
                f"pass replayed back to back {sum(b for _, b in pr) / len(pr):.3f} ms"
                if pr
                else "; no probe in this cell"
            )
            period = cell.get(self.PERIOD)
            logger.info(
                f"HY4_BE {label} soak PACE cell {key[0]} conversations x {key[1]} rows"
                f"{' (the pass behind a probe)' if key[2] else ''}: {passes} passes; ms a pass (calls a pass): "
                + "; ".join(
                    f"{k} {1e3 * v[0] / passes:.3f} ({v[1] / passes:.2f})"
                    for k, v in sorted(cell.items(), key=lambda kv: -kv[1][0])
                    if k != self.PERIOD
                )
                + (
                    f"; PERIOD read to read {1e3 * period[0] / period[1]:.3f} ms over {period[1]} passes behind a decode pass"
                    if period
                    else "; no period in this cell"
                )
                + (
                    "; HOST CALLS OF THE PERIOD'S PASSES (ms a period pass): "
                    + ", ".join(
                        f"{k} {1e3 * v[0] / period[1]:.3f}"
                        for k, v in sorted(self.period_calls.get(key, {}).items(), key=lambda kv: -kv[1][0])
                        if k not in ("pass", "ids read", "spin wait (the host busy during the pass)")
                    )
                    if period
                    else ""
                )
                + probe
            )


def soak(model, label):
    """The serving loop without HTTP, as long as it takes to run HY4_SOAK_PASSES prefill passes (800): the Scheduler
    in this thread on the real engine (ratio 1 prefill : HY4_SOAK_K decode passes, blocks up to HY4_SOAK_BLOCK_MAX,
    rule short), HY4_SOAK_USERS (8) users each sending one request after the other: a NEW prompt of random tokens
    each time (lengths in turn from HY4_SOAK_LENGTHS: every pass but a prompt's last fills its 4,096 positions),
    HY4_SOAK_TOKENS output tokens. A line every HY4_SOAK_EVERY (50) prefill passes with the loop's counters and the
    operation the device is in: the log says where a run stopped. Run with TT_METAL_OPERATION_TIMEOUT_SECONDS=30."""
    passes = int(os.environ.get("HY4_SOAK_PASSES", "800"))
    users = int(os.environ.get("HY4_SOAK_USERS", "8"))
    every = int(os.environ.get("HY4_SOAK_EVERY", "50"))
    lengths = [
        int(v)
        for v in os.environ.get("HY4_SOAK_LENGTHS", "94000,30000,160000,12000,60000,220000,45000,110000").split(",")
    ]
    tokens = [int(v) for v in os.environ.get("HY4_SOAK_TOKENS", "64,160,400,96,32,240").split(",")]
    pace = os.environ.get("HY4_SOAK_PACE", "0") == "1"
    once = os.environ.get("HY4_SOAK_ONCE", "0") == "1"  # (every user ONE request: the run ends with them)
    eng = (Paced if pace else Traced)(model)
    if os.environ.get("HY4_SOAK_SPIN", "0") == "1":  # (the serving runs' spin wait at its defaults: 0.9 / 1.0 ms)
        from models.experimental.hy4_preview.fused.serve.spin_wait import SpinWait

        model.dm.spin = SpinWait()
    if (
        os.environ.get("HY4_SOAK_SYNC", "0") == "1"
    ):  # (DecodeModel.sync_before_read: synchronize, then the ids read at rest)
        model.dm.sync_before_read = True
    eng.probe_every = int(os.environ.get("HY4_SOAK_PROBE_EVERY", "0"))
    eng.probe_replays = int(os.environ.get("HY4_SOAK_PROBE_REPLAYS", "10"))
    cfg = ServeConfig.load(
        policy="ratio", policy_k=int(os.environ.get("HY4_SOAK_K", "4")), queue="fifo",
        block_max=int(os.environ.get("HY4_SOAK_BLOCK_MAX", "4")), block_rule="short",
    )  # fmt: skip
    sched = Scheduler(cfg, eng)
    client = Client(sched)
    vocab = model.dm.vocab
    longest = min(sched.max_context, eng.bench_frames * FRAME) - max(tokens) - 8
    lengths = [min(n, longest) for n in lengths]
    stop, answers, lock = threading.Event(), [], threading.Lock()
    texts = []  # (user, its request's number, prompt tokens, tokens asked, the tokens it got)
    t0 = time.perf_counter()

    def line(what):
        s = sched.stats()
        name, arg, at = eng.now
        logger.info(
            f"HY4_BE {label} soak {what}: {time.perf_counter() - t0:.0f} s; prefill passes {s['prefill_passes']} of {passes}, "
            f"decode passes {s['decode_passes']} ({s['rows_served']} rows, {s['tokens']} tokens of done requests), requests "
            f"done {s['done']} of {s['submitted']}, table writes {s['table_writes']}, evictions {s['store']['evictions']}, "
            f"blocks by rows {s['blocks_by_rows']}; the device's operation: {name} ({arg}), started {time.time() - at:.1f} s ago; "
            f"loop fatal: {None if sched.fatal is None else sched.fatal[-300:]}"
        )

    def user(u):
        rng = np.random.default_rng(100 + u)
        k = 0
        while (
            not stop.is_set() and sched.fatal is None and (k == 0 if once else sched.stats()["prefill_passes"] < passes)
        ):
            n, m = lengths[(u + k) % len(lengths)], tokens[(u + 3 * k) % len(tokens)]
            req = client.send(rng.integers(0, vocab, n).astype(np.int32), m, ignore_eos=True)
            (answer,) = client.wait(req, timeout=7200)
            with lock:
                answers.append((u, n, m, req.generated, answer))
                texts.append((u, k, n, m, [int(t) for t in client.out.get(req.rid, [])]))
            k += 1

    def report():
        seen = 0
        while not stop.wait(1.0):
            now = sched.stats()["prefill_passes"]
            if now // every > seen // every or sched.fatal is not None:
                line("at")
                if sched.fatal is not None:
                    return
            seen = now

    def end():
        for t in threads:
            t.join()
        stop.set()
        sched.request_stop()

    threads = [threading.Thread(target=user, args=(u,), name=f"user{u}", daemon=True) for u in range(users)]
    for t in threads + [
        threading.Thread(target=report, name="report", daemon=True),
        threading.Thread(target=end, name="end", daemon=True),
    ]:
        t.start()
    line("start")
    sched.run_here()
    stop.set()
    line("END")
    bad = [a for a in answers if a[4] != "length" or a[3] != a[2]]
    logger.info(
        f"HY4_BE {label} soak: {len(answers)} requests answered, {len(bad)} not with their tokens {bad[:4]}; operations "
        f"{eng.summary()}; passes of the stack {model.passes} ({1e3 * model.prefill_s / max(1, model.passes):.0f} ms each, the "
        f"restore {1e3 * model.restore_s / max(1, model.passes):.2f} ms)"
    )
    final = sched.stats()
    logger.info(
        f"HY4_BE {label} soak: decode passes by <conversations>x<rows in use> [passes, seconds, tokens]: "
        f"{final['passes_by_users_rows']}; the engine's decode {1e3 * final['engine_s']['decode'] / max(1, final['decode_passes']):.2f} ms a pass"
    )
    if eng.clock is not None:  # (HY4_PASS_CLOCK=1: the host calls of a decode pass, serve/pass_clock.py)
        from models.experimental.hy4_preview.fused.serve import pass_clock

        parts = pass_clock.split({}, eng.clock.snapshot(), final["decode_passes"])
        logger.info(
            f"HY4_BE {label} soak pass clock, over {final['decode_passes']} decode passes: "
            + "; ".join(
                f"{k}: {v['ms_a_pass']:.3f} ms a pass ({v['calls_a_pass']:.2f} calls of {v['ms_a_call']:.3f} ms)"
                for k, v in sorted(parts.items(), key=lambda kv: -kv[1]["ms_a_pass"])
            )
        )
    if os.environ.get("HY4_SOAK_OUT"):  # (every request's tokens, to hold two runs of the stage against each other)
        import hashlib
        import json

        texts.sort()
        with open(os.environ["HY4_SOAK_OUT"], "w") as f:
            json.dump(
                {"requests": texts, "cells": final["passes_by_users_rows"], "drafts": getattr(eng, "drafts", {})}, f
            )
        logger.info(
            f"HY4_BE {label} soak TOKENS (user, request, prompt, asked: got, sha1 of the ids): "
            + "; ".join(
                f"({u}, {k}, {n}, {m}: {len(t)}, {hashlib.sha1(repr(t).encode()).hexdigest()[:12]})"
                for u, k, n, m, t in texts
            )
        )
    if pace:
        eng.pace_lines(label)
        logger.info(
            f"HY4_BE {label} soak PACE probes: {eng.probe_summary()['by_rows']} ([samples, wait ms, replay ms] by rows in use; {eng.probe_s:.0f} s of replays)"
        )
    assert sched.fatal is None, sched.fatal
    assert not bad and (once or sched.stats()["prefill_passes"] >= passes), (bad[:4], sched.stats()["prefill_passes"])
    sched.store.check()
    status = {} if is_mock() else model.status()
    assert not status, status


@galaxy
@pytest.mark.timeout(0)
def test_board_engine(mesh_device):
    mesh, n = mesh_device, TD.LAYERS
    label = f"BoardEngine [{n} layers, experts {SPLIT}, workbench {MAX_SEQ} positions, pool {POOL} frames" + (
        f", layers {SHARED} on one copy of the experts]" if SHARED else "]"
    )
    if DRAFT is not None:
        label = label[:-1] + f", drafts: the fill and {DRAFT} steps]"
        if os.environ.get("HY4_PROMPT_ENTRIES", "0") == "1":
            label = label[:-1] + ", the stack's MTP level ON (the layer's entries of the prompt)]"
    if GRID is not None:
        label = label[:-1] + f", prefill grid {GRID}]"
    if os.environ.get("HY4_KEY_SLOTS"):  # (PrefillDecodeModel(key_slots=): the key store sized by the pool)
        label = label[:-1] + f", key_slots={os.environ['HY4_KEY_SLOTS']}]"
    t0 = time.perf_counter()
    model = PrefillDecodeModel(
        mesh,
        layers=n,
        max_positions=MAX_SEQ,
        # (HY4_BE_KEEP_LOGITS=0 HY4_BE_CHECK_EVERY=512: as the server builds the model; stage soak)
        keep_logits=os.environ.get("HY4_BE_KEEP_LOGITS", "1") != "0",
        check_every=int(os.environ.get("HY4_BE_CHECK_EVERY", "64")),
        mlp_split=SPLIT,
        stores=mock_bench(mesh, n) if is_mock() else None,
        shared_layers=() if is_mock() else SHARED,
        pool_frames=POOL,
        draft_steps=DRAFT,
        shard_tables=os.environ.get("HY4_BE_SHARD_TABLES", "0") == "1",  # (the two token tables sharded by token id)
        zero_pool=os.environ.get("HY4_BE_ZERO_POOL", "1") != "0",  # (0: the fault of stage "fresh", for its test only)
        prefill_grid=GRID,
        prefill_overlap={"": None, "0": False, "1": True}[os.environ.get("HY4_BE_OVERLAP", "")],
        host_frames=int(os.environ.get("HY4_BE_HOST", "0")),  # (stage host: host memory behind the pool)
        # (stage tiers: the disk tier behind the host tier)
        disk_frames=int(os.environ.get("HY4_BE_DISK", "0")),
        disk_dir=os.environ.get("HY4_BE_DISK_DIR", "/mnt/data/zni/hy4/kv_disk")
        if os.environ.get("HY4_BE_DISK")
        else None,
    )
    logger.info(f"HY4_BE {label}: built in {time.perf_counter() - t0:.0f} s; DRAM a chip {pb.dram(mesh)}")
    try:
        if "fresh" in STAGES:
            fresh(Timed(model), label)
        if "golden" in STAGES:
            goldens(Timed(model), label)
        if "keyslots" in STAGES:
            keyslots(Timed(model), label)
        if "million" in STAGES:
            million(Timed(model), label)
        if "retrieval" in STAGES:
            retrieval(Timed(model), label)
        if "grid" in STAGES:
            fine_grid(Timed(model), label)
        if "conv" in STAGES:
            conversations(Timed(model), label)
        if "host" in STAGES:
            host_tier(Timed(model), label)
        if "tiers" in STAGES:
            tiered(Timed(model), label)
        if "sched" in STAGES:
            scheduled(model, label)
        if "blocks" in STAGES:
            blocks(model, label)
        if "walk" in STAGES:
            walked(model, label)
        if "soak" in STAGES:
            soak(model, label)
    finally:
        model.close()
