# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""model/prefill_decode_model.py PrefillDecodeModel: the object a serving loop drives, with both ways into a
conversation (``prefill``: the prefill stack's pass; ``step``: the decode pass), both weight sets resident.

    HY4_MOCK=1 pytest <this file>                                 (the decode side on stores of the stack's layout; no stack)
    HY4_TEST_TIMEOUT=2400 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest <this file> -x

Env: HY4_DM_LAYERS (6 | 78), HY4_DM_SPLIT, HY4_PD_PREFILL (tp32), HY4_PDM_MAX_SEQ (16384: two frames a row),
HY4_ROPE_PAIRING=interleaved with its HY4_GOLDEN_DIR (the 31-token and the 3,000-token decode goldens of the depth).

What runs, as a serving loop would call it:
  1. row 0: the 31-token golden's prompt by ONE prefill pass, a rewind by one, its first 16 golden steps alone
  2. row 1 arrives: the 3,000-token golden's prompt by one prefill pass while row 0 is in the middle of its
     conversation; then both rows in the same passes, row 0 its remaining golden steps and row 1 its own: each against
     its golden (row 0's tokens also against what it gave in the swapped-weights form, by the count)
  3. a prompt of three chunks (9,000 tokens: the long golden's prompt three times over) on row 2 and, fresh, on row 3:
     the same first token, the logits compared
  4. a second turn on row 2: a prompt that shares its first 6,000 tokens with the first one. The passes restart at
     the chunk boundary below (4,096) over rows that passes and steps of the first turn wrote; the same prompt fresh
     on row 4: the same first token, the logits compared
Lines start with HY4_PDM.
"""

import os
import time

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.model.prefill_decode_model import (
    LATENT_SCALE,
    TRACE_REGION,
    PrefillDecodeModel,
    append_form,
)
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.model.tests import test_prefill_decode as PD
from models.experimental.hy4_preview.tests.common import pcc
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MAX_SEQ = int(os.environ.get("HY4_PDM_MAX_SEQ", "16384"))
LAYOUT = os.environ.get("HY4_PD_PREFILL", "tp32")
SHARED = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]  # layers with ONE copy of the experts

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), TD.MESH)],
    indirect=True,
    ids=["8x4"],
)


def prefill_prompt(model, row, ids):
    """A prompt from position 0 the way a loop brings it in: passes of a chunk, then the rewind by one. Returns the
    seconds of each pass."""
    times = []
    model.reset_row(row)
    for start in range(0, len(ids), model.prefill_chunk):
        t0 = time.perf_counter()
        model.prefill(row, ids, start, min(start + model.prefill_chunk, len(ids)))
        times.append(time.perf_counter() - t0)
    model.reset_row(row, keep=len(ids) - 1)
    return times


def one(model, steps_by_row):
    """One pass: {row: (token, position)}; the other rows idle. Returns (ids, logits or None on the mock)."""
    tokens = [steps_by_row[r][0] if r in steps_by_row else None for r in range(ROWS)]
    positions = [steps_by_row[r][1] if r in steps_by_row else 0 for r in range(ROWS)]
    got = model.step(tokens, positions)
    return got, (None if is_mock() else model.read_logits().clone())


def test_append_follows_the_stacks_pack(expect_error):
    """The decode model's append and scalar from the rounding the prefill stacks' KVPE caches declare (host only):
    today's caches declare none and the pack truncates; a cache that says "nearest" (a string or an enum with that
    value) gives decode's own rounding and no scalar; stacks that disagree and an unknown rounding refuse."""
    import enum

    class Rounding(str, enum.Enum):
        TRUNCATE, NEAREST = "truncate", "nearest"

    cache = lambda **said: type("Cache", (), said)()
    today = ("truncate", LATENT_SCALE)
    assert append_form([]) == today, "stores handed in: no stack to ask"
    assert append_form([cache()]) == append_form([cache(), cache()]) == today
    assert (
        append_form([cache(fp8_rounding="truncate")]) == append_form([cache(fp8_rounding=Rounding.TRUNCATE)]) == today
    )
    assert (
        append_form([cache(fp8_rounding=Rounding.NEAREST)] * 2)
        == append_form([cache(fp8_rounding="nearest")])
        == ("nearest", None)
    )
    with expect_error(AssertionError, "round the FP8 latent differently"):
        append_form([cache(fp8_rounding=Rounding.NEAREST), cache()])
    with expect_error(AssertionError, "the decode model appends"):
        append_form([cache(fp8_rounding="even")])
    # the truncating form's scalar is the checkpoint's (spec 4.4): the preview's is the module's constant, the same float
    from models.experimental.hy4_preview.checkpoint import checkpoint_or_none

    ck = checkpoint_or_none()
    if ck is not None:
        assert append_form([], ck) == ("truncate", ck.latent_scale)
        assert append_form([cache(fp8_rounding="nearest")], ck) == ("nearest", None)
        if ck.family == "preview":
            assert ck.latent_scale == LATENT_SCALE == 1.0430 and append_form([], ck) == append_form([])


def test_append_form_follows_hy4_kv_fp8_rounding_for_decode_only(monkeypatch, expect_error):
    """Decode-only builds (no prefill stacks) follow HY4_KV_FP8_ROUNDING just like Hy4Adapter,
    and reject contradictions between explicit fp8_rounding and HY4_KV_FP8_ROUNDING or prefill caches."""
    cache = lambda **said: type("Cache", (), said)()
    today = ("truncate", LATENT_SCALE)

    monkeypatch.delenv("HY4_KV_FP8_ROUNDING", raising=False)
    assert append_form([]) == today
    assert append_form([], rounding="nearest") == ("nearest", None)

    monkeypatch.setenv("HY4_KV_FP8_ROUNDING", "nearest")
    assert append_form([]) == ("nearest", None)
    assert append_form([], rounding="nearest") == ("nearest", None)
    with expect_error(AssertionError, "round the FP8 latent differently"):
        append_form([], rounding="truncate")

    monkeypatch.setenv("HY4_KV_FP8_ROUNDING", "truncate")
    assert append_form([]) == today
    with expect_error(AssertionError, "round the FP8 latent differently"):
        append_form([], rounding="nearest")

    monkeypatch.setenv("HY4_KV_FP8_ROUNDING", "invalid")
    with expect_error(ValueError, "HY4_KV_FP8_ROUNDING"):
        append_form([])

    # P-only / combined validation: explicit rounding disagreeing with a stack cache fails loudly.
    monkeypatch.delenv("HY4_KV_FP8_ROUNDING", raising=False)
    with expect_error(AssertionError, "round the FP8 latent differently"):
        append_form([cache(fp8_rounding="nearest")], rounding="truncate")


def test_the_decode_tests_on_a_stack_follow_its_pack(monkeypatch):
    """test_prefill_decode / test_prefill_beside_decode build DecodeModel on the bridge's caches directly: their append
    and scalar are append_form's for those caches unless HY4_PD_APPEND / HY4_PD_LATENT_SCALE say otherwise (host)."""
    from models.experimental.hy4_preview.fused.model.tests import test_prefill_decode as PD

    cache = lambda **said: type("Cache", (), said)()
    monkeypatch.delenv("HY4_PD_APPEND", raising=False)
    monkeypatch.delenv("HY4_PD_LATENT_SCALE", raising=False)
    assert PD.append_and_scale([cache()]) == PD.append_and_scale([cache(fp8_rounding="truncate")])
    assert PD.append_and_scale([cache()]) == ("truncate", LATENT_SCALE)
    assert PD.append_and_scale([cache(fp8_rounding="nearest")]) == ("nearest", None)
    monkeypatch.setenv("HY4_PD_APPEND", "truncate")
    monkeypatch.setenv("HY4_PD_LATENT_SCALE", "")
    assert PD.append_and_scale([cache(fp8_rounding="nearest")]) == ("truncate", None)


@galaxy
@pytest.mark.timeout(0)
def test_prefill_decode_model(mesh_device):
    mesh, n = mesh_device, TD.LAYERS
    short, long = TD.golden_of(31), TD.golden_of(3000)
    label = (
        f"PrefillDecodeModel [{n} layers, prefill layout {LAYOUT}, experts {TD.SPLIT}, {MAX_SEQ} positions a row"
        + (f", layers {SHARED} on one copy of the experts]" if SHARED else "]")
    )
    t0 = time.perf_counter()
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import stack_eps_differs

    if stack_eps_differs():  # (no PrefillDecodeModel while the prefill stack's eps is not the checkpoint's)
        pytest.skip(stack_eps_differs())
    PD.MAX_SEQ = MAX_SEQ  # (mock_stores reads it)
    model = PrefillDecodeModel(
        mesh,
        layers=n,
        max_positions=MAX_SEQ,
        keep_logits=True,
        prefill_layout=LAYOUT,
        mlp_split=TD.SPLIT,
        stores=PD.mock_stores(mesh, n) if is_mock() else None,
        shared_layers=() if is_mock() else SHARED,
    )
    logger.info(f"HY4_PDM {label}: built in {time.perf_counter() - t0:.0f} s; DRAM a chip {pb.dram(mesh)}")
    try:
        ids_s, N_s, T_s = [int(t) for t in short["input_ids"]], short["meta"]["prompt_len"], short["meta"]["steps"]
        ids_l, N_l, T_l = [int(t) for t in long["input_ids"]], long["meta"]["prompt_len"], long["meta"]["steps"]
        want_s = [int(v) for v in short["cached_logits_argmax"][:T_s]]
        want_l = [int(v) for v in long["cached_logits_argmax"][:T_l]]
        # 1. row 0 alone
        pass_s = {"P31": prefill_prompt(model, 0, ids_s[:N_s])}
        got_s, pcc_s, half = [], [], T_s // 2
        for j in range(half):
            got, logits = one(model, {0: (ids_s[N_s - 1 + j], N_s - 1 + j)})
            got_s.append(got[0])
            if logits is not None:
                pcc_s.append(pcc(short["logits"][j].float(), logits[0]))
        # 2. row 1 arrives in the middle of row 0's conversation
        pass_s["P3000"] = prefill_prompt(model, 1, ids_l[:N_l])
        got_l, pcc_l = [], []
        for j in range(half, T_s):
            k = j - half
            feed = {0: (ids_s[N_s - 1 + j], N_s - 1 + j)}
            if k < T_l:
                feed[1] = (ids_l[N_l - 1 + k], N_l - 1 + k)
            got, logits = one(model, feed)
            got_s.append(got[0])
            if k < T_l:
                got_l.append(got[1])
            if logits is not None:
                pcc_s.append(pcc(short["logits"][j].float(), logits[0]))
                if k < T_l:
                    pcc_l.append(pcc(long["logits"][k].float(), logits[1]))
        if not is_mock():
            status = model.status()
            lost = [j for j in range(T_s) if got_s[j] != want_s[j]]
            logger.info(
                f"HY4_PDM {label} ROW 0 (31-token prompt by one prefill pass; row 1 prefilled after its step {half - 1}): token = the "
                f"golden's on {T_s - len(lost)} of {T_s} steps (lost {lost}); logits pcc min {min(pcc_s):.6f} mean {sum(pcc_s) / len(pcc_s):.6f}"
            )
            logger.info(
                f"HY4_PDM {label} ROW 1 (3,000-token prompt by one prefill pass while row 0 decodes): token = the golden's on "
                f"{sum(a == b for a, b in zip(got_l, want_l))} of {len(got_l)} steps; logits pcc min {min(pcc_l):.6f} mean "
                f"{sum(pcc_l) / len(pcc_l):.6f}; status {status or 'at rest'}"
            )
            assert not status, status
        # 3. three chunks, twice
        first = (ids_l[:N_l] * 3)[:9000]
        pass_s["9000 (row 2)"] = prefill_prompt(model, 2, first)
        pass_s["9000 (row 3)"] = prefill_prompt(model, 3, first)
        got, logits = one(model, {2: (first[-1], len(first) - 1), 3: (first[-1], len(first) - 1)})
        tok3, same3 = (got[2], got[3]), None if logits is None else bool(torch.equal(logits[2], logits[3]))
        diff3 = None if logits is None else float((logits[2] - logits[3]).abs().max())
        # 4. a second turn on row 2 that keeps 6,000 tokens: the passes restart at 4,096
        second = first[:6000] + ids_s[:N_s] * 90  # (2,790 other tokens: 8,790 in all)
        keep = 6000 // model.prefill_grid * model.prefill_grid
        model.reset_row(2, keep=keep)
        again = []
        for start in range(keep, len(second), model.prefill_chunk):
            t1 = time.perf_counter()
            model.prefill(2, second, start, min(start + model.prefill_chunk, len(second)))
            again.append(time.perf_counter() - t1)
        model.reset_row(2, keep=len(second) - 1)
        pass_s["turn 2 from 4096 (row 2)"] = again
        pass_s["8790 fresh (row 4)"] = prefill_prompt(model, 4, second)
        got, logits = one(model, {2: (second[-1], len(second) - 1), 4: (second[-1], len(second) - 1)})
        tok4, same4 = (got[2], got[4]), None if logits is None else bool(torch.equal(logits[2], logits[4]))
        diff4 = None if logits is None else float((logits[2] - logits[4]).abs().max())
        status = {} if is_mock() else model.status()
        logger.info(
            f"HY4_PDM {label} THREE CHUNKS: a 9,000-token prompt on rows 2 and 3: first tokens {tok3}, logits equal in every bit "
            f"{same3} (largest difference {diff3}); SECOND TURN on row 2 (6,000 tokens kept, passes from 4,096) against the same "
            f"prompt fresh on row 4: first tokens {tok4}, logits equal in every bit {same4} (largest difference {diff4}); status "
            f"{status or 'at rest'}"
        )
        logger.info(
            f"HY4_PDM {label} passes, ms each with the restore (per prompt): "
            f"{ {k: [round(1e3 * v, 1) for v in t] for k, t in pass_s.items()} }; {model.passes} passes in all, the stack's part "
            f"{1e3 * model.prefill_s / max(model.passes, 1):.1f} ms a pass, the restore {1e3 * model.restore_s / max(model.passes, 1):.2f} ms"
        )
        if is_mock():
            return
        assert not status, status
        assert tok3[0] == tok3[1], f"the same 9,000-token prompt on two rows gave {tok3}"
        assert tok4[0] == tok4[1], f"the second turn (passes from 4,096) and the same prompt fresh gave {tok4}"
        assert sum(a == b for a, b in zip(got_l, want_l)) >= T_l - 1, (got_l, want_l)
        assert min(pcc_s) > 0.7 and min(pcc_l) > 0.9, (min(pcc_s), min(pcc_l))
    finally:
        model.close()
