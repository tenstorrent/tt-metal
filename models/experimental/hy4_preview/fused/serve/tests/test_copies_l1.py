# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The store's three copies (PrefillDecodeModel.copy_in / copy_out / copy_pool: KvCopy programs replayed as traces
between decode replays) write NOTHING of the decode step's L1, so they need no restore; a prefill pass does.

    HY4_MOCK=1 pytest <this file>                      (builds only)
    TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest <this file> -x

By construction: a copy is compiled after the step's L1 tensors exist, and the dispatcher refuses a program whose
circular buffers reach an allocated L1 tensor. Here it is read back from the device (model/hostwrites.py verify: every
L1 tensor the host ever wrote, on all 32 chips, against what the host last wrote; a scratch tensor in the ranges that
must be zero at rest) and from the four frame-table tensors (which the restore does not cover):

  0  the restore trace, then verify: the state at rest (the baseline: nothing differs)
  1  the three copies with real frames, then verify and the tables: nothing differs
  2  a decode pass of all rows, the copies, the same decode pass again (a rewind): the same tokens and logits
  3  a prefill pass in the workbench WITHOUT the restore (the stack's trace alone), then verify: the control; it
     must differ (the stack's programs write over the step's L1), and the tables are read back as well
  then the restore and the tables written again: verify is clean and the decode pass gives 2's logits once more
Env as tests/test_board_engine.py. Lines start with HY4_CL1.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.kv_store import frames as fr
from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.serve.tests import test_board_engine as BE


@BE.galaxy
@pytest.mark.timeout(0)
def test_copies_leave_the_steps_l1(mesh_device):
    mesh, n = mesh_device, TD.LAYERS
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import stack_eps_differs

    if stack_eps_differs():  # (no PrefillDecodeModel while the prefill stack's eps is not the checkpoint's)
        pytest.skip(stack_eps_differs())
    label = f"copies and L1 [{n} layers, workbench {BE.MAX_SEQ} positions, pool {BE.POOL} frames]"
    model = PrefillDecodeModel(
        mesh,
        layers=n,
        max_positions=BE.MAX_SEQ,
        keep_logits=True,
        mlp_split=BE.SPLIT,
        stores=BE.mock_bench(mesh, n) if is_mock() else None,
        shared_layers=() if is_mock() else BE.SHARED,
        pool_frames=BE.POOL,
    )
    try:
        if is_mock():
            return
        dm, hw = model.dm, model.dm.st.hw
        gen = torch.Generator().manual_seed(3)
        prompt = torch.randint(0, BE.id_bound(model), (5000,), generator=gen).tolist()
        for start in range(0, len(prompt), fr.PERIOD):
            model.prefill_bench(prompt, start, min(start + fr.PERIOD, len(prompt)))
        # the same conversation in 8 places of the pool: row r on frame r (frames 8 .. are for the copies below)
        model.copy_out([(0, 0)])
        model.copy_pool([(0, r) for r in range(1, ROWS)])
        frames = [[r] for r in range(ROWS)]
        model.set_tables(frames)

        def tables_ok():
            want_lat = [v for row in frames for v in dm.lat_store.table(row)]
            want_key = [v for row in frames for v in dm.key_store.table(row)]
            st, wrong = dm.st, []
            for name, ft, want in (
                ("readers", st.a.sm.frame_tables, want_lat),
                ("append", st.a.frames, want_lat),
                ("key append", st.af.key_frames, want_key),
                ("scan", st.scan.frame_tables, want_key),
            ):
                for chip in (0, 13, 31):
                    got = ft.read(chip)  # [cores, tables, rows, 128]
                    ref = torch.tensor(want, dtype=torch.int64).reshape(1, 1, ROWS, fr.TABLE_FRAMES)
                    if not bool((got == ref).all()):
                        wrong.append((name, chip, int((got != ref).sum())))
            return wrong

        def verify():
            return hw.verify(mesh, ranges_only=True)

        def restore():
            ttnn.execute_trace(mesh, model.restore_trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)

        def one_pass():
            steps = [(r, prompt[-1], len(prompt) - 1) for r in range(ROWS)]
            ids, logits = model.decode(steps, want_logits=True)
            return ids, logits.clone()

        def copies():
            model.copy_in([(0, 0)])  # pool -> workbench
            model.copy_out([(0, 8), (1, 9)])  # workbench -> pool
            model.copy_pool([(8, 10), (9, 11)])  # inside the pool

        # 0. the state at rest
        restore()
        base = verify()
        # 1. the copies
        copies()
        after_copies, tables_after_copies = verify(), tables_ok()
        # 2. decode, copies, the same decode again
        ids_a, logits_a = one_pass()
        copies()
        ids_b, logits_b = one_pass()
        same_b = ids_a == ids_b and torch.equal(logits_a, logits_b)
        # 3. the control: a prefill pass without the restore
        restore()
        clean = verify()
        model.pf(0, 0, 3000, prompt)
        ttnn.synchronize_device(mesh)
        after_pass, tables_after_pass = verify(), tables_ok()
        restore()
        model._tables_stale = True
        after_restore = verify()
        ids_c, logits_c = one_pass()
        same_c = ids_a == ids_c and torch.equal(logits_a, logits_c)
        summary = lambda bad: f"{len(bad)} (tensor, chip) differ" + (f", e.g. {bad[:3]}" if bad else "")
        logger.info(
            f"HY4_CL1 {label}: at rest after the restore: {summary(base)}; after the three copies: {summary(after_copies)}, "
            f"frame tables that differ {tables_after_copies}; a decode pass, the copies, the same pass again: tokens and "
            f"logits equal in every bit {same_b}; at rest again: {summary(clean)}; CONTROL, a prefill pass without the "
            f"restore: {summary(after_pass)}, frame tables that differ {tables_after_pass}; after the restore: "
            f"{summary(after_restore)}; the decode pass after restore and tables again: equal in every bit {same_c}"
        )
        assert not base and not clean, "the state at rest is not what the host wrote: the baseline is not clean"
        assert not after_copies and not tables_after_copies, "a copy wrote L1 of the decode step"
        assert same_b and same_c
        assert not after_restore
        assert after_pass or tables_after_pass, "the control did not show: a prefill pass left the step's L1 as it was"
        assert not model.status(), model.status()
    finally:
        model.close()
