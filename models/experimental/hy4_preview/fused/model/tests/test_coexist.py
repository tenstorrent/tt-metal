# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The prefill stack and the fused decode step in one process WITHOUT releasing the prefill model: a prefill pass
(a replay of the stack's trace) between two decode steps (PLAN.md sections 24 and 26).

    HY4_MOCK=1 run_in_ktree.sh mk11_coexist_mock <this file>     (the fused side, the reserve, the snapshots)
    HY4_TEST_TIMEOUT=2400 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 run_in_ktree.sh mk11_coexist_L6 <this file> -x

Env: as tests/test_real.py; HY4_COEXIST_RESERVE_GB (3: the DRAM held for the fused step's tensors, per chip).

Sequence (lines HY4_MK11 coexist):
  a. the prefill stack through its adapter in TRACE mode (PrefillRunParams(use_trace=True)), its caches for 8 users,
     runtime.compile (the eager warm-up: every program of the stack is enqueued here, with nothing of ours in L1)
  b. a DRAM ballast holds the range the fused step's tensors will take (model/reserve.py: the Stack makes its L1
     state before its DRAM weights, so the reserve stands in for "our DRAM tensors before the capture")
  c. runtime.capture_trace
  d. prefill by replay: the golden's prompt and HF's continuation into the 8 slots; slot 1 twice (is a pass
     bit-equal to its repeat?); both caches read on all 32 chips
  e. plugs over all free DRAM, the ballast freed, the fused L1 state, the decode weights, the step's tensors (all DRAM
     of ours inside the reserved range, checked by address), the plugs freed
  f. decode step A on the 8 slots' rows, program by program, against HF; then every device tensor of ours is read
     (L1: all chips, kept; DRAM: checksums, the large streams on three chips) with the stack's two caches
  g. ONE prefill pass by replay for slot 1 (the same tokens) with our tensors allocated. A throw is reported with
     its origin (the enqueue-time clash check or elsewhere) and ends the test
  h. the same reads: what the replay changed of ours (per tensor: chips, cores, byte range) and of the caches (the
     slots it did not touch; slot 1 against the same pass of d, all chips)
  i. Stack.reset() (the host's restore of the hand-over words), what still differs from f, then the host writes f's
     contents back into every L1 tensor that still differs; decode step B against HF and against step A
"""

import os
import time
import traceback

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import reserve as RS
from models.experimental.hy4_preview.fused.model.program import Stack, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_chain as TC
from models.experimental.hy4_preview.fused.model.tests import test_real as TR
from models.experimental.hy4_preview.tt import prefill_bridge as pb
from models.experimental.hy4_preview.tt.kv_layout import BlockCyclicLayout

RESERVE = int(float(os.environ.get("HY4_COEXIST_RESERVE_GB", "3")) * (1 << 30))
PER_STEP = ("streams", ".f", ".y", ".xn", "rope", "sel", "canary")  # rewritten or only counted: named in the report


def storage(mesh, kv_caches):
    """Both caches of the prefill stack as bytes, [32 chips, ...] each."""
    ttnn.synchronize_device(mesh)
    out = {}
    for name, t in (("kvpe", kv_caches.kvpe.storage), ("index", kv_caches.index)):
        if t is not None:
            out[name] = torch.stack([RS.chip_bytes(t, c)[1] for c in range(TC.CHIPS)])
    return out


def slot_differences(a, b, slots):
    """Per cache, the slots (of ``slots`` equal parts of a chip's bytes) and chips where a and b differ."""
    out = {}
    for name in a:
        x, y = a[name].reshape(TC.CHIPS, slots, -1), b[name].reshape(TC.CHIPS, slots, -1)
        diff = (x != y).any(dim=-1)  # [chips, slots]
        out[name] = {
            "slots": sorted(diff.any(dim=0).nonzero().flatten().tolist()), "chips": int(diff.any(dim=1).sum()),
            "bytes": int((x != y).sum()),
        }
    return out


@TR.galaxy
@pytest.mark.timeout(0)
def test_coexist(mesh_device, monkeypatch):
    mesh = mesh_device
    marks = {}

    def mark(name, t0):
        marks[name] = (round(time.perf_counter() - t0, 1), TR.gb(mesh)) + TR.l1_view(mesh)
        logger.info(
            f"HY4_MK11 coexist {name}: {marks[name][0]} s, DRAM per chip {marks[name][1]} GB, L1 tensors {marks[name][2]} B per core, "
            f"largest free L1 block {marks[name][3]} B"
        )

    g = TC.hf_harness.find_decode_golden(TC.LAYERS, TC.PROMPT)
    N, n, steps = g["meta"]["prompt_len"], TC.LAYERS, g["meta"]["steps"]
    layout = BlockCyclicLayout()
    tokens = [int(v) for v in g["input_ids"][: N + steps - 1]]
    bridge = chain = reserve = prefill = None
    kv = None
    try:
        mark("0 mesh open", time.perf_counter())
        banks = RS.dram_view(mesh)["banks"]
        if not is_mock():
            # a. the prefill stack in trace mode (the bridge builds it; the one parameter it does not pass is use_trace)
            import models.demos.common.prefill.adapter as AD
            from models.experimental.hy4_preview.fused.kv_store.engine import StackPrefill

            params = AD.PrefillRunParams
            monkeypatch.setattr(AD, "PrefillRunParams", lambda **kw: params(**dict(kw, use_trace=True)))
            t0 = time.perf_counter()
            bridge = pb.PrefillBridge(mesh, num_layers=n, num_users=TR.USERS, max_seq_len=TR.MAX_SEQ)
            bridge.build()
            monkeypatch.undo()
            mark("a prefill stack built in trace mode, warmed", t0)
        # b. the reserve
        t0 = time.perf_counter()
        reserve = RS.DramReserve(mesh, RESERVE // banks)
        mark(f"b ballast of {RESERVE >> 20} MB per chip", t0)
        if not is_mock():
            # c. the capture
            t0 = time.perf_counter()
            runtime, caches = bridge.runtime, bridge.kv_caches
            runtime.capture_trace(caches)
            ttnn.synchronize_device(mesh)
            mark(f"c prefill trace captured ({runtime._controller.num_segments} segments, {runtime._controller.trace_bytes()} B)", t0)
            # d. prefill by replay
            prefill = StackPrefill(runtime, caches, mesh, pb.MESH, trace=True)
            t0 = time.perf_counter()
            for user in range(TR.USERS):
                prefill(user, 0, len(tokens), tokens)
            mark(f"d prefill of {len(tokens)} tokens into {TR.USERS} slots by replay", t0)
            first = storage(mesh, caches)
            t0 = time.perf_counter()
            prefill(1, 0, len(tokens), tokens)
            ttnn.synchronize_device(mesh)
            pass_ms = (time.perf_counter() - t0) * 1e3
            base = storage(mesh, caches)
            again = {k: slot_differences({k: first[k]}, {k: base[k]}, 1)[k] for k in first}
            logger.info(
                f"HY4_MK11 coexist d: slot 1's pass repeated before anything of ours exists ({pass_ms:.0f} ms with its "
                f"input): the caches against the first pass (bytes that differ, chips): {again}"
            )
            del first
            kv = caches.kvpe.storage
            TR.run_sanity(mesh, "after the capture and the replays, the prefill model built")
        # e. ours: nothing free in DRAM but the reserved range while it is allocated
        t0 = time.perf_counter()
        before = RS.buffers(mesh, "DRAM")
        l1_before = RS.buffers(mesh, "L1")
        reserve.plug()
        reserve.open()
        chain = TC.Chain(mesh, load=False)
        st = chain.st
        mark("e1 fused L1 state", t0)
        t0 = time.perf_counter()
        chain.load_layers()
        kv = TR.prepare_step(chain, mesh, kv, N, steps, layout)
        used, outside = reserve.close(before)
        mark(f"e2 fused decode weights and the step's tensors ({used * banks >> 20} MB per chip of the reserve)", t0)
        assert not outside, f"DRAM tensors of ours outside the reserved range: {outside}"
        tensors = RS.device_tensors(chain, "chain")
        ours_l1 = {p: t for p, t in tensors.items() if RS.kind_of(t) == "L1"}
        ours_dram = {p: t for p, t in tensors.items() if RS.kind_of(t) == "DRAM" and t is not kv}
        found = {int(ttnn.get_device_tensors(t)[0].buffer_address()) for t in ours_l1.values()}
        unwalked = {k: v for k, v in RS.buffers(mesh, "L1").items() if k not in l1_before and k[1] not in found}
        logger.info(
            f"HY4_MK11 coexist e: {len(ours_l1)} L1 tensors and {len(ours_dram)} DRAM tensors of ours; L1 buffers of ours that "
            f"are not tensors of the step's objects (global semaphores and the like: restored by Stack.reset()): {unwalked}"
        )
        if is_mock():
            Stack.launch(st.step_programs(audit=True))
            snap = RS.snapshot(mesh, dict(list(ours_l1.items())[:3]))
            assert not RS.differences(tensors, snap, snap)
            return
        label = f"coexist, {n} layers, P{TC.PROMPT} [{TC.MOE_FIDELITY}], rows by the prefill stack's replay"
        head, lm = TC.head_reference()

        def step(name):
            records = []
            chain.reset_streams()
            TR.set_rope(chain)
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            out = TC.run_step_untraced(chain, f"{label}, step {name}", records)
            res = TC.check_logits(chain, head, lm, out[(n - 1, "streams_out")], f"{label}, step {name}")
            TC.table(records, [res], f"{label}, step {name}")
            mark(f"step {name}, untraced, with the host's reads", t0)
            return out, res

        # f. step A and the state at rest
        out_a, res_a = step("A")

        def read_all():
            l1 = RS.snapshot(mesh, ours_l1)
            dram = RS.snapshot(mesh, ours_dram, keep=False, max_elements=64_000_000)
            return l1, dram, storage(mesh, caches)

        t0 = time.perf_counter()
        l1_f, dram_f, caches_f = read_all()
        mark("f every tensor of ours and both caches read", t0)
        again = slot_differences(base, caches_f, 1)
        logger.info(f"HY4_MK11 coexist f: the caches after step A against before it (no append: nothing may differ): {again}")
        # g. the prefill pass with our tensors allocated
        t0 = time.perf_counter()
        try:
            prefill(1, 0, len(tokens), tokens)
            ttnn.synchronize_device(mesh)
        except Exception as e:
            text = str(e)
            origin = "the enqueue-time clash check" if "clash with L1 buffers" in text else "elsewhere"
            frames_ = traceback.format_exc().strip().splitlines()
            logger.info(
                f"HY4_MK11 coexist g: the replay with our tensors allocated THREW ({type(e).__name__}) from {origin}: "
                f"{text[:1500]!r}; Python frames: {frames_[-12:]}"
            )
            pytest.fail(f"the prefill replay threw from {origin}: {text[:300]}")
        mark("g one prefill pass by replay with our tensors allocated", t0)
        # h. what it changed
        t0 = time.perf_counter()
        l1_h, dram_h, caches_h = read_all()
        mark("h the same reads", t0)
        d_l1 = RS.differences(tensors, l1_f, l1_h)
        d_dram = RS.differences(tensors, dram_f, dram_h)
        slots = TR.USERS  # (a chip's bytes are user-major in both caches)
        d_caches = slot_differences(caches_f, caches_h, slots)
        logger.info(f"HY4_MK11 coexist h: L1 tensors of ours changed by the replay: {len(d_l1)} of {len(ours_l1)}")
        for line in RS.describe(d_l1):
            logger.info(f"HY4_MK11 coexist h L1: {line}")
        logger.info(
            f"HY4_MK11 coexist h: DRAM tensors of ours changed by the replay: {len(d_dram)} of {len(ours_dram)} "
            f"{ {p: d['chips'] for p, d in d_dram.items()} }; frame tables: none allocated in this form (no append, no pool)"
        )
        logger.info(
            f"HY4_MK11 coexist h/j: the prefill stack's caches after the replay against before it, {slots} user slots, all "
            f"32 chips (slot 1 is the replayed one, the same tokens; the other slots were not touched): {d_caches}"
        )
        # i. the restore from the host and step B
        t0 = time.perf_counter()
        st.reset()
        l1_r = RS.snapshot(mesh, ours_l1)
        d_reset = RS.differences(tensors, l1_f, l1_r)
        logger.info(
            f"HY4_MK11 coexist i: after Stack.reset(), L1 tensors that still differ from their contents after step A: "
            f"{len(d_reset)} (reset restored {sorted(set(d_l1) - set(d_reset))})"
        )
        for line in RS.describe(d_reset):
            logger.info(f"HY4_MK11 coexist i still differs: {line}")
        RS.write_back(mesh, tensors, l1_f, list(d_reset))
        # (Stack.reset() also zeroes words that were not at zero after step A on purpose: counters; they are back now)
        l1_w = RS.snapshot(mesh, ours_l1)
        left = RS.differences(tensors, l1_f, l1_w)
        mark("i Stack.reset() and the host's write-back", t0)
        assert not left, f"the write-back left differences: {RS.describe(left)}"
        st.reset()
        out_b, res_b = step("B")
        key = (n - 1, "streams_out")
        logger.info(
            f"HY4_MK11 coexist i: step B against step A: last streams pcc {TC.pcc(out_a[key], out_b[key]):.6f}, logits pcc vs HF "
            f"A {res_a['logits']:.6f} B {res_b['logits']:.6f}, tokens equal to HF's A {res_a['tokens']} B {res_b['tokens']} of 8; "
            f"status after B {st.status()}; canary {st.canary_summary()}"
        )
        logger.info(f"HY4_MK11 coexist phases (s, DRAM GB per chip, L1 tensors B, largest free L1 block B): {marks}")
        assert not st.status()
        assert not d_dram, f"the replay changed DRAM tensors of ours: {list(d_dram)}"
        assert abs(res_a["logits"] - res_b["logits"]) < 2e-3 and res_b["tokens"] >= res_a["tokens"] - 1, (res_a, res_b)
    finally:
        if reserve is not None:
            reserve.release()
        if chain is not None and chain.sel is not None:
            ttnn.deallocate(chain.sel)
        if bridge is not None:
            bridge.close()
