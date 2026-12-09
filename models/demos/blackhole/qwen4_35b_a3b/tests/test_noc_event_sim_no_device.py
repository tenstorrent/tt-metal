# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the NoC event simulator ``tests/noc_event_sim.py`` pinned RULE BY RULE (P2 M3, design v3 s6; audit F-10).  No device, numpy only, independent of the plan modules.

The plan batteries run the REAL traces through the simulator, where the static checker and the random-completion simulator overlap: weakening one rule survives because the other still catches the traces.  Here every rule has
its own hand-written bad trace and every dynamic behaviour its own deterministic schedule:

* static checker: write-after-read on a ring slot, read-after-write (sampled by a write, used by a compute op), double landing, the same four rules on the IDS cells (a ``read_pool`` / ``write_pool`` / ``own_latch`` that
  dereferences an ids buffer before its page landed), pending reads / writes / flag write at the end;
* ``p_complete = 1.0`` (everything completes at the next op boundary: the benign schedule) and ``p_complete = 0.0`` (everything completes only at its barrier: the adversarial schedule): a correct R1 / W2 trace is right
  under both, and each dropped barrier, an ids page not barriered, a source read not barriered is right under 1.0 and WRONG under 0.0 (a write that samples its L1 source at COMPLETION, an ids read that lands at its
  barrier, a barrier that forces completion, L1 poisoned at kernel return);
* the owner gate (``own_latch``), the NaN poison of never-landed source rows;
* every MUTANT of the simulator and of the checker (``MUTANTS``) is caught; the two equivalent ones are named.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parent / "noc_event_sim.py"


def load(path=SRC, name="noc_event_sim_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sim_mod = load()

# ----------------------------------------------------------------------------------------------------------------------- hand-written traces
BAD = {  # name: (trace, fragment of the violation message)
    "war_ring_slot_reused_before_the_write_ack": (
        [
            ("ids_read", 0, 0),
            ("rbar",),
            ("read_pool", 0, 0, 0, 0),
            ("rbar",),
            ("write_out", 0, 0, 0),
            ("read_pool", 0, 0, 0, 1),
            ("rbar",),
            ("wbar",),
        ],
        "still samples it",
    ),
    "raw_write_issued_before_its_read_landed": (
        [("ids_read", 0, 0), ("rbar",), ("read_pool", 0, 0, 0, 0), ("write_out", 0, 0, 0), ("rbar",), ("wbar",)],
        "before the read",
    ),
    "raw_quant_before_the_source_landed": (
        [("read_src", 0, 0, 0), ("quant", 0, 0, 1), ("rbar",), ("wbar",)],
        "before the read",
    ),
    "double_landing_in_a_source_slot": (
        [("read_src", 0, 0, 0), ("read_src", 0, 0, 1), ("rbar",)],
        "second unbarriered",
    ),
    "double_landing_in_an_ids_buffer": ([("ids_read", 0, 0), ("ids_read", 0, 1), ("rbar",)], "second unbarriered"),
    "ids_dereferenced_by_read_pool_before_landing": (
        [("ids_read", 0, 0), ("read_pool", 0, 0, 0, 0), ("rbar",), ("rbar",), ("wbar",)],
        "('ids', 0)",
    ),
    "ids_dereferenced_by_write_pool_before_landing": (
        [("ids_read", 0, 0), ("write_pool", 0, 0, 0), ("wbar",)],
        "('ids', 0)",
    ),
    "ids_dereferenced_by_own_latch_before_landing": (
        [("ids_read", 0, 0), ("own_latch", 0, 0), ("rbar",)],
        "('ids', 0)",
    ),
    "kernel_ends_with_a_pending_read": ([("read_src", 0, 0, 0)], "ends with unbarriered reads"),
    "kernel_ends_with_a_pending_write": (
        [("ids_read", 0, 0), ("rbar",), ("read_pool", 0, 0, 0, 0), ("rbar",), ("write_out", 0, 0, 0)],
        "ends with unacked writes",
    ),
    "kernel_ends_with_a_pending_flag_write": ([("flag_write_if_nan", 3)], "ends with unacked writes"),
}


def r1(nslots, *, wbar=True, rbar=True, final=True, ids_rbar=True):
    """A hand-written R1 trace: 2-row slots, ring of two slots, ONE ids block (ids page 0 -> buffer 0), ``nslots`` slots; flags remove one barrier each."""

    def rd(k):
        return [("read_pool", k & 1, j, 0, 2 * k + j) for j in range(2)]

    tr = [("ids_read", 0, 0)] + ([("rbar",)] if ids_rbar else []) + rd(0)
    for k in range(nslots):
        if rbar:
            tr.append(("rbar",))
        if wbar and k >= 1:
            tr.append(("wbar",))
        tr += [("write_out", k & 1, j, 2 * k + j) for j in range(2)]
        if k + 1 < nslots:
            tr += rd(k + 1)
    if final:
        tr.append(("wbar",))
    return tr


def w2(nslots, *, wbar=True, flag=True, latch_after_landing=True, lane=3):
    """A hand-written W2 trace: 2-row slots, source ring of two slots, ONE staging slot, ONE ids block."""

    def sr(k):
        return [("read_src", k & 1, j, 2 * k + j) for j in range(2)]

    tr = [("ids_read", 0, 0)] + sr(0)
    if flag and not latch_after_landing:
        tr.append(("own_latch", 0, 0))
    tr.append(("rbar",))
    if flag and latch_after_landing:
        tr.append(("own_latch", 0, 0))
    for k in range(nslots):
        if k >= 1:
            tr.append(("rbar",))
        if k + 1 < nslots:
            tr += sr(k + 1)
        if wbar and k >= 1:
            tr.append(("wbar",))
        tr.append(("quant", k & 1, 2 * k, 2))
        tr += [("write_pool", j, 0, 2 * k + j) for j in range(2)]
    if flag:
        tr.append(("flag_write_if_nan", lane))
    tr.append(("wbar",))
    return tr


def run_r1(s, trace, n, p, seed):
    rng = np.random.default_rng(seed)
    pool = rng.integers(0, 256, size=(40, 8), dtype=np.uint8)
    ids = np.zeros((1, 256), dtype=np.uint32)
    ids[0, :n] = rng.permutation(40)[:n]
    out = np.full((n, 8), 0xEE, dtype=np.uint8)
    s.simulate([trace], rng, {"ids": ids, "pool": pool, "out": out}, row_bytes=8, p_complete=p)
    return bool(np.array_equal(out, pool[ids[0, :n]]))


def quant8(bits):
    return (np.asarray(bits[:8]) & 0xFF).astype(np.uint8)


def run_w2(s, trace, n, p, seed, owner=True, nan_row=None, lane=3):
    """Returns ``(pool_ok, flag_page_word0)``: pool rows ``ids[i] = quant8(src[i])`` and the flag tensor of the run."""
    rng = np.random.default_rng(seed)
    src = rng.integers(0, 0x7F00, size=(n, 512)).astype(np.uint16)
    if nan_row is not None:
        src[nan_row, 7] = 0x7FC0
    pool = np.full((300, 8), 0xA5, dtype=np.uint8)
    ids = np.zeros((1, 256), dtype=np.uint32)
    ids[0, :n] = (130 + rng.permutation(150)[:n]) if owner else np.arange(n)
    flag = np.zeros((32, 16), dtype=np.uint32)
    s.simulate(
        [trace],
        rng,
        {"ids": ids, "pool": pool, "src": src, "flag": flag},
        quant=quant8,
        t_real=n,
        row_bytes=8,
        p_complete=p,
    )
    ok = all(np.array_equal(pool[ids[0, i]], quant8(src[i])) for i in range(n))
    return ok, int(flag[lane, 0]), bool((np.delete(flag, lane, axis=0) == 0).all() and (flag[lane, 1:] == 0).all())


def battery(s):
    """Every rule, written against the simulator module ``s`` (the original or a mutant)."""
    # --- the static checker: each rule fires on its own bad trace, and a correct trace is clean
    for name, (trace, frag) in BAD.items():
        bad = s.check_trace(trace)
        assert bad and any(frag in b for b in bad), f"{name}: want a violation with {frag!r}, got {bad}"
    for tr in (r1(4), r1(1), w2(4), w2(1), w2(3, flag=False)):
        assert s.check_trace(tr) == [], s.check_trace(tr)[:2]
    # the dropped barriers of the hand traces are flagged
    for tr in (r1(4, wbar=False), r1(4, rbar=False), r1(4, final=False), r1(4, ids_rbar=False), w2(4, wbar=False)):
        assert s.check_trace(tr)
    # --- the schedules: correct traces are right under the benign (1.0) and the adversarial (0.0) schedule and a random one
    for p in (0.0, 0.3, 1.0):
        for seed in range(6):
            assert run_r1(s, r1(4), 8, p, seed), (p, seed)
            ok, w0, clean = run_w2(s, w2(4), 8, p, seed)
            assert ok and w0 == 0 and clean, (p, seed)
    # each dropped barrier: right under 1.0 (everything lands / is acked at the next boundary), WRONG under 0.0 (everything waits for its barrier)
    for kw in ({"wbar": False}, {"rbar": False}, {"ids_rbar": False}):
        assert run_r1(s, r1(4, **kw), 8, 1.0, 0), f"{kw}: the benign schedule must hide the hazard"
        assert not run_r1(s, r1(4, **kw), 8, 0.0, 0), f"{kw}: the adversarial schedule must show it"
    assert run_w2(s, w2(4, wbar=False), 8, 1.0, 0)[0], "W2 without wbar: the benign schedule must hide the hazard"
    assert not run_w2(s, w2(4, wbar=False), 8, 0.0, 0)[
        0
    ], "W2 without wbar: the pool write samples the staging row at COMPLETION"
    # the final wbar: L1 is poisoned when the kernel returns, so a write still in flight samples poison under EVERY schedule
    for p in (0.0, 1.0):
        assert not run_r1(s, r1(4, final=False), 8, p, 0), p
        assert not run_w2(s, w2(4, flag=False)[:-1], 8, p, 0)[0], p
    # a read that lands only at its rbar: with an rbar that does not force completion the correct trace is wrong (covered by the p = 0.0 runs above); the ids page lands at its rbar, not at issue
    assert not run_r1(s, r1(1, ids_rbar=False), 2, 0.0, 1)
    # --- the owner gate and its read-at-issue
    for seed in range(4):
        for p in (0.0, 0.3, 1.0):
            ok, w0, clean = run_w2(s, w2(3), 6, p, seed, owner=True, nan_row=4)
            assert ok and w0 == 1 and clean, f"owner with a NaN: flag word 0 must be the count 1, got {w0} (p {p})"
            ok, w0, clean = run_w2(s, w2(3), 6, p, seed, owner=False, nan_row=4)
            assert w0 == 0 and clean, f"non-owner with a NaN: the flag tensor must stay zero (p {p})"
    ok, w0, clean = run_w2(s, w2(3, latch_after_landing=False), 6, 0.0, 0, owner=True, nan_row=4)
    assert w0 == 0, "an owner latch issued before its ids page landed reads garbage: no flag may be claimed from it"
    # --- the NaN poison: a quantizer run over a source slot that never landed counts 512 NaN (bf16 poison), a clean count never appears from nothing
    c = s.Core(
        np.random.default_rng(0),
        {"ids": np.zeros((1, 256), np.uint32), "pool": np.zeros((4, 8), np.uint8)},
        quant=quant8,
        t_real=1,
        row_bytes=8,
    )
    c.run([("quant", 0, 0, 1)])
    assert c.nan == 512, c.nan
    # --- an id past the pool raises (the kernel has no bounds guard: the simulator must not hide it)
    rng = np.random.default_rng(0)
    ids = np.zeros((1, 256), dtype=np.uint32)
    ids[0, 0] = 40
    try:
        s.simulate(
            [r1(1)],
            rng,
            {"ids": ids, "pool": np.zeros((40, 8), np.uint8), "out": np.zeros((2, 8), np.uint8)},
            row_bytes=8,
        )
    except IndexError:
        pass
    else:
        raise AssertionError("an id >= pool rows was dereferenced silently")


def test_every_rule_of_the_simulator_has_its_own_pin():
    battery(sim_mod)


def test_the_hand_traces_are_the_protocol_of_the_plans():
    """The hand-written traces use the same op vocabulary as the plan modules and are the shapes the plans emit for a one-ids-block core with two-row slots (the plan batteries run the real ones)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_gather_plan as gp
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows_plan as wp

    for tr in (gp.core_trace(0, 16, 1), wp.core_trace(0, 16, 1, flag=True)):
        assert sim_mod.check_trace(tr) == []
    kinds = {op[0] for tr in (r1(3), w2(3)) for op in tr}
    assert kinds <= {
        "ids_read",
        "read_pool",
        "write_out",
        "read_src",
        "quant",
        "write_pool",
        "rbar",
        "wbar",
        "own_latch",
        "flag_write_if_nan",
    }


MUTANTS = {
    # the schedule
    "p_forced_to_zero": ("self.rng.random() < self.p", "False"),
    "p_forced_to_one": ("self.rng.random() < self.p", "True"),
    "rbar_does_not_force": (
        'elif k == "rbar":\n                self._complete(("r",), force=True)',
        'elif k == "rbar":\n                self._complete(("r",), force=False)',
    ),
    "wbar_does_not_force": (
        'elif k == "wbar":\n                self._complete(("w",), force=True)',
        'elif k == "wbar":\n                self._complete(("w",), force=False)',
    ),
    "no_poison_at_return": (
        "        self.ids = [None, None]\n        self.ring, self.src, self.stag = {}, {}, {}\n",
        "        pass\n",
    ),
    "ids_land_at_issue": (
        'self._issue("r", lambda buf=buf, page=page: self.ids.__setitem__(buf, self.dram["ids"][page].copy()))',
        'self.ids.__setitem__(buf, self.dram["ids"][page].copy())',
    ),
    "pool_write_samples_the_staging_row_at_issue": (
        "def land(j=j, rid=rid):\n                    d = self.stag.get(j)",
        "d0 = self.stag.get(j)\n\n                def land(j=j, rid=rid):\n                    d = d0",
    ),
    "out_write_samples_the_ring_at_issue": (
        "def land(slot=slot, j=j, row=row):\n                    d = self.ring.get((slot, j))",
        "d0 = self.ring.get((slot, j))\n\n                def land(slot=slot, j=j, row=row):\n                    d = d0",
    ),
    "source_poison_is_not_a_nan": ("SRC_POISON_BITS = 0xFFFF", "SRC_POISON_BITS = 0x1234"),
    "owner_gate_dropped": ("if self.nan and self.owner:", "if self.nan:"),
    "owner_threshold_zero": ("int(page[op[2]]) >= OWN_MIN_ID", "int(page[op[2]]) >= 0"),
    # the static checker
    "checker_without_the_write_after_read_rule": (
        "        for c in lands + writes:\n            if c in pend_w:",
        "        for c in lands + writes:\n            if False:",
    ),
    "checker_without_the_read_after_write_rule": (
        "        for c in reads + samples:\n            if c in pend_r:",
        "        for c in reads + samples:\n            if False:",
    ),
    "checker_without_the_double_landing_rule": (
        '        for c in lands:\n            if c in pend_r:\n                bad.append(f"op {n} {op}: second unbarriered read into {c} (first at op {pend_r[c]})")\n',
        "",
    ),
    "checker_ignores_the_ids_cells": (
        "lands, samples, reads, writes = _cells(op)",
        'lands, samples, reads, writes = ([c for c in cs if c[0] != "ids"] for cs in _cells(op))',
    ),
    "checker_without_the_pending_read_at_the_end": ("    if pend_r:\n", "    if False:\n"),
    "checker_without_the_pending_write_at_the_end": ("    if pend_w:\n", "    if False:\n"),
    "checker_forgets_the_flag_write": (
        '        if op[0] == "flag_write_if_nan":\n            pend_w[("flag", op[1])] = n\n',
        "",
    ),
}
# EQUIVALENT (no test can tell them apart, by construction): removing the explicit ``id >= pool rows`` guard of ``Core._id`` (numpy raises the same IndexError at the very next line, covered by the id-past-the-pool check).


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_every_mutant_of_the_simulator_is_caught(name, tmp_path, expect_error):
    old, new = MUTANTS[name]
    text = SRC.read_text()
    assert (
        text.count(old) == 1
    ), f"mutation anchor of {name} found {text.count(old)} times: noc_event_sim.py changed, update MUTANTS"
    path = tmp_path / "noc_event_sim_mut.py"
    path.write_text(text.replace(old, new))
    m = load(path, f"noc_event_sim_mut_{name}")
    with expect_error((AssertionError, ValueError, IndexError, KeyError, TypeError), "."):
        battery(m)
