# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-A0 CPU tests (KSPEC_KERNEL_PLAN.md s6 gate 2, K-A design s4).

1. ``QWEN4_GDN_ROWS_STUB`` host plumbing: default 1 (off), range 1..8, the one-item-per-core / one-deep-CB refusal, and that the compute kernel's off path is the old code
   (every stub line is behind the macro or a constexpr that is false at R = 1).
2. The K-A ORACLE the stub stands in for, in torch fp32 (the algebra of the deferred state write-back, not the silicon): one 8-row round emits the outputs o_j and a pending record
   (k_j, u_j = delta_j, g_j) per row and does NOT write S_1..S_8; the next round replays the first n = accepted + 1 records onto S_0, and the result must equal the serial chain's S_n
   BIT for bit, for every acceptance count (a rejection at each position), on 3 draws, with the rejected rows' records poisoned (NaN / inf).  Same op order as
   ``reference.gated_delta_recurrent`` (state * decay, remembered = key . state, delta = (v - remembered) * beta, state += key (x) delta).
"""

import math
import re
from pathlib import Path

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.reference import gated_delta_recurrent
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs

KDIR = Path(gs.__file__).parent / "kernels"
COMPUTE = (KDIR / "compute.cpp").read_text()
FLAT = re.sub(r"\s+", " ", COMPUTE)  # clang-format owns the indentation


# ---------------------------------------------------------------- host plumbing
def test_default_off(monkeypatch):
    monkeypatch.delenv(gs.ROWS_STUB_ENV, raising=False)
    assert gs.rows_stub() == 1
    monkeypatch.setenv(gs.ROWS_STUB_ENV, "8")
    assert gs.rows_stub() == 8


@pytest.mark.parametrize("bad", ["0", "9", "-1"])
def test_range(monkeypatch, expect_error, bad):
    monkeypatch.setenv(gs.ROWS_STUB_ENV, bad)
    with expect_error(ValueError):
        gs.rows_stub()


def test_stub_needs_one_item_per_core_and_one_deep_state_cbs(monkeypatch, expect_error):
    monkeypatch.setenv("QWEN4_GDN_DEPTH_IN_ITEMS", "1")
    monkeypatch.setattr(gs, "DEPTH_OUT", 1)
    gs.check_rows_stub(8, 1)  # B <= 8 at 8 heads on >= 64 cores, every state CB one item deep: fine
    gs.check_rows_stub(1, 5)  # stub off: nothing is checked, any placement
    with expect_error(ValueError):
        gs.check_rows_stub(8, 2)  # two items on a core (B = 16 on a small grid)
    monkeypatch.setattr(
        gs, "DEPTH_OUT", 2
    )  # the default depth: the snew / outs aliases would drift by one item per repetition
    with expect_error(ValueError):
        gs.check_rows_stub(4, 1)
    monkeypatch.setattr(gs, "DEPTH_OUT", 1)
    monkeypatch.setenv("QWEN4_GDN_DEPTH_IN_ITEMS", "0")  # the state-in CBs three items deep: the smm alias would drift
    with expect_error(ValueError):
        gs.check_rows_stub(4, 1)


def test_two_items_per_core_only_behind_the_knob(monkeypatch, expect_error):
    """B = 16 (D-760): 128 items on 13 x 8 cores = 2 per core on some; default refused, QWEN4_GDN_CHUNK_ITEMS=2 allows 2 (never 3), the depth rules stay."""
    monkeypatch.setenv("QWEN4_GDN_DEPTH_IN_ITEMS", "1")
    monkeypatch.setattr(gs, "DEPTH_OUT", 1)
    monkeypatch.delenv("QWEN4_GDN_CHUNK_ITEMS", raising=False)
    assert gs.chunk_items_max() == 1
    with expect_error(ValueError, "one item per core"):
        gs.check_rows_stub(2, 2)
    monkeypatch.setenv("QWEN4_GDN_CHUNK_ITEMS", "2")
    gs.check_rows_stub(2, 2)
    gs.check_rows_stub(2, 1)
    with expect_error(ValueError, "one item per core"):
        gs.check_rows_stub(2, 3)
    monkeypatch.setattr(gs, "DEPTH_OUT", 2)
    with expect_error(ValueError, "one item per core"):
        gs.check_rows_stub(2, 2)
    monkeypatch.setenv("QWEN4_GDN_CHUNK_ITEMS", "3")
    with expect_error(ValueError, "must be 1 or 2"):
        gs.chunk_items_max()


def test_kernel_off_path_is_the_old_code():
    assert re.search(r"#ifndef GDN_ROWS_STUB\s+#define GDN_ROWS_STUB 1\s+#endif", COMPUTE)
    assert "constexpr bool stub = rows_stub > 1;" in FLAT
    # the repetition loop exists only when the stub is on; the off path is a plain block with fin == true
    assert re.search(
        r"#if GDN_ROWS_STUB > 1\s+(if constexpr \(replay_n\) \{.*?\}\s+\}\s+)?for \(uint32_t rep = 0; rep < rows_stub; \+\+rep\) \{",
        COMPUTE,
        re.S,
    )
    assert re.search(r"#else\s+\{\s+constexpr bool fin = true;\s+#endif", COMPUTE)
    # every pop / push the repetitions must not do early is gated on fin, the ones the stub adds on stub (G-A0b: or on pr, a constexpr false unless QWEN4_GDN_ROWS_FULL)
    for needle in (
        "if (last && fin) { cb_pop(cb_qkv",
        "if (last && fin) { cb_pop(cb_krow",
        "if (last && fin) { cb_pop(cb_qrow",
        "if (last || stub) { cb_pop(cb_kcol",
        "if (first || stub) {",
        "if (fin) { // the stub repetitions before the last keep the state and the scalars state_pop(); }",
        "if (fin || pr) { // (G-A0b: the scalars of every repetition are its own)",
    ):
        assert needle in FLAT, needle
    # only the last repetition hands the state and the o row to the writer (G-A0b: every repetition's o row, and with the V1 bit every repetition's state)
    assert "const uint32_t o_cb = (fin || pr) ? cb_osend : unused_o;" in FLAT
    assert re.search(r"if \(fin \|\| snap_on\) \{\s+snew_to_outs\(\);\s+\} else \{\s+snew_drop\(\);", COMPUTE)


# ---------------------------------------------------------------- the K-A oracle (torch fp32)
DK = DV = 8  # small head dim: the algebra does not depend on 128, the test is about op order and the prefix rule
ROWS = 8  # anchor + 7 proposals


def draw(seed, heads=2):
    g = torch.Generator().manual_seed(seed)
    k = torch.nn.functional.normalize(torch.randn(ROWS, heads, DK, generator=g), dim=-1)
    q = torch.nn.functional.normalize(torch.randn(ROWS, heads, DK, generator=g), dim=-1) / math.sqrt(DK)
    v = torch.randn(ROWS, heads, DV, generator=g)
    beta = torch.rand(ROWS, heads, generator=g)
    g_decay = torch.rand(ROWS, heads, generator=g) * 0.5 + 0.5
    s0 = torch.randn(heads, DK, DV, generator=g)
    return k, q, v, beta, g_decay, s0


def serial_chain(s0, k, q, v, beta, g_decay):
    """The in-round chain: per row j, state_j -> (o_j, state_{j+1}) with the pending record (k_j, u_j, g_j); the same ops as gated_delta_recurrent."""
    s, outs, states, records = s0, [], [s0], []
    for j in range(k.shape[0]):
        s = s * g_decay[j][:, None, None]
        remembered = (s * k[j].unsqueeze(-1)).sum(dim=-2)
        u = (v[j] - remembered) * beta[j].unsqueeze(-1)
        s = s + k[j].unsqueeze(-1) * u.unsqueeze(-2)
        outs.append((s * q[j].unsqueeze(-1)).sum(dim=-2))
        states.append(s)
        records.append((k[j].clone(), u.clone(), g_decay[j].clone()))
    return torch.stack(outs), states, records


def replay(s0, records, n):
    """The next round's prologue: the first n pending records onto S_0, the same sequential fp32 updates, written once."""
    s = s0
    for kj, uj, gj in records[:n]:
        s = s * gj[:, None, None]
        s = s + kj.unsqueeze(-1) * uj.unsqueeze(-2)
    return s


def test_serial_chain_is_the_reference_recurrence():
    k, q, v, beta, g_decay, s0 = draw(0)
    outs, states, _ = serial_chain(s0, k, q, v, beta, g_decay)
    # reference.gated_delta_recurrent: [B, S, Hv, D]; its l2-norm is off (inputs are normalised) and it scales q by 1/sqrt(dk), which draw() already folded in
    ref_out, ref_state = gated_delta_recurrent(
        q.unsqueeze(0) * math.sqrt(DK),
        k.unsqueeze(0),
        v.unsqueeze(0),
        g_decay.log().unsqueeze(0),
        beta.unsqueeze(0),
        s0.unsqueeze(0),
        l2_normalize_qk=False,
    )
    torch.testing.assert_close(outs, ref_out[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(states[-1], ref_state[0], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_replay_of_the_accepted_prefix_equals_the_serial_chain_bitwise(seed):
    k, q, v, beta, g_decay, s0 = draw(seed)
    outs, states, records = serial_chain(s0, k, q, v, beta, g_decay)
    for accepted in range(
        ROWS
    ):  # a rejection after `accepted` proposals: rows 0..accepted are committed (anchor + accepted proposals)
        n = accepted + 1
        poisoned = [
            (kj * float("nan"), uj * float("inf"), gj * float("nan")) if j >= n else (kj, uj, gj)
            for j, (kj, uj, gj) in enumerate(records)
        ]  # the rejected rows' records are garbage: the replay must never read them
        committed = replay(s0, poisoned, n)
        assert torch.equal(committed, states[n]), (seed, accepted)
        assert torch.isfinite(committed).all()
        # causality: the outputs of the committed rows do not depend on any later row (they were emitted by the chain before it)
        assert torch.isfinite(outs[:n]).all()
        # the round after: continuing from the committed state gives the same rows as a chain that never speculated
        k2, q2, v2, b2, g2, _ = draw(seed + 100)
        again = serial_chain(committed, k2, q2, v2, b2, g2)[0]
        base = serial_chain(states[n], k2, q2, v2, b2, g2)[0]
        assert torch.equal(again, base)


def test_replay_special_values():
    k, q, v, beta, g_decay, s0 = draw(7)
    s0 = s0.clone()
    s0[0, 0, 0], s0[1, 2, 3] = -0.0, 0.0  # signed zeros survive the same op sequence
    k[3] = 0.0  # a zero key row: delta = v * beta, the outer product is zero
    beta[5] = 0.0  # beta 0: the row leaves the state decayed only
    g_decay[6] = 1.0  # no decay
    _, states, records = serial_chain(s0, k, q, v, beta, g_decay)
    for n in range(1, ROWS + 1):
        assert torch.equal(replay(s0, records, n), states[n])
    assert torch.equal(replay(s0, records, 0), s0)  # nothing accepted-and-committed: the state is untouched


def test_pending_record_and_traffic_numbers_of_the_plan():
    """KSPEC_KERNEL_PLAN.md K-A: a pending record of about 8 KB per item and one state read + one write per round whatever K."""
    rec_bytes = ROWS * (D.HEAD_DIM + D.HEAD_DIM + 1) * 4  # k_j, u_j (fp32 x 128 each) and g_j per row
    assert rec_bytes == 8224
    state_bytes = D.HEAD_DIM * D.HEAD_DIM * 4
    assert state_bytes == 65536  # S_0 stays 64 KB in L1 for the whole round
    assert rec_bytes / state_bytes < 0.13
