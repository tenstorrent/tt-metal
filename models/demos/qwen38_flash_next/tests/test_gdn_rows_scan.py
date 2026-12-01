# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The GDN verify pass as one program (tt/fused/gdn_rows_scan.py, QWEN38_VERIFY_GDN_ROWS_SCAN) on the host. No device:
what can be checked without the kernels (the Galaxy checks are tests/test_galaxy_gdn_rows_scan.py).

- numerics (tests/gdn_rows_scan_reference.py, pure torch): the program's emulation (its rounding points and its
  kernels' index arithmetic: the packed a / b tile, the reader's row compaction and conv window, the writer's slots)
  against the chain's (conv_verify_rows -> verify_rows_inputs -> gdn_verify -> rms_norm -> gate) at k = 0 .. 3, from
  slot 0 and from other slots, with held users: the gated rows and every prefix state within the stated tolerance;
  held users' recurrent state (every slot they write) and conv window bit for bit unchanged; the conv state
  (conv_window_commit) bit for bit the chain's;
- program: the named args every kernel reads are passed; the CB plan (unique indices < 64, the unpack-to-dest list
  never an FPU operand, the L1 budget); the work split; the projection's column tiles against qwen36's fold; operand
  checks; the gate constants' layout;
- wiring: the switch off runs the chain exactly (the scan path's functions, conv_verify_rows' op count unchanged), on
  calls the program with the expected operands after the conv window commit.
"""

import re
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import gdn_rows_scan_reference as ref
from models.demos.qwen38_flash_next.tt import gdn as gdn_module
from models.demos.qwen38_flash_next.tt.fused import gdn_rows_scan as rs
from models.demos.qwen38_flash_next.tt.fused import program as fp
from models.demos.qwen38_flash_next.tt.gdn import conv_verify_rows, conv_window_commit, verify_rows_inputs
from models.demos.qwen38_flash_next.tt.gdn_slots import conv_selection_host

GRID = SimpleNamespace(x=12, y=10)  # the Galaxy chips' compute grid
# The device's per-chip geometry (checkpoint de4b8e4): 4 users of a mesh row, 12 / 4 heads, 128 x 128.
DEVICE = dict(users=4, heads=12, key_heads=4, dk=128, dv=128)
# Small heads for the numerics (whole tiles, GQA 3, a / b in one tile right after z, as the device).
SMALL = dict(users=4, heads=6, key_heads=2, dk=32, dv=32)
USERS = SMALL["users"]
SCALE, EPS, RMS_EPS = SMALL["dk"] ** -0.5, 1e-6, 1e-6
KERNEL_DIR = fp.REPO_ROOT / fp.KERNEL_ROOT / rs.NAME
NAMED_READ = re.compile(r'get_named_compile_time_arg_val\("([A-Za-z0-9_]+)"\)')
# Tolerances of the program against the chain [D: 24 cases, k = 0..3, seeds 10..15, PCC >= 0.99987, gated p99
# <= 0.5 % of max, rare elements up to 8 %, states <= 1.2e-2]: the conv rounds its 4-term sum to bf16 once (the chain
# after every term), so q / k / v differ by <= 1 bf16 ulp where they differ; the gated rows are bf16 (the chain's fp32),
# and a row of small rms amplifies its differences in the norm.
MIN_PCC = 0.9995
MAX_STATE_REL = 2e-2  # max |diff| / max |state| per slot
MAX_GATED_P99_REL = 1e-2  # 99th percentile |diff| / max |gated|
MAX_GATED_REL = 1e-1  # max |diff| / max |gated|


def _geometry(tokens, slots, dims=SMALL):
    return rs.Geometry(tokens=tokens, slots=slots, **dims).check()


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def _keep(active):
    flags = torch.as_tensor(active, dtype=torch.float32)
    return SimpleNamespace(conv=flags[None, :, None], conv_hold=(1 - flags)[None, :, None], gate=flags[:, None, None])


def _case(g, seed, sel=None, active=None):
    """One chip's state and inputs at geometry g -> (state, inputs); every value bf16-representable where the device's
    is bf16."""
    gen = torch.Generator().manual_seed(seed)
    users, H, C = g.users, g.heads, g.qkv_dim
    A = g.slots - 1
    width = g.width + 7  # the DRAM-sharded weight pads columns after b: the program must not care
    projected = ref.bf16(torch.randn(g.rows, width, generator=gen))
    projected[:, g.qkv_dim + H * g.dv : g.qkv_dim + H * g.dv + H] *= 2  # a: a spread of decays
    taps = [ref.bf16(torch.randn(1, 1, C, generator=gen) * 0.5) for _ in range(rs.CONV_TAPS)]
    sel = torch.zeros(users, dtype=torch.long) if sel is None else torch.as_tensor(sel)
    state = {
        "live_conv": [ref.bf16(torch.randn(1, users, C, generator=gen)) for _ in range(rs.CONV_TAPS)],
        "ahead_conv": ref.bf16(torch.randn(A, users, C, generator=gen)),
        "select": conv_selection_host(sel[None], rs.CONV_TAPS, g.slots)[0, 0],
        "live": torch.randn(users, H, g.dk, g.dv, generator=gen) * 0.1,
        "ahead": torch.randn(A * users, H, g.dk, g.dv, generator=gen) * 0.1 if A else None,
        "sel": sel,
    }
    inputs = {
        "projected": projected,
        "taps": taps,
        "dt_bias": torch.randn(H, generator=gen),
        "neg_exp_A": -ref.bf16(torch.rand(H, generator=gen) * 4 + 0.1),
        "norm_w": ref.bf16(1 + 0.2 * torch.randn(g.dv, generator=gen)),
        "keep": None if active is None else _keep(active),
    }
    return state, inputs


def _clone(state):
    return {
        k: ([t.clone() for t in v] if isinstance(v, list) else (v.clone() if torch.is_tensor(v) else v))
        for k, v in state.items()
    }


def _both(g, state, inputs, gate="sigmoid"):
    chain_state, program_state = _clone(state), _clone(state)
    chain = ref.chain_pass(conv_verify_rows, verify_rows_inputs, chain_state, inputs, g, SCALE, EPS, RMS_EPS, gate)
    program = ref.program_pass(conv_window_commit, program_state, inputs, g, SCALE, EPS, RMS_EPS, gate)
    return chain, chain_state, program, program_state


def _slots(state, users):
    ahead = [] if state["ahead"] is None else list(state["ahead"].split(users))
    return [state["live"]] + ahead


# ------------------------------------------------------------------------------------------------ numerics
@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("gate", ["sigmoid", "silu"])
def test_program_matches_the_chain_within_tolerance(k, gate):
    """Every prefix state the pass writes (slot t: the state after input t) and the gated rows, k = 0 .. 3."""
    g = _geometry(k + 1, slots=4)
    state, inputs = _case(g, seed=10 + k)
    chain, cs, program, ps = _both(g, state, inputs, gate)
    assert _pcc(program, chain) > MIN_PCC, f"gated PCC {_pcc(program, chain):.6f}"
    diff, top = (program - chain).abs(), chain.abs().max()
    assert diff.flatten().quantile(0.99) <= MAX_GATED_P99_REL * top and diff.max() <= MAX_GATED_REL * top
    for t, (a, b) in enumerate(zip(_slots(ps, USERS), _slots(cs, USERS))):
        if t >= g.tokens:
            assert torch.equal(a, b), f"slot {t} past the pass's inputs was written"
            continue
        rel = ((a - b).abs().max() / b.abs().max()).item()
        assert _pcc(a, b) > MIN_PCC and rel <= MAX_STATE_REL, f"slot {t}: PCC {_pcc(a, b):.6f}, rel {rel:.2e}"


@pytest.mark.parametrize("k", [1, 3])
def test_from_other_slots_with_held_users(k):
    """Users start from different slots (sel) and two are held: the program still tracks the chain, the held users'
    recurrent state is their start state bit for bit in every slot the pass writes, and their live conv window is
    unchanged bit for bit; the conv state of every user is conv_verify_rows' bit for bit."""
    g = _geometry(k + 1, slots=4)
    sel, active = [0, 2, 1, 3], [True, False, True, False]
    state, inputs = _case(g, seed=30 + k, sel=sel, active=active)
    start_states = [_slots(state, USERS)[s][b].clone() for b, s in enumerate(sel)]
    chain, cs, program, ps = _both(g, state, inputs)
    held = [b for b in range(USERS) if not active[b]]
    for b in held:
        for t in range(g.tokens):
            assert torch.equal(_slots(ps, USERS)[t][b], start_states[b]), f"held user {b}, slot {t}"
    for a, b in zip(ps["live_conv"], cs["live_conv"]):
        assert torch.equal(a, b), "conv window: conv_window_commit vs conv_verify_rows"
    assert torch.equal(ps["ahead_conv"], cs["ahead_conv"]), "conv ahead slots"
    live = [b for b in range(USERS) if active[b]]
    p_rows = program.reshape(g.tokens, USERS, -1)[:, live]
    c_rows = chain.reshape(g.tokens, USERS, -1)[:, live]
    assert _pcc(p_rows, c_rows) > MIN_PCC
    for t in range(g.tokens):
        a, b = _slots(ps, USERS)[t][live], _slots(cs, USERS)[t][live]
        assert _pcc(a, b) > MIN_PCC, f"slot {t}"


def test_held_users_keep_their_conv_window_from_slot_0():
    """sel = 0 for every user: a held user's live conv window is the one it had, bit for bit."""
    g = _geometry(4, slots=4)
    active = [False, True, False, True]
    state, inputs = _case(g, seed=7, active=active)
    before = [w.clone() for w in state["live_conv"]]
    _, _, _, ps = _both(g, state, inputs)
    for b in (0, 2):
        for w, w0 in zip(ps["live_conv"], before):
            assert torch.equal(w[0, b], w0[0, b])


def test_every_prefix_state_is_the_sequential_single_input_pass():
    """Slot t of a k = 3 pass equals t + 1 one-input passes chained (the program's claim, upstream's 'die proof' on
    the host): the state after each input is kept, none is skipped."""
    g4 = _geometry(4, slots=4)
    state, inputs = _case(g4, seed=50)
    _, _, _, full = _both(g4, state, inputs)
    seq = _clone(state)
    for t in range(4):
        g1 = _geometry(1, slots=4)
        rows = inputs["projected"].reshape(4, USERS, -1)[t]
        one = dict(inputs, projected=rows)
        ref.program_pass(conv_window_commit, seq, one, g1, SCALE, EPS, RMS_EPS, "sigmoid")
        assert torch.allclose(_slots(full, USERS)[t], seq["live"], rtol=0, atol=1e-6), f"input {t}"


def test_packed_ab_columns_are_qwen36s_a_and_b():
    """The program reads g from column j and beta from column H + j of the packed tile right after z: the columns
    qwen36's _project_qkvzab slices a and b from (a = [qz + vz, + Nv), b = [+ Nv, + 2 Nv))."""
    for dims in (SMALL, DEVICE):
        g = _geometry(1, 1, dims)
        az = g.qkv_dim + g.heads * g.dv
        for j in range(g.heads):
            assert g.ab_tile * rs.TILE + g.a_col(j) == az + j
            assert g.ab_tile * rs.TILE + g.b_col(j) == az + g.heads + j
    d = _geometry(4, 4, DEVICE)
    assert (d.k_tile0, d.v_tile0, d.z_tile0, d.ab_tile, d.qkv_dim // rs.TILE) == (16, 32, 80, 128, 80)
    assert d.item_conv_columns(5) == [4, 5, 6, 7, 20, 21, 22, 23, 52, 53, 54, 55]  # key head 1, value head 5
    assert d.width == 4120  # qkvzab per chip: 2560 + 1536 + 24 (padded to 4128)


# ------------------------------------------------------------------------------------------------ program
@pytest.mark.parametrize("kernel", ["reader", "compute", "writer"])
def test_every_named_arg_a_kernel_reads_is_passed(kernel):
    source = (KERNEL_DIR / f"{kernel}.cpp").read_text()
    read = set(NAMED_READ.findall(source))
    assert read
    g = _geometry(4, 4, DEVICE)
    passed = rs.named_args(g, rs.cb_plan(g), SCALE, EPS, RMS_EPS, "sigmoid", True)
    assert read <= set(passed), f"{kernel}.cpp reads {sorted(read - set(passed))}, not passed"


def test_cb_plan():
    g = _geometry(4, 4, DEVICE)
    plan = rs.cb_plan(g)
    indices = [i for idx, _, _ in plan.values() for i in idx]
    assert len(indices) == len(set(indices)) and max(indices) < fp.CB_COUNT
    names = rs.cb_indices(plan)
    assert set(rs.UNPACK_TO_DEST_FP32) <= set(names)
    fpu_operands = {"q", "k", "kc", "qc", "h", "hn", "bdelta", "p", "s", "t", "orows", "r", "nrm", "sq", "w", "scaler"}
    assert not fpu_operands & set(rs.UNPACK_TO_DEST_FP32)
    assert plan["h"][2] == g.vt * g.kt and plan["hn"][2] == (g.vt + 1) * g.kt
    assert rs.cb_bytes(plan) <= rs.CB_L1_BUDGET, f"{rs.cb_bytes(plan)} B of CBs per core"


def test_work_split_one_item_per_core():
    g = _geometry(4, 4, DEVICE)
    work = fp.split_work(g.users * g.heads, GRID)
    assert len(work) == 48 and {w.count for w in work} == {1}
    assert [it for w in work for it in range(w.start, w.start + w.count)] == list(range(48))
    reader, writer, compute = rs.runtime_args(work, {n: i for i, n in enumerate(_ADDRESSES)}, g)
    assert [len(a) for _, a in reader[:1] + writer[:1] + compute[:1]] == [14, 5, 2]


_ADDRESSES = (
    "projected", "start", "tap0", "tap1", "tap2", "tap3", "constants", "norm", "keep", "sel", "live", "ahead", "out"
)  # fmt: skip


def _fake(shape, dtype, layout=ttnn.TILE_LAYOUT):
    return SimpleNamespace(shape=tuple(shape), dtype=dtype, layout=layout, is_sharded=lambda: False)


def _operands(g):
    f32, b16 = ttnn.float32, ttnn.bfloat16
    return dict(
        projected=_fake((1, g.rows, g.width), b16),
        start=_fake((4, g.users, g.qkv_dim), b16),
        taps=[_fake((1, 1, g.qkv_dim), b16) for _ in range(4)],
        constants=_fake((2, 32, g.heads), f32),
        norm=_fake((1, 1, g.dv), b16),
        keep_gate=_fake((g.users, 1, 1), f32),
        sel=_fake((1, 1, 1, 32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
        live=_fake((g.users, g.heads, g.dk, g.dv), f32),
        ahead=_fake(((g.slots - 1) * g.users, g.heads, g.dk, g.dv), f32),
    )


def test_operand_checks(expect_error):
    g = _geometry(4, 4, DEVICE)
    rs.check_operands(g, **_operands(g))
    bad = _operands(g)
    bad["keep_gate"] = _fake((1, 1, 1, g.users), ttnn.float32)  # the flags row, not DecodeKeep.gate
    with expect_error(ValueError, "keep gate"):
        rs.check_operands(g, **bad)
    bad = _operands(g)
    bad["start"] = _fake((4, g.users, g.qkv_dim), ttnn.float32)
    with expect_error(ValueError, "start must be"):
        rs.check_operands(g, **bad)
    with expect_error(ValueError, "prefix slots"):
        _geometry(5, 4, DEVICE)
    with expect_error(ValueError, "one tile row"):
        rs.Geometry(users=8, heads=12, key_heads=4, dk=128, dv=128, tokens=5, slots=5).check()


def test_gate_constants_layout():
    dt = torch.randn(1, 1, 6)
    nea = ref.bf16(-torch.rand(1, 1, 6))
    out = rs.gate_constants(_DtypeView(), _DT(dt, ttnn.float32), _DT(nea, ttnn.bfloat16))
    assert tuple(out.shape) == (2, 32, 6)
    assert torch.equal(out[0], dt[0].expand(32, 6)) and torch.equal(out[1], nea[0].expand(32, 6))


class _DT:
    """A torch tensor with a ttnn dtype (what gate_constants reads)."""

    def __init__(self, t, dtype):
        self.t, self.dtype, self.shape = t, dtype, tuple(t.shape)


class _DtypeView:
    """The ttnn calls of gate_constants on _DT / torch tensors."""

    def typecast(self, x, dtype):
        return _DT(x.t.float(), dtype)

    def reshape(self, x, shape):
        return x.t.reshape(shape)

    def repeat(self, x, reps):
        return x.repeat(*reps)

    def concat(self, parts, dim):
        return torch.cat(parts, dim=dim)

    def deallocate(self, x):
        pass


# ------------------------------------------------------------------------------------------------ wiring
def _layer(monkeypatch, switch, fuse_ab=True):
    m = object.__new__(gdn_module.Qwen38GatedDeltaNet)
    m.args = SimpleNamespace(verify_gdn_rows_scan=switch)
    m.prefix_scan, m.decode_fused, m._fuse_ab = True, True, fuse_ab
    m.n_users, m.Nv, m.Nk, m.Dk, m.Dv, m.K = USERS, 6, 2, 32, 32, 4
    m.qkv_dim_tp, m.value_dim_tp, m.scale, m.out_gate = 320, 192, SCALE, "sigmoid"
    m._row_ahead = torch.zeros(3 * USERS, 6, 32, 32)
    m._row_rec = torch.zeros(USERS, 6, 32, 32)
    m._rows_scan_constants = "constants" if switch else None
    m._selection = SimpleNamespace(slots=4, tensor="sel", conv_select=None, pending=False)
    m.tw = {"conv_taps": "taps", "norm_w": "norm", "out": "w_out"}
    return m


def test_rows_scan_ready_needs_the_switch_the_scan_and_the_fused_projection(monkeypatch):
    assert _layer(monkeypatch, True).rows_scan_ready
    assert not _layer(monkeypatch, False).rows_scan_ready
    assert not _layer(monkeypatch, True, fuse_ab=False).rows_scan_ready
    m = _layer(monkeypatch, True)
    m._row_ahead = None  # no prefix slots: no scan, so no program
    assert not m.rows_scan_ready


class _Stop(Exception):
    pass


@pytest.mark.parametrize("switch", [False, True])
def test_forward_verify_row_takes_the_program_only_when_switched_on(monkeypatch, switch, expect_error):
    """Off: the chain's projection runs (its five slices, the gates, _verify_scan ...) and the program is never called;
    on: _verify_rows_scan's gated rows go straight to the out projection."""
    m = _layer(monkeypatch, switch)
    m._row_conv = []
    calls = []
    monkeypatch.setattr(
        gdn_module, "ttnn", SimpleNamespace(L1_MEMORY_CONFIG=None, clone=lambda t: t, reshape=lambda x, s: x)
    )

    def chain_projection(*a, **k):
        calls.append("chain")
        raise _Stop("stop")

    def program(x, n, keep):
        calls.append(("program", n, keep))
        return "gated"

    def row_proj(gated, w):
        calls.append(("row_proj", gated, w))
        raise _Stop("stop")

    monkeypatch.setattr(m, "_project_qkvzab", chain_projection, raising=False)
    monkeypatch.setattr(m, "_verify_rows_scan", program, raising=False)
    monkeypatch.setattr(m, "_row_proj", row_proj, raising=False)
    x = SimpleNamespace(shape=(1, 1, 4 * USERS, 64))
    with expect_error(_Stop, "stop"):
        m.forward_verify_row(x, "keep", 4, record=None)
    if switch:
        assert calls == [("program", 4, "keep"), ("row_proj", "gated", "w_out")]
    else:
        assert calls == ["chain"]


def test_verify_rows_scan_commits_the_conv_window_and_calls_the_program(monkeypatch):
    """The program gets the unsliced projection, the start window conv_window_commit returns (the window at each
    user's slot), the layer's taps / gate constants / norm / keep gate / sel / live and ahead state, the pass's
    geometry and the layer's scale, eps and gate; the conv state is committed as conv_verify_rows commits it."""
    g = _geometry(4, slots=4)
    sel, active = [0, 1, 3, 2], [True, True, False, True]
    state, inputs = _case(g, seed=70, sel=sel, active=active)
    m = _layer(monkeypatch, True)
    m._row_conv = [w.clone() for w in state["live_conv"]]
    m._conv_ahead = state["ahead_conv"].clone()
    m._selection.conv_select = state["select"]
    ops = ref.Bf16Ops()
    monkeypatch.setattr(gdn_module, "ttnn", ops)
    qkvzab = inputs["projected"][None]
    monkeypatch.setattr(m, "_project_qkvzab_rows", lambda x3, rows: qkvzab, raising=False)
    got = {}

    def program(*args, **kwargs):
        got["args"], got["kwargs"] = args, kwargs
        return "gated"

    monkeypatch.setattr(rs, "gdn_rows_scan", program)
    keep = inputs["keep"]
    x = torch.zeros(1, 1, g.rows, 64)
    assert m._verify_rows_scan(x, 4, keep) == "gated"
    projected, start, taps, constants, norm, keep_gate, sel_t, live, ahead, geometry = got["args"]
    assert projected is qkvzab and taps == "taps" and constants == "constants" and norm == "norm"
    assert keep_gate is keep.gate and sel_t == "sel" and live is m._row_rec and ahead is m._row_ahead
    assert geometry == g
    assert got["kwargs"] == dict(scale=SCALE, eps=gdn_module.qwen36_gdn.L2_NORM_EPS, rms_eps=1e-6, gate="sigmoid",
                                 memory_config=None)  # fmt: skip
    expected_start = gdn_module.conv_start_window(
        ref.Bf16Ops(), state["live_conv"], state["ahead_conv"], state["select"]
    )
    assert torch.equal(start, expected_start)
    chain = _clone(state)
    conv_verify_rows(ref.Bf16Ops(), chain["live_conv"], chain["ahead_conv"], chain["select"],
                     qkvzab[:, :, : g.qkv_dim].clone(), inputs["taps"], 4, USERS, keep=keep)  # fmt: skip
    assert all(torch.equal(a, b) for a, b in zip(m._row_conv, chain["live_conv"]))
    assert torch.equal(m._conv_ahead, chain["ahead_conv"])


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_conv_verify_rows_op_count_is_unchanged(n):
    """The refactor (the shared commit) leaves conv_verify_rows' ops as they were (test_gdn_verify_rows: the same
    count at every n, +3 for a pass shorter than the slots)."""
    from models.demos.qwen38_flash_next.tests.test_gdn_verify_rows import TorchOps
    from models.demos.qwen38_flash_next.tests.test_gdn_verify_rows import _keep as keep_rows_keep
    from models.demos.qwen38_flash_next.tests.test_gdn_verify_rows import _rows, _select, _state, _taps

    live, ahead = _state(5)
    ops = TorchOps()
    conv_verify_rows(ops, live, ahead, _select(torch.zeros(4, dtype=torch.long), 5), _rows(n, n), _taps(), n, 4,
                     keep=keep_rows_keep(torch.tensor([True, True, False, True])))  # fmt: skip
    assert ops.ops == (27 if n < 5 else 24)


def test_the_switch_is_on_by_default():
    from models.demos.qwen38_flash_next.tt import run_config as rc

    assert rc.RunConfig().verify_gdn_rows_scan is True
    assert rc.RunConfig.from_env({rc.VERIFY_GDN_ROWS_SCAN_ENV: "0"}).verify_gdn_rows_scan is False
