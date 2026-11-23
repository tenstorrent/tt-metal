# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The GDN verify program (tt/fused/gdn_verify.py, its kernels under tt/fused/kernels/gdn_verify/) and its prefix-slot
wiring (tt/gdn_slots.py, spec_verify.verify_recorded_states) on the host. No device: the kernels have never compiled;
these check what can be checked without them.

- program: every named compile-time arg a kernel reads is passed; the CB plan (indices, pages, L1 bytes); the work
  split covers every (user, head, V tile) once; the slot and input page arithmetic of the kernels against the tile
  order of the tensors; the shape checks; the runtime argument order;
- slot semantics (tests/spec_kernel_reference.gdn_verify_reference, the program on the host in the op's scalar-norm
  form): tokens = 1 from slot 0 is gdn_decode's step; slot t holds the state after t + 1 steps; the next pass from
  sel = a equals a chain that never saw the rejected inputs; settle (zeros, beta = g = 0) is the exact identity; a held
  user keeps its state in every slot;
- wiring: sel = kept - 1, its per-chip row, and the verify snapshots leave the recurrent state out only with the scan.
"""

import re
from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tests.spec_kernel_reference import gdn_op_step, gdn_verify_reference
from models.demos.qwen38_flash_next.tt.fused import gdn_verify as gv
from models.demos.qwen38_flash_next.tt.fused import program as fp
from models.demos.qwen38_flash_next.tt.gdn_slots import selection_after_commit, selection_host_values
from models.demos.qwen38_flash_next.tt.spec_verify import verify_recorded_states

GRID = SimpleNamespace(x=12, y=10)  # the Galaxy chips' compute grid
# Per chip on the (8, 4) mesh, checkpoint de4b8e4: 4 users of the mesh row, 12 value heads, dk = dv = 128.
USERS, HEADS, K, V = 4, 12, 128, 128
KT, VT = K // fp.TILE, V // fp.TILE
KERNEL_DIR = fp.REPO_ROOT / fp.KERNEL_ROOT / gv.NAME
NAMED_READ = re.compile(r'get_named_compile_time_arg_val\("([A-Za-z0-9_]+)"\)')


# ------------------------------------------------------------------------------------------------ program
@pytest.mark.parametrize("kernel", ["reader", "compute", "writer"])
def test_every_named_arg_a_kernel_reads_is_passed(kernel):
    """A name the kernel reads but the host does not pass fails only at the JIT compile: catch it here."""
    source = (KERNEL_DIR / f"{kernel}.cpp").read_text()
    read = set(NAMED_READ.findall(source))
    assert read, f"{kernel}.cpp reads no named args"
    passed = gv.named_args(HEADS, KT, VT, USERS, tokens=4, slots=4, scale=K**-0.5, eps=1e-6)
    assert read <= set(passed), f"{kernel}.cpp reads {sorted(read - set(passed))}, not passed"


def test_cb_plan():
    """gdn_decode's 70 fp32 pages at Kt = 4 plus cb_hn (2 Kt) and the sel scratch page: 79 pages, 316 KiB."""
    indices = [i for indices, _ in gv.CB_PLAN.values() for i in indices]
    assert len(indices) == len(set(indices)), "a CB index used twice"
    assert max(indices) < fp.CB_COUNT
    names = gv.cb_indices()
    assert set(gv.UNPACK_TO_DEST_FP32) <= set(names)
    assert names["h32"] == names["h"] + 1 and names["hn32"] == names["hn"] + 1
    pages = gv.cb_pages(KT)
    assert pages["hn"] == pages["h"] == pages["h_out"] == 2 * KT
    assert sum(pages.values()) == 79
    assert gv.cb_bytes(KT) == 79 * 4096 == 323_584
    assert gv.cb_bytes(KT) < 1_400_000  # within a Blackhole worker's L1 (1.5 MB, less the firmware's share)


def test_the_matmul_views_are_not_unpacked_to_dest():
    """cb_h / cb_hn feed the FPU matmuls (k @ h, q @ h): unpack-to-dest fp32 would break them; their fp32 views do not."""
    assert not {"h", "hn", "q", "k", "kc", "qc", "bdelta"} & set(gv.UNPACK_TO_DEST_FP32)
    assert {"h32", "hn32"} <= set(gv.UNPACK_TO_DEST_FP32)


def test_work_split_covers_every_unit_once():
    units = USERS * HEADS * VT  # 192
    work = fp.split_work(units, GRID)
    assert len(work) == GRID.x * GRID.y == 120
    covered = [u for w in work for u in range(w.start, w.start + w.count)]
    assert covered == list(range(units))
    assert {w.count for w in work} == {1, 2}  # 72 cores take 2 units: the critical path is 2 (k + 1) token steps
    assert sum(w.count == 2 for w in work) == 72
    coords = {gv.unit_coords(u, HEADS, VT) for u in range(units)}
    assert coords == {(b, j, vt) for b in range(USERS) for j in range(HEADS) for vt in range(VT)}


def _tile_page(shape, index):
    """The page of element `index` in an interleaved TILE tensor of this shape (tiles over the last two dims, padded;
    pages in row-major order of the batch dims, then tile rows, then tile columns)."""
    *batch, rows, cols = shape
    *bi, r, c = index
    page = 0
    for n, i in zip(batch, bi):
        page = page * n + i
    row_tiles, col_tiles = -(-rows // fp.TILE), -(-cols // fp.TILE)
    return (page * row_tiles + r // fp.TILE) * col_tiles + c // fp.TILE


@pytest.mark.parametrize("slots", [1, 2, 4, 5])
def test_slot_pages_are_the_tiles_of_the_slot(slots):
    """Slot s of user b is row s * B + b of [live; ahead]: the kernels' page of state tile (kt, vt) of (b, j) is that
    tile's page in the live tensor (s = 0) or the ahead tensor (s >= 1)."""
    for s in range(slots):
        for b in range(USERS):
            for j in (0, 5, HEADS - 1):
                for kt in range(KT):
                    for vt in range(VT):
                        tensor, page = gv.slot_page(s, b, j, kt, vt, USERS, HEADS, KT, VT)
                        element = (b if s == 0 else (s - 1) * USERS + b, j, kt * fp.TILE, vt * fp.TILE)
                        rows = USERS if s == 0 else (slots - 1) * USERS
                        assert tensor == ("live" if s == 0 else "ahead")
                        assert page == _tile_page((rows, HEADS, K, V), element)


@pytest.mark.parametrize("tokens", [1, 4])
def test_input_rows_are_token_major(tokens):
    """q of input t of user b, head j is in tile row input_head_tile of [tokens * B, 1, H, K], at row j % 32."""
    for t in range(tokens):
        for b in range(USERS):
            for j in range(HEADS):
                page = gv.input_head_tile(t, b, j, USERS, -(-HEADS // fp.TILE)) * KT
                assert page == _tile_page((tokens * USERS, 1, HEADS, K), (t * USERS + b, 0, j, 0))
                # g and beta [rows, 1, H]: the head is a column of the tile row
                assert gv.input_head_tile(t, b, j, USERS, 1) == _tile_page(
                    (tokens * USERS, 1, HEADS), (t * USERS + b, 0, j)
                )


def _shapes(tokens, slots):
    rows = tokens * USERS
    ahead = None if slots == 1 else ((slots - 1) * USERS, HEADS, K, V)
    q = (rows, 1, HEADS, K)
    return q, q, (rows, 1, HEADS, V), (rows, 1, HEADS), (rows, 1, HEADS), (USERS, HEADS, K, V), ahead, (1, 1, 1, 32)


def test_shape_checks():
    assert gv.check_shapes(*_shapes(4, 4), 4) == (USERS, HEADS, K, V, 4)
    assert gv.check_shapes(*_shapes(1, 1), 1)[-1] == 1  # the plain step: no ahead tensor
    assert gv.check_shapes(*_shapes(1, 4), 1)[-1] == 4  # settle: one token, any slot


@pytest.mark.parametrize(
    "case, message",
    [
        ("more tokens than slots", "prefix slots"),
        ("ahead not whole slots", "not whole slots"),
        ("q rows", "expected"),
        ("too many users", "users"),
    ],
)
def test_bad_shapes_are_refused(case, message, expect_error):
    shapes = list(_shapes(4, 4))
    tokens = 4
    if case == "more tokens than slots":
        tokens, shapes = 4, list(_shapes(4, 3))
    elif case == "ahead not whole slots":
        shapes[6] = (3 * USERS + 1, HEADS, K, V)
    elif case == "q rows":
        shapes[0] = (3 * USERS, 1, HEADS, K)
    else:
        shapes = list(_shapes(1, 1))
        shapes[5] = (33, HEADS, K, V)
        shapes[0] = shapes[1] = (33, 1, HEADS, K)
        tokens = 1
    with expect_error(ValueError, message):
        gv.check_shapes(*shapes, tokens)


def test_runtime_args_follow_the_kernels_order():
    work = fp.split_work(USERS * HEADS * VT, GRID)
    addresses = {n: 1000 + i for i, n in enumerate(("q", "k", "v", "g", "beta", "live", "ahead", "sel", "o"))}
    reader, writer, compute = gv.runtime_args(work, addresses)
    w = work[3]
    assert reader[3] == (w.core, [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, w.start, w.count])
    assert writer[3] == (w.core, [1008, 1005, 1006, w.start, w.count])
    assert compute[3] == (w.core, [w.count])
    # The kernels' documented order
    assert (
        "0 q   1 k   2 v   3 g   4 beta   5 live state   6 ahead state   7 sel"
        in (KERNEL_DIR / "reader.cpp").read_text()
    )
    assert (
        "0 o   1 live state   2 ahead state (addresses)   3 start_unit   4 num_units"
        in (KERNEL_DIR / "writer.cpp").read_text()
    )


# ------------------------------------------------------------------------------------------------ slot semantics
B, H, DK, DV = 3, 4, 32, 32
SCALE, EPS = DK**-0.5, 1e-6


def _inputs(tokens, seed):
    g = torch.Generator().manual_seed(seed)
    rows = tokens * B
    return (
        torch.randn(rows, H, DK, generator=g),
        torch.randn(rows, H, DK, generator=g),
        torch.randn(rows, H, DV, generator=g),
        torch.rand(rows, H, generator=g),
        -torch.rand(rows, H, generator=g),
    )


def _rows(x, t):
    return x[t * B : (t + 1) * B]


def _chain(state, inputs, tokens):
    """tokens single-token gdn_decode steps from state -> (outputs [tokens * B, ...], states after each)."""
    outs, states = [], []
    for t in range(tokens):
        o, state = gdn_op_step(*(_rows(x, t) for x in inputs), state, SCALE, EPS)
        outs.append(o)
        states.append(state)
    return torch.cat(outs), states


def _state(seed=7):
    return torch.randn(B, H, DK, DV, generator=torch.Generator().manual_seed(seed))


def test_one_token_from_slot_0_is_the_plain_step():
    h0 = _state()
    inputs = _inputs(1, 1)
    live, ahead = h0.clone(), torch.full((3 * B, H, DK, DV), float("nan"))
    o = gdn_verify_reference(*inputs, live, ahead, torch.zeros(B, dtype=torch.long), 1, SCALE, EPS)
    o_ref, h_ref = gdn_op_step(*inputs, h0, SCALE, EPS)
    assert torch.equal(o, o_ref) and torch.equal(live, h_ref)
    assert ahead.isnan().all(), "a plain step writes no other slot"


def test_one_slot_without_ahead_is_the_plain_step():
    """ahead=None (one slot), as gdn_verify takes it (review finding 4)."""
    h0, inputs = _state(), _inputs(1, 1)
    live = h0.clone()
    o = gdn_verify_reference(*inputs, live, None, torch.zeros(B, dtype=torch.long), 1, SCALE, EPS)
    o_ref, h_ref = gdn_op_step(*inputs, h0, SCALE, EPS)
    assert torch.equal(o, o_ref) and torch.equal(live, h_ref)


def test_the_reader_zeroes_the_cbs_over_their_host_depth():
    """The reader's zeroing depth is the host's DOUBLE, passed as a named arg (review finding 5)."""
    args = gv.named_args(HEADS, KT, VT, USERS, tokens=4, slots=4, scale=K**-0.5, eps=1e-6)
    assert args["buffers"] == gv.DOUBLE
    for name in ("q", "k", "kc", "qc"):
        assert gv.cb_pages(KT)[name] == args["buffers"] * KT
    assert gv.cb_pages(KT)["v"] == args["buffers"]
    assert 'get_named_compile_time_arg_val("buffers")' in (KERNEL_DIR / "reader.cpp").read_text()


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_slot_t_holds_the_state_after_t_plus_1_steps(k):
    h0, inputs = _state(), _inputs(k + 1, 2)
    live, ahead = h0.clone(), torch.zeros(max(k, 1) * B, H, DK, DV)
    o = gdn_verify_reference(*inputs, live, ahead, torch.zeros(B, dtype=torch.long), k + 1, SCALE, EPS)
    o_ref, states = _chain(h0, inputs, k + 1)
    assert torch.equal(o, o_ref)
    slots = [live] + list(ahead.split(B))
    for t in range(k + 1):
        assert torch.equal(slots[t], states[t]), f"slot {t}"


@pytest.mark.parametrize("k", [1, 2, 3])
def test_next_pass_from_sel_equals_a_chain_without_the_rejected_inputs(k):
    """Every accepted a = 0..k per user (different users different a): the next pass (k + 1 new inputs) from sel = a
    equals a chain of the a + 1 kept inputs then the new ones; it overwrites the slot it reads."""
    h0, first, second = _state(), _inputs(k + 1, 3), _inputs(k + 1, 4)
    for accepted in [torch.tensor([a, (a + 1) % (k + 1), k]) for a in range(k + 1)]:
        live, ahead = h0.clone(), torch.zeros(k * B, H, DK, DV)
        gdn_verify_reference(*first, live, ahead, torch.zeros(B, dtype=torch.long), k + 1, SCALE, EPS)
        o = gdn_verify_reference(*second, live, ahead, accepted, k + 1, SCALE, EPS)
        _, states = _chain(h0, first, k + 1)
        start = torch.stack([states[int(a)][b] for b, a in enumerate(accepted)])
        o_ref, states2 = _chain(start, second, k + 1)
        assert torch.equal(o, o_ref)
        slots = [live] + list(ahead.split(B))
        for t in range(k + 1):
            assert torch.equal(slots[t], states2[t])


def test_settle_moves_the_selected_slot_into_the_live_one_exactly():
    """One token of zeros, beta = g = 0: h * exp(0) + k^T (0 * delta) = h bit for bit; o stays finite."""
    k = 3
    live, ahead = _state(1), torch.randn(k * B, H, DK, DV, generator=torch.Generator().manual_seed(2))
    sel = torch.tensor([0, 2, 3])
    expected = torch.stack([([live] + list(ahead.split(B)))[int(s)][b].clone() for b, s in enumerate(sel)])
    zeros = (torch.zeros(B, H, DK), torch.zeros(B, H, DK), torch.zeros(B, H, DV), torch.zeros(B, H), torch.zeros(B, H))
    o = gdn_verify_reference(*zeros, live, ahead, sel, 1, SCALE, EPS)
    assert torch.equal(live, expected)
    assert torch.isfinite(o).all()


def test_a_held_user_keeps_its_state_in_every_slot():
    """beta = g = 0 on every input of user 1 (DecodeKeep.gate): every slot gets its selected state, so any sel is right."""
    k = 2
    live, ahead = _state(3), torch.randn(k * B, H, DK, DV, generator=torch.Generator().manual_seed(5))
    sel = torch.tensor([0, 2, 1])
    held = ([live] + list(ahead.split(B)))[2][1].clone()
    q, kk, v, beta, g = _inputs(k + 1, 6)
    for t in range(k + 1):
        beta[t * B + 1] = 0
        g[t * B + 1] = 0
    gdn_verify_reference(q, kk, v, beta, g, live, ahead, sel, k + 1, SCALE, EPS)
    for slot in [live] + list(ahead.split(B)):
        assert torch.equal(slot[1], held)


# ------------------------------------------------------------------------------------------------ wiring
def test_sel_is_kept_minus_one():
    kept = torch.tensor([[1, 4, 2, 3], [4, 4, 1, 1]])
    assert torch.equal(selection_after_commit(kept, torch.ones_like(kept, dtype=torch.bool)), kept - 1)


def test_sel_rows_hold_their_mesh_rows_users():
    sel = torch.tensor([[0, 1, 2, 3], [3, 3, 0, 1]])
    host = selection_host_values(sel)
    assert tuple(host.shape) == (2, 4, 1, 1, 1, 32) and host.dtype == torch.int32
    for r in range(2):
        for c in range(4):
            assert host[r, c, 0, 0, 0, :4].tolist() == sel[r].tolist()  # every chip of row r: the row's 4 users
            assert not host[r, c, 0, 0, 0, 4:].any()


def _gdn_layer(scan_ready):
    rec, conv = object(), [object(), object()]
    attention = SimpleNamespace(_row_rec=rec, _row_conv=conv, scan_ready=scan_ready)
    return SimpleNamespace(is_linear=True, layer_idx=3, attention=attention), rec


@pytest.mark.parametrize("scan_ready", [False, True])
def test_verify_snapshots_leave_the_gdn_state_out_only_with_the_scan(scan_ready):
    """With the scan the recurrent state and the conv window are both in prefix slots (tests/test_gdn_verify_rows.py):
    nothing of the layer is snapshot; without it both roll back by snapshot."""
    layer, rec = _gdn_layer(scan_ready)
    recorded = [t for _, t, _ in verify_recorded_states(layer)]
    assert (rec in recorded) is not scan_ready
    assert all((w in recorded) is not scan_ready for w in layer.attention._row_conv)


def test_the_scan_switch_is_off_by_default():
    from models.demos.qwen38_flash_next.tt.run_config import RunConfig

    assert RunConfig().spec_gdn_scan is False
    assert RunConfig.from_env({"QWEN38_SPEC_GDN_SCAN": "1"}).spec_gdn_scan is True


def test_restart_users_with_prefix_slots_zeroes_only_the_live_state(monkeypatch):
    """review2 finding 1: once enable_prefix_slots has allocated the conv ahead rows (in state_buffers), a new user's
    restart must still work and leave the ahead rows alone (settled: sel = 0 never reads them)."""
    from models.demos.qwen38_flash_next.tt import gdn as gdn_module
    from models.demos.qwen38_flash_next.tt.gdn import Qwen38GatedDeltaNet

    def buf(name):
        return SimpleNamespace(name=name, dtype="fp32")

    m = object.__new__(Qwen38GatedDeltaNet)
    m.n_users = 4
    m._row_rec, m._row_carry, m._row_conv = buf("rec"), buf("carry"), [buf(f"conv{j}") for j in range(3)]
    m._conv_ahead = buf("ahead")
    m._row_ahead = None
    m._selection = None
    monkeypatch.setattr(Qwen38GatedDeltaNet, "slots_pending", property(lambda self: False))
    m._row_values = lambda values, dtype: values
    zeroed = []
    stub = SimpleNamespace(
        reshape=lambda t, shape: t,
        multiply=lambda b, mask: b,
        copy=lambda src, dst: zeroed.append(dst.name),
        deallocate=lambda t: None,
    )
    monkeypatch.setattr(gdn_module, "ttnn", stub)
    assert m._conv_ahead in m.state_buffers()
    m.restart_users(torch.tensor([[True, False, False, False]]))
    assert sorted(zeroed) == ["carry", "conv0", "conv1", "conv2", "rec"]
