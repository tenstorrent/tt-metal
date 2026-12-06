# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-gdn L-A (``QWEN4_GDN_SNAPOUT``) CPU tests: ``gdn_step.run(recurrent_out=...)`` validation, the kernel sources (every state WRITE goes through
``state_w``, every state READ through ``state``, the runtime-arg order the host builds), and the call sequence of the two-row mixers with the flag off / on
(faked ops).  The kernels' behaviour is checked on the simulator by ``tests/perf/gdn/snapout_smoke.py``."""

import re
from pathlib import Path

import pytest

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp

KDIR = Path(gs.__file__).parent / "kernels"
READER, WRITER = (KDIR / "reader.cpp").read_text(), (KDIR / "writer.cpp").read_text()


class T:
    """Just enough tensor for check_state_out."""

    def __init__(self, addr, shape=(8, 4, 128, 128), mc="mc", dtype="fp32", layout="tile", args=(1, 2, 3)):
        self.addr, self.shape, self.mc, self.dtype, self.layout, self.args = addr, shape, mc, dtype, layout, list(args)

    def buffer_address(self):
        return self.addr

    def memory_config(self):
        return self.mc


@pytest.fixture(autouse=True)
def fake_accessor(monkeypatch):
    monkeypatch.setattr(fp, "accessor_args", lambda t: list(t.args))


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv(gs.SNAPOUT_ENV, raising=False)
    assert not gs.snapout_enabled()
    monkeypatch.setenv(gs.SNAPOUT_ENV, "1")
    assert gs.snapout_enabled()
    monkeypatch.setenv(gs.SNAPOUT_ENV, "0")
    assert not gs.snapout_enabled()


def test_check_state_out_accepts_a_second_buffer_of_the_same_layout():
    gs.check_state_out(T(0x1000), T(0x2000))


@pytest.mark.parametrize(
    "bad",
    [
        T(0x1000),  # the same buffer: that is the in-place call, spelled without recurrent_out
        T(0x2000, shape=(8, 8, 128, 128)),
        T(0x2000, mc="other"),
        T(0x2000, dtype="bf16"),
        T(0x2000, layout="rm"),
        T(0x2000, args=(1, 2, 4)),  # different accessor description: the kernel builds both from one
    ],
)
def test_check_state_out_refuses(bad):
    try:
        gs.check_state_out(T(0x1000), bad)
    except ValueError:
        return
    raise AssertionError("check_state_out accepted a mismatched recurrent_out")


def test_kernels_write_through_state_w_and_read_through_state():
    for name, src in (("reader", READER), ("writer", WRITER)):
        # every NoC write whose destination is a state accessor names state_w (the second tensor), never state
        for m in re.finditer(r"noc\.async_write\(\s*([^,]+),\s*(\w+),", src):
            dest = m.group(2)
            assert dest not in ("state",), f"{name}: a state write still targets the READ accessor ({m.group(0)!r})"
        assert "state_w," in src, name
        # no state READ through state_w
        for m in re.finditer(r"noc\.async_read\(\s*(\w+),", src):
            assert m.group(1) != "state_w", f"{name}: a state read goes through the write accessor"
        # the second accessor is built from the first one's compile-time args under the define, and aliases it otherwise
        assert re.search(
            r"#if GDN_STATE_OUT\s+const auto state_w = TensorAccessor\(state_args, state_out_addr\);", src
        ), name
        assert re.search(r"#else\s+const auto& state_w = state;\s+#endif", src), name
        assert "#ifndef GDN_STATE_OUT\n#define GDN_STATE_OUT 0\n#endif" in src, name


def test_runtime_arg_order_matches_the_host():
    # reader: ..., newest, items, write_flags, [state_out], then the (lane, head) pairs; writer: state, out, [state_out], items, then the pairs
    names = re.findall(r"const uint32_t (\w+) = get_arg_val<uint32_t>\(arg\+\+\);", READER)
    i = names.index("items")
    assert names[i : i + 4] == ["items", "write_flags", "state_out_addr", "in_row_base"], names  # L-A then L-B
    w = re.findall(r"const uint32_t (\w+) = get_arg_val<uint32_t>\(arg\+\+\);", WRITER)
    assert w[:5] == ["state_addr", "out_addr", "state_out_addr", "out_row_base", "items"], w
    for src, name in (
        (READER, "state_out_addr"),
        (WRITER, "state_out_addr"),
        (READER, "in_row_base"),
        (WRITER, "out_row_base"),
    ):
        define = "GDN_STATE_OUT" if name == "state_out_addr" else "GDN_ROW_BASES"
        guarded = rf"#if {define}\s+const uint32_t {name} = get_arg_val<uint32_t>\(arg\+\+\);\s+#endif"
        assert re.search(guarded, src), name
    for src in (READER, WRITER):
        assert "#ifndef GDN_ROW_BASES\n#define GDN_ROW_BASES 0\n#endif" in src


def test_check_row_bases():
    gs.check_row_bases(4, 4, 4)
    gs.check_row_bases(16, 16, 16)
    gs.check_row_bases(4, 0, 4)  # the x-row call may use one base only
    for rows, i, o in (
        (4, 3, 4),
        (17, 17, 0),
        (4, 4, 29),
        (4, -1, 0),
        (4, 4.0, 4),
    ):  # in-place shift needs base >= rows; rows + base <= 32; ints
        try:
            gs.check_row_bases(rows, i, o)
        except ValueError:
            continue
        raise AssertionError((rows, i, o))


def test_row_base_kernel_pieces():
    # the conv shift is guarded by the runtime base, uses the tile-row helper, and the writer keeps the SOURCE row at the lane and moves only the destination
    assert "if (in_row_base) {" in READER and "shift_tile_rows(" in READER and "invalidate_l1_cache();" in READER
    assert "tile_row_offset(lane + in_row_base)" in READER and "tile_row_offset(z_lane + in_row_base)" in READER
    assert "{.page_id = page, .offset_bytes = dst_row_offset}" in WRITER
    assert "{.offset_bytes = tile_offset + row_offset}," in WRITER
    assert "rows == 1 && !GDN_ROW_BASES" in WRITER  # a base always takes the per-row path, also at one lane


# ---- the mixers' call sequence (faked ops): the flag changes WHICH buffer each call reads / writes and removes the snapshot copy -----------------------------
class Ring(T):
    pass


class Shift:
    def up(self, p):
        return ("up", p)

    def down(self, p):
        return ("down", p)


@pytest.fixture
def mixer(monkeypatch):
    calls = []
    monkeypatch.setattr(
        gs,
        "run",
        lambda proj, hist, write, taps, consts, norm, state, out, recurrent_out=None, **kw: calls.append(
            (
                "run",
                proj.name if hasattr(proj, "name") else proj,
                state.name,
                None if recurrent_out is None else recurrent_out.name,
            )
        ),
    )
    monkeypatch.setattr(ttnn, "copy", lambda a, b, **k: calls.append(("copy", a.name, b.name)))
    monkeypatch.setattr(ttnn, "deallocate", lambda *a, **k: None)
    monkeypatch.setattr(ttnn, "reshape", lambda t, *a, **k: t)  # the B < 32 view of the projection
    monkeypatch.setattr(ttnn, "add", lambda a, b, **k: ("add", a, b))

    class P:
        def __init__(self, name):
            self.name = name
            self.shape = (1, 1, L.ROWS, 3136)

        def memory_config(self):
            return type("MC", (), {"is_sharded": lambda self: False})()

    class N(T):
        def __init__(self, name):
            super().__init__(0)
            self.name = name

    g = L.GdnShard.__new__(L.GdnShard)
    g.rows, g.ring = L.ROWS, [N("a"), N("b"), N("c"), N("w1")]
    g.state, g.snap, g.w2, g.out, g.out2 = N("state"), N("snap"), N("w2"), N("out"), N("out2")
    g.taps, g.constants, g.norm = [], None, None
    g.out_mc, g.out_direct = None, True
    g.shift = type("S", (), {"up": lambda s, p: P("proj2"), "down": lambda s, p: ("lo", p)})()
    g.project = lambda block, *a, **k: P("proj")
    g.out_project = lambda both=None, **k: "res"
    return g, calls


def test_mixer_v2_flag_off_is_the_in_place_chain_with_a_copy(monkeypatch, mixer):
    monkeypatch.delenv(gs.SNAPOUT_ENV, raising=False)
    g, calls = mixer
    g.mixer_v2(object())
    assert calls == [("run", "proj", "state", None), ("copy", "state", "snap"), ("run", "proj2", "state", None)]


def test_mixer_v2_flag_on_chains_through_snap_without_a_copy(monkeypatch, mixer):
    monkeypatch.setenv(gs.SNAPOUT_ENV, "1")
    g, calls = mixer
    g.mixer_v2(object())
    # call 1: S0 (state) -> S1 (snap); call 2: S1 (snap) -> S2 (state); afterwards state = S2 and snap = S1, the invariant commit / rollback rely on
    assert calls == [("run", "proj", "state", "snap"), ("run", "proj2", "snap", "state")]


def test_mixer_rows2_flag_on_chains_through_snap_without_a_copy(monkeypatch, mixer):
    monkeypatch.setenv(gs.SNAPOUT_ENV, "1")
    g, calls = mixer
    g.mixer_rows2(object(), 0)
    assert calls == [("run", "proj", "state", "snap"), ("run", "proj2", "snap", "state")]


def test_rowbase_flag_default_off(monkeypatch):
    monkeypatch.delenv(gs.ROWBASE_ENV, raising=False)
    assert not gs.rowbase_enabled()
    monkeypatch.setenv(gs.ROWBASE_ENV, "1")
    assert gs.rowbase_enabled()


def _kw_recorder(monkeypatch, g):
    calls = []
    monkeypatch.setattr(
        gs,
        "run",
        lambda proj, hist, write, taps, consts, norm, state, out, **kw: calls.append(
            (
                proj.name,
                [h.name for h in hist],
                write.name,
                state.name,
                out.name,
                dict(sorted((k, getattr(v, "name", v)) for k, v in kw.items())),
            )
        ),
    )
    for name in ("copy",):
        monkeypatch.setattr(ttnn, name, lambda a, b, **k: calls.append(("copy", a.name, b.name)))
    deallocated = []
    monkeypatch.setattr(ttnn, "deallocate", lambda t, **k: deallocated.append(t.name))
    g.shift = type("S", (), {"up": lambda s, p: calls.append("UP"), "down": lambda s, p: calls.append("DOWN")})()
    monkeypatch.setattr(ttnn, "add", lambda *a, **k: calls.append("ADD"))
    return calls, deallocated


def test_mixer_v2_rowbase_runs_no_shift_or_add_and_keeps_the_projection_for_call_2(monkeypatch, mixer):
    monkeypatch.setenv(gs.ROWBASE_ENV, "1")
    monkeypatch.delenv(gs.SNAPOUT_ENV, raising=False)
    g, _ = mixer
    calls, dealloc = _kw_recorder(monkeypatch, g)
    g.rows = 4
    assert g.mixer_v2(object()) == "res"
    assert calls == [
        ("proj", ["a", "b", "c"], "w1", "state", "out", {}),
        ("copy", "state", "snap"),
        ("proj", ["b", "c", "w1"], "w2", "state", "out", {"in_row_base": 4, "out_row_base": 4}),
    ]
    assert dealloc == ["proj"]  # once, after call 2 (call 1 keeps it)


def test_mixer_v2_rowbase_with_snapout(monkeypatch, mixer):
    monkeypatch.setenv(gs.ROWBASE_ENV, "1")
    monkeypatch.setenv(gs.SNAPOUT_ENV, "1")
    g, _ = mixer
    calls, dealloc = _kw_recorder(monkeypatch, g)
    g.rows = 4
    g.mixer_v2(object())
    assert calls == [
        ("proj", ["a", "b", "c"], "w1", "state", "out", {"recurrent_out": "snap"}),
        (
            "proj",
            ["b", "c", "w1"],
            "w2",
            "snap",
            "out",
            {"in_row_base": 4, "out_row_base": 4, "recurrent_out": "state"},
        ),
    ]
    assert dealloc == ["proj"]


def test_mixer_rows2_rowbase_uses_the_two_ring_phases(monkeypatch, mixer):
    monkeypatch.setenv(gs.ROWBASE_ENV, "1")
    monkeypatch.delenv(gs.SNAPOUT_ENV, raising=False)
    g, _ = mixer
    calls, dealloc = _kw_recorder(monkeypatch, g)
    g.rows = 4
    g.mixer_rows2(object(), 0)
    # call 1 at phase 0 reads [b, c, w1] and writes a; call 2 at phase 1 reads [c, w1, a] and writes b (the V1 rotation); both into self.out
    assert calls[0] == ("proj", ["b", "c", "w1"], "a", "state", "out", {})
    assert calls[1] == ("copy", "state", "snap")
    assert calls[2] == ("proj", ["c", "w1", "a"], "b", "state", "out", {"in_row_base": 4, "out_row_base": 4})
    assert "UP" not in calls and "DOWN" not in calls and "ADD" not in calls


def test_mixer_rows2_flag_off_unchanged(monkeypatch, mixer):
    monkeypatch.delenv(gs.SNAPOUT_ENV, raising=False)
    g, calls = mixer
    g.mixer_rows2(object(), 0)
    assert calls == [("run", "proj", "state", None), ("copy", "state", "snap"), ("run", "proj2", "state", None)]


# ---- QWEN4_GDN_DEPTH_IN_ITEMS: the state-in CBs sized by the busiest core's item count (host only) ----
class FakeMesh:
    def __init__(self, x=11, y=10):
        self.grid = ttnn.CoreCoord(x, y)

    def compute_with_storage_grid_size(self):
        return self.grid


def test_depth_in_items_default_off(monkeypatch):
    monkeypatch.delenv(gs.DEPTH_IN_ITEMS_ENV, raising=False)
    assert not gs.depth_in_items_enabled()
    assert gs.state_depth(1) == gs.DEPTH_IN
    monkeypatch.setenv(gs.DEPTH_IN_ITEMS_ENV, "1")
    assert gs.depth_in_items_enabled()
    assert gs.state_depth(1) == 1 and gs.state_depth(3) == 3
    monkeypatch.setenv(gs.DEPTH_IN_ITEMS_ENV, "0")
    assert gs.state_depth(1) == gs.DEPTH_IN


def test_state_allocs_default_is_the_stock_four():
    tile = fp.TILE_BYTES[gs.FP32]
    expect = [((gs.CB_STATE, gs.CB_SMM), (gs.STATE_TILES - gs.SPLIT_TILES) * gs.DEPTH_IN)]
    if gs.SPLIT_TILES:
        expect.append(((gs.CB_STATE_B, gs.CB_SMM_B), gs.SPLIT_TILES * gs.DEPTH_IN))
    expect.append(((gs.CB_SNEW, gs.CB_OUTS), (gs.STATE_TILES - gs.OUT_SPLIT) * gs.DEPTH_OUT))
    if gs.OUT_SPLIT:
        expect.append(((gs.CB_SNEW_B, gs.CB_OUTS_B), gs.OUT_SPLIT * gs.DEPTH_OUT))
    assert gs.state_allocs(gs.DEPTH_IN) == expect
    plain = sum({gs.BF16: 2048, gs.FP32: 4096}[d] * p for _, d, p in gs.CBS)
    assert gs.l1_bytes(gs.DEPTH_IN) == plain + sum(t for _, t in expect) * tile


def test_depth_changes_only_the_state_in_cbs():
    # 16 state tiles x 4 KiB per item and depth step; the new-state CBs and every other CB are untouched
    assert gs.l1_bytes(3) - gs.l1_bytes(1) == 2 * gs.STATE_TILES * 4096
    assert gs.l1_bytes(2) - gs.l1_bytes(1) == gs.STATE_TILES * 4096
    out_ids = {gs.CB_SNEW, gs.CB_OUTS, gs.CB_SNEW_B, gs.CB_OUTS_B}
    assert [a for a in gs.state_allocs(1) if out_ids & set(a[0])] == [
        a for a in gs.state_allocs(3) if out_ids & set(a[0])
    ]


@pytest.mark.parametrize("rows, items", [(1, 1), (4, 1), (8, 1), (16, 2), (32, 3)])
def test_busiest_core_items_and_freed_bytes(monkeypatch, rows, items):
    monkeypatch.setenv(gs.DEPTH_IN_ITEMS_ENV, "1")
    work = gs.head_major_work(rows, FakeMesh())
    busiest = max(w.count for w in work)
    assert busiest == items and sum(w.count for w in work) == rows * gs.HEADS
    assert gs.state_depth(busiest) == items <= gs.DEPTH_IN
    # what the 40-layer model gets back per core (3 = the stock depth)
    assert gs.l1_bytes(gs.DEPTH_IN) - gs.l1_bytes(items) == (gs.DEPTH_IN - items) * gs.STATE_TILES * 4096


# ---- QWEN4_GDN_EARLY_SIG (L-C): sigmoid(z) of the first N z tiles at kernel start ----
COMPUTE = (KDIR / "compute.cpp").read_text()


def test_early_sig_flag_default_off_and_validated(monkeypatch):
    monkeypatch.delenv(gs.EARLY_SIG_ENV, raising=False)
    monkeypatch.setenv("QWEN4_GDN_CONV_AHEAD", "3")
    assert gs.early_sig_tiles() == 0
    for n in range(5):
        monkeypatch.setenv(gs.EARLY_SIG_ENV, str(n))
        assert gs.early_sig_tiles() == n
    for bad in ("5", "-1"):
        monkeypatch.setenv(gs.EARLY_SIG_ENV, bad)
        try:
            gs.early_sig_tiles()
        except ValueError:
            continue
        raise AssertionError(f"{bad} accepted")
    monkeypatch.setenv(gs.EARLY_SIG_ENV, "2")
    monkeypatch.setenv("QWEN4_GDN_CONV_AHEAD", "0")  # the z reads take the transaction id after the conv groups'
    try:
        gs.early_sig_tiles()
    except ValueError:
        pass
    else:
        raise AssertionError("accepted without conv-ahead")


def test_early_sig_cb_is_a_new_fp32_page_run_that_costs_n_tiles():
    assert gs.CB_SIGE not in {i for i, _, _ in gs.CBS}
    assert gs.CB_SIGE not in {
        gs.CB_STATE,
        gs.CB_SMM,
        gs.CB_STATE_B,
        gs.CB_SMM_B,
        gs.CB_SNEW,
        gs.CB_OUTS,
        gs.CB_SNEW_B,
        gs.CB_OUTS_B,
    }
    assert f"cb_sige = {gs.CB_SIGE}" in COMPUTE  # the kernel's index is the host's
    for n in range(5):
        assert gs.l1_bytes(gs.DEPTH_IN, n) - gs.l1_bytes(gs.DEPTH_IN) == n * fp.TILE_BYTES[gs.FP32]


def test_early_sig_kernel_pieces():
    # compute: the early sigmoid is the tail's op sequence (copy_tile, sigmoid_tile, pack fp32) on tiles 0..N-1; the tail keeps tiles N.. and reads the early ones from cb_sige
    early = COMPUTE[COMPUTE.index("ALWI void early_sigmoid()") : COMPUTE.index("// gated = bf16(")]
    assert (
        "copy_n(cb_z, 0, early_sig)" in early
        and "sigmoid_tile<VectorMode::RC, false>(j)" in early
        and "pack_n(cb_sige, early_sig)" in early
    )
    assert "cb_pop" not in early  # z stays for the tail's other tiles
    tail = COMPUTE[COMPUTE.index("ALWI void gated_norm()") : COMPUTE.index("void kernel_main()")]
    assert "copy_n(cb_z, early_sig, late_sig)" in tail
    assert tail.count("cb_wait(cb_sige, early_sig)") == 1 and tail.count("cb_pop(cb_sige, early_sig)") == 1
    assert "j < early_sig ? cb_sige : cb_sig" in tail
    assert tail.count("cb_pop(cb_z, head_tiles)") == 1
    assert "early_sigmoid();" in COMPUTE[COMPUTE.index("void kernel_main()") :]
    # reader: z first with its own transaction id (conv groups use 1..AHEAD), barrier on that id only, then the push; off: z where it was
    assert "constexpr uint32_t z_trid = GDN_CONV_AHEAD + 1;" in READER
    assert "!GDN_EARLY_SIG || GDN_CONV_AHEAD" in READER and "static_assert(" in READER
    assert READER.count("issue_z(head);") == 2 and "async_read_barrier<NocOptions::TXN_ID>({.trid = z_trid})" in READER
    assert READER.count("CircularBuffer(cb_z).push_back(head_tiles)") == 2
    assert "if constexpr (!GDN_EARLY_SIG)" in READER


def test_outline_helpers_and_plumbing():
    # QWEN4_GDN_OUTLINE (TRISC binary shrink): one noinline + noclone copy of every repeated sequence (IPA-CP would otherwise clone one per constant-argument call site), the old
    # inline code when off; every circular-buffer op of the kernel goes through the cb_* wrappers (level 2), none is left raw
    assert "#define GDN_OL __attribute__((noinline, noclone))" in COMPUTE and "#define GDN_OL ALWI" in COMPUTE
    assert "#if GDN_OUTLINE >= 2" in COMPUTE and "#define GDN_OL2 ALWI" in COMPUTE
    for helper in (
        "pack_n",
        "copy_n",
        "mul_n",
        "mulc_n",
        "mulr_n",
        "reduce_n",
        "cfg_copy",
        "cfg_mul",
        "cfg_mulr",
        "cfg_mulc",
        "cfg_mm",
        "mulb",
        "mulb_init",
        "mm_vread",
        "mm_readout",
    ):
        assert re.search(rf"GDN_OL void {helper}\(", COMPUTE), helper
    raw = re.findall(r"CircularBuffer\(\w+\)\.(?:wait_front|pop_front|reserve_back|push_back)\(", COMPUTE)
    assert len(raw) == 4, raw  # only the four wrapper bodies
    assert "mul_binary_tile(" not in COMPUTE.replace("{ mul_binary_tile(a, b, c); }", "")
    src = (Path(gs.__file__).parent / "__init__.py").read_text()
    assert (
        'defines.append(("GDN_OUTLINE", os.environ["QWEN4_GDN_OUTLINE"]))' in src
    )  # default off: no define, the kernel keeps the inline code


def test_taps_packed_flag(monkeypatch, expect_error):
    monkeypatch.delenv(gs.TAPS_PACKED_ENV, raising=False)
    assert gs.taps_packed_enabled() is False  # default off
    monkeypatch.setenv(gs.TAPS_PACKED_ENV, "1")
    monkeypatch.delenv("QWEN4_GDN_TAPS_ROW", raising=False)
    monkeypatch.delenv("QWEN4_GDN_CONV_AHEAD", raising=False)
    with expect_error(ValueError, "TAPS_ROW"):
        gs.taps_packed_enabled()
    monkeypatch.setenv("QWEN4_GDN_TAPS_ROW", "1")
    with expect_error(ValueError, "CONV_AHEAD"):
        gs.taps_packed_enabled()
    monkeypatch.setenv("QWEN4_GDN_CONV_AHEAD", "3")
    assert gs.taps_packed_enabled() is True
    monkeypatch.setenv("QWEN4_GDN_TAPS_ROW", "2")  # the NaN-fill check mode is not packed
    with expect_error(ValueError, "TAPS_ROW"):
        gs.taps_packed_enabled()


def test_tap_image_layout_and_padding():
    import torch

    # the geometry the kernels and the host agree on
    assert (
        gs.TAP_IMAGE_BYTES == gs.TAP_IMAGE_PAGES * gs.TAP_PIECE_BYTES == 5184 and gs.TAP_IMAGE_BYTES % 64 == 0
    )  # DRAM page alignment
    assert (
        gs.TAP_PIECE_BYTES % 16 == 0 and gs.TAP_FACE_OFFSET == 512
    )  # unpacker addresses are 16 B words; face 1 is 512 B (16 x 16 bf16) after face 0
    pieces = 4 * gs.CONV_TILES
    taps = torch.arange(4 * gs.QKV_WIDTH, dtype=torch.float32).reshape(4, gs.QKV_WIDTH).to(torch.bfloat16)
    img = gs.tap_image(taps)
    assert tuple(img.shape) == (gs.HEADS, gs.TAP_IMAGE_BYTES // 2)
    raw = img.view(torch.int16)
    cover = torch.zeros(gs.TAP_IMAGE_BYTES, dtype=torch.int32)  # how many pieces claim each byte: 1 or 0, never 2
    for p in range(pieces):
        for off in (p * gs.TAP_PIECE_BYTES, p * gs.TAP_PIECE_BYTES + gs.TAP_FACE_OFFSET):
            cover[off : off + 32] += 1
    assert (
        int(cover.max()) == 1 and int((cover > 0).sum()) == pieces * 64
    )  # no collision for all 12 tiles x 4 taps (x 2 halves)
    assert int(cover.nonzero().max()) + 1 <= 5056 < gs.TAP_IMAGE_BYTES  # the last piece ends at byte 5,056
    for head in range(gs.HEADS):
        pages = gs.tap_pages_of(head)
        assert len(pages) == gs.CONV_TILES and all(0 <= pg < gs.QKV_WIDTH // 32 for pg in pages)
        for t, page in enumerate(pages):
            for i in range(4):
                p = (
                    4 * t + i
                )  # what mul_tiles_bcast_rows(cb_s, cb_t, 3t + tap, 4t + tap) / (cb_p, cb_t, t, 4t + 3) addresses
                lo, hi = p * gs.TAP_PIECE_BYTES // 2, (p * gs.TAP_PIECE_BYTES + gs.TAP_FACE_OFFSET) // 2
                want = taps[i, 32 * page : 32 * page + 32].view(torch.int16)
                assert torch.equal(raw[head, lo : lo + 16], want[:16]) and torch.equal(
                    raw[head, hi : hi + 16], want[16:]
                )
    # q / k tile pages are shared by the two value heads of a GQA pair, v pages are not
    per = gs.HEAD_DIM // 32
    assert (
        gs.tap_pages_of(0)[: 2 * per] == gs.tap_pages_of(1)[: 2 * per]
        and gs.tap_pages_of(0)[2 * per :] != gs.tap_pages_of(1)[2 * per :]
    )
    assert len({pg for h in range(gs.HEADS) for pg in gs.tap_pages_of(h)[2 * per :]}) == gs.HEADS * per


def test_taps_packed_l1_and_kernel_pieces():
    assert gs.l1_bytes(gs.DEPTH_IN, 0, True) == gs.l1_bytes(gs.DEPTH_IN) - (
        98304 - 5184
    )  # cb_t 48 x 2 KiB -> 54 x 96 B: 93,120 B per core
    assert gs.l1_bytes(gs.DEPTH_IN, 0, False) == gs.l1_bytes(gs.DEPTH_IN)
    assert (
        f"{gs.CB_TAPS}" == re.search(r"cb_t = (\d+)", COMPUTE).group(1) == re.search(r"cb_t = (\d+)", READER).group(1)
    )
    assert (
        f"constexpr uint32_t tap_piece_bytes = {gs.TAP_PIECE_BYTES}, tap_image_pages = {gs.TAP_IMAGE_PAGES}" in READER
    )
    assert f"GDN_TAPS_PACKED ? {gs.TAP_IMAGE_PAGES} : 4 * 12" in COMPUTE
    # reader: the per-group tap reads are compiled out, ONE image read (page = head, group 0's transaction id), the image is pushed once with group 0
    assert "!skip_taps && !GDN_TAPS_PACKED" in READER and READER.count("tap_image_bytes,") == 1
    assert "{.page_id = head}" in READER and "if (t == 0) {" in READER and "push_back(tap_image_pages)" in READER
    assert "GDN_TAPS_ROW == 1 && GDN_CONV_AHEAD" in READER
    # compute indexes the image exactly like the 4-page-per-tile layout (piece 4t + i) and pops the whole image once
    assert "cb_pop(cb_t, tap_pages)" in COMPUTE and "4 * (t0 + u) + tap" in COMPUTE and "4 * (t0 + u) + 3" in COMPUTE


def test_taps_packed_keeps_the_original_taps():
    # the packed tensor is gdn_step-only: run() builds a NEW list for the reader and never touches the caller's taps; only the decode layer (layer.py GdnShard, once at load, flag-gated) builds it, never the prefill
    src = (Path(gs.__file__).parent / "__init__.py").read_text()
    assert "taps = [packed_taps, *taps[1:]]" in src and "taps.append" not in src and "taps[0] =" not in src
    root = Path(gs.__file__).parents[2]  # ttnn/
    users = [
        p.name for p in root.rglob("*.py") if "fused/gdn_step" not in p.as_posix() and "pack_taps" in p.read_text()
    ]
    assert users == ["layer.py"], users
    layer_src = (root / "layer.py").read_text()
    assert (
        "if gs.taps_packed_enabled() else None" in layer_src
        and 'rows_kw["packed_taps"] = self.packed_taps' in layer_src
    )
    for name in ("gdn_prefill.py", "layer.py"):
        assert "gdn_conv_taps" in (root / name).read_text()  # still read from the original weights
