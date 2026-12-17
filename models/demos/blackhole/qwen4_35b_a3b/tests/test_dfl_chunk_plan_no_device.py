# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-A (D-722): ``ttnn/dfl/chunk_plan.py`` (the flag, the kernel's environment contract, buffer shapes, row maps, the L1 check) and the ``gdn_step`` host contract the wide model's chunked round relies on
(``chunk_round``, the record page stride, ``chunk_l1_bytes``).  No device: the plan is pure, the gdn_step module only builds descriptors at ``run`` time (the mock-device check is
``tests/perf/gdn/chunk_seam_mock.py``; the layer / model seam on mocked ops is ``test_wide_chunk_seam_host.py``)."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import chunk_plan as CP
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs

KDIR = Path(gs.__file__).parent / "kernels"
GOOD = {
    "QWEN4_WIDE_GDN": "chunk",
    "QWEN4_GDN_COMMIT_WIDE": "1",
    "QWEN4_WIDE_TIMING_ONLY": "1",
    "QWEN4_GDN_DEPTH_OUT": "1",
    "QWEN4_GDN_DEPTH_IN_ITEMS": "1",
    "QWEN4_GDN_TAPS_PACKED": "1",
    "QWEN4_GDN_OUTLINE": "1",
    "QWEN4_GDN_CHUNK_OPT": "127",
}
SERVED = [(4, 4), (4, 5), (4, 6), (4, 8), (8, 4)]


# ---- the flag -------------------------------------------------------------------------------------------------------------------------------------------------
def test_mode_default_is_serial_and_typos_are_loud(expect_error):
    assert CP.mode({}) == "serial" and not CP.active({})
    assert CP.mode({"QWEN4_WIDE_GDN": "serial"}) == "serial" and CP.mode({"QWEN4_WIDE_GDN": " Chunk "}) == "chunk"
    assert CP.active({"QWEN4_WIDE_GDN": "chunk"})
    with expect_error(ValueError, match=r"QWEN4_WIDE_GDN='chunked': one of"):
        CP.mode({"QWEN4_WIDE_GDN": "chunked"})


def test_apply_env_is_a_noop_without_both_flags():
    for env in ({}, {"QWEN4_WIDE": "8"}, {"QWEN4_WIDE_GDN": "chunk"}, {"QWEN4_WIDE": "8", "QWEN4_WIDE_GDN": "serial"}):
        before = dict(env)
        assert CP.apply_env(env) == {} and env == before


def test_apply_env_sets_the_contract_and_keeps_explicit_defaults(expect_error):
    env = {"QWEN4_WIDE": "8", "QWEN4_WIDE_GDN": "chunk", "QWEN4_GDN_CHUNK_OPT": "3"}
    out = CP.apply_env(env)
    assert {k: env[k] for k in CP.REQUIRED} == CP.REQUIRED and env[
        "QWEN4_GDN_CHUNK_OPT"
    ] == "3"  # an explicit OPT stays
    assert env["QWEN4_GDN_FILL_UNROLL"] == "1" and env["QWEN4_GDN_OUTLINE"] == "1" and "QWEN4_GDN_CHUNK_OPT" not in out
    assert CP.apply_env(env) == {}  # idempotent
    for name, bad in (("QWEN4_GDN_DEPTH_OUT", "2"), ("QWEN4_GDN_TAPS_PACKED", "0"), ("QWEN4_GDN_DEPTH_IN_ITEMS", "0")):
        with expect_error(ValueError, match=f"needs {name}={CP.REQUIRED[name]}"):
            CP.apply_env({"QWEN4_WIDE": "8", "QWEN4_WIDE_GDN": "chunk", name: bad})


# ---- the refusals ---------------------------------------------------------------------------------------------------------------------------------------------
def test_check_flags_passes_the_good_environment_and_serial_is_never_checked():
    CP.check_flags(dict(GOOD))
    CP.check_flags({})  # serial: nothing to check, whatever else is set
    CP.check_flags({"QWEN4_GDN_DEPTH_OUT": "2", "QWEN4_WIDE_ABLATE": "gdn"})
    CP.check_flags({k: v for k, v in GOOD.items() if k != "QWEN4_WIDE_TIMING_ONLY"}, kernel_real=True)


@pytest.mark.parametrize(
    "drop,set_,match",
    [
        ("QWEN4_GDN_COMMIT_WIDE", {}, "needs QWEN4_GDN_COMMIT_WIDE=1.*PENDING mode"),
        ("QWEN4_WIDE_TIMING_ONLY", {}, "census stub.*QWEN4_WIDE_TIMING_ONLY=1"),
        (None, {"QWEN4_WIDE_ABLATE": "ple,gdn", "QWEN4_WIDE_TIMING_ONLY": "1"}, "ABLATE=gdn.*not combinable"),
        ("QWEN4_GDN_DEPTH_OUT", {}, "needs QWEN4_GDN_DEPTH_OUT=1, got None"),
        (None, {"QWEN4_GDN_DEPTH_OUT": "2"}, "needs QWEN4_GDN_DEPTH_OUT=1, got '2'"),
        (None, {"QWEN4_GDN_TAPS_PACKED": "0"}, "needs QWEN4_GDN_TAPS_PACKED=1"),
        (None, {"QWEN4_GDN_OUTLINE": "0"}, "OUTLINE >= 1"),
        (None, {"QWEN4_GDN_CHUNK_OPT": "128"}, "bitmask 0..127"),
        (None, {"QWEN4_GDN_ROWS_STUB": "8"}, "QWEN4_GDN_ROWS_STUB is set per launch by gdn_step.chunk_round"),
        (None, {"QWEN4_GDN_REC_STRIDE": "8"}, "QWEN4_GDN_REC_STRIDE is set per launch"),
    ],
)
def test_check_flags_refusals(drop, set_, match, expect_error):
    env = {k: v for k, v in GOOD.items() if k != drop}
    env.update(set_)
    with expect_error(ValueError, match=match):
        CP.check_flags(env)


def test_check_shape(expect_error):
    for B, W in SERVED:
        CP.check_shape(B, W)
    for B, W in ((4, 9), (4, 1), (5, 8), (8, 5), (14, 2), (0, 4)):
        with expect_error(ValueError, match="(rows per user must be in 2..8|2 <= W <= 8)"):
            CP.check_shape(B, W)


def test_check_shape_b16_needs_two_items_per_core(expect_error):
    """D-760: B = 16 W = 2 is 128 items (> 110 cores) = 2 per core on some: only behind QWEN4_GDN_CHUNK_ITEMS=2; B W = 64 (B = 16 W = 4) stays refused (one 32-row tile)."""
    with expect_error(ValueError, match="B 8 <= 110"):
        CP.check_shape(16, 2, {})
    CP.check_shape(16, 2, {"QWEN4_GDN_CHUNK_ITEMS": "2"})
    CP.check_shape(8, 4, {})
    with expect_error(ValueError, match="B W <= 32"):
        CP.check_shape(16, 4, {"QWEN4_GDN_CHUNK_ITEMS": "2"})
    with expect_error(ValueError, match="must be 1 or 2"):
        CP.check_shape(16, 2, {"QWEN4_GDN_CHUNK_ITEMS": "3"})


# ---- buffers --------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("B,W", SERVED)
def test_buffer_shapes_agree_with_the_contract_and_the_committer(B, W):
    assert CP.QKV_WIDTH == D.QKV_WIDTH and CP.HEADS == D.HEADS == I.GDN_HEADS_PER_CHIP
    assert CP.ring_stack_shape(W) == (
        1,
        1,
        32 * I.ring_pages(W),
        D.QKV_WIDTH,
    )  # K-B1's gdn_commit/wide.py validates exactly this
    assert CP.rec_shape(B) == (B * D.HEADS * I.MAX_W, 1, 1, gs.REC_PAGE_ELEMS)
    assert CP.REC_STRIDE == gs.MAX_W == I.MAX_W and CP.REC_PAGE_BYTES == gs.REC_PAGE_BYTES == 1088
    nb = CP.buffer_bytes(B, W)
    assert nb["ring_stack"] == 32 * (W + 3) * 2048 * 2 and nb["rec"] == B * 8 * 8 * 1088
    assert nb["total"] == 30 * nb["layer"]
    # the serial path's V1 slab would be (W - 1) B 8 64 KB per layer on top of its W - 1 role pages: the chunked round has none
    assert (W - 1) * B * 8 * I.GDN_STATE_BYTES > nb["rec"]


def test_one_layer_of_records_is_the_documented_size():
    nb = CP.buffer_bytes(4, 8)
    assert (nb["ring_stack"], nb["rec"]) == (
        1441792,
        278528,
    )  # KA_DESIGN.md section 1: 278,528 B of records per layer per chip at B = 4
    assert CP.buffer_bytes(4, 8)["total"] < 64 * 2**20  # 51.6 MB per chip over 30 layers


# ---- row maps -------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("B,W", SERVED)
def test_row_maps_are_a_bijection_and_match_the_frozen_compact_row(B, W):
    cfg = I.Cfg(B=B, K=W - 1) if hasattr(I, "Cfg") else None
    perm = CP.row_perm(B, W)
    live = perm[perm >= 0]
    assert len(live) == B * W and sorted(live.tolist()) == list(range(B * W))  # every carrier row exactly once
    assert (perm[B * W :] == -1).all()
    for u in range(B):
        rows = [CP.chunk_row(u, j, W) for j in range(W)]
        assert rows == list(range(u * W, u * W + W))  # the R rows of a lane are contiguous in the kernel's tile
        assert [perm[r] for r in rows] == [CP.compact_row(B, u, j) for j in range(W)]
        if cfg is not None:
            assert [CP.compact_row(B, u, j) for j in range(W)] == [I.compact_row(cfg, u, j) for j in range(W)]


@pytest.mark.parametrize("B,W", SERVED)
def test_permutation_matrices_move_rows_and_zero_the_padding(B, W):
    P = CP.perm_matrix(B, W)
    carrier = np.random.default_rng(B * 10 + W).normal(size=(32, 6)).astype(np.float32)
    kernel = P @ carrier
    for u in range(B):
        for j in range(W):
            assert np.array_equal(kernel[CP.chunk_row(u, j, W)], carrier[CP.compact_row(B, u, j)])
    assert not kernel[B * W :].any()
    back = P.T @ kernel
    assert (
        np.array_equal(back[: B * W], carrier[: B * W]) and not back[B * W :].any()
    )  # padded carrier rows come back as zeros
    assert (P.sum(axis=0)[: B * W] == 1).all() and (P.sum(axis=1)[: B * W] == 1).all()


# ---- the L1 check ---------------------------------------------------------------------------------------------------------------------------------------------
def test_budget_constant_is_the_models(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step2

    assert CP.L1_BUDGET == gdn_step2.MODEL_L1_BUDGET == 770112


def production_env(monkeypatch):
    """The module constants the p3 preset + the chunk contract give at import (DEPTH_OUT 1, the NoC-1 splits of 4 tiles)."""
    monkeypatch.setattr(gs, "DEPTH_OUT", 1)
    monkeypatch.setattr(gs, "SPLIT_TILES", 4)
    monkeypatch.setattr(gs, "OUT_SPLIT", 4)


def test_static_cb_bytes_fit_only_with_the_packed_taps(monkeypatch):
    production_env(monkeypatch)
    plain, packed = gs.chunk_l1_bytes(1, False, real=False), gs.chunk_l1_bytes(1, True, real=False)
    assert plain == 786432 and packed == 693312  # KA_DESIGN.md section 5: the stub as built / with the E1 taps
    assert (
        gs.chunk_l1_bytes(1, False, real=True) == 795648 > CP.L1_BUDGET
    )  # the real round needs the packed taps as well
    assert plain > CP.L1_BUDGET > packed and CP.L1_BUDGET - packed == 76800
    assert gs.CB_REGION_START + packed == 805888  # the CB region ends below the model's 882,688 B limit


def fake_gs(depth_out=1, packed=True, need=693312, real=False):
    return SimpleNamespace(
        DEPTH_OUT=depth_out,
        KERNEL_REAL=real,
        taps_packed_enabled=lambda: packed,
        chunk_l1_bytes=lambda d, p: need if p else need + 93120,
    )


def test_check_build_facts_and_refusals(expect_error):
    facts = CP.check_build(fake_gs(), 4, 8)
    assert facts == {"cb_bytes": 693312, "budget": 770112, "margin": 76800, "kernel_real": False}
    with expect_error(ValueError, match="DEPTH_OUT == 1.*read at import.*got 2"):
        CP.check_build(fake_gs(depth_out=2), 4, 8)
    with expect_error(ValueError, match="needs the packed taps.*786432 B"):
        CP.check_build(fake_gs(packed=False), 4, 8)
    with expect_error(ValueError, match="over the model's L1 budget 770112 B by 1 B"):
        CP.check_build(fake_gs(need=770113), 4, 8)
    with expect_error(ValueError, match="B W <= 32"):
        CP.check_build(fake_gs(), 8, 8)


def test_check_build_on_the_real_module(monkeypatch):
    production_env(monkeypatch)
    monkeypatch.setenv("QWEN4_GDN_TAPS_PACKED", "1")
    monkeypatch.setenv("QWEN4_GDN_TAPS_ROW", "1")
    monkeypatch.setenv("QWEN4_GDN_CONV_AHEAD", "3")
    assert CP.check_build(gs, 4, 8)["cb_bytes"] == (702528 if gs.KERNEL_REAL else 693312)


# ---- gdn_step: chunk_round / the record stride -----------------------------------------------------------------------------------------------------------------
STUB_KEYS = ("QWEN4_GDN_ROWS_STUB", "QWEN4_GDN_ROWS_CHUNKED_STUB", "QWEN4_GDN_REC_STRIDE", "QWEN4_GDN_CHUNK_OPT")


def test_chunk_round_sets_and_restores_the_environment(monkeypatch, expect_error):
    for k in STUB_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("QWEN4_GDN_ROWS_FULL", "3")  # implied by the chunked flag: dropped for the call, restored after
    monkeypatch.setenv("QWEN4_GDN_REC_STRIDE", "5")
    with gs.chunk_round(6, opt=127):
        assert os.environ["QWEN4_GDN_ROWS_STUB"] == "6" and os.environ["QWEN4_GDN_ROWS_CHUNKED_STUB"] == "1"
        assert os.environ["QWEN4_GDN_REC_STRIDE"] == "8" and os.environ["QWEN4_GDN_CHUNK_OPT"] == "127"
        assert "QWEN4_GDN_ROWS_FULL" not in os.environ
        assert gs.rows_stub() == 6 and gs.rows_chunked() == 1 and gs.rows_full() == (3, 1) and gs.rec_stride() == 8
    assert "QWEN4_GDN_ROWS_STUB" not in os.environ and "QWEN4_GDN_CHUNK_OPT" not in os.environ
    assert os.environ["QWEN4_GDN_ROWS_FULL"] == "3" and os.environ["QWEN4_GDN_REC_STRIDE"] == "5"
    with expect_error(RuntimeError):  # restored on an exception too
        with gs.chunk_round(4, solve=2):
            assert os.environ["QWEN4_GDN_ROWS_CHUNKED_STUB"] == "2"
            raise RuntimeError
    assert "QWEN4_GDN_ROWS_CHUNKED_STUB" not in os.environ and os.environ["QWEN4_GDN_REC_STRIDE"] == "5"
    for width, solve in ((1, 1), (9, 1), (4, 3)):
        with expect_error(ValueError, match="chunk_round"):
            with gs.chunk_round(width, solve=solve):
                pass


def test_chunk_round_without_opt_leaves_the_opt_bits_alone(monkeypatch):
    monkeypatch.setenv("QWEN4_GDN_CHUNK_OPT", "5")
    with gs.chunk_round(8):
        assert os.environ["QWEN4_GDN_CHUNK_OPT"] == "5"
    assert os.environ["QWEN4_GDN_CHUNK_OPT"] == "5"


def test_rec_stride_parse_and_the_records_check(monkeypatch, expect_error):
    monkeypatch.delenv("QWEN4_GDN_REC_STRIDE", raising=False)
    assert gs.rec_stride() == 0
    for bad in ("1", "9", "-3"):
        monkeypatch.setenv("QWEN4_GDN_REC_STRIDE", bad)
        with expect_error(ValueError, match="record page stride 2..8"):
            gs.rec_stride()
    rec = lambda pages: SimpleNamespace(dtype=gs.FP32, shape=(pages, 1, 1, gs.REC_PAGE_ELEMS))  # noqa: E731
    rec_check = lambda r, stride: gs.check_rows_full(4, 3, 1, 4, 16, 1, r, None, None, stride)  # noqa: E731
    rec_check(rec(4 * 8 * 4), 0)  # the default stride is R = 4: 128 pages
    with expect_error(ValueError, match=r"\[>= 256, 1, 1, 272\]"):
        rec_check(rec(4 * 8 * 4), 8)  # stride 8 needs 256 pages
    rec_check(rec(4 * 8 * 8), 8)
    with expect_error(ValueError, match="records of one item would overlap"):
        rec_check(rec(4 * 8 * 8), 3)


@pytest.mark.parametrize("name", ["reader", "writer"])
def test_record_stride_is_compiled_out_by_default_in_the_kernels(name):
    src = " ".join((KDIR / f"{name}.cpp").read_text().split())
    assert "#ifndef GDN_REC_STRIDE #define GDN_REC_STRIDE 0 #endif" in src
    assert "constexpr uint32_t rec_stride = GDN_REC_STRIDE ? GDN_REC_STRIDE : pr_rows;" in src
    assert "item_page(lane, head, rows) * pr_rows" not in src  # every record page goes through rec_stride
    assert src.count("item_page(lane, head, rows) * rec_stride") >= 1
    assert "GDN_REC_STRIDE" not in " ".join(
        (KDIR / "compute.cpp").read_text().split()
    )  # compute never addresses a record page


def test_host_passes_the_stride_define_only_with_records():
    host = (KDIR.parent / "__init__.py").read_text()
    i = host.index('head_defines.append(("GDN_ROWS_REC", "1"))')
    assert 'head_defines.append(("GDN_REC_STRIDE", str(rec_stride())))' in host[i : i + 200]


def test_the_kernel_is_real_unless_the_stub_is_asked_for():
    assert gs.KERNEL_REAL is (
        os.environ.get("QWEN4_GDN_CHUNK_STUB", "0") != "1"
    )  # G-A1: the real round is the chunk round; the census stub is an env away (timing comparisons)
    assert gs.CHUNK_STUB_ENV == "QWEN4_GDN_CHUNK_STUB"


# ---- G-A1: the REAL kernel's index arithmetic (kernels/reader.cpp read_conv_history + ring writes, kernels/writer.cpp replay prep) -------------------------------------------------
def apply_runs(runs, x, hist, B, k):
    """Build the conv-input tile X(-k) with the reader's row copies: ``x`` the projection page [32, c], ``hist`` the history roles A, B, C ([32, c] each, users in rows 0 .. B - 1)."""
    tile, covered = np.full_like(x, np.nan), np.zeros(32, int)
    for src, d, s, n in runs:
        assert d % 16 + n <= 16 and s % 16 + n <= 16  # one face row at both ends: one NoC read per half row
        if src == "x":
            tile[d : d + n] = x[s : s + n]
        else:
            j = d // B
            tile[d : d + n] = hist[CP.conv_history_role(k, j)][s : s + n]
        covered[d : d + n] += 1
    return tile, covered


@pytest.mark.parametrize("B", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_conv_gather_runs_build_the_carrier_shift(B, k):
    rng = np.random.default_rng(B * 10 + k)
    x = rng.standard_normal((32, 6)).astype(np.float32)
    hist = [np.zeros((32, 6), np.float32) for _ in range(3)]
    for h in hist:
        h[:B] = rng.standard_normal((B, 6))
    tile, covered = apply_runs(CP.conv_gather_runs(B, k), x, hist, B, k)
    assert (covered[:32] == 1).all()  # every row of the tile once: no zero fill, no ordering between the reads
    for j in range(32 // B):  # round row j of user u at carrier row j B + u: x(j - k), history below k
        for u in range(B):
            want = x[(j - k) * B + u] if j >= k else hist[3 - k + j][u]
            assert np.array_equal(tile[j * B + u], want), (B, k, j, u)


def test_conv_gather_runs_refuse_other_shapes(expect_error):
    for B, k in ((3, 1), (32, 1), (4, 0), (4, 4)):
        with expect_error(ValueError, match="conv_gather_runs"):
            CP.conv_gather_runs(B, k)
    assert (
        len(CP.conv_gather_runs(4, 1)) == 3 + 1 and len(CP.conv_gather_runs(4, 3)) == 3 + 3
    )  # B = 4: 3 shifted runs + k history runs, 2 halves each (reads)


@pytest.mark.parametrize("n", range(0, 9))
def test_replay_scales_are_the_state_recursion(n):
    rng = np.random.default_rng(n)
    g = (0.6 + 0.4 * rng.random(8)).astype(np.float32)
    k, u = rng.standard_normal((8, 5)), rng.standard_normal((8, 3))
    S0 = rng.standard_normal((5, 3))
    S = S0.copy()
    for j in range(n):  # S_j = g_j S_(j-1) + k_j u_j^T
        S = float(g[j]) * S + np.outer(k[j], u[j])
    G, gamma = CP.replay_scales(g, n)
    got = float(G) * S0 + sum(float(gamma[j]) * np.outer(k[j], u[j]) for j in range(n))
    assert np.allclose(got, S, rtol=1e-6, atol=1e-6)
    assert len(gamma) == n and (n == 0 or gamma[n - 1] == 1.0) and (n > 0 or G == 1.0)
    assert isinstance(G, np.float32)


@pytest.mark.parametrize("W", range(2, 9))
@pytest.mark.parametrize("cores", range(1, 9))
def test_ring_write_roles_cover_every_round_row_once(W, cores):
    masks = [CP.ring_write_roles(cores, r, W) for r in range(cores)]
    assert sum(masks) == (1 << W) - 1 and all(a & b == 0 for i, a in enumerate(masks) for b in masks[i + 1 :])
    assert (
        max(masks) < 1 << 8
    )  # the flags keep the tile kinds in bits 0 / 1 and the roles in bits 8 ..: W <= 8 fits one byte


def test_chunk_round_real_flag_and_the_real_cb_budget(monkeypatch, expect_error):
    monkeypatch.delenv("QWEN4_GDN_CHUNK_REAL", raising=False)
    assert gs.chunk_real() is False
    for flag in (False, True):  # default: the module's KERNEL_REAL
        monkeypatch.setattr(gs, "KERNEL_REAL", flag)
        with gs.chunk_round(8):
            assert os.environ["QWEN4_GDN_CHUNK_REAL"] == ("1" if flag else "0") and gs.chunk_real() is flag
    with gs.chunk_round(8, real=True):
        assert os.environ["QWEN4_GDN_CHUNK_REAL"] == "1" and gs.chunk_real() is True
    assert "QWEN4_GDN_CHUNK_REAL" not in os.environ
    production_env(monkeypatch)
    # the real round drops the 3 conv-shift tiles, adds the decay tile + 4 scaled u tiles + the 1 KiB table scratch: 693,312 - 12,288 + 20,480 + 1,024
    assert gs.chunk_l1_bytes(1, True, real=True) == 693312 + 21504 - 12288 == 702528 < CP.L1_BUDGET
    assert gs.chunk_l1_bytes(1, True, real=False) == 693312
    monkeypatch.setattr(gs, "KERNEL_REAL", True)
    assert gs.chunk_l1_bytes(1, True) == 702528
    monkeypatch.setattr(gs, "KERNEL_REAL", False)
    assert gs.chunk_l1_bytes(1, True) == 693312
    assert "QWEN4_GDN_CHUNK_REAL" in CP.OWNED
    with expect_error(ValueError, match="process-wide|set per launch"):
        CP.check_flags({**GOOD, "QWEN4_GDN_CHUNK_REAL": "1"}, kernel_real=True)


def fake_tensor(shape, dtype, layout):
    return SimpleNamespace(shape=shape, dtype=dtype, layout=layout)


def test_check_chunk_real_refusals(monkeypatch, expect_error):
    import ttnn

    monkeypatch.setenv("QWEN4_GDN_ROWS_CHUNKED_STUB", "1")
    monkeypatch.setenv("QWEN4_GDN_CHUNK_OPT", "127")
    ring = fake_tensor((1, 1, 32 * 11, 2048), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    table = fake_tensor((1, 1, 1, 152), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    rec = object()
    gs.check_chunk_real(8, 4, ring, table, rec)  # accepted
    gs.check_chunk_real(4, 8, fake_tensor((1, 1, 32 * 7, 2048), ttnn.bfloat16, ttnn.TILE_LAYOUT), table, rec)
    gs.check_chunk_real(
        4, 8, ring, table, rec
    )  # a narrower round on the stack of the widest (W_max = 8): K-F's adaptive widths
    with expect_error(ValueError, match="bf16 tile .1, 1, 32 .W_max . 3., 2048. with 8 <= W_max"):
        gs.check_chunk_real(8, 4, fake_tensor((1, 1, 32 * 10, 2048), ttnn.bfloat16, ttnn.TILE_LAYOUT), table, rec)
    with expect_error(ValueError, match="needs ring_stack, table and rec"):
        gs.check_chunk_real(8, 4, ring, None, rec)
    with expect_error(ValueError, match="uint32 row-major commit table"):
        gs.check_chunk_real(8, 4, ring, fake_tensor((1, 1, 1, 152), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), rec)
    for lanes, width in ((3, 4), (4, 9), (8, 5), (4, 1)):
        with expect_error(ValueError, match="must fit one tile"):
            gs.check_chunk_real(width, lanes, ring, table, rec)
    monkeypatch.setenv("QWEN4_GDN_CHUNK_OPT", "125")
    with expect_error(ValueError, match="CHUNK_OPT & 3 == 3"):
        gs.check_chunk_real(8, 4, ring, table, rec)
    monkeypatch.delenv("QWEN4_GDN_ROWS_CHUNKED_STUB")
    with expect_error(ValueError, match="needs QWEN4_GDN_ROWS_CHUNKED_STUB"):
        gs.check_chunk_real(8, 4, ring, table, rec)


@pytest.mark.parametrize("name", ["reader", "writer", "compute"])
def test_the_real_round_is_compiled_out_by_default_in_the_kernels(name):
    src = " ".join((KDIR / f"{name}.cpp").read_text().split())
    assert "#ifndef GDN_CHUNK_REAL #define GDN_CHUNK_REAL 0 #endif" in src
    host = (KDIR.parent / "__init__.py").read_text()
    assert 'head_defines.append(("GDN_CHUNK_REAL", "1"))' in host


@pytest.mark.parametrize(
    "opt,ok", [("127", True), ("3", True), ("1", False), ("2", False), ("0", False), ("124", False)]
)
def test_check_flags_real_round_needs_the_writer_built_chunk_inputs(expect_error, opt, ok):
    env = {k: v for k, v in GOOD.items() if k != "QWEN4_WIDE_TIMING_ONLY"} | {"QWEN4_GDN_CHUNK_OPT": opt}
    if ok:
        CP.check_flags(env, kernel_real=True)
    else:
        with expect_error(ValueError, match="needs QWEN4_GDN_CHUNK_OPT & 3 == 3"):
            CP.check_flags(env, kernel_real=True)
        CP.check_flags({**env, "QWEN4_WIDE_TIMING_ONLY": "1"})  # the stub does not care


def test_b16_w2_chunk_shape_and_cb_depth(monkeypatch, expect_error):
    # D-792: B = 16 W = 2 = 128 items on 110 cores: refused without QWEN4_GDN_CHUNK_ITEMS=2, accepted with it; the CB check sizes the state depth by items per core
    monkeypatch.delenv("QWEN4_GDN_CHUNK_ITEMS", raising=False)
    with expect_error(ValueError, match="B 8 <= 110"):
        CP.check_shape(16, 2)
    monkeypatch.setenv("QWEN4_GDN_CHUNK_ITEMS", "2")
    CP.check_shape(16, 2)
    with expect_error(ValueError, match="B W <= 32"):
        CP.check_shape(16, 3)
    seen = []
    gs16 = fake_gs()
    gs16.chunk_l1_bytes = lambda depth, packed=True, real=None: seen.append(depth) or 700000
    CP.check_build(gs16, 16, 2)
    CP.check_build(gs16, 8, 4)
    assert seen == [2, 1]


# ---- K7 (D-796): the half-tile layout, B = 8 W = 8 = 64 rows, one item per core -----------------------------------------------------------------------------------
TL4 = {"QWEN4_GDN_TILE_LANES": "4"}


def test_half_tile_is_off_by_default_and_changes_no_default_refusal(expect_error):
    assert CP.tile_lanes({}) == 0
    for B, W in ((8, 8), (16, 4), (4, 9)):  # B W > 32 stays refused without the flag
        with expect_error(ValueError):
            CP.check_shape(B, W, {})


def test_half_tile_check_shape(expect_error):
    CP.check_shape(8, 8, TL4)  # 64 rows = 2 tiles x 4 lanes, 64 items on 64 cores
    CP.check_shape(4, 8, TL4)  # the plain B = 4 W = 8 (one half) still passes
    CP.check_shape(12, 8, TL4)  # 96 items
    for B, W in ((6, 8), (14, 8), (8, 9), (8, 1)):
        with expect_error(ValueError):
            CP.check_shape(B, W, TL4)
    with expect_error(ValueError, match="8 W <= 32"):
        CP.check_shape(8, 8, {"QWEN4_GDN_TILE_LANES": "8"})  # 8 lanes x 8 rows do not fit a tile
    with expect_error(
        ValueError, match="ONE item per core"
    ):  # B = 16 (128 items) would be 2 per core: the L1 problem of D-795, not this layout
        CP.check_shape(16, 8, TL4 | {"QWEN4_GDN_CHUNK_ITEMS": "2"})
    with expect_error(ValueError, match="divisor of 16"):
        CP.check_shape(8, 8, {"QWEN4_GDN_TILE_LANES": "3"})


def test_half_row_maps_are_the_kernels_carrier_row_and_a_permutation():
    # kernels (reader.cpp / writer.cpp): tile row = j TL + u % TL, tile (page shift) = u / TL
    for B, W, tl in ((8, 8, 4), (4, 8, 4), (8, 4, 2), (12, 8, 4)):
        perm = CP.half_row_perm(B, W, tl)
        assert perm.size == 32 * (B // tl)
        used = perm[perm >= 0]
        assert sorted(used) == list(range(B * W))  # every carrier row exactly once
        for u in range(B):
            for j in range(W):
                r = CP.half_row(B, W, u, j, tl)
                assert r // 32 == u // tl and r % 32 == j * tl + u % tl and perm[r] == CP.compact_row(B, u, j)
        P = CP.half_perm_matrix(B, W, tl)
        assert P.shape == (32 * (B // tl), 32 * -(-B * W // 32)) and set(np.unique(P)) <= {0.0, 1.0}
        carrier = np.arange(P.shape[1], dtype=np.float32)
        back = P.T @ (P @ carrier)  # P^T P = identity on the live carrier rows, zero on the padded ones
        assert np.array_equal(back[: B * W], carrier[: B * W]) and not back[B * W :].any()
    assert CP.half_perm_matrix(8, 8, 4).shape == (64, 64)
    # each half is exactly the 32-row layout of its lanes: row j TL + u' of half h == the one-tile map of TL lanes
    for u in range(4):
        for j in range(8):
            assert CP.half_row(8, 8, u + 4, j, 4) == 32 + CP.half_row(4, 8, u, j, 4) == 32 + j * 4 + u


def test_half_tile_check_build_margin(monkeypatch, expect_error):
    production_env(monkeypatch)
    monkeypatch.setenv("QWEN4_GDN_TAPS_PACKED", "1")
    monkeypatch.setenv("QWEN4_GDN_TAPS_ROW", "1")
    monkeypatch.setenv("QWEN4_GDN_CONV_AHEAD", "3")
    real = gs.chunk_l1_bytes(1, True, real=True)
    assert real == 702528  # the B = 4 W = 8 build that boots: depth 1, one item per core
    facts = CP.check_build(gs, 8, 8, TL4)
    assert (
        facts["cb_bytes"] == 702528 == CP.check_build(gs, 4, 8)["cb_bytes"]
    )  # the SAME CB set as the booting B = 4 W = 8
    assert facts["tile_lanes"] == 4 and facts["budget_measured"] == 759616 == 872192 - 112576
    assert facts["margin_measured"] == 57088 and facts["margin"] == 67584
    assert (
        768064 - CP.L1_BUDGET_MEASURED == 8448
    )  # the D-795 overrun of the 2-item build, reproduced from the two measured addresses
    assert "tile_lanes" not in CP.check_build(gs, 4, 8)  # default facts unchanged
    with expect_error(ValueError, match="over the measured L1 budget 759616 B .* by 1 B"):
        CP.check_build(fake_gs(need=759617), 8, 8, TL4)
    CP.check_build(fake_gs(need=759616), 8, 8, TL4)
    with expect_error(ValueError, match="over the model's L1 budget"):
        CP.check_build(fake_gs(need=770113), 8, 8, TL4)


def test_gdn_step_tile_lanes_host_contract(monkeypatch, expect_error):
    monkeypatch.delenv("QWEN4_GDN_TILE_LANES", raising=False)
    assert gs.tile_lanes() == 0
    monkeypatch.setenv("QWEN4_GDN_TILE_LANES", "4")
    assert gs.tile_lanes() == 4 and gs.half_lanes(64, 4) == 8 and gs.half_lanes(32, 4) == 4
    for rows in (16, 40, 0):
        with expect_error(ValueError, match="whole 32-row tiles"):
            gs.half_lanes(rows, 4)
    monkeypatch.setenv("QWEN4_GDN_TILE_LANES", "5")
    with expect_error(ValueError, match="divisor of 16"):
        gs.tile_lanes()
    monkeypatch.delenv("QWEN4_GDN_TILE_LANES")
    with gs.chunk_round(8, tile_lanes_=4):  # per launch, restored after (a trace capture sees it at call time)
        assert gs.tile_lanes() == 4
    assert "QWEN4_GDN_TILE_LANES" not in os.environ
    with gs.chunk_round(8):
        assert gs.tile_lanes() == 0


def test_half_tile_kernels_are_default_off_and_keep_the_lane_layout_args():
    """The kernel text: GDN_TILE_LANES defaults to 0 in the reader and writer, the stacked-ring page stride stays 64 (K-B1's commit is unchanged) and the host only defines it behind the flag."""
    for name in ("reader.cpp", "writer.cpp"):
        text = (KDIR / name).read_text()
        assert "#ifndef GDN_TILE_LANES\n#define GDN_TILE_LANES 0\n#endif" in text
        assert "GDN_TILE_LANES ? GDN_TILE_LANES : get_compile_time_arg_val(0)" in text
    assert "* 64 + " in (KDIR / "reader.cpp").read_text()
    host = (Path(gs.__file__)).read_text()
    assert 'head_defines.append(("GDN_TILE_LANES", str(tl)))' in host and "if tl:" in host


def test_check_persistent_l1_catches_the_boot16_clash(expect_error):
    """boot16_b8_1217_1054Z: 64-row build, 775,168 B/bank allocated, largest free block 555,072 < the half-tile kernel's 702,528 B of static CBs (D-110 / D-111 / D-795)."""
    bad = {"allocated": 775168, "largest_free": 555072}
    with expect_error(ValueError, match="persistent L1 clash before boot.*555072.*702528"):
        CP.check_persistent_l1(bad, 702528)
    ok = CP.check_persistent_l1({"allocated": 698624, "largest_free": 751424}, 702528)
    assert ok["margin_l1"] == 48896
    assert CP.check_persistent_l1(bad, 0) == {}  # no chunked build in this process: nothing to check
