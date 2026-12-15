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
    plain, packed = gs.chunk_l1_bytes(1, False), gs.chunk_l1_bytes(1, True)
    assert plain == 786432 and packed == 693312  # KA_DESIGN.md section 5: the stub as built / with the E1 taps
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
    assert CP.check_build(gs, 4, 8)["cb_bytes"] == 693312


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


def test_the_kernel_real_flag_is_false_until_g_a1():
    assert gs.KERNEL_REAL is False  # flip together with the gaps of KA_DESIGN.md section 13
