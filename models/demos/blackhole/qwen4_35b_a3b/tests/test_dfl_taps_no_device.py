# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-G (D-715) host checks (no device): the tap layer mapping (and its cross-check against the prefill hook ``g0_tap``), the ``HcChain`` hook (off = untouched, on = 5 copies per pass, in place, BEFORE the mixer),
the A / B source switch, and the G-G1 PCC harness (``tests/perf/taps/g1_pcc.py``) on synthetic prefill / decode taps.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=<tests dir> tests/test_dfl_taps_no_device.py
"""
import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import hc_taps
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_chain import HcChain

HERE = Path(__file__).resolve().parent
LAYERS = 40


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g1 = _load(HERE / "perf" / "taps" / "g1_pcc.py")


# ---------------------------------------------------------------------------------------------------------------- mapping
def test_tap_slot_mapping():
    hit = {li: hc_taps.tap_slot(li, "attn") for li in range(LAYERS)}
    assert {li: i for li, i in hit.items() if i is not None} == {20: 0, 24: 1, 28: 2, 32: 3, 36: 4}
    assert all(hc_taps.tap_slot(li, "mlp") is None for li in range(LAYERS))
    assert iface.TAP_TARGET_LAYERS == (19, 23, 27, 31, 35) and iface.TAP_READ_LAYERS == (20, 24, 28, 32, 36)
    assert [iface.TAP_TARGET_LAYERS[hc_taps.tap_slot(li, "attn")] for li in iface.TAP_READ_LAYERS] == [
        li - 1 for li in iface.TAP_READ_LAYERS
    ]


def test_mapping_equals_prefill_hook_rule():
    """``g0_tap.G0Tap.a(li, block)``: tap k = li - 1 with k in TAPS.  Read from the g0 branch (skipped when the ref is absent)."""
    try:
        src = subprocess.run(
            ["git", "show", "ssinghal/qwen4-g0:models/demos/blackhole/qwen4_35b_a3b/ttnn/prefill/g0_tap.py"],
            capture_output=True,
            text=True,
            check=True,
            cwd=HERE,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("branch ssinghal/qwen4-g0 not available")
    assert "TAPS = (19, 23, 27, 31, 35)" in src
    assert (
        "s = self._slot.get(li - 1)" in src and "def a(self, li: int, block)" in src
    )  # A: read layer li taps k = li - 1
    assert "s = self._slot.get(li)" in src and "def b(self, li: int, R)" in src  # B: after layer li's write: k = li
    ns = {}
    exec("TAPS = (19, 23, 27, 31, 35)", ns)
    assert tuple(ns["TAPS"]) == iface.TAP_TARGET_LAYERS


def test_bytes_and_shape():
    assert hc_taps.ROWS * hc_taps.HIDDEN * 2 * iface.NUM_TAPS == iface.taps_bytes() == 655360


# ---------------------------------------------------------------------------------------------------------------- HcChain hook
class FakeLayer:
    def __init__(self, i, log):
        self.index, self.log = i, log

    def hc_read(self, which, R):
        self.log.append(("read", self.index, which))
        return ("block", self.index, which), "coef"

    def hc_write(self, which, reduced, R, coef):
        self.log.append(("write", self.index, which))
        return R

    def hc_read_absorbed(self, which, R, reduced, coef_prev, inplace=False):
        self.log.append(("read_absorbed", self.index, which))
        return ("block", self.index, which), "coef", ("Rprime", self.index, which)

    def mixer(self, block):
        self.log.append(("mixer", self.index, block))


def run_pass(absorb: bool, log):
    chain = HcChain(absorb)
    R = "R0"
    for i in range(LAYERS):
        layer = FakeLayer(i, log)
        block, coef, R = chain.read(layer, "attn", R)
        layer.mixer(block)
        R = chain.write(layer, "attn", "reduced", R, coef)
        block, coef, R = chain.read(layer, "mlp", R)
        layer.mixer(block)
        R = chain.write(layer, "mlp", "reduced", R, coef)
    chain.flush(R)


@pytest.fixture
def armed(monkeypatch):
    log = []
    monkeypatch.setattr(hc_taps.ttnn, "copy", lambda src, dst: log.append(("copy", src, dst)))
    monkeypatch.setattr(hc_taps.ttnn, "mean", lambda R, dim, keepdim: ("mean", R))
    monkeypatch.setattr(hc_taps.ttnn, "deallocate", lambda t: log.append(("free", t)))

    def make(source="A"):
        t = hc_taps.Taps.__new__(hc_taps.Taps)
        t.mesh, t.source, t.slots, t.written = None, source, [f"slot{i}" for i in range(iface.NUM_TAPS)], 0
        monkeypatch.setattr(hc_taps, "_ACTIVE", t)
        return t

    yield log, make
    monkeypatch.setattr(hc_taps, "_ACTIVE", None)


@pytest.mark.parametrize("absorb", [False, True])
def test_off_path_untouched(armed, absorb):
    log, _ = armed
    assert hc_taps.active() is None and HcChain(absorb).taps is None
    run_pass(absorb, log)
    assert not any(e[0] in ("copy", "free") for e in log)
    assert len(log) == (
        LAYERS * 4 + 1 if absorb else LAYERS * 6
    )  # read, mixer, write per sub-block (absorbed: the writes ride on the next read, one flush at the end)


@pytest.mark.parametrize("absorb", [False, True])
def test_on_five_copies_in_place_before_mixer(armed, absorb):
    log, make = armed
    t = make("A")
    run_pass(absorb, log)
    copies = [e for e in log if e[0] == "copy"]
    assert [(e[1][1], e[2]) for e in copies] == [
        (20, "slot0"),
        (24, "slot1"),
        (28, "slot2"),
        (32, "slot3"),
        (36, "slot4"),
    ]
    assert all(
        e[1][2] == "attn" and e[1][0] == "block" for e in copies
    )  # the BLOCK of the attn read (source A), nothing else
    assert t.written == 5 and not any(e[0] == "free" for e in log)
    for e in copies:  # the copy is enqueued before the mixer is handed the block
        k = log.index(e)
        assert log[k - 1][:3] in (("read", e[1][1], "attn"), ("read_absorbed", e[1][1], "attn"))
        assert log[k + 1] == ("mixer", e[1][1], e[1])
    stripped = [e for e in log if e[0] != "copy"]
    ref = []
    uninstalled = hc_taps._ACTIVE
    hc_taps._ACTIVE = None
    run_pass(absorb, ref)
    hc_taps._ACTIVE = uninstalled
    assert stripped == ref  # same reads / writes / mixers in the same order: the taps only ADD programs


def test_source_b_mean_of_the_residual_the_read_returns(armed):
    log, make = armed
    make("B")
    run_pass(True, log)
    copies = [e for e in log if e[0] == "copy"]
    assert [e[1] for e in copies] == [
        ("mean", ("Rprime", li, "attn")) for li in iface.TAP_READ_LAYERS
    ]  # absorbed read: R' = the residual after layer k's mlp write
    assert sum(e[0] == "free" for e in log) == 5
    log.clear()
    run_pass(False, log)
    assert [e[1] for e in log if e[0] == "copy"] == [
        ("mean", "R0")
    ] * 5  # plain chain: the R passed in (writes already applied); the fake write returns R unchanged


def test_install_from_env(monkeypatch):
    monkeypatch.setattr(hc_taps, "Taps", lambda mesh, source: ("taps", mesh, source))
    monkeypatch.delenv(hc_taps.ENV, raising=False)
    assert hc_taps.install_from_env("m") is None and hc_taps.active() is None
    monkeypatch.setenv(hc_taps.ENV, "1")
    monkeypatch.setenv(hc_taps.SOURCE_ENV, "B")
    assert hc_taps.install_from_env("m") == ("taps", "m", "B") and hc_taps.active() == ("taps", "m", "B")
    hc_taps.uninstall()
    assert hc_taps.active() is None


def test_bad_source_refused(expect_error):
    with expect_error(ValueError):
        hc_taps.Taps(None, "C")


# ---------------------------------------------------------------------------------------------------------------- G-G1 harness
def make_case(tmp_path, noise=0.0, shift_user1=False):
    rng = np.random.default_rng(0)
    n, B = 40, 2
    for u in range(B):
        ids = torch.from_numpy(rng.integers(0, 1000, n))
        A = torch.from_numpy(rng.standard_normal((5, n, 2048)).astype(np.float32)).to(torch.bfloat16)
        torch.save({"ids": ids, "A": A, "B": A.flip(0)}, tmp_path / f"u{u:02d}.pt")
    pre = [torch.load(tmp_path / f"u{u:02d}.pt", weights_only=False) for u in range(B)]
    rounds = []
    for pos0 in (5, 8, 11, 30, 38):
        pos = [pos0, pos0 + 1]
        x = torch.tensor([int(pre[u]["ids"][pos[u]]) for u in range(B)])
        d = torch.tensor(
            [int(pre[0]["ids"][min(pos0 + 1, n - 1)]), 123456]
        )  # user 0: the true next token (accepted); user 1: a rejected draft
        taps = torch.zeros(5, 2 * B, 2048, dtype=torch.bfloat16)
        for u in range(B):
            taps[:, u] = pre[u]["A"][:, pos[u]]
            taps[:, B + u] = (
                pre[u]["A"][:, min(pos[u] + 1, n - 1)] if u == 0 else torch.randn(5, 2048).to(torch.bfloat16)
            )
        if noise:
            taps = (taps.float() + noise * torch.randn_like(taps.float())).to(torch.bfloat16)
        rounds.append(dict(x=x, d=d, pos=torch.tensor(pos), taps=taps))
    return dict(B=B, W=2, source="A", rounds=rounds)


def test_harness_exact_taps_pass_and_rejected_rows_skipped(tmp_path):
    res = g1.compare(str(tmp_path), make_case(tmp_path), min_rows=1)
    assert res["passed"] and all(t["pcc"] > 0.99999 and t["ok"] for t in res["taps"])
    # compared: user 0 rows j = 0 and 1 in 5 rounds (10), user 1 row 0 in 5 rounds (5); user 1 row 1 = a rejected draft (4 id mismatches; in the last round it is past the sequence: 1 beyond)
    assert res["taps"][0]["rows"] == 15 and res["skipped"]["id_mismatch"] == 4 and res["skipped"]["beyond"] == 1


def test_harness_catches_a_bad_tap_and_a_thin_window(tmp_path):
    bad = g1.compare(str(tmp_path), make_case(tmp_path, noise=0.5), min_rows=1)
    assert not bad["passed"] and all(t["pcc"] < 0.999 for t in bad["taps"])
    thin = g1.compare(str(tmp_path), make_case(tmp_path), min_rows=200)
    assert not thin["passed"] and all(
        t["pcc"] > 0.9999 and not t["ok"] for t in thin["taps"]
    )  # exact but too few rows: a window that compared nothing cannot pass
    empty = make_case(tmp_path)
    for r in empty["rounds"]:
        r["x"] = r["x"] + 1  # every anchor token wrong: nothing comparable
    res = g1.compare(str(tmp_path), empty, min_rows=1)
    assert not res["passed"] and all(t["rows"] == 0 for t in res["taps"])


def test_harness_row_layout_is_compact(tmp_path):
    """Row j B + u: swapping user 0's and user 1's anchor rows breaks the PCC."""
    case = make_case(tmp_path)
    for r in case["rounds"]:
        r["taps"] = r["taps"][:, [1, 0, 2, 3]]
    assert not g1.compare(str(tmp_path), case, min_rows=1)["passed"]
