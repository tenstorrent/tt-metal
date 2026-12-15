# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-C (Dflash2 wide verify, D-714), CPU only: how the MoE front routes the padded / idle rows of the 32-row carrier (answer to K-0's open question), the c_moe model, the chip-bench sampler.
Mock env, host only:  PYTHONPATH=<tree> TT_METAL_MOCK_CLUSTER_DESC_PATH=.../blackhole_P150.yaml nice -n 19 taskset -c 4-7 python -m pytest --noconftest -p no:cacheprovider <this file>."""

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.moeblock import bench_wide_experts as bw
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.moeblock import kc_model as km
from models.demos.blackhole.qwen4_35b_a3b.ttnn import moe_front_flag as F
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.moe_front import reference as ref
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.moe_front import wide

TARGETS = [(4, 3), (4, 4), (4, 5), (4, 7), (8, 3)]  # I.SERVED: (B, K)


def _w(B, K):
    return K + 1


# ---------------------------------------------------------------- the open question: padded rows ----------------------------------------------------------------------------------
@pytest.mark.parametrize("B,K", TARGETS)
def test_padded_rows_route_like_compact_row_0_under_the_fold(B, K):
    """The fold (live_tokens = B W): idx / scores of every padded row are compact row 0's bit for bit, live rows untouched -> the expert union is the live rows' union."""
    W = _w(B, K)
    g = torch.Generator().manual_seed(B * 10 + K)
    logits = torch.randn(32, 256, generator=g).bfloat16()
    src = wide.source_rows(B, W)
    idx, sc = ref.router_top8(logits[src])
    idx0, sc0 = ref.router_top8(logits)
    n = B * W
    assert torch.equal(idx[:n], idx0[:n]) and torch.equal(sc[:n], sc0[:n])
    if n < 32:
        assert torch.equal(idx[n:], idx0[:1].expand(32 - n, 8)) and torch.equal(sc[n:], sc0[:1].expand(32 - n, 8))
    assert set(idx.flatten().tolist()) == set(idx0[:n].flatten().tolist()) if n < 32 else True


def test_replicated_ids_alone_do_not_keep_the_padded_rows_clones_of_row_0():
    """K-0's text said padded rows 'replicate compact row 0' (``iface.pad_compact``): true for the ids / positions the host builds, NOT for the hidden state the router sees: a padded row has no
    lane, its attention output is 0 from layer 0 on while row 0 gets a real one, so its router input differs and it routes by its own set: extra experts on the busiest chip (the WP5 finding)
    unless the fold / fill runs.  Toy: row 0 and the pads share x; only row 0 receives an attention delta."""
    g = torch.Generator().manual_seed(3)
    Wr = torch.randn(256, 2048, generator=g) * 0.05
    extra = []
    for s in range(6):
        gs = torch.Generator().manual_seed(s)
        x0 = torch.randn(1, 2048, generator=gs)
        live = torch.randn(16, 2048, generator=gs)  # rows 0..15 live, 16..31 padded clones of row 0 at the embedding
        x = torch.cat([live[:1], live[1:], x0.expand(16, 2048)], 0)
        x[16:] = x[:1]  # pads = clones of row 0 (what pad_compact gives)
        x[:1] = x[:1] + torch.randn(1, 2048, generator=gs)  # row 0's attention output; the pads' is 0
        lg = (x @ Wr.T).bfloat16()
        idx_nofold, _ = ref.router_top8(lg)
        idx_fold, _ = ref.router_top8(lg[wide.source_rows(2, 8)])  # B W = 16 live rows
        extra.append(len(set(idx_nofold.flatten().tolist())) - len(set(idx_fold.flatten().tolist())))
        assert set(idx_fold[16:].flatten().tolist()) <= set(idx_fold[0].tolist())
    assert min(extra) >= 0 and max(extra) > 0  # without the fold the pads add experts


@pytest.mark.parametrize("B", [1, 4, 8, 15])
def test_fill_matrix_is_the_2B_matrix_generalised(B):
    assert torch.equal(wide.fill_matrix(2 * B), mtp_v2.dead_fill_matrices(B)[0])


@pytest.mark.parametrize("B,K", TARGETS)
def test_fill_matmul_equals_the_fold_on_the_router_logits(B, K):
    W = _w(B, K)
    g = torch.Generator().manual_seed(1)
    lg = torch.randn(32, 256, generator=g).bfloat16()
    n = B * W
    assert torch.equal((wide.fill_matrix(n).double() @ lg.double()).bfloat16(), lg[wide.source_rows(B, W)])


@pytest.mark.parametrize("B,K", TARGETS)
def test_pad_compact_and_source_rows_agree(B, K):
    cfg = I.compile_cfg(B, K)
    cmp = I.pad_compact(cfg, np.arange(cfg.rows))
    assert list(cmp) == wide.source_rows(B, cfg.W)


@pytest.mark.parametrize("B,K", TARGETS)
def test_table_all_live_equals_the_suffix_fold(B, K):
    W = _w(B, K)
    assert wide.source_table(B, W) == wide.source_rows(B, W) == ref.token_source_rows(B * W)
    assert wide.source_table(B, W, [True] * B) == wide.source_rows(B, W)


def test_table_idle_lanes_and_nobody_live():
    B, W = 4, 4
    tab = wide.source_table(B, W, [True, False, True, False])
    for c in range(32):
        u = c % B if c < B * W else None
        assert tab[c] == (c if u in (0, 2) else 0)  # lowest live row = lane 0's row 0
    tab = wide.source_table(B, W, [False, True, False, True])
    assert [tab[c] for c in (0, 1, 2, 3, 5, 16, 31)] == [
        1,
        1,
        1,
        3,
        5,
        1,
        1,
    ]  # idle lane 0, 2 and the pads -> row 1 (lowest live)
    assert wide.source_table(B, W, [False] * B) == [0] * 32
    # W = 2 = the documented semantics of the levers branch (live lane's rows u and B + u by themselves, every other row by the lowest live row)
    t2 = wide.source_table(4, 2, [False, True, True, False])
    assert t2 == [1 if r in (0, 3, 4, 7) or r >= 8 else r for r in range(32)]


def test_no_padded_rows_at_32_rows():
    for B, W in ((4, 8), (8, 4)):
        p = wide.wide_plan(B, W)
        assert p["rows"] == 32 and p["padded"] == 0 and not p["fold_needed"] and p["live_tokens"] == 32
        assert p["source_rows"] == list(range(32))
    for W in (4, 5, 6):
        assert wide.wide_plan(4, W)["fold_needed"] and wide.wide_plan(4, W)["live_tokens"] == 4 * W
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        wide.live_rows(8, 5)


def test_experts_program_choice_matches_the_stream_guard():
    assert wide.STREAM_MAX_ROWS == mb.STREAM_MAX_ROWS == 8
    assert [wide.block_kind(4, w) for w in (2, 4, 5, 6, 8)] == ["k2a", "stock", "stock", "stock", "stock"]


def test_finding_stream_rows_flag_refuses_the_rows_of_w5_and_w6():
    """FINDING for K-H: ``QWEN4_MOE_STREAM=1`` is a B = 4 V2 ring lever DEFAULT (D-274); ``moe_front_flag.stream_rows`` / ``model_build.stream_rows`` accept only {2, 4, 8, 16, 32} rows, so B = 4 at W = 5 (20 rows)
    and W = 6 (24 rows) raise at build unless the wide path forces QWEN4_MOE_STREAM=0 (W = 4 / 8 -> 16 / 32 rows build, 'stream off (rows N)' = the stock block).
    """
    assert {4 * w for w in (4, 8)} <= set(F.STREAM_ROWS_OK)
    assert not ({4 * w for w in (5, 6)} & set(F.STREAM_ROWS_OK))
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        F.stream_rows(20)


# ---------------------------------------------------------------- c_moe model ---------------------------------------------------------------------------------------------------
def test_geometry_matches_the_tree():
    geo = es.ep4(0)
    assert (
        geo.expert_bytes_bfp4 == km.EXPERT_BYTES == 1_769_472
        and geo.local_experts == km.EL
        and geo.hidden == km.HIDDEN
        and geo.inter == km.INTER
    )
    assert abs(km.a_uniform(32) - geo.expected_active) < 1e-9 and abs(km.a_uniform(32) - 40.83) < 0.01
    assert km.bank_layout()["balanced"] and km.bank_layout()["bytes_per_bank"] == 221_184
    assert abs(km.floor_report()["stream_copy_gib"] - 4.21875) < 1e-9


def test_floor_vs_measured_slopes():
    r = km.floor_report()
    assert r["floor_us_per_expert"] == {"455 GB/s practical bound": 3.889, "511.5 GB/s custom peak": 3.459}
    assert abs(km.SLOPE_GM0 - 4.161) < 1e-3
    m = r["measured"]
    assert 93 < m["stock LoFi 32 rows (G-M0, the production recipe)"]["pct_of_455"] < 94
    assert m["K2a stream rows 8 (DRAM-bound)"]["pct_of_455"] > 97


def test_c_moe_reproduces_the_plan_scenarios():
    assert abs(km.c_moe(41, 8) - 0.83) < 0.01  # D-702 central
    assert abs(km.c_moe(45, 8) - 0.94) < 0.011  # hi (plan 0.95 at A = 44.8)
    assert abs(km.c_moe(28, 8) - 0.46) < 0.01  # opt
    s = km.summary(8)
    assert (
        s["floor"] < s["central"] < s["ceiling"]
        and s["floor"] < 0.35
        and 0.5 < s["central"] < 0.65
        and s["ceiling"] < 0.96
    )
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        km.c_moe(30, 2)


def test_scenarios_floor_row_uses_no_loss_and_the_floor_slope():
    rows = {r["name"]: r for r in km.scenarios(8)}
    f = rows["proxy x1.0, no loss + slope at the 455 GB/s floor (FLOOR)"]
    assert f["loss_us"] == 0.0 and abs(f["slope_us"] - 3.889) < 1e-3 and f["c_moe"] < 0.33


# ---------------------------------------------------------------- sampler / recorder / readout ---------------------------------------------------------------------------------------
def _fake_ids(U=5, n=200, L=2, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 256, size=(U, n, L, 8)).astype(np.int16)
    return ids, np.full(U, n)


def test_sample_rows_is_compact_order_and_consecutive():
    ids = np.zeros((4, 300, 1, 8), np.int16)
    for u in range(4):
        for t in range(300):
            ids[u, t, 0, :] = u * 1000 + t  # marker = user, position
    rng = np.random.default_rng(1)
    r = km.sample_rows(ids, np.full(4, 300), rng, 4, 8, False, [0, 1, 2, 3])  # [1, 32, 8]
    users = {int(r[0, u, 0]) // 1000 for u in range(4)}
    assert users == {0, 1, 2, 3}
    for u in range(4):
        p0 = int(r[0, u, 0]) % 1000
        assert [int(r[0, j * 4 + u, 0]) for j in range(8)] == [
            (int(r[0, u, 0]) // 1000) * 1000 + p0 + j for j in range(8)
        ]


def test_remap_keeps_the_busiest_chips_active_set_on_the_local_range():
    ids, n = _fake_ids()
    rng = np.random.default_rng(2)
    rows = km.sample_rows(ids, n, rng, 4, 8, False, [0, 1, 2, 3, 4])[0]
    a = km.active_per_chip(rows)
    b = int(np.argmax(a))
    idx = torch.from_numpy(bw.pad_with_row0(bw.remap_to_chip(rows, b, 64)))
    assert es.active_local(idx, es.ep4(1)) == int(a[b])  # chip 1's local range [64, 128)
    p = bw.pad_with_row0(rows[:20])
    assert p.shape == (32, 8) and (p[20:] == rows[0]).all()


def test_readout_recovers_the_model_and_the_gates():
    import json
    import os
    import tempfile

    def recs(a_by_w, a2=13.0):
        out = []
        for w, a in a_by_w.items():
            for s in range(3):
                out.append(dict(ev="wide_op", src="proxy", W=w, T=4 * w, A=a, us=km.op_us(a)))
        out += [dict(ev="wide_op", src="proxy", W=2, T=8, A=a2, us=km.op_us(a2)) for _ in range(3)]
        return out

    def verdict(a_by_w):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            f.write("\n".join(json.dumps(r) for r in recs(a_by_w)))
        try:
            return km.readout(f.name)
        finally:
            os.unlink(f.name)

    ok = verdict({5: 20.0, 6: 22.0, 8: 25.0})
    assert ok["verdict"] == "PASS" and abs(ok["c_moe"]["proxy"][8] - km.c_moe(25.0, 8, a_base=13.0)) < 2e-3
    assert verdict({5: 30.0, 6: 33.0, 8: 38.0})["verdict"] == "CONDITIONAL"  # c_moe(W=5) = 1.0 ... 1.3
    assert verdict({5: 41.0, 6: 41.0, 8: 41.0})["verdict"] == "STOP"  # W = 5: > 1.4
    assert km.readout.__doc__


def test_expert_log_roundtrip_and_report(tmp_path):
    class Log:  # the ``mtp_v2.ExpertLog`` surface: .rows = [(layer, ids [rows, 8])]
        rows = []

    rng = np.random.default_rng(4)
    for rnd in range(5):
        for layer in (3, 7, 11):
            Log.rows.append((layer, rng.integers(0, 256, size=(32, 8))))
    p = str(tmp_path / "r.npz")
    info = km.dump_expert_log(Log, p, B=4, W=8)
    assert info["rounds"] == 5 and info["layers"] == 3
    rep = km.rounds_log_report(p)
    assert rep["B"] == 4 and rep["W"] == 8 and rep["rounds"] == 5 and len(rep["A_busiest_per_layer"]) == 3
    assert 35 < rep["A_busiest_mean"] < 50  # random ids at 32 rows ~ uniform: 41
    # the bench can replay it
    cases = list(bw.sample_cases(p, 4, [8], 1, 0))
    assert len(cases) == 15 and cases[0][3].shape == (32, 8)
