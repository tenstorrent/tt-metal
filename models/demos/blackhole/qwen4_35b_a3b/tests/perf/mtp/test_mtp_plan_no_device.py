# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the b6 scripts: index alignment of the acceptance statistics and cost-model invariants.

env -u TT_VISIBLE_DEVICES python -m pytest --noconftest -q test_mtp_plan_no_device.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import mtp_acc_stats as st  # noqa: E402
import mtp_cost_model as cm  # noqa: E402


def test_hit_and_fed_alignment():
    U, S = 2, 20
    tok = torch.randint(0, 50, (U, S))
    main = torch.randint(0, 50, (U, S, 5))
    mtp = torch.randint(0, 50, (U, S - 1, 5))
    i = 10  # slot i drafts for x[i+2]; the verifier is the main top-1 at position i+1; the fed token is x[i+1]
    mtp[:, i, 0] = main[:, i + 1, 0]
    main[:, i, 0] = tok[:, i + 1]
    u = st.per_user(dict(tokens=tok, main_ids=main, mtp_ids_stream=mtp))
    col = i - st.FIRST
    assert u["hit"][:, col].all() and u["fed"][:, col].all()
    mtp[:, i, 0] = (main[:, i + 1, 0] + 1) % 50
    assert not st.per_user(dict(tokens=tok, main_ids=main, mtp_ids_stream=mtp))["hit"][:, col].any()


def test_cost_model_orders_and_anchor():
    plain = cm.ANCHOR + cm.N_AR * cm.AR + cm.HOST
    assert abs(1e6 / plain - 57.0) < 0.2  # the brief's ~57 tok/s/u
    s = {o: cm.step(16, 2, o) for o in ("naive", "serial", "wy")}
    assert s["naive"] > s["serial"] > s["wy"]
    assert cm.step(32, 2, "serial") > cm.step(16, 2, "serial")  # 64 rows cost more than 32
    assert abs(cm.gdn_delta(16, 1, None) + cm.GDN_ITEM) < 1e-6  # fewer lanes -> one item less on the critical core


def test_batch_model_anchor_and_ordering():
    import mtp_batch_model as bm

    assert abs(bm.step(32, 1) - 17.53e3) < 30  # plain B=32 = anchor + 80 AR + host
    plain = [bm.step(b, 1) for b in (4, 8, 16, 32)]
    assert plain == sorted(plain)  # smaller B is never slower
    for b in (4, 8, 16, 32):
        assert bm.step(b, 2, "wy") < bm.step(b, 2, "serial") < bm.step(b, 2, "naive")
        assert bm.step(b, 2, "serial", "dup", tuple(bm.LEVERS)) < bm.step(b, 2, "serial")
    assert 8.2e3 < 1.726e6 / 200 < 8.8e3  # 200 tok/s/u at k=1, alpha 0.726 needs ~8.6 ms


def test_tree_shapes_and_deep_model():
    import mtp_deep_model as dm
    import mtp_deep_stats as ds

    ds.NBOOT = 5
    assert ds.nodes([4, 2, 1, 1]) == 28 and ds.nodes([2, 2, 2]) == 14
    rk = torch.randint(1, 7, (4, 10, 7))
    t = ds.tree_stats(rk, torch.ones(4, 10, 7, dtype=torch.bool))
    assert t["[4]"]["E"] >= t["[2]"]["E"] >= t["chain1"]["E"] and t["[2,2]"]["E"] >= t["[2]"]["E"]
    assert dm.shape_info("", [4, 2, 1, 1])["N"] == 28 and dm.shape_info("", (2, 4))["P"] == 2
    # a deeper chain always costs more step time at the same B (serial GDN rows + one more draft pass)
    assert dm.step(4, [1] * 3)[0] > dm.step(4, [1] * 2)[0] > dm.step(4, [1])[0]
