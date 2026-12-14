# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the DSV41_SPEC2_DUMP host side (tt/spec2_dump.py) and the offline evaluator (tools/spec2_dump_eval.py) on a simulated served loop:
argmax drafts, the served match rule over the top-32 law, k alternating 3 / 5, records flushed in several chunks."""

import torch

from models.demos.blackhole.deepseek_v41_flash.tools import spec2_dump_eval as ev
from models.demos.blackhole.deepseek_v41_flash.tt import spec2_dump
from models.demos.blackhole.deepseek_v41_flash.tt import spec2_verify as sv


def test_merge_column_topk():
    g = torch.Generator().manual_seed(0)
    cols, shard, R, K = 8, 505, 12, 32
    full = torch.randn(R, cols * shard, generator=g)
    cv, ci = [], []
    for c in range(cols):
        t = torch.topk(full[:, c * shard : (c + 1) * shard], K, dim=1)
        cv.append(t.values.to(torch.bfloat16).reshape(1, 1, R, K))
        ci.append(t.indices.to(torch.int16).reshape(1, 1, R, K))
    v, i = spec2_dump.merge_column_topk(cv, ci, shard, K)
    ref = torch.topk(full.to(torch.bfloat16).float(), K, dim=1)
    assert torch.equal(v, ref.values)
    assert torch.equal(torch.gather(full.to(torch.bfloat16).float(), 1, i), v)  # ids point at the merged values


def _simulate(path, rounds=300, B=4, V=1600, seed=3):
    g = torch.Generator().manual_seed(seed)
    st = spec2_dump.Spec2Dump(str(path))
    st.every = 64
    temp, top_p = 1.0, 0.95

    def logits(scale):
        return torch.randn(B, V, generator=g) * scale

    def draft_pass():
        lg = [logits(3.0) for _ in range(5)]
        dv, di = zip(*[torch.topk(x, 32, dim=1) for x in lg])
        d = torch.stack([x.argmax(1) for x in lg], dim=1)
        st.add_draft(d, torch.stack(dv, 1), torch.stack(di, 1))
        return d, lg

    d, dlg = draft_pass()
    t = torch.zeros(B, dtype=torch.long)
    for r in range(rounds):
        k = 3 if r % 2 == 0 else 5
        n = k + 1
        X = torch.cat([t.view(B, 1), d[:, :k]], dim=1)
        # target rows: the drafter's logits plus noise (so drafts are often right); row k gets a fresh law
        tl = [dlg[j] + torch.randn(B, V, generator=g) * 1.5 for j in range(k)] + [logits(3.0)]
        tv, ti = zip(*[torch.topk(x, 32, dim=1) for x in tl])
        tv, ti = torch.stack(tv, 1), torch.stack(ti, 1)
        a = torch.zeros(B, n, dtype=torch.long)
        for j in range(n):
            law = sv.shared_sampler_law(tv[:, j].double(), temp, top_p)
            a[:, j] = torch.gather(
                ti[:, j], 1, sv.sample_cat(law, torch.rand(B, generator=g, dtype=torch.float64)).unsqueeze(1)
            ).squeeze(1)
        m = sv._lead(a[:, :k] == X[:, 1:])
        cfg = dict(temperature=[temp] * B, top_k=[0] * B, top_p=[top_p] * B)
        st.add_verify(X, torch.full((B,), 100 + r), -1, a, m, cfg, tv, ti)
        t = torch.gather(a, 1, m.view(B, 1)).squeeze(1)
        d, dlg = draft_pass()
    st.flush()
    return st


def test_dump_eval_pipeline(tmp_path):
    _simulate(tmp_path)
    assert len(list(tmp_path.glob("spec2_*.pt"))) >= 4
    torch.set_default_dtype(torch.float64)
    res = ev.evaluate(str(tmp_path), mc=64)
    assert res["rows_seen"] == res["rows_used"] == 300 * 4
    for j, s in res["pos"].items():
        nr = s["reached"]
        if nr < 200:
            continue
        pm, acc = s["pm_r"] / nr, s["acc_r"] / nr
        se = (acc * (1 - acc) / nr) ** 0.5
        assert abs(pm - acc) < 4 * se + 1e-3, f"pos {j}: law-implied {pm:.4f} vs realized {acc:.4f} (se {se:.4f})"
    for k, s in res["per_k"].items():
        assert s["block"] >= s["token"] - 0.02 * s["rows"]
    print(ev.report(res))
