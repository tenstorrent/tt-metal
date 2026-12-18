# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The sampled batch-1 / two-user verify keeps each device's exact top 32 per row (dflash/verify.py SAMPLE_K), on a
1 x 4 mesh:
1. the LM head stage (LinearStream out_mode 6 over the round-robin BF8 head, LM_TOPK 32 + LM_RR_C, then LMRescore
   select) == the host's exact top 32 per device and row (key desc, ties to the lower column), on logits whose BFP4
   prescreen ranks a different top 32 (exact small-integer arithmetic: x in {-1, 0, 1}, weights m / 32);
2. the merge (ArgmaxGather sample, 32 candidates per device) draws == the host sampler over the row's full logits,
   with every row's global top 40 on one vocabulary shard and near-flat logits (a 12-per-device merge misses most of
   them), over many positions.

    pytest models/demos/gpt_oss/tests/test_b1_sample_k32.py -s
"""

import pytest
import torch

import ttnn
import models.demos.gpt_oss.tests.test_b1_lev as tb
from models.demos.gpt_oss.tests.test_lane_sample import _bf16_key, _draw, mesh  # noqa: F401 (the fixture)
from models.demos.gpt_oss.tt.dflash.lm_head import MASK
from models.demos.gpt_oss.tt.dflash.lm_rescore import LMRescore
from models.demos.gpt_oss.tt.fused_decode.stream import LinearStream, as_stream_tensor, stream_linear_layout

VD = tb.VD
K32 = 32


def _topn(keys, n):
    """keys: [N] int order keys -> the top n (key, column) by (key desc, column asc)."""
    order = sorted(range(len(keys)), key=lambda i: (-keys[i], i))[:n]
    return [(keys[i], i) for i in order]


@pytest.mark.parametrize("M", [4, 8])
def test_lm_stage_exact_top32(mesh, M):
    kx = 8  # hidden 256
    hidden = kx * 32
    banks = mesh.dram_grid_size().x
    readers = 2
    n_tiles = -(-(VD // 32) // (banks * readers)) * banks * readers
    n = n_tiles * 32
    C = n_tiles // banks
    order = [i * banks + b for b in range(banks) for i in range(C)]
    g = torch.Generator().manual_seed(11 + M)
    layouts, exact, pre = [], [], []
    x = torch.zeros(M, hidden)
    for r in range(M):
        idx = torch.randperm(hidden, generator=g)[:8]
        x[r, idx] = torch.randint(0, 2, (8,), generator=g).float() * 2 - 1
    for d in range(4):
        w = torch.randint(-31, 32, (hidden, VD), generator=g).float() / 32  # (BF8 exact, BFP4 rounds them)
        wd = torch.zeros(hidden, n)
        wd[:, :VD] = w
        bias = torch.zeros(n)
        bias[VD:] = MASK
        layouts.append(stream_linear_layout(wd, bias, banks, order))
        lg = (x.double() @ w.double()).float()  # exact: k / 32, |k| <= 248 (BF16 exact)
        assert torch.equal(lg.bfloat16().float(), lg)
        exact.append([[_bf16_key(v) for v in lg[r].tolist()] for r in range(M)])
        # a BFP4 prescreen's logits (BFP4 weights as stored by ttnn, tile layout)
        w4 = ttnn.to_torch(ttnn.from_torch(w, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).float()
        p4 = (x.double() @ w4.double()).float()
        pre.append([[_bf16_key(v) for v in p4.bfloat16().float()[r].tolist()] for r in range(M)])
    w8 = as_stream_tensor(mesh, layouts, layouts[0].shape[0], ttnn.bfloat8_b, None)
    # x: [M, 32, hidden] tiles, row 0 of user r's tiles (x_pages = kx)
    xt = torch.zeros(M, 32, hidden)
    xt[:, 0, :] = x
    x_tt = ttnn.from_torch(xt.unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    lm = LinearStream(mesh, kx, n, ttnn.bfloat8_b, readers=readers, x_pages=kx, out_mode=6, prefetch_cols=4, rows=M,
                      out_page_bytes=8 * K32)  # fmt: skip
    n1 = len(lm.assignments)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    lists1 = ttnn.from_torch(torch.zeros(n1 * M, K32 * 2, dtype=torch.int32), dtype=ttnn.uint32,
                             layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
                             mesh_mapper=rep)  # fmt: skip
    lists2 = ttnn.from_torch(torch.zeros(1, K32 * M * 2, dtype=torch.int32), dtype=ttnn.uint32,
                             layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
                             mesh_mapper=rep)  # fmt: skip
    lm(x_tt, w8, lists1, extra_defines=[("LM_TOPK", str(K32)), ("LM_RR_C", str(C)), ("LM_RR_B", str(banks))])
    LMRescore(mesh, M, K32, n1, hidden, select=True)(lists1, None, None, lists2)
    got = [ttnn.to_torch(t).reshape(-1).long().tolist() for t in ttnn.get_device_tensors(lists2)]
    n_disagree = 0
    for d in range(4):
        for r in range(M):
            dev = []
            for k in range(K32):
                key = got[d][2 * (M * k + r)] & 0xFFFFFFFF
                key = key - (1 << 32) if key & 0x80000000 else key
                dev.append((key, got[d][2 * (M * k + r) + 1]))
            ref = _topn(exact[d][r], K32)
            ties = sum(1 for v in exact[d][r] if v == ref[-1][0])
            pset = {c for _, c in _topn(pre[d][r], K32)}
            n_disagree += pset != {c for _, c in ref}
            assert dev == ref, f"device {d} row {r}: {dev[:4]}.. vs exact {ref[:4]}.. (32nd key ties {ties})"
    print(f"M {M}: exact top 32 on every (device, row); a BFP4 top-32 prescreen differs on {n_disagree}/{4 * M}")
    assert n_disagree > 0, "not adversarial: the BFP4 prescreen ranked the same top 32 everywhere"


def _lists_exact(x, n):
    """Each device's lists: its top n per row by (value desc, column asc) (as LMRescore select writes them; torch.topk
    breaks ties arbitrarily) -> per-device host data in ArgmaxGather's [n, rows, 2] layout."""
    host = []
    for g in range(4):
        sl = x[:, g * VD : (g + 1) * VD]
        i = torch.sort(-sl, dim=1, stable=True).indices[:, :n]
        lst = torch.zeros(n, x.shape[0], 2, dtype=torch.int64)
        for r in range(x.shape[0]):
            for c in range(n):
                lst[c, r, 0] = _bf16_key(float(sl[r, i[r, c]]))
                lst[c, r, 1] = int(i[r, c])
        host.append(lst.reshape(1, -1).int())
    return host


def _row_ref(x, r, samp_words, pos):
    """The host sampler over row r's full logits (its global top 64 by key desc, id asc: the draw keeps <= 32)."""
    v, i = torch.topk(x[r], 256)
    cand = sorted(((_bf16_key(float(a)), int(b)) for a, b in zip(v, i)), key=lambda t: (-t[0], t[1]))[:64]
    w = samp_words
    return _draw([k for k, _ in cand], [c for _, c in cand], w[0], w[1], w[2], w[3], pos)


@pytest.mark.parametrize("samp", [(91, 1.0, 32, 1.0), (7, 0.7, 20, 0.95), (5, 1.0, 13, 1.0), (3, 0.0, 1, 1.0)])
def test_b1_merge_one_shard_top32(mesh, samp, monkeypatch):
    monkeypatch.setattr(tb, "NLV", K32)
    R = tb.ROWS
    g = torch.Generator().manual_seed(29 + samp[0])
    x = torch.randn(R, 4 * VD, generator=g)
    for r in range(R):
        sh = r % 4  # row r's global top 40 all on shard sh, near flat
        cols = sh * VD + torch.randperm(VD, generator=g)[:40]
        x[r, cols] = 12.0 + 0.25 * torch.randn(40, generator=g)  # (BF16: many equal keys, ties to the lower id)
    x = x.bfloat16().float()
    s = tb._Setup(mesh, x, x, samp)
    assert s.vg.n_lists == K32
    s.lv = tb._per_dev(mesh, _lists_exact(x, K32))
    w = s.words
    bad = draws = deep = 0
    for it in range(24):
        start = 2000 + 37 * it
        s.set_start(start)
        s.verify()
        got = s.read(s.result)[R:]
        for r in range(R):
            ref = _row_ref(x, r, w, start + r)
            draws += 1
            bad += got[r] != ref
            # (draws whose token ranks below 12th on its shard: a 12-per-device merge can never produce them)
            sl = x[r, (r % 4) * VD : (r % 4 + 1) * VD]
            deep += int((sl > x[r, ref]).sum()) >= 12
    print(f"samp {samp}: {draws - bad}/{draws} draws equal the host sampler; {deep} drew a token ranked > 12 on its shard")
    assert bad == 0
    if samp[2] > 12:
        assert deep > 0
