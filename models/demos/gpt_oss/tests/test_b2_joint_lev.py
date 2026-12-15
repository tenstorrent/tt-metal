# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_B2_JOINT with DFLASH_SAMPLE_LEV (dflash/argmax.py joint=True; kernels/argmax_merge.cpp ARGMAX_JOINT2 in the
LEV_DRAFT merge, ACCEPT_JOINT in the two-user SAMPLE verify) on a 1 x 4 mesh, synthetic LM-head lists:
1. the joint drafter merge (one 8-row pass: user u's block = rows 4 u .. 4 u + 3) == a host reference (user u's
   params, positions and rows), rows 0 and 4 = the users' last tokens;
2. its stash records == those of the two per-user 4-row merges (out_rows 4, out_off 4 u) on the same rows;
3. the two-user verify with the 4 joint tensors (17 accept tensors) == without them (13): same result, positions and
   per-user drafter inputs; the joint tensors = both users' next 4-row blocks.

    pytest models/demos/gpt_oss/tests/test_b2_joint_lev.py -s
"""

import pytest
import torch

import ttnn
from models.demos.gpt_oss.tt.dflash.argmax import LEV_DRAFT_SALT, ArgmaxGather, lev_qinv
from models.demos.gpt_oss.tests.test_b1_lev import (
    LEVN,
    MASK,
    NLD,
    NLV,
    ROWS,
    VD,
    _dev,
    _lists,
    _logits,
    _per_dev,
    _topn,
)
from models.demos.gpt_oss.tests.test_lane_sample import _draw, mesh  # noqa: F401 (the fixture)

UW = 512  # LEV_USER_BYTES / 4
REC = 4 + 3 * 68  # a 4-row user's stash record: header + 3 draft rows


def _w(mesh, t, v, dt):
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(v, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), t
    )


def _read(t):
    v = [ttnn.to_torch(d).reshape(-1).long().tolist() for d in ttnn.get_device_tensors(t)]
    assert all(x == v[0] for x in v[1:]), "devices disagree"
    return [x & 0xFFFFFFFF for x in v[0]]


def _drafter_inputs(mesh):
    return (_dev(mesh, torch.full((1, 32), MASK, dtype=torch.int32), ttnn.uint32),
            _dev(mesh, torch.full((32,), -1, dtype=torch.int32), ttnn.int32))  # fmt: skip


def _user_tensors(mesh):
    return [_dev(mesh, torch.full((1, 32), MASK, dtype=torch.int32), ttnn.uint32),
            _dev(mesh, torch.full((32,), -1, dtype=torch.int32), ttnn.int32),
            _dev(mesh, torch.zeros(1, 32, dtype=torch.int32), ttnn.uint32),
            _dev(mesh, torch.full((32,), -1, dtype=torch.int32), ttnn.int32),
            _dev(mesh, torch.full((32,), -1, dtype=torch.int32), ttnn.int32),
            _dev(mesh, torch.zeros(1, 32, dtype=torch.int32), ttnn.uint32)]  # fmt: skip


@pytest.mark.parametrize("samps", [((91, 1.0, 32, 1.0), (17, 1.0, 32, 1.0)), ((7, 0.7, 20, 0.95), (5, 1.0, 32, 0.9)),
                                   ((3, 0.0, 1, 1.0), (11, 1.0, 32, 1.0))])  # fmt: skip
def test_b2_joint_lev(mesh, samps):
    g = torch.Generator().manual_seed(17 + samps[0][0])
    base = torch.randn(ROWS, 4 * VD, generator=g) * 1.5
    base[:, :1500] += 5.0
    base[:, VD : VD + 1500] += 5.0
    xd, xv = _logits(g, base, 0.7), _logits(g, base, 0.7)
    dg = ArgmaxGather(mesh, ROWS, NLD, VD, kind=0, lev=True, lev_n=LEVN)
    vg = ArgmaxGather(mesh, ROWS, NLV, VD, kind=1, sample=True, lev=True)
    words = ArgmaxGather.param_words(list(samps))
    _w(mesh, vg.params, torch.tensor(words, dtype=torch.int32).reshape(1, 1, 1, 8), ttnn.uint32)
    hd, cd = _lists(xd, NLD)
    hv, _ = _lists(xv, NLV)
    ld, lv = _per_dev(mesh, hd), _per_dev(mesh, hv)
    starts, lasts = [2000 + samps[0][0], 3000 + samps[1][0]], [7, 9]
    tokens = _dev(mesh, torch.zeros(1, ROWS, dtype=torch.int32), ttnn.uint32, ttnn.L1_MEMORY_CONFIG)
    stash_zero = torch.zeros(1, 2 * UW, dtype=torch.int32)

    # joint drafter inputs
    jt_toks, jt_pos = _drafter_inputs(mesh)
    _w(mesh, jt_toks, torch.tensor([[lasts[r // 4] if r % 4 == 0 and r < 8 else MASK for r in range(32)]], dtype=torch.int32),
       ttnn.uint32)  # fmt: skip
    _w(
        mesh,
        jt_pos,
        torch.tensor([starts[r // 4] + r % 4 if r < 8 else -1 for r in range(32)], dtype=torch.int32),
        ttnn.int32,
    )

    # 1. joint drafts vs host
    _w(mesh, dg.stash, stash_zero, ttnn.uint32)
    dg(ld, jt_toks, tokens, lev=(vg.params, jt_pos), joint=True)
    blk = _read(tokens)
    exp = [lasts[0]] + [None] * 3 + [lasts[1]] + [None] * 3
    for u in range(2):
        w4 = words[4 * u : 4 * u + 4]
        for j in range(1, 4):
            r = 4 * u + j
            c = sum((_topn(cd[r][d], LEVN) for d in range(4)), [])
            exp[r] = _draw([k for k, _ in c], [i for _, i in c], w4[0] ^ LEV_DRAFT_SALT, lev_qinv(w4[1]), w4[2], w4[3],
                           starts[u] + j)  # fmt: skip
    print(f"samps {samps}: joint block {blk} expected {exp}")
    assert blk == exp
    st_joint = _read(dg.stash)

    # 2. the per-user merges on the same rows (user u's rows moved to 0 .. 3) -> the same stash records
    _w(mesh, dg.stash, stash_zero, ttnn.uint32)
    tok_u = _dev(mesh, torch.zeros(1, ROWS, dtype=torch.int32), ttnn.uint32, ttnn.L1_MEMORY_CONFIG)
    for u in range(2):
        xu = torch.cat([xd[4 * u : 4 * u + 4], xd[4 * u : 4 * u + 4]], dim=0)
        hu, _ = _lists(xu, NLD)
        lu = _per_dev(mesh, hu)
        t_toks, t_pos = _drafter_inputs(mesh)
        _w(mesh, t_toks, torch.tensor([[lasts[u]] + [MASK] * 31], dtype=torch.int32), ttnn.uint32)
        _w(mesh, t_pos, torch.tensor([starts[u] + i for i in range(8)] + [-1] * 24, dtype=torch.int32), ttnn.int32)
        dg(lu, t_toks, tok_u, out_rows=4, out_off=4 * u, lev=(vg.params, t_pos))
    blk_u = _read(tok_u)
    st_users = _read(dg.stash)
    print(f"per-user block {blk_u}")
    assert blk_u == blk
    for u in range(2):
        a, b = st_joint[u * UW : u * UW + REC], st_users[u * UW : u * UW + REC]
        assert a[:4] == b[:4], (u, a[:4], b[:4])
        for j in range(3):  # per draft row: [keep, total, draft, 0], ids[:keep], weights[:keep] (the rest is unused)
            ra, rb = a[4 + 68 * j : 4 + 68 * (j + 1)], b[4 + 68 * j : 4 + 68 * (j + 1)]
            keep = ra[0]
            assert (
                ra[:4] == rb[:4] and ra[4 : 4 + keep] == rb[4 : 4 + keep] and ra[36 : 36 + keep] == rb[36 : 36 + keep]
            ), f"user {u} row {j + 1}: joint {ra[:8]} per-user {rb[:8]}"

    # 3. the two-user verify: 17 accept tensors (+ the joint drafter inputs) == 13
    vpos = _dev(mesh, torch.zeros(ROWS, dtype=torch.int32), ttnn.int32)
    result = _dev(mesh, torch.zeros(1, 2 * ROWS, dtype=torch.int32), ttnn.uint32, ttnn.L1_MEMORY_CONFIG)
    users = [_user_tensors(mesh), _user_tensors(mesh)]
    joint4 = [_dev(mesh, torch.full((1, 32), MASK, dtype=torch.int32), ttnn.uint32),
              _dev(mesh, torch.full((32,), -1, dtype=torch.int32), ttnn.int32),
              _dev(mesh, torch.zeros(1, 32, dtype=torch.int32), ttnn.uint32),
              _dev(mesh, torch.full((32,), -1, dtype=torch.int32), ttnn.int32)]  # fmt: skip
    outs = []
    for n in (13, 17):
        _w(mesh, vpos, torch.tensor([starts[r // 4] + r % 4 for r in range(ROWS)], dtype=torch.int32), ttnn.int32)
        dg(ld, jt_toks, tokens, lev=(vg.params, jt_pos), joint=True)  # (a fresh stash, the same drafts)
        ts = [vpos] + users[0] + users[1] + (joint4 if n == 17 else [])
        vg(lv, tokens, result, accept=(MASK, ts, 8))
        outs.append((_read(result), _read(vpos), [_read(t) for t in users[0] + users[1]]))
    print(f"verify 13: {outs[0][0][ROWS:]} vpos {outs[0][1]} | 17: {outs[1][0][ROWS:]} vpos {outs[1][1]}")
    assert outs[0] == outs[1]
    jk, jp, jr, jb = (_read(t) for t in joint4)
    u_tk = [_read(users[u][0]) for u in range(2)]
    u_tp = [_read(users[u][1]) for u in range(2)]
    for i in range(32):
        if i < 8:
            u, j = i // 4, i % 4
            s2 = u_tp[u][0] if u_tp[u][0] < 0x80000000 else u_tp[u][0] - (1 << 32)
            assert jk[i] == (u_tk[u][0] if j == 0 else MASK), (i, jk[i])
            assert (
                jp[i] == (s2 + j) & 0xFFFFFFFF and jr[i] == (s2 + j) & 0xFFFFFFFF and jb[i] == (s2 + 3) & 0xFFFFFFFF
            ), i
        else:
            assert jk[i] == MASK and jp[i] == 0xFFFFFFFF and jr[i] == 0 and jb[i] == 0xFFFFFFFF, i
    print(f"joint inputs t_toks {jk[:8]} t_pos {jp[:8]} t_bound {jb[:8]}")
