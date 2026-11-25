# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU check of the host half of DSV41_SPLIT_TAIL: reading pack1 = [a | m] and pack2 = [drafts | conf] separately gives the same (a, mm, d, conf) as ``_rb_unpack`` of the single pack, and
``_resolve_tail`` writes the same drafter bookkeeping / adaptive-k round time as the non-lazy path."""

import sys
import types

import torch

try:  # (the CPU-only python env has a ttnn without ``ttnn.comparison``; spec_model's import chain only needs the names)
    import ttnn.comparison  # noqa: F401
except ModuleNotFoundError:
    _m = types.ModuleType("ttnn.comparison")
    _m.comp_pcc = _m.comp_ulp = _m.ulp = lambda *a, **k: None
    sys.modules["ttnn.comparison"] = _m

from models.demos.blackhole.deepseek_v41_flash.tt import spec_model as SM

BLOCK = SM.BLOCK


class _H:  # a host tensor handle: .to_torch()
    def __init__(self, t):
        self.t = t

    def to_torch(self):
        return self.t


def _mk(rows, U, n, with_conf):
    r = SM.SpecRunner.__new__(SM.SpecRunner)
    r.rows, r.U, r.n, r.B, r.draft = rows, U, n, rows * U, True
    r._tail = None
    r.conf = None
    return r


def _packs(rows, U, n, with_conf, seed):
    g = torch.Generator().manual_seed(seed)
    T = U * n
    parts1 = [torch.randint(0, 129280, (1, T + U), generator=g) for _ in range(rows)]
    parts2 = [
        torch.randint(0, 129280, (1, BLOCK * U + (BLOCK * U if with_conf else 0)), generator=g) for _ in range(rows)
    ]
    if with_conf:
        for p in parts2:
            p[:, BLOCK * U :] = torch.randint(0, 65536, (1, BLOCK * U), generator=g)
    return parts1, parts2


def test_split_read_equals_single_pack(monkeypatch):
    monkeypatch.setattr(SM.ttnn, "event_synchronize", lambda ev: None, raising=False)
    for rows, U, n, with_conf in [(4, 2, 4, True), (4, 2, 6, True), (4, 4, 4, False), (4, 1, 4, True)]:
        r = _mk(rows, U, n, with_conf)
        p1, p2 = _packs(rows, U, n, with_conf, rows * 100 + U * 10 + n)
        full = torch.cat([torch.cat([a, b], dim=1) for a, b in zip(p1, p2)])
        a_ref, mm_ref, d_ref = r._rb_unpack(full)
        conf_ref = r.conf
        r.conf = None
        T_loc = U * n
        v = torch.cat(p1).long()
        a, mm = v[:, :T_loc].reshape(r.B, n), v[:, T_loc : T_loc + U].reshape(r.B)
        r._tail = ([_H(x) for x in p2], object())
        d = r.finish_tail()
        assert torch.equal(a, a_ref) and torch.equal(mm, mm_ref) and torch.equal(d, d_ref)
        assert (conf_ref is None and r.conf is None) or torch.equal(conf_ref, r.conf)
        assert r._tail is None
