# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of DSV41_LAZY_DRAFT: the lazy proposal + block fill + plugin walk (verified drafts, valid count trimmed to the verified width) commit exactly what the eager path commits."""

import importlib.util
import os
import sys

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import lazy_draft as LZ


def _plugin_spec_decode():
    # spec_decode.py imports only the stdlib: load the file alone so the plugin package (vllm) is not imported
    cands = [os.environ.get("DSV41_PLUGIN_SPEC_DECODE", "")]
    found = importlib.util.find_spec("vllm_tt_plugin")  # the installed plugin (the image's)
    if found is not None and found.submodule_search_locations:
        cands += [os.path.join(d, "spec_decode.py") for d in found.submodule_search_locations]
    cands.append("/mnt/tt-data/ssinghal/wt/ds_dsP_plugin/vllm_tt_plugin/spec_decode.py")  # dev checkout
    for c in cands:
        if c and os.path.isfile(c):
            return c
    pytest.skip("vllm_tt_plugin spec_decode.py not found (install the plugin or set DSV41_PLUGIN_SPEC_DECODE)")


def _accept():
    spec = importlib.util.spec_from_file_location("dsp_spec_decode", _plugin_spec_decode())
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dsp_spec_decode"] = mod
    spec.loader.exec_module(mod)
    return mod.accept_greedy_drafts


def test_placeholder_offer():
    ids, nv = LZ.placeholder_offer(8, 5, [(1, 3), (4, 0)], 5)
    assert ids.shape == (8, 5) and int(ids.abs().sum()) == 0
    assert nv.tolist() == [0, 5, 0, 0, 5, 0, 0, 0]
    _, nv = LZ.placeholder_offer(8, 3, [(2, 1)], 5)
    assert nv.tolist() == [0, 0, 3, 0, 0, 0, 0, 0]


def test_effective_nv():
    assert LZ.effective_nv([0, 5, 2, 5], 3) == [0, 3, 2, 3]


def test_lazy_walk_equals_eager_walk():
    accept = _accept()
    g = torch.Generator().manual_seed(0)
    for trial in range(300):
        W, K = 8, 5
        kk = [3, 5][trial % 2]
        n = kk + 1
        real = torch.randint(1, 1000, (W, K), generator=g).to(torch.int32)  # drafts of the drafter
        sched_nv = torch.where(torch.rand(W, generator=g) < 0.8, torch.full((W,), K), torch.zeros(W, dtype=torch.long))
        room = torch.randint(0, K + 1, (W,), generator=g)
        sched_nv = torch.minimum(sched_nv, room).to(torch.int32)  # context room trims the offer
        live = [i for i in range(W) if trial % 7 != 0 or i < 6]
        # the model's answers: each row agrees with its drafts for a random prefix
        ans = torch.randint(1, 1000, (W, n), generator=g)
        for i in range(W):
            m = int(torch.randint(0, n, (1,), generator=g))
            ans[i, :m] = real[i, :m].long()
        # eager: the plugin holds the real ids, nv = min(sched, kk)
        nv_e = torch.clamp(sched_nv, max=kk)
        eager = accept(ans.to(torch.int32), real[:, :kk], nv_e)
        # lazy: placeholders at the plugin, the adapter fills the block and returns verified drafts
        X = torch.zeros(W, n, dtype=torch.long)
        rows = [(i, i, 0, i) for i in live]
        nv_eff = LZ.effective_nv(sched_nv.tolist(), kk)
        LZ.fill_block(X, rows, real, nv_eff, n)
        ver = LZ.verified_block(X, rows, W, n)
        ids = LZ.attach_verified(ans.to(torch.int32), ver)
        lazy_nv = sched_nv.clamp(max=kk)
        got = accept(ids, ids.verified_drafts, lazy_nv)
        for i in live:  # (a non-live row carries no request; compare live rows)
            nv = int(nv_e[i])
            assert int(got[1][i]) == int(eager[1][i]), (trial, i)
            assert torch.equal(got[0][i], eager[0][i]), (trial, i)
