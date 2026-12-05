# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""moe_front host tests (CPU only, no device): ``env -u TT_VISIBLE_DEVICES python -m pytest --noconftest <this file>``.
The kernel header ``mf_topk8.h`` is compiled with g++ (-DMF_HOST) and driven through ctypes."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.moe_front import reference as ref

KDIR = Path(__file__).resolve().parents[1] / "ttnn" / "fused" / "moe_front" / "kernels"


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no g++")
    so = tmp_path_factory.mktemp("mf") / "mf.so"
    subprocess.run(
        [
            gxx,
            "-std=c++17",
            "-O1",
            "-shared",
            "-fPIC",
            "-DMF_HOST",
            "-Wall",
            "-Werror",
            str(KDIR / "mf_topk8_host.cpp"),
            "-o",
            str(so),
        ],
        check=True,
    )
    L = ctypes.CDLL(str(so))
    L.mf_top8_softmax_256.argtypes = [ctypes.c_void_p] * 1 + [ctypes.c_uint32] + [ctypes.c_void_p] * 2
    L.mf_top8_padded.argtypes = [ctypes.c_void_p] * 3
    L.mf_top8_tiles.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    L.mf_bf16_key.argtypes = [ctypes.c_uint32]
    L.mf_bf16_key.restype = ctypes.c_uint32
    L.mf_ratio_bf16.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    L.mf_ratio_bf16.restype = ctypes.c_uint32
    L.mf_exp_neg_q24.argtypes = [ctypes.c_uint32]
    L.mf_exp_neg_q24.restype = ctypes.c_uint32
    return L


def run_kernel(lib, logits):
    lg = logits.to(torch.bfloat16).contiguous()
    n = lg.shape[0]
    bits = lg.view(torch.int16).contiguous()
    ids = torch.zeros(n, 8, dtype=torch.int16)
    sc = torch.zeros(n, 8, dtype=torch.int16)
    lib.mf_top8_softmax_256(bits.data_ptr(), n, ids.data_ptr(), sc.data_ptr())
    return ids.to(torch.int32) & 0xFFFF, sc.view(torch.bfloat16)


def check_scores(sc, rsc):
    """scores >= 1e-4: within 1 bf16 ulp; below: absolute 1e-6 (the Q24 fixed point flushes < 2^-24; they are < 1e-4 of
    the dominant weight, far under the bf16 resolution of the weighted expert sum)."""
    big = rsc.float() >= 1e-4
    d = ulp_diff(sc, rsc)
    assert int(d[big].max()) <= 1, f"max ulp diff {int(d[big].max())}"
    assert float((sc.float() - rsc.float()).abs()[~big].max() if (~big).any() else 0.0) <= 1e-6
    return float((d[big] == 0).float().mean())


def ulp_diff(a, b):
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    return (ai - bi).abs()


def test_key_transform_orders_all_bf16(lib):
    allb = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    finite = torch.isfinite(allb.float())
    keys = torch.tensor([lib.mf_bf16_key(int(b) & 0xFFFF) for b in range(65536)])
    assert torch.equal(keys, ref.order_key(allb).to(torch.int64))
    f = allb.float()[finite]
    k = keys[finite]
    order = torch.argsort(k)
    fs = f[order]
    assert bool((fs[1:] >= fs[:-1]).all())  # key order == float order (-0 < +0 included as equal floats)
    nz = torch.tensor([lib.mf_bf16_key(0x8000), lib.mf_bf16_key(0x0000)])
    assert nz[0] < nz[1]  # -0 sorts below +0


@pytest.mark.parametrize("scale", [0.05, 1.0, 4.0, 30.0])
def test_top8_ids_exact_and_scores_within_one_ulp(lib, scale):
    g = torch.Generator().manual_seed(int(scale * 100))
    logits = (torch.randn(512, 256, generator=g) * scale).to(torch.bfloat16)
    ids, sc = run_kernel(lib, logits)
    rid, rsc = ref.router_top8(logits)
    assert torch.equal(ids, rid.to(torch.int32))
    assert check_scores(sc, rsc) > 0.97


def test_top8_ties_lower_id_first(lib):
    logits = torch.zeros(4, 256, dtype=torch.bfloat16)
    logits[0, :] = 1.0  # all tied -> ids 0..7
    logits[1, 200:220] = 3.0  # 20 tied -> 200..207
    logits[2, ::2] = 2.0
    logits[2, 255] = 2.0  # 129 tied on the boundary -> 0,2,4,...,14
    logits[3, 10] = -0.0
    logits[3, 11] = 0.0  # +0 above -0, both above the all-negative rest
    logits[3, :10] = -1.0
    logits[3, 12:] = -1.0
    ids, sc = run_kernel(lib, logits)
    rid, rsc = ref.router_top8(logits)
    assert torch.equal(ids, rid.to(torch.int32))
    assert ids[0].tolist() == list(range(8))
    assert ids[1].tolist() == list(range(200, 208))
    assert ids[2].tolist() == list(range(0, 16, 2))
    assert ids[3, :2].tolist() == [11, 10]
    check_scores(sc, rsc)
    assert torch.allclose(sc[0].float(), torch.full((8,), 0.125), atol=1e-6)  # uniform


def test_top8_extreme_logits(lib):
    logits = torch.randn(32, 256).to(torch.bfloat16)
    logits[0, 5] = 1000.0  # one dominant expert: score ~1, the rest ~0
    logits[1, :] = -3000.0
    logits[1, 77] = -2999.0
    logits[2, :8] = torch.tensor([60.0, 40.0, 20.0, 10.0, 5.0, 1.0, 0.0, -1.0])
    ids, sc = run_kernel(lib, logits)
    rid, rsc = ref.router_top8(logits)
    assert torch.equal(ids, rid.to(torch.int32))
    assert float(sc[0, 0]) == 1.0
    check_scores(sc[1:], rsc[1:])


def test_ratio_and_exp_primitives(lib):
    for d in (0, 1, 4096, 8192, 40960, 24 << 12, 1 << 20):
        want = 2**24 * torch.exp(torch.tensor(-min(d, 24 << 12) / 4096.0, dtype=torch.float64)).item()
        got = lib.mf_exp_neg_q24(d)
        assert abs(got - want) <= max(4.0, 3e-4 * want), (d, got, want)
    g = torch.Generator().manual_seed(1)
    for _ in range(2000):
        S = int(torch.randint(2**24, 2**27, (1,), generator=g))
        e = int(torch.randint(1, S + 1, (1,), generator=g))
        got = lib.mf_ratio_bf16(e, S)
        want = torch.tensor([e / S], dtype=torch.float32).to(torch.bfloat16).view(torch.int16).item() & 0xFFFF
        assert abs(got - want) <= 1, (e, S, got, want)
    assert lib.mf_ratio_bf16(0, 12345) == 0
    assert lib.mf_ratio_bf16(777, 777) == 0x3F80  # 1.0


def test_reference_matches_oracle_router():
    from models.demos.blackhole.qwen4_35b_a3b.reference import router_topk

    g = torch.Generator().manual_seed(3)
    logits = (torch.randn(32, 256, generator=g) * 3).to(torch.bfloat16)
    want, widx = router_topk(logits.float(), 8, True)
    ids, sc = ref.router_top8(logits)
    # torch.topk's tie order is unspecified (equal bf16 logits): compare the selected VALUES, and the scores by rank
    assert torch.equal(torch.gather(logits, -1, ids), torch.gather(logits, -1, widx).to(torch.bfloat16))
    assert torch.allclose(sc.float(), want.float(), atol=2e-3)


def test_stream_routing_format():
    idx = torch.tensor([[64, 65, 200, 1, 2, 3, 4, 5], [127, 64, 9, 8, 7, 6, 5, 4]])
    sc = torch.full((2, 8), 0.125).to(torch.bfloat16)
    ids, S = ref.stream_routing(64, 64, idx, sc)
    assert ids.shape == (1, 128) and ids[0, 0] == 3
    assert ids[0, 1:4].tolist() == [0, 1, 63]
    assert S.shape == (64, 2) and float(S[63, 1]) == 0.125 and float(S[63, 0]) == 0.0
    ids0, S0 = ref.stream_routing(64, 64, torch.zeros(2, 8, dtype=torch.long), sc)
    assert ids0[0, 0] == 1 and ids0[0, 1] == 0 and float(S0.abs().sum()) == 0.0


def test_padded_slot_layout_matches_contiguous(lib):
    """The token workers read 8 slots of 80 B (64 B logits + 16 B flag tail): same ids / scores as the contiguous row."""
    g = torch.Generator().manual_seed(9)
    logits = (torch.randn(16, 256, generator=g) * 2).to(torch.bfloat16)
    ids, sc = run_kernel(lib, logits)
    for t in range(16):
        pad = torch.full((8, 40), 0x7FFF, dtype=torch.int16)  # tail garbage must never be read
        pad[:, :32] = logits[t].view(torch.int16).reshape(8, 32)
        pad = pad.contiguous()
        i2 = torch.zeros(8, dtype=torch.int16)
        s2 = torch.zeros(8, dtype=torch.int16)
        lib.mf_top8_padded(pad.data_ptr(), i2.data_ptr(), s2.data_ptr())
        assert torch.equal(i2.to(torch.int32) & 0xFFFF, ids[t])
        assert torch.equal(s2, sc[t].view(torch.int16))


def test_top8_straight_from_tiles_matches_the_contiguous_rows(lib):
    """The token workers read their row out of the 8 landed logit tiles (face layout, 2064 B pages with a flag tail)."""
    g = torch.Generator().manual_seed(11)
    logits = (torch.randn(32, 256, generator=g) * 2).to(torch.bfloat16)
    logits[3, :] = 1.0  # all tied
    logits[4, 100:130] = 2.5  # ties across a tile boundary
    logits[5, :] = -2.0
    logits[5, 250] = -1.0  # a negative threshold throughout
    ids, sc = run_kernel(lib, logits)
    page = 1032  # u16 per landing page: 1024 values + the 8-u16 tail
    tiles = torch.full((8, page), 0x7FFF, dtype=torch.int16)  # tail garbage must never be read
    for n in range(8):
        t = logits[:, 32 * n : 32 * n + 32].view(torch.int16)  # [32 rows, 32 cols]
        faces = t.reshape(2, 16, 2, 16).permute(0, 2, 1, 3).reshape(-1)  # (row half, col half, row, col)
        tiles[n, :1024] = faces
    tiles = tiles.contiguous()
    for r in range(32):
        i2 = torch.zeros(8, dtype=torch.int16)
        s2 = torch.zeros(8, dtype=torch.int16)
        lib.mf_top8_tiles(tiles.data_ptr(), page // 2, r, i2.data_ptr(), s2.data_ptr())
        assert torch.equal(i2.to(torch.int32) & 0xFFFF, ids[r]), r
        assert torch.equal(s2, sc[r].view(torch.int16)), r


# ---------------------------------------------------------------- weight layouts + the kernels' indexing, emulated in torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_front as mf  # noqa: E402


def _tile(tensor, page):
    """Page `page` (32 rows) of a [pages * 32, 32] tensor: what ``noc.async_read(..., {.page_id = page})`` returns."""
    return tensor[page * 32 : (page + 1) * 32]


def emulate_front(x, router, sh_gate, sh_up, sh_sg, sh_down):
    """The dataflow of mf_worker_* / mf_red_* / mf_g_* on host, with the kernels' page indexing: router worker w reads wr page
    (2 kg + ng) * 16 + 4 j + k, shared worker w reads ws page 36 kg + (0 | 16) + 4 j + k, every worker wd page 4 c + k, and bf16
    rounding where the device packs bf16 (a worker's 4-K-tile sum is accumulated in the fp32 dest, rounded once)."""
    wr = mf.prepare_router_weights(router)
    ws, wd = mf.prepare_shared_weights(sh_gate, sh_up, sh_sg, sh_down)
    bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
    partial = torch.zeros(
        mf.NT, mf.KG, 32, 32
    )  # [reducer n][slot kg] = the page the worker of K group kg sends to reducer n
    seen = set()
    for w in range(mf.WORKERS):
        kg, ng = mf.worker_role(w)
        for j, n in enumerate(mf.NSET[ng]):
            assert (n, kg) not in seen  # every (output tile, K group) is produced by exactly one worker
            seen.add((n, kg))
            if w < 32:
                page0 = (2 * kg + ng) * mf.WR_TILES
                tile = lambda k: _tile(wr, page0 + 4 * j + k)  # noqa: E731
            else:
                page0 = kg * mf.WS_PER_KG + (0 if ng == 2 else 4 * mf.KT)
                tile = lambda k: _tile(ws, page0 + 4 * j + k)  # noqa: E731
            acc = sum(x[:, 32 * (4 * kg + k) : 32 * (4 * kg + k + 1)] @ tile(k) for k in range(mf.KT))
            partial[n, kg] = bf(acc)
    assert len(seen) == mf.NT * mf.KG
    red = bf(partial.sum(1))  # reducers: fp32 sum of the 16 partials, one bf16 rounding
    logits = torch.cat([red[n] for n in range(mf.NR)], dim=1)  # token t, experts 32 n + j
    # the reducers apply silu / sigmoid to the fp32 sum (one bf16 rounding after the activation)
    gate = [bf(torch.nn.functional.silu(partial[mf.NR + n].sum(0))) for n in range(mf.NG)]
    up = red[mf.NR + mf.NG : mf.NR + mf.NG + mf.NU]
    sg = partial[mf.NR + mf.NG + mf.NU].sum(0)
    mid = [bf(gate[n] * up[n]) for n in range(mf.NG)]
    gatev = bf(torch.sigmoid(sg))
    shared = torch.zeros(32, mf.HIDDEN)
    for c in range(mf.WORKERS):
        dn = bf(sum(mid[k] @ _tile(wd, c * mf.NDN + k) for k in range(mf.NDN)))
        shared[:, 32 * c : 32 * (c + 1)] = bf(dn * gatev[:, :1])
    return logits, shared


def test_prepared_weights_and_kernel_indexing_reproduce_the_front():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(32, 2048, generator=g).to(torch.bfloat16).float()
    r = (torch.randn(256, 2048, generator=g) * 2048**-0.5).to(torch.bfloat16).float()
    sg_, su_ = [(torch.randn(128, 2048, generator=g) * 2048**-0.5).to(torch.bfloat16).float() for _ in range(2)]
    sgate = (torch.randn(1, 2048, generator=g) * 2048**-0.5).to(torch.bfloat16).float()
    sdown = (torch.randn(2048, 128, generator=g) * 128**-0.5).to(torch.bfloat16).float()
    logits, shared = emulate_front(x, r, sg_, su_, sgate, sdown)
    want_logits = x @ r.T
    assert torch.allclose(logits, want_logits, atol=2e-2, rtol=2e-2)
    ids, _ = ref.router_top8(logits)
    wid, _ = ref.router_top8(want_logits)
    agree = float((torch.sort(ids, -1).values == torch.sort(wid, -1).values).all(-1).float().mean())
    assert agree >= 0.8, agree  # a layout bug gives ~0; bf16 partial rounding flips only near-ties
    mid = torch.nn.functional.silu(x @ sg_.T) * (x @ su_.T)
    want_shared = (mid @ sdown.T) * torch.sigmoid(x @ sgate.T)
    err = (shared - want_shared).norm() / want_shared.norm()
    assert err < 2e-2, float(err)


def test_worker_roles_cover_the_16x4_grid():
    roles = [mf.worker_role(w) for w in range(mf.WORKERS)]
    assert sorted(roles) == [(kg, ng) for kg in range(mf.KG) for ng in range(mf.NGRP)]
    assert all(ng < 2 for _kg, ng in roles[:32]) and all(
        ng >= 2 for _kg, ng in roles[32:]
    )  # token workers = router workers
    assert sorted(n for ng in range(mf.NGRP) for n in mf.NSET[ng]) == list(range(mf.NT))
    for banks in (8,):  # every weight tensor splits evenly over the DRAM banks and a worker's tiles sit in one bank
        assert (2 * mf.KG * mf.WR_TILES) % banks == 0 and (mf.KG * mf.WS_PER_KG) % banks == 0
        assert (mf.WORKERS * mf.NDN) % banks == 0
        for w in range(32):
            kg, ng = mf.worker_role(w)
            first = (2 * kg + ng) * mf.WR_TILES
            assert first // (2 * mf.KG * mf.WR_TILES // banks) == (first + mf.WR_TILES - 1) // (
                2 * mf.KG * mf.WR_TILES // banks
            )
        for w in range(32, 64):
            kg, ng = mf.worker_role(w)
            first, n = kg * mf.WS_PER_KG + (0 if ng == 2 else 16), (16 if ng == 2 else 20)
            per = mf.KG * mf.WS_PER_KG // banks
            assert first // per == (first + n - 1) // per


def test_weight_layout_shapes_and_validation():
    assert mf.prepare_router_weights(torch.zeros(256, 2048)).shape == (2 * mf.KG * mf.WR_TILES * 32, 32)
    ws, wd = mf.prepare_shared_weights(
        torch.zeros(128, 2048), torch.zeros(128, 2048), torch.zeros(1, 2048), torch.zeros(2048, 128)
    )
    assert ws.shape == (mf.KG * mf.WS_PER_KG * 32, 32) and wd.shape == (mf.WORKERS * mf.NDN * 32, 32)
    with pytest.raises(ValueError):  # allow-pytest.raises: host tests run with --noconftest (no fixtures)
        mf.prepare_router_weights(torch.zeros(255, 2048))
    with pytest.raises(ValueError):  # allow-pytest.raises: host tests run with --noconftest (no fixtures)
        mf.prepare_shared_weights(
            torch.zeros(128, 2048), torch.zeros(128, 2048), torch.zeros(2048, 1), torch.zeros(2048, 128)
        )
    with pytest.raises(ValueError):  # allow-pytest.raises: host tests run with --noconftest (no fixtures)
        mf.FrontOpts(part_chunk=7)
    with pytest.raises(ValueError):  # allow-pytest.raises: host tests run with --noconftest (no fixtures)
        mf.FrontOpts(routing_format="nope")


def _noc(grid=(11, 10)):
    return {(x, y): ((x + 1) if x <= 6 else (x + 3), y + 2) for x in range(grid[0]) for y in range(grid[1])}


def test_layout_roles_and_rectangle():
    lay = mf.Layout(_noc(), (10, 9))
    assert (
        len(lay.workers) == 64
        and len(lay.reducers) == 17
        and len(set(lay.workers + lay.reducers + [lay.gather, lay.rgather])) == 83
    )
    assert lay.rect == (1, 2, 7, 11) and len(lay.token_workers) == 32
    assert all(7 <= r[0] <= 10 and 5 <= r[1] <= 9 for r in lay.reducers) and lay.gather[0] >= 7
    assert len({r[0] for r in lay.reducers}) == 4  # P1: the partial exchange is spread over 4 NoC columns
    assert lay.drain not in lay.reducers and lay.drain != lay.gather
    assert [len(lay.groups[k]) for k in ("r", "g", "u")] == [32, 16, 16] and lay.token_workers == lay.groups["r"]
    for drain in mf.REDUCER_CELLS + [(8, 7)]:  # wherever the drain core falls in the right-hand block
        lay = mf.Layout(_noc(), drain)
        roles = lay.workers + lay.reducers + [lay.gather, lay.rgather]
        assert len(set(roles)) == 83 and drain not in roles
    broken = _noc()
    broken[(3, 5)] = (50, 50)  # a gap inside the worker block
    with pytest.raises(RuntimeError):  # allow-pytest.raises: host tests run with --noconftest (no fixtures)
        mf.Layout(broken, (10, 9))
    for bad_drain in (
        (0, 0),
        (3, 5),
        (6, 9),
    ):  # inside the worker rectangle (worker or spare core): the mcast would hit it
        with pytest.raises(RuntimeError, match="worker rectangle"):  # allow-pytest.raises: --noconftest
            mf.Layout(_noc(), bad_drain)
    with pytest.raises(RuntimeError, match="11 x 10"):  # allow-pytest.raises: host tests run with --noconftest
        mf.Layout(_noc((10, 10)), (10, 9), (10, 10))


def test_status_summary():
    opts = mf.FrontOpts()
    st = torch.zeros(mf.STATUS_PAGES, 16, dtype=torch.int64)
    for kind, pages in mf.status_pages(opts).items():
        for p in pages:
            st[p, 0], st[p, 2] = mf.STATUS_MAGIC, 7
    assert mf.summarize_status(st, opts)["ok"]
    st[mf.STATUS_TOKEN + 3, 0] = 0  # a token worker that never finished
    st[mf.STATUS_RED + 5, 1] = 2  # a reducer wait that ran out of budget
    st[mf.STATUS_RED + mf.NT, 1] = 1  # the gather core too
    r = mf.summarize_status(st, opts)
    assert not r["ok"] and r["token"]["missing"] == [mf.STATUS_TOKEN + 3]
    assert r["reducer"]["timeouts"] == 2 and r["gather"]["timeouts"] == 1 and r["worker"]["missing"] == []
    pages = [p for v in mf.status_pages(opts).values() for p in v]
    assert len(pages) == len(set(pages)) and max(pages) < mf.STATUS_PAGES  # the kinds never share a page


def test_cb_ledger_balanced():
    """Every CB of the deadlock review (F1F2_DESIGN.md s3): pages pushed == pages popped, nothing reserved above capacity."""
    ledger = {  # name: (capacity pages, [(kernel, op, pages) per use])
        "x": (mf.KT, [("dm", "push", mf.KT), ("compute", "pop", mf.KT)]),
        "q": (5, [("compute", "push", 5), ("dm", "pop", 5)]),  # a worker's nw (4 or 5) partial tiles, one group
        "wr": (mf.WR_TILES, [("weights", "push", mf.WR_TILES), ("compute", "pop", mf.WR_TILES)]),
        "ws": (20, [("weights", "push", 20), ("compute", "pop", 20)]),
        "wdn": (mf.NDN, [("weights", "push", mf.NDN), ("compute", "pop", mf.NDN)]),
        "mid": (mf.MID_PAGES, [("dm", "push", mf.MID_PAGES), ("compute", "pop", mf.MID_PAGES)]),
        "dn": (1, [("compute", "push", 1), ("compute", "pop", 1)]),
        "out": (1, [("compute", "push", 1), ("dm", "pop", 1)]),
        "part": (mf.KG, [("red_reader", "push", mf.KG), ("red_compute", "pop", mf.KG)]),
        "rs": (1, [("red_compute", "push", 1), ("red_writer", "pop", 1)]),
        "gin": (mf.NS, [("g_reader", "push", mf.NS), ("g_compute", "pop", mf.NS)]),
        "gout": (mf.MID_PAGES, [("g_compute", "push", mf.MID_PAGES), ("g_writer", "pop", mf.MID_PAGES)]),
    }
    for name, (cap, uses) in ledger.items():
        pushed = sum(p for _k, op, p in uses if op == "push")
        popped = sum(p for _k, op, p in uses if op == "pop")
        assert pushed == popped, name
        assert all(p <= cap for _k, _op, p in uses), name
        assert pushed <= cap or name == "q", name  # q is a ring: 17 pages, used once


# ---------------------------------------------------------------- JIT compile + plan checks on the mock device (own process)

import os  # noqa: E402
import sys  # noqa: E402

MOCK_SCRIPT = Path(__file__).resolve().parent / "perf" / "moefront" / "mock_compile.py"
MOCK_DIR = Path("/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples")
MOCK_DESC = MOCK_DIR / "blackhole_P150.yaml"


@pytest.mark.skipif(not MOCK_DESC.is_file(), reason="mock cluster descriptor not available")
@pytest.mark.parametrize(
    "flags,desc,chip",
    [
        ([], "blackhole_P150.yaml", "0"),
        (["do_shared=0", "do_xrm=0"], "blackhole_P150.yaml", "0"),
        (["do_topk=0", "do_dbg=1"], "blackhole_P150.yaml", "0"),
        (["partial_dtype=fp32"], "blackhole_P150.yaml", "0"),
        ([], "blackhole_P300_both_mmio.yaml", "0"),  # the box's cards: P300 (both chips, different harvest masks)
        ([], "blackhole_P300_both_mmio.yaml", "1"),
    ],
)
def test_kernels_compile_and_plan_is_consistent_on_the_mock_device(flags, desc, chip):
    """All kernels JIT-compile and link; kernel / CB / runtime-arg / role consistency (mock_compile.check_plan); every NoC
    coordinate of the layout equals the mock device's worker grid for that cluster descriptor.  No hardware."""
    env = {k: v for k, v in os.environ.items() if k != "TT_VISIBLE_DEVICES"}
    env["MF_MOCK_DESC"] = str(MOCK_DIR / desc)
    env["MF_MOCK_CHIP"] = chip
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[5]) + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, str(MOCK_SCRIPT), *flags], env=env, capture_output=True, text=True, timeout=900)
    out = r.stdout + r.stderr
    assert "PLAN PROBLEM" not in out, [ln for ln in out.splitlines() if "PLAN PROBLEM" in ln]
    assert "NOC OK" in out and "COMPILED" in out, out[-3000:]


def test_check_layout_against_catches_wrong_coordinates():
    """The pre-launch assertion: every coordinate the program addresses must be the device's own NoC coordinate."""
    expected = _noc()
    lay = mf.Layout(expected, (10, 9))
    assert mf.check_layout_against(lay, expected, (11, 10)) == 64 + 17 + 1 + 1 + 1 + 2
    for core in (lay.workers[5], lay.reducers[3], lay.gather, lay.rgather, lay.drain):  # one wrong coordinate at a time
        wrong = dict(expected)
        wrong[core] = (expected[core][0], expected[core][1] + 1)
        lay2 = mf.Layout.__new__(mf.Layout)
        lay2.__dict__.update(lay.__dict__)
        lay2.noc = wrong
        with pytest.raises(RuntimeError, match="NoC coordinate check failed"):  # allow-pytest.raises: --noconftest
            mf.check_layout_against(lay2, expected, (11, 10))
    lay3 = mf.Layout.__new__(mf.Layout)
    lay3.__dict__.update(lay.__dict__)
    lay3.reducers = [(7, 0)] * 16 + [(11, 3)]  # a core outside the 11 x 10 grid
    with pytest.raises(RuntimeError, match="not a core"):  # allow-pytest.raises: --noconftest
        mf.check_layout_against(lay3, expected, (11, 10))
    lay4 = mf.Layout.__new__(mf.Layout)
    lay4.__dict__.update(lay.__dict__)
    lay4.rect = (1, 2, 8, 11)  # a rectangle that spans the NoC gap
    with pytest.raises(RuntimeError, match="rect high|dense"):  # allow-pytest.raises: --noconftest
        mf.check_layout_against(lay4, expected, (11, 10))
