# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_DEV_LOOK (dflash/devlook.py, fused_decode/kernels/devlook.cpp) against the host's lookup.

start: random and structured token histories (planted repeats, periods shorter than the 7 drafts, too-short matches,
histories past the scan limit), uploaded as the serve does (a whole-history write and / or a patch row + the anchor from
the round inputs), random gate state; the device's lookup tokens must equal vllm_batched._lookup's wherever both take a
lookup (the suffix match is exact); gate decision differences (Q16 vs float EMAs, the scan limit) are counted and
logged, not failed. end: random acceptance (with KV caps) -> the appended history and the EMA update vs a Python model.
Timing: 10 start (end) programs per trace, us per program (the ~5.5 us program floor included).

    pytest models/demos/gpt_oss/tests/test_dev_lookup.py   (QuietBox 2; DL_TEST_SEED, DL_TEST_REPS)
"""

import os
import random
import struct
import time
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.gpt_oss.demo.dflash_demo import parametrize_dflash_mesh
from models.demos.gpt_oss.tt.dflash import devlook as dl

B = 8
K = B - 1
HM = 40960  # history positions per request in the test


# -- the host's lookup -----------------------------------------------------------------------------------------------
def _host_class():
    try:
        from models.demos.gpt_oss.tt.dflash.vllm_batched import GptOssBatchedDFlashForCausalLM as C

        return C
    except Exception as e:  # (no vLLM in this environment: the reference below)
        logger.warning(f"vllm_batched not importable ({e!r}): using the in-test reference of _lookup")
        return None


class _HostLook:
    """vllm_batched's _hist_set / _lookup on one request (the real methods when importable)."""

    def __init__(self, C, h, plen, lema, dema, lskip):
        self.C = C
        if C is not None:
            o = C.__new__(C)
            o._hist, o._lidx, o._plen, o._post = [list(h)], [[{}, 0, {}]], [plen], [False]
            o._lema, o._dema, o._lskip = [list(lema)], [dema], [lskip]
            o._lstat, o._shadow, o._lsrc, o._lkd, o._dlh, o._phys = {}, None, 0, {}, None, [0]
            C._hist_set(o, 0, len(h), [])
            self.o = o
        else:
            self.h, self.plen, self.lema, self.dema, self.lskip = list(h), plen, list(lema), dema, lskip
            self.idx = {}
            for e in range(dl.LOOKUP_N, len(h) + 1):
                lst = self.idx.setdefault(tuple(h[e - dl.LOOKUP_N : e]), [])
                if not lst or lst[-1] != e:
                    lst.append(e)
                    if len(lst) > 16:
                        del lst[:8]

    def lookup(self):
        """(tokens or None, 'take' / 'gate' / 'short' / 'none', lskip after)."""
        if self.C is not None:
            o = self.o
            g0 = o._lstat.get("why_gate", 0)
            s0 = o._lstat.get("why_short", 0)
            h = o._hist[0]
            c = self.C._lookup(o, 0, int(h[-1]), len(h) - 1)
            kind = ("take" if c is not None else "gate" if o._lstat.get("why_gate", 0) > g0
                    else "short" if o._lstat.get("why_short", 0) > s0 else "none")  # fmt: skip
            return c, kind, o._lskip[0]
        h, N, L = self.h, dl.LOOKUP_N, len(self.h)
        if L <= N:
            return None, "none", self.lskip
        lst = self.idx.get(tuple(h[L - N :]))
        best, bm = None, 0
        for e in reversed((lst or [])[-8:]):
            if e >= L or h[e - N : e] != h[L - N :]:
                continue
            m = N
            while m < dl.LOOKUP_BACK and e - m - 1 >= 0 and h[e - m - 1] == h[L - m - 1]:
                m += 1
            if m > bm:
                best, bm = e, m
        if best is None:
            return None, "none", self.lskip
        if bm < dl.LOOKUP_MIN:
            return None, "short", self.lskip
        src = 1 if best - N >= self.plen else 0
        if bm < dl.LOOKUP_SURE and self.lema[src] < dl.LOOKUP_GATE * self.dema and self.lskip < dl.LOOKUP_EXPLORE:
            self.lskip += 1
            return None, "gate", self.lskip
        self.lskip = 0
        out, per = [], L - best
        for i in range(K):
            j = best + i
            while j >= L:
                j -= per
            out.append(h[j])
        return out, "take", self.lskip


# -- histories ---------------------------------------------------------------------------------------------------------
def _history(rng, kind, L):
    V = rng.choice((40, 300, 5000))
    h = [rng.randrange(V) for _ in range(L)]
    if kind == "plant" and L > 200:  # (an earlier span copied to the end: a long suffix match)
        n = rng.choice((5, 6, 9, 17, 40, 80))
        a = rng.randrange(0, L - n - 20)
        h[L - n :] = h[a : a + n]
    elif kind == "period":  # (a short period: the 7 drafts wrap)
        per = rng.choice((1, 2, 3, 5))
        base = [rng.randrange(V) for _ in range(per)]
        tail = rng.choice((12, 30, 70))
        for i in range(max(0, L - tail), L):
            h[i] = base[(i - (L - tail)) % per]
    elif kind == "multi" and L > 400:  # (the same key many times: only the 7 latest earlier ones count)
        key = h[L - 4 :]
        for _ in range(20):
            a = rng.randrange(0, L - 10)
            m = rng.randrange(0, 12)
            if a - m >= 0:
                h[a : a + 4] = key
    elif kind == "far" and L > dl.SCAN + 200:  # (the only earlier occurrence past the scan limit)
        n = 20
        a = rng.randrange(0, 100)
        h[L - n :] = h[a : a + n]
    return h


def _rt_tensor(mesh, t, dtype):
    return ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )


def _tile(mesh, t):
    return ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def _lane(mesh, U, shared):
    rows = U * B
    r = SimpleNamespace(users=U, block=B, rows=rows, mesh=mesh, lane=SimpleNamespace(), kcap=None)
    r.in_i = _rt_tensor(mesh, torch.zeros(1, 17 * U, dtype=torch.int32), ttnn.int32)
    r.in_u = _rt_tensor(mesh, torch.zeros(1, 2 * rows, dtype=torch.int32), ttnn.uint32)
    # (img_samp15: no tail_ok -> the unfused / DFLASH_SAMPLE round: the start program also writes this look tile)
    r.look = _tile(mesh, torch.full((1, 1, rows, 1), 5.0))
    dl.lane_enable(r, shared)
    return r


def _set_inputs(r, anchors, poss):
    U, rows = r.users, r.rows
    st = torch.tensor(poss, dtype=torch.int32)
    steps = st[None] + torch.arange(B)[:, None]
    vi = torch.cat([steps.reshape(-1), steps.T.reshape(-1), st + B - 1]).reshape(1, -1)
    toks = torch.zeros(1, rows, dtype=torch.int32)
    toks[0, :U] = torch.tensor(anchors, dtype=torch.int32)
    vu = torch.cat([toks.reshape(-1), steps.reshape(-1)]).reshape(1, -1)
    for src, dst, dt in ((vi, r.in_i, ttnn.int32), (vu, r.in_u, ttnn.uint32)):
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(src, dtype=dt, mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh)), dst
        )


def _read(t, n=None):
    x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).reshape(-1)
    return x if n is None else x[:n]


def _time(mesh, fn, reps):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(10):
        fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = (time.perf_counter() - t0) / reps / 10
    ttnn.release_trace(mesh, tid)
    return dt * 1e6


@pytest.mark.timeout(1800)
@parametrize_dflash_mesh()
def test_dev_lookup(mesh_device, device_params):
    mesh = mesh_device
    seed = int(os.environ.get("DL_TEST_SEED", "7"))
    reps = int(os.environ.get("DL_TEST_REPS", "20"))
    rng = random.Random(seed)
    C = _host_class()
    NP = 32
    shared = dl.DevLookShared(mesh, NP, HM)
    kinds = ("plant", "period", "multi", "far", "random", "short")
    tot = dict(cases=0, take_eq=0, tok_diff=0, tok_diff_far=0, gate_diff=0, kind_diff=0)
    for U in (4, 32):
        for it in range(3):
            r = _lane(mesh, U, shared)
            phys = rng.sample(range(NP), U)
            hs, hosts, anchors, poss, st_rows, kl = [], [], [], [], [], []
            patch = torch.zeros(U, dl.PW, dtype=torch.int32)
            for j in range(U):
                kind = kinds[(j + it) % len(kinds)]
                L = (rng.randrange(2, 8) if kind == "short" else
                     rng.randrange(dl.SCAN + 300, min(HM - 64, dl.SCAN + 4000)) if kind == "far" and dl.SCAN else
                     rng.randrange(64, 12000))  # fmt: skip
                h = _history(rng, kind, L)
                kl.append(kind)
                plen = rng.randrange(0, L)
                lema = [rng.choice((1.0, 2.5, 4.0, 6.25, 7.5)), rng.choice((1.0, 2.5, 4.0, 6.25, 7.5))]
                dema = rng.choice((1.5, 2.75, 3.0, 5.0))
                lskip = rng.randrange(0, dl.LOOKUP_EXPLORE + 1)
                hosts.append(_HostLook(C, h, plen, lema, dema, lskip))
                hs.append(h)
                pos = L - 1
                anchors.append(h[pos])
                poss.append(pos)
                # (the serve's upload: the whole history, or a prefix + a patch row for the last <= 496 positions)
                p = phys[j]
                cut = max(0, pos - rng.choice((0, 1, 9, dl.PW - 16)))
                shared.write_hist(p, h[:cut] + [0] * 3)
                n = pos - cut
                patch[j, 0] = 1 | (2 if n else 0)
                patch[j, 1], patch[j, 2] = cut, n
                if n:
                    patch[j, 16 : 16 + n] = torch.tensor(h[cut:pos], dtype=torch.int32)
                patch[j, 3:8] = torch.tensor([dl.q16(lema[0]), dl.q16(lema[1]), dl.q16(dema), lskip, plen])
                st_rows.append((p, plen))
            if U > 4:  # (one dead row)
                phys[U - 1] = -1
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([phys], dtype=torch.int32), dtype=ttnn.int32,
                                                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), r.lane.dl_map)  # fmt: skip
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(patch, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)),
                                            r.lane.dl_patch)  # fmt: skip
            _set_inputs(r, anchors, poss)
            dl.start(r)
            ttnn.synchronize_device(mesh)
            res = _read(r.lane.dl_res).reshape(U, 16).tolist()
            lk = _read(r.look).tolist()  # (DL_LOOKT: row i U + j = res[j][i] (i >= 1, -1 kept), row j = the flag)
            for j in range(U):
                for i in range(B):
                    want = float(res[j][i]) if (i == 0 or res[j][i] >= 0) else -1.0
                    assert lk[i * U + j] == want, f"look tile row {i * U + j} (u {j}, i {i}): {lk[i * U + j]} vs {want}"
            tot["lookt_rows"] = tot.get("lookt_rows", 0) + U * B
            stt = shared.read_state()
            ph = _read(r.lane.dl_patch).reshape(U, dl.PW)
            for j in range(U):
                if phys[j] < 0:
                    f = dl.decode_flag(res[j][0])
                    assert f is not None and f[0] == dl.C_NONE and res[j][8] == -1, f"dead row {j}: {res[j]}"
                    continue
                assert int(ph[j, 0]) == 0, f"row {j}: the patch header was not cleared"
                hd = shared.read_hist(phys[j], poss[j] + 1).tolist()
                assert hd == hs[j][: poss[j] + 1], f"row {j}: device history differs from the host's"
                c, kind, lsk = hosts[j].lookup()
                f = dl.decode_flag(res[j][0])
                assert f is not None, res[j]
                dk = {dl.C_NONE: "none", dl.C_SHORT: "short", dl.C_GATE: "gate"}.get(f[0], "take")
                toks = res[j][1 : 1 + K]
                tot["cases"] += 1
                if c is not None and dk == "take":
                    if [int(x) for x in c[:K]] == toks:
                        tot["take_eq"] += 1
                    else:  # ("far": the host's candidates past the device's scan limit)
                        tot["tok_diff_far" if kl[j] == "far" else "tok_diff"] += 1
                        logger.error(f"U {U} it {it} row {j} L {poss[j] + 1}: host {c[:K]} device {toks} res {res[j]}")
                elif dk != kind:
                    k_ = "gate_diff" if "gate" in (dk, kind) else "kind_diff"
                    tot[k_] += 1
                    logger.info(
                        f"U {U} it {it} row {j} L {poss[j] + 1}: host {kind} device {dk} (match {f[2]}, "
                        f"scanned {res[j][13]}, key hits {res[j][12]})"
                    )
                if dk == kind:
                    assert int(stt[phys[j], 3]) == lsk, f"row {j}: lskip device {int(stt[phys[j], 3])} host {lsk}"
            # -- the end program: random acceptance on these rows
            rows = U * B
            v = torch.randint(0, 200000, (B, U)).float()
            d = torch.randint(0, 200000, (B, U)).float()
            ks = [rng.randrange(0, B) for _ in range(U)]
            for u in range(U):
                for i in range(ks[u]):
                    d[i + 1, u] = v[i, u]
            caps = [poss[u] + rng.choice((0, 2, 5, 100)) for u in range(U)]
            d_tok = _tile(mesh, d.reshape(1, 1, rows, 1))
            v_tok = _tile(mesh, v.reshape(1, 1, rows, 1))
            kc_t = _tile(mesh, torch.tensor(caps, dtype=torch.float32).reshape(1, 1, 1, U))
            st0 = shared.read_state()
            dl.end(r, d_tok, v_tok, kc_t)
            ttnn.synchronize_device(mesh)
            st1 = shared.read_state()
            for u in range(U):
                p = phys[u]
                if p < 0:
                    continue
                k = ks[u]
                kc = min(k, caps[u] - poss[u])
                want = hs[u][: poss[u] + 1] + [int(x) for x in v[: kc + 1, u].tolist()]
                got = shared.read_hist(p, len(want)).tolist()
                assert got == want, f"end row {u}: history after the append differs (k {k}, kc {kc})"
                f = dl.decode_flag(res[u][0])
                a16 = (k + 1) << 16
                e0 = st0[p].tolist()
                if f[0] >= dl.C_TAKE0:
                    i_ = f[0] - dl.C_TAKE0
                    e0[i_] = e0[i_] + ((a16 - e0[i_]) >> 2)
                else:
                    e0[2] = e0[2] + (((a16 - e0[2]) * 6554) >> 16)
                e0[5] += 1
                assert st1[p].tolist() == e0, f"end row {u}: state {st1[p].tolist()} expected {e0}"
            # -- timing (these rows' histories, U cores)
            us_s = _time(mesh, lambda: dl.start(r), reps)
            us_e = _time(mesh, lambda: dl.end(r, d_tok, v_tok, kc_t), reps)
            mL = sum(poss) / U
            logger.info(
                f"DEVLOOK U {U} it {it}: mean history {mL:.0f}, start {us_s:.1f} us/program, end {us_e:.1f} "
                f"us/program; max scanned {max(x[13] for x in res)}"
            )
            for t in (d_tok, v_tok, kc_t, r.in_i, r.in_u, r.look, r.lane.dl_map, r.lane.dl_res, r.lane.dl_patch):
                t.deallocate(True)
    logger.info(f"DEVLOOK vs host lookup: {tot}")
    assert tot["tok_diff"] == 0, tot
    assert tot["take_eq"] > 0, tot
