# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""G0 (pone Ph3, track tail): CPU tests of tt/p_tail.py (P computes rel7's prefill outputs for decode) and P's tt/weight_source.py,
no device, no ttnn import (a data-carrying, aliasing fake ttnn is passed to PTail; ttnn is never imported).

  * zone_plan: the chunk grid with DECODER_SKIP=exact's flags covers [start, n), the zone = the chunks holding [n - R, n), the exactness
    rule (zone start <= n - 2668 unless it starts at position 0), refusals (R too small, a resume whose zone starts at the request start);
  * dense shards: rel7's transform (dense_host, = tt/attention.py DSV41Attention.__init__) vs P's TP shards (P tt/attention.py
    _own_weights, mirrored here) per chip column: wq_b / wo_b equal, wo_a = [512 zero rows; P's rows], and the zero-head adapter
    [0 | x] @ wo_a_rel7 == x @ wo_a_P;
  * weight_source: layer lists, sources, the provider protocol, refusals;
  * tap ids: every tap position selected by exactly the chip that holds it in P's own-rows layout (chunk 1024 .. 5120, a tap window over
    two chunks); stash ids = tt/prefill_taps.py's row rule on the user's mesh row only;
  * PTail end to end on a fake 4x8 mesh: taps written into the stash (user's row, all 8 columns, == the mean of the 4 streams in fp32 then
    bf16, as rel7's own_rows), other users / rows untouched, tap_n == n; the first token = argmax of the head on P's row n - 1 (streams +
    pre gathered from the holding chip); prev_cs of layers 2 / 8 / 14 updated on the user's row only; no temporary left alive, the
    caller's tensors never freed (a full-range slice is a view in the fake).

    cd <tree> && PYTHONPATH=<tree> pytest --noconftest -q models/demos/blackhole/deepseek_v41_flash/tests/test_p_tail_cpu.py
"""

import types

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT

ROWS, COLS = 4, 8
raises = pytest.raises  # allow-pytest.raises: run with --noconftest (CPU, no repo conftest fixtures)


# ==================================================================================================== fake ttnn (data-carrying, aliasing)
class _Buf:
    n = 0

    def __init__(self):
        _Buf.n += 1
        self.uid, self.alive = _Buf.n, True


class _T:
    def __init__(self, d, dtype, layout, buf=None, host=False, fake=None, mc="dram"):
        self.d, self.dtype, self.layout, self.host, self.mc = d, dtype, layout, host, mc
        self.buf = buf or _Buf()
        if fake is not None and not host:
            fake.live[self.buf.uid] = self

    @property
    def shape(self):
        return tuple(next(iter(self.d.values())).shape)

    def is_allocated(self):
        return self.buf.alive

    def buffer_address(self):
        return self.buf.uid

    def memory_config(self):
        return self.mc


def _bf(x):
    return x.to(torch.bfloat16).to(torch.float32)


class FakeTT(types.ModuleType):
    ROW_MAJOR_LAYOUT, TILE_LAYOUT, DRAM_MEMORY_CONFIG = "rm", "tile", "dram"
    uint32, int32, bfloat16, bfloat8_b, float32 = "u32", "i32", "bf16", "bfp8", "f32"

    def __init__(self):
        super().__init__("ttnn")
        self.live = {}
        self.sig = (
            []
        )  # (op, static args): what a device program would be keyed on (page-copy offsets are runtime: not in it)

    def Shape(self, s):
        return list(s)

    def allocate_tensor_on_device(self, shape, dtype, layout, md, mc):
        self.sig.append(("alloc", tuple(shape), dtype, layout))
        return self._new({k: torch.zeros(list(shape)) for k in self._keys()}, dtype, layout)

    def _keys(self):
        return [(r, c) for r in range(ROWS) for c in range(COLS)]

    def _new(self, d, dtype, layout, buf=None, mc="dram"):
        return _T(d, dtype, layout, buf=buf, fake=self, mc=mc)

    def _need(self, *ts):
        for t in ts:
            if isinstance(t, _T):
                assert t.is_allocated(), "read of a freed tensor"

    @staticmethod
    def _round(x, dtype):
        return _bf(x) if dtype == "bf16" else x

    # ---- construction
    def ReplicateTensorToMesh(self, md):
        return ("rep",)

    def ShardTensor2dMesh(self, md, dims, mesh_shape):
        return ("shard", tuple(dims))

    def from_torch(self, x, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None):
        d = {}
        for r, c in self._keys():
            v = x.clone().float() if dtype not in ("u32", "i32") else x.clone().long()
            if dtype == "u32":  # (an int32 host tensor uploaded as uint32: -1 is 0xFFFFFFFF on the device)
                v = v & 0xFFFFFFFF
            if mesh_mapper is not None and mesh_mapper[0] == "shard":
                d0, d1 = mesh_mapper[1]
                if d0 is not None:
                    v = v.chunk(ROWS, dim=d0)[r]
                if d1 is not None:
                    v = v.chunk(COLS, dim=d1)[c]
            d[(r, c)] = self._round(v.clone(), dtype)
        if device is None:
            return _T(d, dtype, layout, host=True)
        return self._new(d, dtype, layout, mc=memory_config if memory_config is not None else "dram")

    def zeros(self, shape, dtype=None, layout=None, device=None, memory_config=None):
        self.sig.append(("zeros", tuple(shape), dtype, layout, memory_config))
        return self._new({k: torch.zeros(list(shape)) for k in self._keys()}, dtype, layout, mc=memory_config or "dram")

    def copy_host_to_device_tensor(self, host, dev):
        self._need(dev)
        for k in dev.d:
            assert dev.d[k].shape == host.d[k].shape
            dev.d[k].copy_(host.d[k])

    # ---- data ops
    def slice(self, t, a, b):
        self._need(t)
        self.sig.append(("slice", t.shape, t.dtype, t.mc, tuple(a), tuple(b)))
        full = all(x == 0 for x in a) and tuple(b) == t.shape
        idx = tuple(slice(x, y) for x, y in zip(a, b))
        if full:  # (a view of its input, as ttnn's full-range slice)
            return self._new({k: v[idx] for k, v in t.d.items()}, t.dtype, t.layout, buf=t.buf)
        return self._new({k: v[idx].clone() for k, v in t.d.items()}, t.dtype, t.layout)

    def typecast(self, t, dtype):
        self._need(t)
        self.sig.append(("typecast", t.shape, t.dtype, t.mc, dtype))
        return self._new({k: self._round(v.clone(), dtype) for k, v in t.d.items()}, dtype, t.layout)

    def _bin(self, a, b, op, output_tensor=None, name="bin"):
        self._need(a, b)
        bd = b.d if isinstance(b, _T) else None
        # (every device op records its signature: G2a g2a_d (12-03) found warm() never ran _zero_taps' in-place multiply by a scalar)
        bsig = (b.shape, b.dtype, b.mc) if bd is not None else ("scalar",)
        self.sig.append((name, a.shape, a.dtype, a.mc, bsig, output_tensor is not None))
        res = {k: self._round(op(v, bd[k] if bd is not None else b), a.dtype) for k, v in a.d.items()}
        if output_tensor is not None:
            self._need(output_tensor)
            for k in output_tensor.d:
                output_tensor.d[k].copy_(res[k])
            return output_tensor
        return self._new(res, a.dtype, a.layout)

    def add(self, a, b, output_tensor=None):
        return self._bin(a, b, lambda x, y: x + y, output_tensor, "add")

    def multiply(self, a, b, output_tensor=None):
        return self._bin(a, b, lambda x, y: x * y, output_tensor, "multiply")

    def neg(self, a):
        self._need(a)
        self.sig.append(("neg", a.shape, a.dtype, a.mc))
        return self._new({k: -v for k, v in a.d.items()}, a.dtype, a.layout)

    def to_layout(self, t, layout):
        self._need(t)
        self.sig.append(("to_layout", t.shape, t.dtype, t.mc, layout))
        return self._new({k: v.clone() for k, v in t.d.items()}, t.dtype, layout)

    def reshape(self, t, shape):
        self._need(t)
        return self._new({k: v.reshape(shape) for k, v in t.d.items()}, t.dtype, t.layout, buf=t.buf)

    def concat(self, ts, dim):
        self._need(*ts)
        self.sig.append(("concat", tuple((t.shape, t.dtype, t.mc) for t in ts), dim))
        return self._new({k: torch.cat([t.d[k] for t in ts], dim=dim) for k in ts[0].d}, ts[0].dtype, ts[0].layout)

    def embedding(self, ids, table, layout=None, dtype=None):
        self._need(ids, table)
        self.sig.append(("embedding", ids.shape, ids.dtype, ids.mc, table.shape, table.dtype, table.mc, layout, dtype))
        out = {}
        for k in table.d:
            tab = table.d[k].reshape(-1, table.d[k].shape[-1])
            out[k] = tab[ids.d[k].reshape(-1).long()].reshape(1, -1, tab.shape[-1]).clone()
        return self._new(out, dtype or table.dtype, layout or table.layout)

    def repeat(self, t, reps):
        self._need(t)
        self.sig.append(("repeat", t.shape, t.dtype, t.mc, tuple(reps)))
        return self._new({k: v.repeat(*reps) for k, v in t.d.items()}, t.dtype, t.layout)

    def copy(self, src, dst):
        self._need(src, dst)
        self.sig.append(("copy", src.shape, src.dtype, src.mc, dst.shape, dst.dtype, dst.mc))
        for k in dst.d:
            dst.d[k].copy_(src.d[k].reshape(dst.d[k].shape))

    def clone(self, t):
        return self.to_layout(t, t.layout)

    def deallocate(self, t):
        assert t.is_allocated(), "double free"
        t.buf.alive = False
        self.live.pop(t.buf.uid, None)

    def get_device_tensors(self, t):
        return [_T({(0, 0): t.d[k]}, t.dtype, t.layout, host=True) for k in self._keys()]

    def to_torch(self, t):
        return t.d[(0, 0)]


def _pages(t, k):
    """the pages of device k's data of a [1, 1, R, W] tensor: TILE = 32 x 32 tiles in row-major tile order, ROW_MAJOR = rows"""
    v = t.d[k]
    R, W = v.shape[-2], v.shape[-1]
    if t.layout == "tile":
        wt = -(-W // 32)
        return [
            (slice(32 * (p // wt), 32 * (p // wt) + 32), slice(32 * (p % wt), 32 * (p % wt) + 32))
            for p in range(-(-R // 32) * wt)
        ]
    return [(slice(r, r + 1), slice(0, W)) for r in range(R)]


def fake_page_copy(tt):
    def pc(src, dst, s0, d0, n):
        tt._need(src, dst)
        assert src.layout == dst.layout and src.dtype == dst.dtype, (src.layout, dst.layout, src.dtype, dst.dtype)
        tt.sig.append(
            ("page_copy", src.dtype, src.layout, src.mc, dst.mc, n)
        )  # (s0 / d0: runtime; shapes: interleaved geometry is shape-free)
        for k in src.d:
            sp, dp = _pages(src, k), _pages(dst, k)
            for i in range(n):
                (sr, sc), (dr, dc) = sp[s0 + i], dp[d0 + i]
                blk = src.d[k][0, 0, sr, sc]
                dst.d[k][0, 0, dr, dc][: blk.shape[0], : blk.shape[1]] = blk

    return pc


def fake_page_copy_ind(tt, tail):
    """trace mode's indirect page copy on the fake: every Ind evaluated on the words of PTail's own table (replicated), then the
    direct copy; the signature records the Ind specs (the program's static slots), never their values"""
    from models.demos.deepseek_v41_flash_d_p.tt.indirect import Ind

    base = fake_page_copy(tt)

    def pci(src, dst, s0, d0, n):
        words = [int(v) for v in tail.ttab.d[(0, 0)].reshape(-1).tolist()]
        spec = tuple((v.word, v.shift, v.mul, v.add) if isinstance(v, Ind) else int(v) for v in (s0, d0, n))
        tt.sig.append(("page_copy_ind", src.dtype, src.layout, dst.layout, spec))
        val = lambda v: v.value(words) if isinstance(v, Ind) else int(v)  # noqa: E731
        sig_before = len(tt.sig)
        base(src, dst, val(s0), val(d0), val(n))
        del tt.sig[sig_before:]  # (the direct copy's own record: not this program's)

    return pci


class FakeCC:
    """the mesh collectives on the fake: gather over an axis (concat in axis order), allsum over every chip"""

    SP, TP = 0, 1

    def __init__(self, tt):
        self.tt = tt

    def gather(self, t, dim, axis):
        self.tt._need(t)
        self.tt.sig.append(("gather", t.shape, dim, axis))
        out = {}
        for r, c in t.d:
            src = [t.d[(r, cc)] for cc in range(COLS)] if axis == self.TP else [t.d[(rr, c)] for rr in range(ROWS)]
            out[(r, c)] = torch.cat(src, dim=dim)
        return self.tt._new(out, t.dtype, t.layout)

    def allsum(self, t):
        self.tt._need(t)
        tot = sum(v for v in t.d.values())
        return self.tt._new({k: FakeTT._round(tot.clone(), t.dtype) for k in t.d}, t.dtype, t.layout)


# ==================================================================================================== zone plan
@pytest.mark.parametrize("chunk", [1024, 2048, 3072, 4096, 5120])
@pytest.mark.parametrize(
    "n", [1, 200, 2667, 2668, 3072, 3073, 5119, 5120, 5121, 9000, 10240 + 33, 65536 + 4095, 1048000]
)
def test_zone_plan(n, chunk):
    R = 3072
    plan = PT.zone_plan(n, chunk, R=R)
    assert plan[0][0] == 0 and plan[-1][1] == n
    assert all(plan[i][1] == plan[i + 1][0] for i in range(len(plan) - 1))
    assert all(lo % chunk == 0 and hi - lo <= chunk for lo, hi, _ in plan)
    z = max(0, n - R)
    for lo, hi, last in plan:
        assert (last is None) == (hi > z), (lo, hi, last, z)
        assert last in (None, False)
    zone = [lo for lo, _, last in plan if last is None]
    assert zone and zone[0] <= z and (zone[0] == 0 or zone[0] <= n - 2668)
    # the zone is contiguous to the end
    assert all(last is None for _, _, last in plan[len(plan) - len(zone) :])


def test_zone_plan_refusals():
    with raises(ValueError, match="R .* too small|exact_rows"):
        PT.zone_plan(20000, 1024, R=2048)  # zone start 17920 > 20000 - 2668
    with raises(ValueError, match="TODO\\(Ph2\\)"):
        PT.zone_plan(10000, 5120, R=3072, start=8192)  # a resume whose zone starts at the request's start
    # a resume with the zone past the start: fine
    plan = PT.zone_plan(30000, 5120, R=3072, start=8192)
    assert plan[0] == (8192, 13312, False) and plan[-1][2] is None


@pytest.mark.parametrize("start", [0, 8192])
@pytest.mark.parametrize("chunk", [4096, 5120])
def test_zone_plan_split(chunk, start):
    """T-stair step 0 (PONE_TAIL_STAIR=split): a zone that would span two chunks becomes one. The second-to-last chunk ends at
    cut = floor512(n - R) and the zone chunk is [cut, n). The chunk count is unchanged, every chunk end but n stays on the APC's 512 grid,
    and the windows are exact at n and at the tip (apc's 'zone' rule). A one-chunk zone is left as it is."""
    R, two = 3072, 0
    for n in range(start + 2669, start + 4 * chunk + 700, 37):
        base = PT.zone_plan(n, chunk, R=R, start=start, split=False)
        plan = PT.zone_plan(n, chunk, R=R, start=start, split=True)
        assert plan[0][0] == start and plan[-1][1] == n
        assert all(plan[i][1] == plan[i + 1][0] for i in range(len(plan) - 1))
        assert all(lo % 32 == 0 and 0 < hi - lo <= chunk for lo, hi, _ in plan)
        assert all(hi % 512 == 0 for _, hi, _ in plan[:-1]), plan  # (APC records at chunk ends)
        assert len(plan) == len(base), (n, base, plan)
        zone = [(lo, hi) for lo, hi, last in plan if last is None]
        assert all(last is False for _, _, last in plan[:-1]) and len(zone) == 1 and zone[0][1] == n, (n, plan)
        zs = zone[0][0]
        assert zs <= max(start, n - R) and (zs == start or zs <= n - 2668), (n, plan)
        nbz = sum(1 for _, _, last in base if last is None)
        if nbz == 1:
            assert plan == base
        else:
            two += 1
            assert zs == max(base[-2][0], (n - R) // 512 * 512), (n, base, plan)
        starts = {L: zs for L in range(20, 40)}
        if zs > start:  # (a zone at the request's start has every row: nothing to check)
            r = PT.tail_exact(n, starts)
            assert r["window_rows"] and r["taps"] and r["last128"], (n, plan)
            assert PT.halo_exact(n, starts, PT.tip_of(n)), (n, plan)  # (apc's B halo at the tip)
    assert two > 0


@pytest.mark.parametrize("chunk", [5120, 3072])
def test_zone_plan_resume_b(chunk, monkeypatch):
    """apc's resume contract row 6: a request resumed at h (a multiple of 512, h <= n - 128) with n - h < the exact rows refuses today
    (TODO(Ph2): the zone would start at h with its decoder windows truncated there). With PONE_TAIL_RESUME_B=1 and the decoder carry
    restored at h (carry_from=h) the zone starts at h, every chunk from h runs the decoder, and everything decode, the drafter and the
    APC's next record read is exact (the exactness model with the carry at h). The switch off: the refusal as before."""
    monkeypatch.delenv("PONE_TAIL_STAIR", raising=False)
    for h in (512, 8192, 65536):
        for n in (h + 128, h + 1000, h + 2667, h + 2668, h + 5000, h + 9000):
            monkeypatch.delenv("PONE_TAIL_RESUME_B", raising=False)
            if n - h < 2668:
                with raises(ValueError, match="TODO\\(Ph2\\)"):
                    PT.zone_plan(n, chunk, R=3072, start=h, carry_from=h)  # (switch off: carry_from ignored)
            monkeypatch.setenv("PONE_TAIL_RESUME_B", "1")
            plan = PT.zone_plan(n, chunk, R=3072, start=h, carry_from=h)
            assert plan[0][0] == h and plan[-1][1] == n
            assert all(plan[i][1] == plan[i + 1][0] for i in range(len(plan) - 1))
            zs = next(lo for lo, _, last in plan if last is None)
            assert zs == max(h, next(lo for lo, hi, _ in plan if hi > n - 3072)), (h, n, plan)
            starts = {L: zs for L in range(20, 40)}
            r = PT.tail_exact(n, starts, carry_at=h)
            assert r["window_rows"] and r["taps"] and r["last128"] and r["first_token"], (h, n, plan, r["e"][39])
            assert PT.halo_exact(n, starts, PT.tip_of(n), carry_at=h), (h, n, plan)
            if zs == h:  # (the carry makes every decoder layer exact right from h)
                assert PT.exact_from(n, starts, carry_at=h)[39] == h
            with raises(ValueError, match="restored at"):
                PT.zone_plan(n, chunk, R=3072, start=h, carry_from=h + 512)
    monkeypatch.delenv("PONE_TAIL_RESUME_B", raising=False)


def _toy_layers(n_enc, n_dec, D, seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(D, D, generator=g, dtype=torch.float64) * 0.7 for _ in range(n_enc + n_dec)]


def _toy_layer(W, x, lo, carry=None, win=PT.WIN):
    """One toy layer with P's window semantics on positions [lo, lo + len(x)): y[p] = x[p] + tanh(mean(window rows) @ W), the window
    [p - win + 1, p] cut at lo unless ``carry`` (the restored rows [lo - win, lo)) is given. The same window contents give the same bits
    (a direct sum over an unfolded window, never a running sum)."""
    D = x.shape[1]
    pre = carry if carry is not None else torch.zeros(win, D, dtype=x.dtype)
    have = torch.ones(win, dtype=x.dtype) if carry is not None else torch.zeros(win, dtype=x.dtype)
    xa = torch.cat([pre[-(win - 1) :], x])  # [win - 1 + S, D]
    va = torch.cat([have[-(win - 1) :], torch.ones(x.shape[0], dtype=x.dtype)])
    ws = xa.unfold(0, win, 1).contiguous().sum(-1)  # [S, D]
    cnt = va.unfold(0, win, 1).sum(-1).unsqueeze(-1)
    return x + torch.tanh((ws / cnt) @ W)


def _toy_run(Ws, n_enc, x0, start, zs, carries=None):
    """A request [start, n) on the toy: encoder layers on every row from start (carry A when ``carries``), decoder layers from the zone
    start zs (DECODER_SKIP=exact: windows cut at zs, or the restored carry B there when zs == start and ``carries``). -> {layer: rows}
    of every layer's INPUT (index = layer) and the final output, positions from start (decoder layers: from zs, padded with NaN).
    """
    n = start + x0.shape[0]
    ins, x = {}, x0
    for i, W in enumerate(Ws):
        if i == n_enc:  # (the zone: decoder rows from zs)
            x = x[zs - start :]
        lo = start if i < n_enc else zs
        ins[i] = x
        c = carries[i] if (carries is not None and lo == start) else None
        x = _toy_layer(W, x, lo, carry=c)
    ins[len(Ws)] = x
    return ins, n


@pytest.mark.parametrize("h,suffix", [(8192, 700), (8192, 2600), (16384, 1500)])
def test_resume_b_toy_equals_cold(h, suffix, monkeypatch):
    """apc's resume contract row 6 on a toy with P's window semantics (4 encoder + 20 decoder layers, window 128, float64): the prompt's
    reference (every layer on every row from 0) vs (a) the cold request (D4's zone), (b) a resume at h with carry A and B restored (the
    reference's layer inputs at [h - 128, h): what the APC's exact halo records hold), (c) a resume at h with B NOT restored (today's
    truncation at h). (b)'s zone starts at h (zone_plan with carry_from) and its zone's window input at h IS the cold run's / the
    reference's: every decoder output from h on equals the reference bit for bit, as does (a) on the last 128 rows; (c) differs there.
    """
    monkeypatch.delenv("PONE_TAIL_STAIR", raising=False)
    monkeypatch.setenv("PONE_TAIL_RESUME_B", "1")
    n_enc, n_dec, D, C = 4, 20, 4, 5120
    Ws = _toy_layers(n_enc, n_dec, D, seed=h + suffix)
    n = h + suffix
    x0 = torch.randn(n, D, generator=torch.Generator().manual_seed(n), dtype=torch.float64)
    ref, _ = _toy_run(Ws, n_enc, x0, 0, 0)  # (every layer from 0: the truth)
    # (a) cold, D4's zone (start 0)
    plan_a = PT.zone_plan(n, C, R=3072)
    za = next(lo for lo, _, last in plan_a if last is None)
    cold, _ = _toy_run(Ws, n_enc, x0, 0, za)
    out = len(Ws)
    assert torch.equal(cold[out][-128:], ref[out][-128:])  # (D4: exact on the last 128 rows)
    # (b) resume at h, carries A and B = the reference's inputs at [h - 128, h)
    plan_b = PT.zone_plan(n, C, R=3072, start=h, carry_from=h)
    zb = next(lo for lo, _, last in plan_b if last is None)
    assert zb == h  # (suffix < R: the zone is the whole resumed request)
    carries = {i: ref[i][h - 128 : h] for i in range(len(Ws))}
    res, _ = _toy_run(Ws, n_enc, x0[h:], h, zb, carries=carries)
    for i in range(n_enc, len(Ws)):  # (the zone's window input at h: the restored carry == the reference's rows)
        assert torch.equal(carries[i], ref[i][h - 128 : h])
    for i in range(n_enc, out + 1):  # (every decoder layer's rows from h on, and the output)
        assert torch.equal(res[i], ref[i][h:]), i
    assert torch.equal(res[out][-128:], cold[out][-128:])  # (resumed == cold on what decode / the first token read)
    # (c) resume at h without B (the decoder windows cut at h): inexact where the switch would matter
    carries_a = {i: c for i, c in carries.items() if i < n_enc}
    trunc_a, _ = _toy_run(
        Ws[:n_enc], n_enc, x0[h:], h, h, carries=carries_a
    )  # (encoder with carry A only: its output is exact)
    assert torch.equal(trunc_a[n_enc], ref[n_enc][h:])
    x = trunc_a[n_enc]
    for i in range(n_enc, len(Ws)):
        x = _toy_layer(Ws[i], x, h)  # (no carry B: cut at h)
    if (
        suffix <= 1500
    ):  # (near 2668 the cut reaches the last rows only through ~20 window edges, ~(1/128)^k each: below float64's
        # resolution on the toy, so the bits agree although the rule counts them inexact)
        assert not torch.equal(x[-128:], ref[out][-128:])
    monkeypatch.delenv("PONE_TAIL_RESUME_B", raising=False)


@pytest.mark.parametrize("start", [0, 8192])
@pytest.mark.parametrize("chunk", [4096, 5120])
def test_zone_flag_matches_zone_plan(chunk, start, monkeypatch):
    """zone_flag (the per-chunk rule for a grid someone else cuts: the server's pieces) gives zone_plan's flags on zone_plan's own grids
    (uniform and split), refuses where zone_plan refuses, and accepts a resume's zone at its start with carry_from (row 6).
    """
    monkeypatch.delenv("PONE_TAIL_STAIR", raising=False)
    monkeypatch.delenv("PONE_TAIL_RESUME_B", raising=False)
    R = 3072
    for n in range(start + 300, start + 4 * chunk + 700, 61):
        for split in (False, True):
            try:
                plan = PT.zone_plan(n, chunk, R=R, start=start, split=split)
            except ValueError:
                first = start  # (the only refusal reachable here: the zone at the request's start, n - start < the exact rows)
                with raises(ValueError, match="TODO\\(Ph2\\)"):
                    PT.zone_flag(first, min(first + chunk, n), n, R=R, start=start)
                monkeypatch.setenv("PONE_TAIL_RESUME_B", "1")
                assert PT.zone_flag(first, min(first + chunk, n), n, R=R, start=start, carry_from=start) is None
                monkeypatch.delenv("PONE_TAIL_RESUME_B", raising=False)
                continue
            for lo, hi, last in plan:
                assert PT.zone_flag(lo, hi, n, R=R, start=start) == last, (n, split, plan, lo)


@pytest.mark.parametrize("start", [0, 8192])
@pytest.mark.parametrize("chunk", [4096, 5120])
def test_piece_end_gives_the_split_grid(chunk, start, monkeypatch):
    """The server's step pieces with piece_end (a scheduler that takes chunk tokens a step, clipped by piece_end): split on -> exactly
    zone_plan(split=True)'s grid (one zone chunk where the uniform grid has two), every end but n on the 512 grid; split off -> the uniform
    grid."""
    monkeypatch.delenv("PONE_TAIL_STAIR", raising=False)
    R, two = 3072, 0
    for n in range(start + 2669, start + 4 * chunk + 700, 37):
        for split in (False, True):
            pieces, pos = [], start
            while pos < n:
                e = PT.piece_end(pos, min(pos + chunk, n), n, chunk, R=R, start=start, split=split)
                assert pos < e <= min(pos + chunk, n)
                pieces.append((pos, e))
                pos = e
            plan = PT.zone_plan(n, chunk, R=R, start=start, split=split)
            assert pieces == [(lo, hi) for lo, hi, _ in plan], (n, split, pieces, plan)
            flags = [PT.zone_flag(lo, hi, n, R=R, start=start) for lo, hi in pieces]
            if split:
                assert flags.count(None) == 1 and flags[-1] is None, (n, pieces, flags)
                assert all(hi % 512 == 0 for _, hi in pieces[:-1])
            else:
                two += flags.count(None) == 2
    assert two > 0


def test_stair_mode_env(monkeypatch):
    monkeypatch.delenv("PONE_TAIL_STAIR", raising=False)
    n = 5120 + 77
    assert PT.stair_mode() == "off" and PT.zone_plan(n, 5120) == PT.zone_plan(n, 5120, split=False)
    monkeypatch.setenv("PONE_TAIL_STAIR", "split")
    assert PT.stair_mode() == "split" and PT.zone_plan(n, 5120) == PT.zone_plan(n, 5120, split=True)
    assert PT.zone_plan(n, 5120) != PT.zone_plan(n, 5120, split=False)
    monkeypatch.setenv("PONE_TAIL_STAIR", "1")  # (the staircase proper: not built, refused loudly)
    with raises(NotImplementedError, match="PONE_TAIL_STAIR"):
        PT.zone_plan(n, 5120)


# ==================================================================================================== dense shards (F4) + adapter
def _p_tp_shards(wq_b, wo_a, wo_b, heads, d, groups, rank, cols):
    """P's TP path upload (tt/attention.py TtWindowAttention._own_weights, ROPE_IMPL=on: checkpoint order) split per chip column"""
    wq_b_t = wq_b.float().view(heads, d, -1).reshape(heads * d, -1).t().reshape(1, 1, -1, heads * d)
    wo_a_t = wo_a.float().view(groups, rank, -1).transpose(1, 2).unsqueeze(0)  # [1, G, hpg d, rank]
    wo_b_t = wo_b.float().t().reshape(1, 1, -1, wo_b.shape[0])
    return wq_b_t.chunk(cols, 3), wo_a_t.chunk(cols, 1), wo_b_t.chunk(cols, 2)


def test_dense_shards_match_p_tp_path():
    torch.manual_seed(0)
    heads, d, groups, rank, q_lora, dim = 16, 64, 8, 32, 48, 96
    bf = lambda *s: torch.randn(*s).bfloat16().float()  # noqa: E731
    wq_b, wo_a, wo_b = bf(heads * d, q_lora), bf(groups * rank, heads * d // groups), bf(dim, groups * rank)
    wq, wa, wb = PT.dense_host(wq_b, wo_a, wo_b, n_heads=heads, head_dim=d, groups=groups, rank=rank)
    pq, pa, pb = _p_tp_shards(wq_b, wo_a, wo_b, heads, d, groups, rank, COLS)
    for c, (dq, da, db) in enumerate(
        zip(PT.chip_shards(wq, 3, COLS), PT.chip_shards(wa, 3, COLS), PT.chip_shards(wb, 2, COLS))
    ):
        assert torch.equal(dq, pq[c]), c
        assert torch.equal(db, pb[c]), c
        assert torch.equal(da[..., :d, :], torch.zeros_like(da[..., :d, :])), c  # rel7's lead rows: zero
        assert torch.equal(da[..., d:, :], pa[c]), c
        # the adapter: P's wo_a input with one zero head in front, times rel7's shard == P's own product
        x = bf(1, 1, 40, heads // COLS * d)
        xz = torch.cat([torch.zeros(1, 1, 40, d), x], dim=-1)
        assert torch.allclose(xz @ da, x @ pa[c], rtol=0, atol=1e-4)


# ==================================================================================================== weight_source
def test_weight_source(monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt import weight_source as WS
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    settings.thaw()
    assert WS.parse_layers("21-39") == frozenset(range(21, 40))
    assert WS.parse_layers("0-3, 20") == frozenset([0, 1, 2, 3, 20]) and WS.parse_layers("") == frozenset()
    for k in (
        "DS41_DENSE_SRC",
        "DS41_DENSE_SRC_LAYERS",
        "DS41_EXPERTS_SRC",
        "DS41_EXPERTS_SRC_LAYERS",
        "DS41_ROPE_SRC",
    ):
        monkeypatch.delenv(k, raising=False)
    prev = WS.install(None)
    try:
        assert all(WS.dense(i) is None and WS.experts(i) is None for i in range(40)) and WS.rope("yarn") is None
        monkeypatch.setenv("DS41_DENSE_SRC", "rel7")
        assert [WS.dense_source(i) for i in (0, 20, 21, 39)] == ["own", "own", "rel7", "rel7"]
        with raises(RuntimeError, match="no rel7 weight provider"):
            WS.dense(21)

        class Prov:
            def dense(self, L):
                return {"wq_b": ("q", L), "wo_a": ("a", L), "wo_b": ("b", L), "lead": 512}

            def experts(self, L):
                return {"w0_w1": ("w01", L), "w2": ("w2", L)}

            def rope(self, kind):
                return {"cos": ("c", kind), "sin": ("s", kind)}

        WS.install(Prov())
        assert WS.dense(20) is None and WS.dense(22)["wq_b"] == ("q", 22) and WS.dense(22)["lead"] == 512
        monkeypatch.setenv("DS41_DENSE_SRC_LAYERS", "21,22")
        assert WS.dense(23) is None and WS.dense(21) is not None
        monkeypatch.setenv("DS41_EXPERTS_SRC", "rel7")
        assert all(WS.experts(i)["w2"] == ("w2", i) for i in (0, 20, 39))  # D5: every layer by default
        monkeypatch.setenv("DS41_ROPE_SRC", "rel7")
        assert WS.rope("yarn") == {"cos": ("c", "yarn"), "sin": ("s", "yarn")}
        with raises(ValueError):
            monkeypatch.setenv("DS41_DENSE_SRC", "bogus")
            WS.dense_source(21)
    finally:
        WS.install(prev)


# ==================================================================================================== tap ids
@pytest.mark.parametrize("chunk", [1024, 2048, 5120])
@pytest.mark.parametrize("n_off", [1, 50, 127, 128, 129, 300])
def test_tap_select_ids(chunk, n_off):
    """every tap position in the chunk is selected by exactly the chip holding it (own rows: block r TP + c), at its local row"""
    B = PT.own_block(chunk, ROWS, COLS)
    for start in (0, chunk):
        n = start + n_off  # the prompt ends n_off into the chunk at start (the taps may reach into the chunk before)
        if n_off > chunk:
            continue
        for lo in sorted({start - chunk, start} - {-chunk}):
            hi = lo + chunk
            ids = PT.tap_select_ids(n, lo, min(hi, n), chunk, ROWS, COLS)
            pos = torch.arange(n - 128, n)
            inside = (pos >= max(lo, 0)) & (pos < min(hi, n))
            if not bool(inside.any()):
                assert ids is None
                continue
            for j in range(128):
                holders = [(r, c) for r in range(ROWS) for c in range(COLS) if int(ids[r, c, j]) != B]
                if not bool(inside[j]):
                    assert holders == [], (j, holders)
                    continue
                o = int(pos[j]) - lo
                q = o // B
                assert holders == [(q // COLS, q % COLS)], (j, holders)
                assert int(ids[q // COLS, q % COLS, j]) == o % B


def test_tap_stash_ids_rule():
    """stash row of piece c of position p of user (row r, ud) = 10 (ud 128 + p % 128) + c (tt/prefill_taps.py), user's mesh row only"""
    U, n, user = 2, 1000, 5
    ids = PT.tap_stash_ids(n, user, U, ROWS)
    r, ud = user // U, user % U
    assert (ids[[x for x in range(ROWS) if x != r]] == PT.SKIP).all()
    row = ids[r].reshape(128, 10)
    for j in range(128):
        p = n - 128 + j
        assert row[j].tolist() == [10 * (ud * 128 + p % 128) + c for c in range(10)]
    short = PT.tap_stash_ids(40, 1, U, ROWS)[0].reshape(128, 10)
    assert (short[:88] == PT.SKIP).all() and (short[88:] != PT.SKIP).all()


# ==================================================================================================== PTail end to end on the fake mesh
class _H:
    def __init__(self, streams, pre):
        self.streams, self.pre = streams, pre


def _own(tt, X, chunk, dtype):
    """natural rows [chunk, W] -> P's own rows on the fake mesh (chip (r, c) = block r TP + c)"""
    B = chunk // (ROWS * COLS)
    d = {
        (r, c): tt._round(X[(r * COLS + c) * B : (r * COLS + c + 1) * B].reshape(1, 1, B, -1).clone(), dtype)
        for r in range(ROWS)
        for c in range(COLS)
    }
    return tt._new(d, dtype, "tile")


def _sp_rows(tt, X, chunk):
    """natural rows [chunk, W] -> the SP row layout replicated over TP (the compressor projection p)"""
    S = chunk // ROWS
    d = {(r, c): X[r * S : (r + 1) * S].reshape(1, 1, S, -1).clone() for r in range(ROWS) for c in range(COLS)}
    return tt._new(d, "f32", "tile")


class _Head:
    """rel7's head on the fake: collapse (pre @ streams) -> logits = y @ Wv (full vocab on every chip: the sampler / gather are trivial)"""

    def __init__(self, tt, D, V=97):
        self.tt, self.Wv = tt, torch.randn(D, V)

    def forward(self, streams, pre):
        assert streams.shape == (1, 1, 4, streams.shape[-1]) and pre.shape == (1, 1, 1, 4), (streams.shape, pre.shape)
        return self.tt._new(
            {k: (pre.d[k][0, 0] @ streams.d[k][0, 0] @ self.Wv).reshape(1, 1, 1, -1) for k in streams.d}, "f32", "tile"
        )

    def sample_global(self, logits, mc, ccl):
        return self.tt._new({k: v.reshape(-1).argmax().reshape(1, 1).float() for k, v in logits.d.items()}, "u32", "rm")

    def gather_logits(self, logits):
        return torch.stack([logits.d[(r, 0)].reshape(-1) for r in range(ROWS)])


@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize(
    "chunk,n,split",
    [
        (5120, 5120 * 2 + 77, False),
        (1024, 1024 * 3 + 64, False),
        (2048, 2048 + 2048, False),
        (5120, 100, False),
        (5120, 5120 * 2 + 77, True),  # (T-stair step 0: the zone [7168, 10317) after a short chunk [5120, 7168))
        (5120, 12017, True),
        (4096, 9000, True),
    ],
)
def test_ptail_end_to_end(chunk, n, split, defer, monkeypatch):
    _ptail_e2e(chunk, n, split, defer, monkeypatch)


@pytest.mark.parametrize(
    "chunk,n,split,sizes",
    [
        (5120, 5120 * 2 + 77, False, None),
        (5120, 12017, True, None),  # (T-stair step 0: a short non-zone chunk before the zone)
        (1024, 1024 * 3 + 64, False, None),  # (a zone of 3 chunks: two hold no tap row / not n - 1)
        (1024, 1717, False, (5120, 1024)),  # (the 1024 lane of a multi-size sink)
        (5120, 100, False, (5120, 1024)),
    ],
)
def test_ptail_trace_mode_end_to_end(chunk, n, split, sizes, monkeypatch):
    """PONE_TAIL_TRACE=1 (pone trace B): the per-chunk host half in begin_chunk (select ids, PTail's row words, bookkeeping), the
    in-chunk hooks device-only (taps always in a zone chunk, the projection row by indirect copies), the head row by the same
    words: the same taps / first token / prev_cs as the direct path"""
    _ptail_e2e(chunk, n, split, False, monkeypatch, sizes=sizes, warm_first=True, trace=True)


@pytest.mark.parametrize(
    "chunk,n,start,sizes",
    [
        (5120, 12017, 11264, None),  # (one zone chunk at an off-grid start: 11264 = 2 x 5120 + 1024)
        (5120, 20000, 13312, None),  # (13312 = 2 x 5120 + 3072: a full off-grid zone chunk, then the final partial one)
        (
            5120,
            26624 + 700,
            26624,
            None,
        ),  # (26624 = 11264 + 15360: the same start class as 11264, lcm(5120, 192) = 15360)
        (1024, 2600, 1536, (5120, 1024)),  # (the 1024 lane: 1536 = 1024 + 512, then a partial final chunk)
        (1024, 5300, 4608, (5120, 1024)),  # (4608 = 1536 + 3072: 1536's class, lcm(1024, 192) = 3072)
    ],
)
def test_ptail_trace_mode_off_grid_resume(chunk, n, start, sizes, monkeypatch):
    """trace B step 4 (tail's half): a request resumed at an off-grid start (on the 512 grid, start % chunk != 0) in trace mode: begin_chunk's
    tap select ids / row words of every chunk from ``start``, the device-only hooks, finish's two halves: the direct path's taps / first token
    / prev_cs (the taps' 128 rows all after ``start``)"""
    assert start % 512 == 0 and start % chunk and n - start >= 128
    _ptail_e2e(chunk, n, False, False, monkeypatch, sizes=sizes, warm_first=True, trace=True, start=start)


def test_ptail_trace_mode_off_grid_zone_chunks_run_the_same_ops(monkeypatch):
    """trace B step 4: the tail's ops of a zone chunk (hooks + finish_device) are the same program sequence at an on-grid start, at off-grid
    starts of any class and at a resume's first chunk: no tail op keys the start class (perf-trace's start-class keys come from P's layers)
    """
    monkeypatch.setenv("PONE_TAIL_TRACE", "1")
    monkeypatch.setenv("PONE_TAIL_RESUME_B", "1")
    tt = FakeTT()
    D = 1024
    m = _tap_model(tt, D)

    def scatter(stash, src, ids, base_offset=0):
        for k in stash.d:
            for i, v in enumerate(ids.d[k].reshape(-1).tolist()):
                if v != PT.SKIP:
                    stash.d[k][0, 0, v + base_offset] = src.d[k][0, 0, i]

    tail = PT.PTail(m, 1024, tt=tt, cc=FakeCC(tt), d_model=D)
    tail.scatter = scatter
    tail.page_copy = fake_page_copy(tt)
    tail.page_copy_ind = fake_page_copy_ind(tt, tail)
    tail.warm()  # (the boot order: the sink's programs and its persistent finish outputs before any finish / capture)
    hook_sigs, fin_sigs = set(), set()
    for n, start in ((3136, 0), (2600, 1536), (4700, 4608), (5000, 2560), (3500, 512)):
        plan = PT.zone_plan(n, 1024, R=3072, start=start, carry_from=start or None)
        tail.bind(5, n)
        for lo, hi, last in plan:
            tail.begin_chunk(lo, 1024, last)
            s0 = len(tt.sig)
            for L in (2, 8, 14):
                p = _sp_rows(tt, torch.randn(1024, 1024), 1024)
                tail.proj_rows(L, p, lo)
                tt.deallocate(p)
            if last is None:
                for L in PT.TAP_LAYERS:
                    h = _H(_own(tt, _bf(torch.randn(1024, 4 * D)), 1024, "bf16"), None)
                    tail.layer_in(L, h, lo, hi)
                    tt.deallocate(h.streams)
                hook_sigs.add(tuple(tt.sig[s0:]))
        out = _H(_own(tt, _bf(torch.randn(1024, 4 * D)), 1024, "bf16"), _own(tt, torch.randn(1024, 24), 1024, "f32"))
        s0 = len(tt.sig)
        tok_t, logits = tail.finish_device(out)
        fin_sigs.add(tuple(tt.sig[s0:]))
        tail.finish_host(tok_t, logits, own=False)  # (PTail's persistent outputs)
        tt.deallocate(out.streams)
        tt.deallocate(out.pre)
    assert len(hook_sigs) == 1, f"{len(hook_sigs)} different zone-chunk tail op sequences"
    assert len(fin_sigs) == 1, f"{len(fin_sigs)} different finish_device op sequences"


def test_ptail_trace_mode_hooks_are_device_only_and_position_independent(monkeypatch):
    """trace mode: no host write inside layer_in / proj_rows, and every zone chunk's hook ops (with or without tap rows, holding n - 1
    or not, at any start) are the same program sequence: one trace serves them all; an unprepared zone chunk is refused
    """
    monkeypatch.setenv("PONE_TAIL_TRACE", "1")
    tt = FakeTT()
    D = 1024
    m = _tap_model(tt, D)
    tail = PT.PTail(m, 1024, tt=tt, cc=FakeCC(tt), d_model=D)
    tail.page_copy = fake_page_copy(tt)
    tail.page_copy_ind = fake_page_copy_ind(tt, tail)
    writes = []
    real_w = tt.copy_host_to_device_tensor
    tt.copy_host_to_device_tensor = lambda h, d: (writes.append(1), real_w(h, d))[1]
    sigs = []
    for n in (1024 * 3 + 64, 2900):
        plan = PT.zone_plan(n, 1024, R=3072)
        tail.bind(5, n)
        for lo, hi, last in plan:
            tail.begin_chunk(lo, 1024, last)
            w0, s0 = len(writes), len(tt.sig)
            for L in (2, 8, 14):
                p = _sp_rows(tt, torch.randn(1024, 1024), 1024)
                tail.proj_rows(L, p, lo)
                tt.deallocate(p)
            for L in PT.TAP_LAYERS:
                if last is None:
                    h = _H(_own(tt, _bf(torch.randn(1024, 4 * D)), 1024, "bf16"), None)
                    tail.layer_in(L, h, lo, hi)
                    tt.deallocate(h.streams)
            assert len(writes) == w0, f"a host write inside the chunk at {lo}"
            if last is None:
                sigs.append(tuple(tt.sig[s0:]))
            else:
                assert len(tt.sig) == s0, "a non-zone chunk runs tail ops (trace A's graph would change)"
        tail.unbind()
    assert len(sigs) >= 4 and all(x == sigs[0] for x in sigs), "zone chunks differ in their tail ops"
    tail.bind(5, 1500)
    h = _H(_own(tt, _bf(torch.randn(1024, 4 * D)), 1024, "bf16"), None)
    with pytest.raises(RuntimeError, match="not prepared"):  # allow-pytest.raises: host error, G0
        tail.layer_in(37, h, 1024, 1500)
    tail.unbind()


@pytest.mark.parametrize(
    "chunk,n,split,warm_first",
    [
        (1024, 1717, False, True),  # (the 1024 lane: a cold request <= 2048, the taps across its two chunks)
        (1024, 1024 + 64, False, False),
        (1024, 600, False, True),  # (one partial chunk)
        (5120, 12017, True, True),  # (the main size of the same multi-size sink)
    ],
)
def test_ptail_multi_size(chunk, n, split, warm_first, monkeypatch):
    """pone M1, the 1024 lane: ONE sink built for sizes (5120, 1024) (PONE_P_SIZES) serves a request at either size, bound with
    bind(chunk=): the same taps / first token / prev_cs as a sink built for that size alone; warm builds both geometries first
    """
    _ptail_e2e(chunk, n, split, False, monkeypatch, sizes=(5120, 1024), warm_first=warm_first)


def test_ptail_multi_size_refusals():
    """a size not built is refused at bind; a chunk of another size than the bound one is refused at the tap hook (its own rows would be
    read as the bound geometry's); the geometry returns to the main size after a request"""
    tt = FakeTT()
    m, D = _tap_model(tt), 1024
    tail = PT.PTail(m, 5120, tt=tt, cc=FakeCC(tt), d_model=D, sizes=(1024,))
    assert tail.sizes == (5120, 1024) and tail.chunk == 5120 and tail.B == 160
    with pytest.raises(ValueError, match="not built"):  # allow-pytest.raises: host error, G0
        tail.bind(5, 2000, chunk=2048)
    assert tail.req is None
    tail.bind(5, 1717, chunk=1024)
    assert (tail.chunk, tail.B) == (1024, 32)
    wrong = _H(_own(tt, _bf(torch.randn(5120, 4 * D)), 5120, "bf16"), None)  # (a 5120 chunk's own rows: 160 a chip)
    with pytest.raises(RuntimeError, match="own rows"):  # allow-pytest.raises: host error, G0
        tail.layer_in(37, wrong, 1024, 1717)
    tail.unbind()
    assert (tail.chunk, tail.B, tail.req) == (5120, 160, None)


def test_ptail_trace_mode_finish_device_is_request_independent(monkeypatch):
    """trace mode, part 4: finish_device (taps scatter, head row, sample, prev_cs) makes no host write and runs the same op sequence for
    requests of different users, lengths and final-chunk starts (its inputs are device data written at bind / begin_chunk): one finish
    trace per final-chunk key serves every request; finish_host reads after it"""
    monkeypatch.setenv("PONE_TAIL_TRACE", "1")
    tt = FakeTT()
    D = 1024
    m = _tap_model(tt, D)

    def scatter(stash, src, ids, base_offset=0):
        for k in stash.d:
            for i, v in enumerate(ids.d[k].reshape(-1).tolist()):
                if v != PT.SKIP:
                    stash.d[k][0, 0, v + base_offset] = src.d[k][0, 0, i]

    tail = PT.PTail(m, 1024, tt=tt, cc=FakeCC(tt), d_model=D)
    tail.scatter = scatter
    tail.page_copy = fake_page_copy(tt)
    tail.page_copy_ind = fake_page_copy_ind(tt, tail)
    tail.warm()  # (the boot order: the persistent finish outputs exist before any finish / capture)
    writes = []
    real_w = tt.copy_host_to_device_tensor
    tt.copy_host_to_device_tensor = lambda h, d: (writes.append(1), real_w(h, d))[1]
    sigs, toks = [], []
    for user, n in ((5, 1717), (2, 700), (7, 3100)):
        plan = PT.zone_plan(n, 1024, R=3072)
        tail.bind(user, n)
        for lo, hi, last in plan:
            tail.begin_chunk(lo, 1024, last)
            for L in (2, 8, 14):
                p = _sp_rows(tt, torch.randn(1024, 1024), 1024)
                tail.proj_rows(L, p, lo)
                tt.deallocate(p)
        lo = plan[-1][0]
        out = _H(_own(tt, _bf(torch.randn(1024, 4 * D)), 1024, "bf16"), _own(tt, torch.randn(1024, 24), 1024, "f32"))
        w0, s0, live0 = len(writes), len(tt.sig), set(tt.live)
        tok_t, logits = tail.finish_device(out)
        assert len(writes) == w0, "a host write inside finish_device"
        assert (tok_t, logits) == tail._outs, "finish_device's outputs are not PTail's persistent buffers"
        assert set(tt.live) == live0, "finish_device left a buffer allocated (a capture would keep it: trackgate)"
        sigs.append(tuple(tt.sig[s0:]))
        tok, row = tail.finish_host(tok_t, logits, own=False)
        toks.append(tok)
        assert m.tap_n[user] == n and tail.req is None
        tt.deallocate(out.streams)
        tt.deallocate(out.pre)
    assert all(x == sigs[0] for x in sigs), "finish_device's ops differ between requests"


def _fin_tail(tt, m, D):
    def scatter(stash, src, ids, base_offset=0):
        for k in stash.d:
            for i, v in enumerate(ids.d[k].reshape(-1).tolist()):
                if v != PT.SKIP:
                    stash.d[k][0, 0, v + base_offset] = src.d[k][0, 0, i]

    tail = PT.PTail(m, 1024, tt=tt, cc=FakeCC(tt), d_model=D)
    tail.scatter = scatter
    tail.page_copy = fake_page_copy(tt)
    tail.page_copy_ind = fake_page_copy_ind(tt, tail)
    return tail


def _fin_out(tt, D, seed):
    g = torch.Generator().manual_seed(seed)
    return _H(
        _own(tt, _bf(torch.randn(1024, 4 * D, generator=g)), 1024, "bf16"),
        _own(tt, torch.randn(1024, 24, generator=g), 1024, "f32"),
    )


def test_ptail_trace_mode_finish_outputs_are_persistent(monkeypatch):
    """trackgate (coordinator 12-04): a +fin trace kept its token and logits, DRAM buffers allocated inside its capture (after rel7's first
    capture) and alive at rel7's replays. Now the warm (before rel7's first capture) makes PTail's two persistent output buffers once (and
    their copy programs) and checks the copies bitwise; finish_device copies into them and frees its own: inside a capture nothing stays
    allocated, the outputs are the same two buffers for every request, and their values are the fresh computation's"""
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PTS

    monkeypatch.setenv("PONE_TAIL_TRACE", "1")
    tt = FakeTT()
    D = 1024
    m = _tap_model(tt, D)
    tail = _fin_tail(tt, m, D)
    assert tail._outs is None
    s0 = len(tt.sig)
    tail.warm()
    assert tail._outs is not None and all(t.is_allocated() for t in tail._outs)
    warm_copies = [
        x
        for x in tt.sig[s0:]
        if x[0] == "copy" and x[2] in ("u32", "f32") and x[1] in (tail._outs[0].shape, tail._outs[1].shape)
    ]
    assert len(warm_copies) >= 2, "the warm did not build the output copies' programs"
    outs = tail._outs
    vals = []
    for user, n, seed in ((5, 1717, 1), (2, 700, 2)):
        tail.bind(user, n)
        out = _fin_out(tt, D, seed)
        live0 = set(tt.live)
        monkeypatch.setattr(PTS, "CAPTURING", [True])  # (as inside PTraceSet.capture)
        try:
            tok_t, logits = tail.finish_device(out)
        finally:
            monkeypatch.setattr(PTS, "CAPTURING", [False])
        assert (tok_t, logits) == outs and tail._outs is outs, "a new output pair"
        assert set(tt.live) == live0, "finish_device left a buffer allocated: a capture would keep it"
        vals.append((tok_t.d[(0, 0)].clone(), logits.d[(0, 0)].clone()))
        tail.finish_host(tok_t, logits, own=False)
        assert all(t.is_allocated() for t in outs), "the host half freed PTail's outputs"
        tt.deallocate(out.streams)
        tt.deallocate(out.pre)
    assert not torch.equal(vals[0][1], vals[1][1]), "the second finish did not write the shared buffers"


def test_ptail_trace_mode_finish_outputs_match_the_fresh_ones(monkeypatch):
    """the persistent outputs hold exactly the fresh token / logits: the same request through a tail whose copies are skipped (its outputs
    left as the head made them) gives the same values"""
    monkeypatch.setenv("PONE_TAIL_TRACE", "1")
    tt = FakeTT()
    D = 1024
    m = _tap_model(tt, D)
    a = _fin_tail(tt, m, D)
    a.warm()
    a.bind(5, 1717)
    out = _fin_out(tt, D, 7)
    tok_a, lg_a = a.finish_device(out)
    got = (tok_a.d[(0, 0)].clone(), lg_a.d[(0, 0)].clone())
    a.finish_host(tok_a, lg_a, own=False)
    b = _fin_tail(tt, m, D)
    b._persist_outs = lambda tok_t, logits: (tok_t, logits)  # (the old path: the head's own tensors)
    b.bind(5, 1717)
    tok_b, lg_b = b.finish_device(out)
    assert torch.equal(got[0], tok_b.d[(0, 0)]) and torch.equal(got[1], lg_b.d[(0, 0)])


def test_ptail_trace_mode_finish_outputs_refused_inside_a_capture(monkeypatch):
    """no warm before the capture (a boot order error): the first finish would make the persistent outputs inside the capture: refused"""
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PTS

    monkeypatch.setenv("PONE_TAIL_TRACE", "1")
    tt = FakeTT()
    D = 1024
    m = _tap_model(tt, D)
    tail = _fin_tail(tt, m, D)
    tail.bind(5, 1717)
    monkeypatch.setattr(PTS, "CAPTURING", [True])
    with pytest.raises(RuntimeError, match="before any capture"):  # allow-pytest.raises: --noconftest G0
        tail.finish_device(_fin_out(tt, D, 3))
    assert tail._outs is None


def test_ptail_trace_mode_finish_outputs_checked_once(monkeypatch):
    """the first allocation checks the copies bitwise (a device read, at the boot warm): a copy that does not reproduce its source is refused"""
    monkeypatch.setenv("PONE_TAIL_TRACE", "1")
    tt = FakeTT()
    D = 1024
    m = _tap_model(tt, D)
    tail = _fin_tail(tt, m, D)
    real = tt.copy

    def bad_copy(src, dst):
        real(src, dst)
        if dst.dtype == "f32" and dst.shape[-1] == 97:  # (the logits' copy)
            for k in dst.d:
                dst.d[k].add_(1.0)

    tt.copy = bad_copy
    with pytest.raises(RuntimeError, match="differ from their sources"):  # allow-pytest.raises: --noconftest G0
        tail.warm()


def test_ptail_trace_mode_deferred_read_survives_the_next_finish(monkeypatch):
    """DSV41_PONE_DEFER_READ=1 with the shared output buffers: request A's PendingFirst reads (enqueued right behind A's finish; the fake's
    from_device copies at the call, as the command queue orders the read before B's finish) still give A's token after B's finish wrote
    the same buffers"""
    monkeypatch.setenv("PONE_TAIL_TRACE", "1")
    monkeypatch.setenv("DSV41_PONE_DEFER_READ", "1")
    tt = FakeTT()
    tt.from_device = lambda t, blocking=True: tt._new({k: v.clone() for k, v in t.d.items()}, t.dtype, t.layout)
    tt.record_event = lambda md, cq: "ev"
    tt.event_synchronize = lambda ev: None
    D = 1024
    m = _tap_model(tt, D)
    tail = _fin_tail(tt, m, D)
    tail.warm()
    res, want = [], []
    for user, n, seed in ((5, 1717, 11), (2, 700, 12)):
        tail.bind(user, n, want_logits=True)
        out = _fin_out(tt, D, seed)
        tok_t, logits = tail.finish_device(out)
        want.append((int(tok_t.d[(0, 0)].reshape(-1)[0]), logits.d[(0, 0)].reshape(-1).clone()))
        res.append(tail.finish_host(tok_t, logits, own=False))
        tt.deallocate(out.streams)
        tt.deallocate(out.pre)
    for r, (tok, lg) in zip(res, want):
        t, row = r.result()
        assert t == tok and torch.equal(row, lg)
    assert all(t.is_allocated() for t in tail._outs)


def _outs_uids(tail) -> set:
    """the buffer ids of PTail's persistent finish outputs (trace mode, made by the warm / the first eager finish)"""
    return {t.buf.uid for t in (tail._outs or ())}


def _tap_model(tt, D=1024, U=2):
    pieces = D // PT.ROW_W
    S10 = U * 128 * pieces
    m = types.SimpleNamespace(md=types.SimpleNamespace(shape=(ROWS, COLS)), U=U, tap_n={}, mc=None, ccl=None)
    m.sink = types.SimpleNamespace(
        taps=types.SimpleNamespace(
            Ud=U,
            S10=S10,
            stash=tt.from_torch(
                torch.zeros(ROWS, 1, 3 * S10, PT.ROW_W),
                dtype="bf16",
                layout="rm",
                device=1,
                mesh_mapper=("shard", (0, None)),
            ),
        )
    )
    m.attns = {
        L: types.SimpleNamespace(
            prev_cs=tt.from_torch(
                torch.zeros(1, 1, ROWS * U, 1024),
                dtype="f32",
                layout="tile",
                device=1,
                mesh_mapper=("shard", (2, None)),
            )
        )
        for L in (2, 8, 14)
    }
    m.head = _Head(tt, D)
    return m


def _ptail_e2e(chunk, n, split, defer, monkeypatch, sizes=None, warm_first=False, trace=False, start=0):
    # (defer: DSV41_PONE_DEFER_READ=1, pone wire: the first token / logits read non-blocking, resolved by PendingFirst.result())
    monkeypatch.setenv("DSV41_PONE_DEFER_READ", "1" if defer else "0")
    monkeypatch.setenv("PONE_TAIL_TRACE", "1" if trace else "0")
    torch.manual_seed(1)
    tt = FakeTT()
    if defer:  # (the fake's data is in place at once: the read hands the tensor itself, the event is a no-op)
        tt.from_device = lambda t, blocking=True: t
        tt.record_event = lambda md, cq: "ev"
        tt.event_synchronize = lambda ev: None
    cc = FakeCC(tt)
    D, U, user = 1024, 2, 5  # (D small: 2 stash pieces a token; the logic is width-free)
    pieces = D // PT.ROW_W
    S10 = U * 128 * pieces
    m = types.SimpleNamespace(md=types.SimpleNamespace(shape=(ROWS, COLS)), U=U, tap_n={}, mc=None, ccl=None)
    m.sink = types.SimpleNamespace(
        taps=types.SimpleNamespace(
            Ud=U,
            S10=S10,
            stash=tt.from_torch(
                torch.zeros(ROWS, 1, 3 * S10, PT.ROW_W),
                dtype="bf16",
                layout="rm",
                device=1,
                mesh_mapper=("shard", (0, None)),
            ),
        )
    )
    cs0 = torch.randn(1, 1, ROWS * U, 1024)
    m.attns = {
        L: types.SimpleNamespace(
            prev_cs=tt.from_torch(cs0.clone(), dtype="f32", layout="tile", device=1, mesh_mapper=("shard", (2, None)))
        )
        for L in (2, 8, 14)
    }
    m.attns[20] = types.SimpleNamespace()
    m.head = _Head(tt, D)
    if sizes:  # (one sink for every size: the main is the largest, this request binds its own)
        tail = PT.PTail(m, max(sizes), tt=tt, cc=cc, d_model=D, sizes=sizes)
        assert chunk in tail.sizes
    else:
        tail = PT.PTail(m, chunk, tt=tt, cc=cc, d_model=D)

    def scatter(stash, src, ids, base_offset=0):
        tt._need(stash, src, ids)
        for k in stash.d:
            for i, v in enumerate(ids.d[k].reshape(-1).tolist()):
                if v != PT.SKIP:
                    stash.d[k][0, 0, v + base_offset] = src.d[k][0, 0, i]

    tail.scatter = scatter
    tail.page_copy = fake_page_copy(tt)
    tail.page_copy_ind = fake_page_copy_ind(tt, tail)
    assert tail.trace == trace
    persistent = set(tt.live)
    # the request's natural-order data
    S = -(-n // chunk) * chunk + chunk  # (a split grid's chunks start off the chunk grid: rows to lo + chunk)
    streams = {L: _bf(torch.randn(S, 4 * D)) for L in PT.TAP_LAYERS}
    last_streams = _bf(torch.randn(S, 4 * D))
    pre = torch.randn(S, 24)
    proj = {L: torch.randn(S, 1024) for L in (2, 8, 14)}
    if (
        start
    ):  # (a request resumed at ``start`` with its decoder carry restored: apc's resume contract row 6, trace B step 4's off-grid case)
        monkeypatch.setenv("PONE_TAIL_RESUME_B", "1")
    plan = PT.zone_plan(n, chunk, R=3072, split=split, start=start, carry_from=start or None)
    assert plan[0][0] == start
    assert not split or sum(1 for *_, last in plan if last is None) == 1
    if warm_first:  # (every size's programs before the request, as before rel7's first capture)
        tail.warm(pre_w=24)
        assert (tail._outs is not None) == trace  # (trace mode: the persistent finish outputs, made by the warm)
        assert set(tt.live) == persistent | _outs_uids(tail), "warm left temporaries"
        assert (tail.chunk, tail.req) == (tail.main, None)
        assert all(float(b.d[(0, 0)].abs().sum()) == 0 for b in tail.tap_buf) and m.tap_n == {}
    tail.bind(user, n, want_logits=defer, chunk=chunk if sizes else None)
    assert (tail.chunk, tail.B) == (chunk, chunk // (ROWS * COLS))
    out = None
    for lo, hi, last in plan:
        tail.begin_chunk(lo, chunk, last)  # (P's begin_chunk hook: a no-op on the direct path)
        for L in (2, 8, 14):
            p = _sp_rows(tt, proj[L][lo : lo + chunk], chunk)
            tail.proj_rows(L, p, lo)
            tt.deallocate(p)
        for L in PT.TAP_LAYERS:
            h = _H(_own(tt, streams[L][lo : lo + chunk], chunk, "bf16"), None) if last is None else object()
            tail.layer_in(L, h, lo, hi)
            if last is None:
                assert h.streams.is_allocated()
                tt.deallocate(h.streams)
        if lo == plan[-1][0]:
            out = _H(
                _own(tt, last_streams[lo : lo + chunk], chunk, "bf16"), _own(tt, pre[lo : lo + chunk], chunk, "f32")
            )
    res = tail.finish(out, plan[-1][0])
    assert isinstance(res, PT.PendingFirst) == defer
    tok, row = res.result() if defer else res
    assert out.streams.is_allocated() and out.pre.is_allocated()  # (the caller's: never freed by the sink)
    tt.deallocate(out.streams)
    tt.deallocate(out.pre)
    assert (tail._outs is not None) == trace
    assert set(tt.live) == persistent | _outs_uids(tail), f"temporaries left: {len(set(tt.live) - persistent)}"
    # ---- taps: the user's mesh row, all columns; nothing else written
    r, ud = user // U, user % U
    assert m.tap_n == {user: n}
    for li, L in enumerate(PT.TAP_LAYERS):
        x = streams[L]
        for j in range(128):
            p = n - 128 + j
            if p < 0:
                continue
            want = _bf((((x[p, :D] + x[p, D : 2 * D]) + (x[p, 2 * D : 3 * D] + x[p, 3 * D :])) * 0.25))
            base = li * S10 + pieces * (ud * 128 + p % 128)
            for c in range(COLS):
                got = tt.to_torch(tt.get_device_tensors(m.sink.taps.stash)[r * COLS + c])[
                    0, 0, base : base + pieces
                ].reshape(-1)
                assert torch.equal(got, want), (li, j, c)
    written = 0
    for k, v in m.sink.taps.stash.d.items():
        nz = v.abs().sum(-1).ne(0).sum().item()
        if k[0] != r:
            assert nz == 0, k
        else:
            written = max(written, nz)
    assert written <= 3 * min(n, 128) * pieces
    # ---- first token: the head on row n - 1 (streams + pre of the holding chip)
    y = pre[n - 1, :4] @ last_streams[n - 1].reshape(4, D)
    assert tok == int((y @ m.head.Wv).argmax()) and (row is None) != defer
    assert row is None or int(row.argmax()) == tok
    # ---- prev_cs: the user's row = the projection row n - 1, every other row unchanged
    for L in (2, 8, 14):
        for k, v in m.attns[L].prev_cs.d.items():
            ref = cs0[0, 0, k[0] * U : (k[0] + 1) * U].clone()
            if k[0] == r:
                ref[ud] = proj[L][n - 1]
            assert torch.equal(v[0, 0], ref), (L, k)
    # ---- the buffers are zero again for the next request
    assert all(float(b.d[(0, 0)].abs().sum()) == 0 for b in tail.tap_buf)
    assert tail.chunk == tail.main and tail.req is None  # (back at the main geometry)


def test_ptail_refuses_missing_prev_cs_row():
    tt = FakeTT()
    m = types.SimpleNamespace(md=types.SimpleNamespace(shape=(ROWS, COLS)), U=2, tap_n={}, mc=None, ccl=None, sink=None)
    m.attns = {
        2: types.SimpleNamespace(
            prev_cs=tt.from_torch(
                torch.zeros(1, 1, ROWS * 2, 1024),
                dtype="f32",
                layout="tile",
                device=1,
                mesh_mapper=("shard", (2, None)),
            )
        )
    }
    m.head = _Head(tt, 1024)
    tail = PT.PTail(m, 1024, tt=tt, cc=FakeCC(tt), d_model=1024)
    tail.page_copy = fake_page_copy(tt)
    assert tail.tap_buf == [] and tail.cs_layers == (2,)
    tail.bind(0, 1000)
    out = _H(_own(tt, _bf(torch.randn(1024, 4096)), 1024, "bf16"), _own(tt, torch.randn(1024, 24), 1024, "f32"))
    with raises(RuntimeError, match="no projection row of layer 2"):
        tail.finish(out, 0)


# ==================================================================================================== run_request (the model-direct driver)
class _FakeP:
    """P's model surface run_request uses; ``layer`` calls the tail hook as TtDS41Model.layer does"""

    def __init__(self, chunk, fail_at=None):
        from models.demos.deepseek_v41_flash_d_p.tt import tail_api

        self.tail_api, self.chunk, self.fail_at = tail_api, chunk, fail_at
        self.layers, self.decoder = list(range(40)), list(range(20, 40))
        self.begins, self.freed, self.n_h = [], [], 0

    def exact_rows(self):
        return len(self.decoder) * 127 + 128

    def begin_chunk(self, ids, lo, last=None, valid=None):
        self.begins.append((lo, last))

    def embed(self, ids, lo):
        self.n_h += 1
        return ("h", lo, -1, self.n_h)

    def layer(self, i, h, lo, st, end=None):
        if self.tail_api._sink is not None:
            self.tail_api.layer_in(i, h, lo, end)
        if self.fail_at == (lo, i):
            raise RuntimeError("device error")
        self.n_h += 1
        return ("h", lo, i, self.n_h)

    def free(self, h):
        self.freed.append(h)


class _State:
    def __init__(self):
        self.notes = []

    def note_tokens(self, ids, lo, hi):
        self.notes.append((lo, hi))


class _Sink:
    def __init__(self):
        self.calls = []

    def bind(self, user, n, want_logits, dry=False, chunk=None):
        self.calls.append(("bind", user, n, want_logits))
        self.bound_chunk = chunk  # (run_request binds at the model's chunk size: a PONE_P_SIZES sibling's own geometry)

    def layer_in(self, i, h, lo, end):
        if i in PT.TAP_LAYERS:
            self.calls.append(("in", i, lo, end))

    def proj_rows(self, *a):
        pass

    def finish(self, out, lo):
        self.calls.append(("finish", out, lo))
        return 7, None

    def unbind(self):
        self.calls.append(("unbind",))


@pytest.mark.parametrize("chunk,n", [(5120, 12017), (5120, 10317), (1024, 5000), (5120, 300)])
def test_run_request(chunk, n):
    from models.demos.deepseek_v41_flash_d_p.tt import tail_api

    p, st, sink = _FakeP(chunk), _State(), _Sink()
    prev = tail_api.install("outer")
    try:
        tok, row, plan = PT.run_request(p, st, torch.arange(n), n, sink, user=3, want_logits=True)
        assert tail_api.active() == "outer"  # (restored)
    finally:
        tail_api.install(prev)
    assert tok == 7 and row is None and plan == PT.zone_plan(n, chunk)
    assert p.begins == [(lo, last) for lo, _, last in plan] and st.notes == [(lo, hi) for lo, hi, _ in plan]
    assert sink.calls[0] == ("bind", 3, n, True)
    assert sink.bound_chunk == chunk  # (bound at the model's own size)
    fin = sink.calls[-1]
    assert fin[0] == "finish" and fin[2] == plan[-1][0] and fin[1][1:3] == (plan[-1][0], 39), fin
    # the tap layers' inputs were offered on every chunk (the sink filters), in layer order
    ins = [c for c in sink.calls if c[0] == "in"]
    assert ins == [("in", i, lo, hi) for lo, hi, _ in plan for i in PT.TAP_LAYERS]
    # every chunk's boundary freed except the one handed to finish, which run_request frees after it
    assert fin[1] in p.freed and p.freed.count(fin[1]) == 1


def test_run_request_error_unbinds():
    from models.demos.deepseek_v41_flash_d_p.tt import tail_api

    p, st, sink = _FakeP(5120, fail_at=(5120, 30)), _State(), _Sink()
    prev = tail_api.install(None)
    try:
        with raises(RuntimeError, match="device error"):
            PT.run_request(p, st, torch.arange(12017), 12017, sink)
        assert tail_api.active() is None
    finally:
        tail_api.install(prev)
    assert sink.calls[-1] == ("unbind",) and not any(c[0] == "finish" for c in sink.calls)


# ==================================================================================================== zone exactness (uniform vs staircase, CPU)
NS_EXACT = [3073, 3200, 5120, 5121, 7000, 8191, 10240 + 33, 12017, 65536 + 4095, 1048000, 1048575]


@pytest.mark.parametrize("n", NS_EXACT)
@pytest.mark.parametrize("l20_window", [False, True])
def test_uniform_zone_exact(n, l20_window):
    r = PT.tail_exact(n, PT.layer_starts(n, 5120, "uniform"), l20_window)
    assert r["window_rows"] and r["taps"] and r["last128"] and r["first_token"], (n, r["e"][38], r["e"][39])


@pytest.mark.parametrize("n", NS_EXACT + [1024, 2048, 3072, 100])
@pytest.mark.parametrize("l20_window", [False, True])
def test_stair_zone_exact(n, l20_window):
    """the regrouped staircase (20-24 on 3072, 25-32 on 2048, 33-39 on 1024) is exact on everything decode and the drafter read, with no
    carry pass, whether or not layer 20's window is complete (P's kv_only pass writes no window KV: l20_window=False is today's code)
    """
    st = PT.layer_starts(n, mode="stair")
    r = PT.tail_exact(n, st, l20_window)
    assert r["window_rows"] and r["taps"] and r["last128"] and r["first_token"], (
        n,
        {L: n - r["e"][L] for L in (24, 32, 39)},
    )
    if (
        n > 3072 and n % 32 == 0
    ):  # (the coordinator's numbers: exact rows of layers 24 / 32 / 39; a step at position 0 is exact everywhere)
        assert n - r["e"][24] == 3072 - (4 if l20_window else 5) * 127
        assert n - r["e"][32] >= 1024 and n - r["e"][39] >= 128
        if not l20_window:
            assert (n - r["e"][32], n - r["e"][39]) == (2048 - 8 * 127, 1024 - 7 * 127) == (1032, 135)


def test_stair_rows_and_offbyone_grouping_fails():
    n = 100 * 1024
    uni = PT.tail_exact(n, {L: n - 3072 for L in range(20, 40)})
    st = PT.tail_exact(n, PT.layer_starts(n, mode="stair"))
    assert (uni["rows"], st["rows"]) == (20 * 3072, 5 * 3072 + 8 * 2048 + 7 * 1024) == (61440, 38912)  # -37 % [C]
    # the first grouping (20-23 / 24-31 / 32-39) with truncated windows leaves layer 39 exact on its last 8 rows only: a hole
    bad = ((tuple(range(20, 24)), 3072), (tuple(range(24, 32)), 2048), (tuple(range(32, 40)), 1024))
    b = PT.tail_exact(n, PT.layer_starts(n, mode="stair", steps=bad))
    assert not b["last128"] and n - b["e"][39] == 1024 - 8 * 127 == 8


def test_decoder_halo_exactness_for_apc():
    """Ph2 input (APC publish of layers 20-39's halos at a block end h < n): a halo at h needs every decoder layer's window rows
    [h - 128, h) exact. Report how far back from n that holds: uniform zone vs staircase (the staircase shrinks it to the tip).
    """
    n = 64 * 1024 + 300
    for mode, want in (("uniform", None), ("stair", None)):
        r = PT.tail_exact(n, PT.layer_starts(n, mode=mode))
        lo = max(r["e"][L - 1] for L in range(21, 40))  # every decoder layer's input exact from here
        back = n - (lo + 128)  # a halo at h is exact for h >= lo + 128
        if mode == "stair":
            assert (
                back < 256
            )  # (the tip only: 134 rows + the 32-alignment of the last step; a block end further back has inexact decoder halos)
        else:
            assert back >= 512  # (uniform R = 3072: halos at block ends up to ~n - 512 and more are exact)


# ==================================================================================================== T-stair anchored at the APC tip (apc F-A13)
@pytest.mark.parametrize("d", [0, 100, 134, 159, 160, 287, 288, 415, 416, 511])
def test_stair_tip_anchored(d):
    """the cheapest legal per-layer shapes with decode exact at n AND the tip's part-B halo exact (apc PONE_APC_B_RULE=tip): the step
    boundaries move with d = n - tip (layers move from the 1024 step into the 3072 step), never more than 45,056 rows"""
    n = 100 * 1024 + d
    rows, seq = PT.stair_search(n)
    starts = {L: max(0, (n - x) // 32 * 32) for L, x in seq.items()}
    r = PT.tail_exact(n, starts)
    assert r["window_rows"] and r["taps"] and r["last128"] and PT.halo_exact(n, starts, PT.tip_of(n))
    k3 = 5 + (d >= 160) + (d >= 288) + (d >= 416)  # layers on 3072 (the rest: 8 on 2048, 20 - 8 - k3 on 1024)
    assert sorted(seq.values(), reverse=True) == [3072] * k3 + [2048] * 8 + [1024] * (12 - k3), (d, seq)
    assert rows == 38912 + 2048 * (k3 - 5) <= 45056
    # the n-anchored staircase misses the tip's halo once d > 134 + its last step's 32-alignment slack (apc: ~74 % of prompts)
    st = PT.layer_starts(n, mode="stair")
    assert PT.halo_exact(n, st, PT.tip_of(n)) == (d <= 134 + (n - 1024) % 32)


# ==================================================================================================== position-independent row select (wire F-W2)
def _tail_for_rows(chunk=5120, D=256):
    tt = FakeTT()
    m = types.SimpleNamespace(
        md=types.SimpleNamespace(shape=(ROWS, COLS)), U=2, tap_n={}, mc=None, ccl=None, sink=None, attns={}
    )
    m.head = _Head(tt, D)
    tail = PT.PTail(m, chunk, tt=tt, cc=FakeCC(tt), d_model=D)
    tail.page_copy = fake_page_copy(tt)
    return tt, tail


@pytest.mark.parametrize("chunk", [1024, 5120])
def test_row_select_position_independent(chunk):
    """_row issues the same ops with the same static arguments for every position (the offsets are page-copy runtime values): no program
    is built for a new position after rel7's capture; and it returns the right row, exactly, for bf16 and fp32 (any dtype: data moves)
    """
    tt, tail = _tail_for_rows(chunk)
    torch.manual_seed(3)
    for own, dtype, W in ((True, "bf16", 4 * 256), (True, "f32", 24), (False, "f32", 1024)):
        rows = chunk if own else chunk
        X = torch.randn(rows, W)
        sigs = []
        for start, pos in ((0, 5), (0, chunk - 1), (chunk, chunk + 37), (2 * chunk, 2 * chunk + chunk // 2 + 3)):
            t = _own(tt, X, chunk, dtype) if own else _sp_rows(tt, X, chunk)
            tt.sig = []
            out = tail._row(t, pos, start, own)
            sigs.append(list(tt.sig))
            want = FakeTT._round(X[pos - start].clone(), dtype)
            for k, v in out.d.items():
                assert torch.equal(v.reshape(-1)[:W], want), (own, dtype, pos, k)
            assert t.is_allocated()
            tt.deallocate(out)
            tt.deallocate(t)
        assert all(sg == sigs[0] for sg in sigs), (own, dtype)


def test_warm_writes_nothing():
    tt = FakeTT()
    D, U = 1024, 2
    S10 = U * 128 * (D // PT.ROW_W)
    m = types.SimpleNamespace(md=types.SimpleNamespace(shape=(ROWS, COLS)), U=U, tap_n={}, mc=None, ccl=None)
    stash0 = torch.randn(ROWS, 1, 3 * S10, PT.ROW_W)
    m.sink = types.SimpleNamespace(
        taps=types.SimpleNamespace(
            Ud=U,
            S10=S10,
            stash=tt.from_torch(stash0.clone(), dtype="bf16", layout="rm", device=1, mesh_mapper=("shard", (0, None))),
        )
    )
    cs0 = torch.randn(1, 1, ROWS * U, 1024)
    m.attns = {
        L: types.SimpleNamespace(
            prev_cs=tt.from_torch(cs0.clone(), dtype="f32", layout="tile", device=1, mesh_mapper=("shard", (2, None)))
        )
        for L in (2, 8, 14)
    }
    m.head = _Head(tt, D)
    tail = PT.PTail(m, 5120, tt=tt, cc=FakeCC(tt), d_model=D)
    tail.page_copy = fake_page_copy(tt)

    def scatter(stash, src, ids, base_offset=0):
        for k in stash.d:
            for i, v in enumerate(ids.d[k].reshape(-1).tolist()):
                if v != PT.SKIP:
                    stash.d[k][0, 0, v + base_offset] = src.d[k][0, 0, i]

    tail.scatter = scatter
    persistent = set(tt.live)
    tail.warm()
    # (no temporary left; trace mode: + the persistent finish outputs)
    assert set(tt.live) == persistent | _outs_uids(tail)
    assert m.tap_n == {}
    for k, v in m.sink.taps.stash.d.items():
        assert torch.equal(v, FakeTT._round(stash0.chunk(ROWS, 0)[k[0]].clone(), "bf16")), k
    for L in (2, 8, 14):
        for k, v in m.attns[L].prev_cs.d.items():
            assert torch.equal(v, cs0.chunk(ROWS, 2)[k[0]]), (L, k)
    assert all(float(b.d[(0, 0)].abs().sum()) == 0 for b in tail.tap_buf)


# ==================================================================================================== warm covers a request's programs (G2a tracker miss, 12-03)
def _sink_for_warm(chunk=1024, D=1024):
    tt = FakeTT()
    U = 2
    S10 = U * 128 * (D // PT.ROW_W)
    m = types.SimpleNamespace(md=types.SimpleNamespace(shape=(ROWS, COLS)), U=U, tap_n={}, mc=None, ccl=None)
    m.sink = types.SimpleNamespace(
        taps=types.SimpleNamespace(
            Ud=U,
            S10=S10,
            stash=tt.from_torch(
                torch.zeros(ROWS, 1, 3 * S10, PT.ROW_W),
                dtype="bf16",
                layout="rm",
                device=1,
                mesh_mapper=("shard", (0, None)),
            ),
        )
    )
    m.attns = {
        L: types.SimpleNamespace(
            prev_cs=tt.from_torch(
                torch.randn(1, 1, ROWS * U, 1024),
                dtype="f32",
                layout="tile",
                device=1,
                mesh_mapper=("shard", (2, None)),
            )
        )
        for L in (2, 8, 14)
    }
    m.head = _Head(tt, D)
    tail = PT.PTail(m, chunk, tt=tt, cc=FakeCC(tt), d_model=D)
    tail.page_copy = fake_page_copy(tt)

    def scatter(stash, src, ids, base_offset=0):
        tt.sig.append(("scatter", src.shape))
        for k in stash.d:
            for i, v in enumerate(ids.d[k].reshape(-1).tolist()):
                if v != PT.SKIP:
                    stash.d[k][0, 0, v + base_offset] = src.d[k][0, 0, i]

    tail.scatter = scatter
    return tt, tail, m


def _request_sigs(tt, tail, chunk, n, pre_mc, dry=False):
    """one request's sink calls on P-like tensors (``pre`` in memory config ``pre_mc``) -> the op signatures the sink issued"""
    D = tail.D
    plan = PT.zone_plan(n, chunk, R=3072)
    X = _bf(torch.randn(-(-n // chunk) * chunk, 4 * D))
    pre = torch.randn(-(-n // chunk) * chunk, 24)
    proj = torch.randn(-(-n // chunk) * chunk, 1024)
    tt.sig = []
    tail.bind(5, n, dry=dry)
    for lo, hi, last in plan:
        for L in (2, 8, 14):
            pt = _sp_rows(tt, proj[lo : lo + chunk], chunk)
            tail.proj_rows(L, pt, lo)
            tt.deallocate(pt)
        if last is None:
            for L in PT.TAP_LAYERS:
                h = _H(_own(tt, X[lo : lo + chunk], chunk, "bf16"), None)
                tail.layer_in(L, h, lo, hi)
                tt.deallocate(h.streams)
    lo = plan[-1][0]
    out = _H(_own(tt, X[lo : lo + chunk], chunk, "bf16"), _own(tt, pre[lo : lo + chunk], chunk, "f32"))
    out.pre.mc = pre_mc
    tail.finish(out, lo)
    tt.deallocate(out.streams)
    tt.deallocate(out.pre)
    return set(tt.sig), out


def test_warm_covers_request_programs():
    """every op signature a real request issues (incl. the memory config of the caller tensors the sink reads) was issued by warm(like=...):
    nothing is built after rel7's first capture; plain warm() (DRAM dummies) MISSES a request whose pre sits elsewhere (the G2a tracker's
    one late program, 12-03; g2a_d named it: 'taps_scatter' step = finish's _zero_taps, an in-place multiply by a scalar warm() never ran,
    caught here since the fake records every op's signature)"""
    chunk = 1024
    tt, tail, m = _sink_for_warm(chunk)
    req, _ = _request_sigs(tt, tail, chunk, 2 * chunk + 300, pre_mc="l1")
    # plain warm (DRAM dummies): misses
    tt.sig = []
    tail.warm()
    plain = set(tt.sig)
    assert req - plain, "expected a miss: the L1 pre's page copy"
    # warm with the real tensors' specs: covers
    like = {
        "streams": _own(tt, torch.zeros(chunk, 4 * tail.D), chunk, "bf16"),
        "pre": _own(tt, torch.zeros(chunk, 24), chunk, "f32"),
        "p": _sp_rows(tt, torch.zeros(chunk, 1024), chunk),
    }
    like["pre"].mc = "l1"
    tt.sig = []
    tail.warm(like=like)
    covered = set(tt.sig)
    missing = {x for x in req - covered if x[0] not in ("zeros",)}
    assert not missing, missing


def test_dry_request_writes_nothing():
    chunk = 1024
    tt, tail, m = _sink_for_warm(chunk)
    stash0 = {k: v.clone() for k, v in m.sink.taps.stash.d.items()}
    cs0 = {L: {k: v.clone() for k, v in a.prev_cs.d.items()} for L, a in m.attns.items()}
    _request_sigs(tt, tail, chunk, 2 * chunk + 300, pre_mc="dram", dry=True)
    assert m.tap_n == {}
    assert all(torch.equal(v, stash0[k]) for k, v in m.sink.taps.stash.d.items())
    assert all(torch.equal(v, cs0[L][k]) for L, a in m.attns.items() for k, v in a.prev_cs.d.items())
    assert all(float(b.d[(0, 0)].abs().sum()) == 0 for b in tail.tap_buf)
    # and a real request right after still writes (the dry flag is per binding)
    _request_sigs(tt, tail, chunk, 2 * chunk + 300, pre_mc="dram")
    assert m.tap_n == {5: 2 * chunk + 300}


# ==================================================================================================== wo_a grouped_matmul CBs fit the free L1 (wire r3, 12-03)
def test_gmm_fit_tp_path():
    from models.demos.deepseek_v41_flash_d_p.tt import gmm_fit as GF

    a = b = o = 1088  # (bfloat8_b tiles: x, the weight, the output under GEMM_INPUTS=bfp8)
    m, k, n, gx = (
        1280,
        4608,
        1024,
        11,
    )  # (the TP path's wo_a at chunk 5120 on 4x8: M = the SP block, K = the zero head + 8 heads)
    need4 = GF.cb_bytes(40, 4, 3, 4, a, b, o)
    need2 = GF.cb_bytes(40, 4, 3, 2, a, b, o)
    assert (
        need4 == 4 * 40 * 4 * 1088 + 4 * 4 * 3 * 1088 + 40 * 3 * 4096 + 40 * 3 * 1088 == 1370624
    )  # (~1.31 MiB: wire's clash)
    # P alone (~1.4 MiB of CB room): the configured knobs
    assert GF.choose(m, k, n, gx, a, b, o, 1_420_000, 4, 4) == (4, 4)
    # rel7's top-of-L1 buffers in the process: depth 2 fits, depth 4 does not
    assert GF.choose(m, k, n, gx, a, b, o, need4 - 1, 4, 4) == (4, 2)
    # less room: narrower blocks; nothing fits -> None (the stock matmul)
    r = GF.choose(m, k, n, gx, a, b, o, need2 - 1, 4, 4)
    assert r is not None and r[1] == 2 and r[0] < 4 and GF.cb_bytes(40, r[0], 3, 2, a, b, o) <= need2 - 1
    assert GF.choose(m, k, n, gx, a, b, o, 100_000, 4, 4) is None
    # the sp32 shape (M = 160 own rows, 8 groups: per-group M 160) keeps its knobs at the old 1 MiB
    assert GF.choose(160, 4096, 1024, gx, a, b, o, 1024 * 1024, 4, 4) == (4, 4)
