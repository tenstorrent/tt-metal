# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""kf_tail (rel10) one-chip microbenchmarks on a 1x1 mesh: the layer-tail programs that need no fabric, at the deployed (catalog) settings.

test_kft_rs   : router + shared expert as one program (tt/router_shared.run), arms over DSV41_ROUTER_SHARED_SEQ / DSV41_KF_TAIL_RS_WAIT;
                every arm's outputs (shared partial rows < T, router weights, ids) bit for bit against the deployed arm, then the traced
                wall per call, arms alternated KFT_ALT times. KFT lines + KFT_OUT/kft_rs.json.
test_kft_tail : the fused MoE tail (tt/moe_tail.py) at the catalog flags, traced wall per call per T; arms over the tail env.
Every test also prints the static circular-buffer bytes per core of each program it runs (KFT_L1 lines): the L1 budget input.
Random weights / activations (timing and bit equality only; no checkpoint needed).
"""

import json
import os
import statistics
import time

for _k, _v in (
    ("DSV41_ROUTER", "fused2"),
    ("DSV41_ROUTER_S", "5"),
    ("DSV41_ROUTER_SHARED", "1"),
    ("DSV41_ROUTER_SHARED_SEQ", "1"),
    ("DSV41_ROUTER_LAYOUT", "wide_lo"),
    ("DSV41_DENSE_PLACE", "1"),
    ("DSV41_DENSE_RECT", "1"),
    ("DSV41_SKINNY_SHARED", "1"),
    ("DSV41_MOE_TAIL_V2", "1"),
    ("DSV41_TAIL_CORES", "40"),
    ("DSV41_TAIL_FOLD", "1"),
    ("DSV41_TAIL_TILIZE", "1"),
):
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402

OUT = os.environ.get("KFT_OUT", "/tmp/kft")
DIM = 5120
N = int(os.environ.get("KFT_N", "20"))  # calls per trace
R = int(os.environ.get("KFT_R", "15"))  # replays
ALT = int(os.environ.get("KFT_ALT", "3"))
DP = {"l1_small_size": 16384, "trace_region_size": 100_000_000}


def _wall(md, fn):
    """median unprofiled us per call of ``fn`` (N calls per trace, R replays; one eager call first compiles)."""
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    try:
        for _ in range(N):
            fn()
    except Exception:
        ttnn.end_trace_capture(md, tid, cq_id=0)
        ttnn.release_trace(md, tid)
        raise
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
    ws = []
    for _ in range(R):
        t0 = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ws.append((time.perf_counter() - t0) / N * 1e6)
    ttnn.release_trace(md, tid)
    return statistics.median(ws)


def _chips(t):
    return [ttnn.to_torch(d).contiguous() for d in ttnn.get_device_tensors(t)]


def _eq(a, b):
    return all(torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(a, b))


# ---- static CB bytes per core of the programs a call issues (ttnn.generic_op wrapped while ``_l1_probe`` is active)
_PROBE = []


def _cb_per_core(prog):
    per = {}
    for cb in prog.cbs:
        try:
            cores = ttnn.corerange_to_cores(cb.core_ranges, row_wise=True)
        except Exception:  # noqa: BLE001
            return None
        for c in cores:
            per[(c.x, c.y)] = per.get((c.x, c.y), 0) + int(cb.total_size)
    return per


def _l1_probe(fn):
    orig = ttnn.generic_op

    def wrap(io, desc):
        progs = [desc] if isinstance(desc, ttnn.ProgramDescriptor) else []
        if not progs:
            try:
                progs = [p for _, p in desc.items()] if hasattr(desc, "items") else []
            except Exception:  # noqa: BLE001
                progs = []
        for p in progs[:1]:
            per = _cb_per_core(p)
            if per:
                _PROBE.append(dict(cores=len(per), cb_max=max(per.values()), cb_min=min(per.values())))
        return orig(io, desc)

    ttnn.generic_op = wrap
    try:
        return fn()
    finally:
        ttnn.generic_op = orig


def _l1_view(md):
    mv = ttnn.get_memory_view(md, ttnn.BufferType.L1)
    return dict(
        alloc_per_bank=mv.total_bytes_allocated_per_bank, largest_free=mv.largest_contiguous_bytes_free_per_bank
    )


# ---------------------------------------------------------------------------------------------------------------- router + shared
RS_ARMS = {
    "seq": {"DSV41_ROUTER_SHARED_SEQ": "1"},  # deployed
    "par": {"DSV41_ROUTER_SHARED_SEQ": "0"},
    "w48": {"DSV41_ROUTER_SHARED_SEQ": "1", "DSV41_KF_TAIL_RS_WAIT": "48"},
    "w36": {"DSV41_ROUTER_SHARED_SEQ": "1", "DSV41_KF_TAIL_RS_WAIT": "36"},
    "w24": {"DSV41_ROUTER_SHARED_SEQ": "1", "DSV41_KF_TAIL_RS_WAIT": "24"},
    "w12": {"DSV41_ROUTER_SHARED_SEQ": "1", "DSV41_KF_TAIL_RS_WAIT": "12"},
    "seq_rect": {"DSV41_ROUTER_SHARED_SEQ": "1", "DSV41_ROUTER_LAYOUT": ""},
}
RS_KEYS = ("DSV41_ROUTER_SHARED_SEQ", "DSV41_KF_TAIL_RS_WAIT", "DSV41_ROUTER_LAYOUT")
_BASE = {k: os.environ.get(k) for k in RS_KEYS}


def _rs_set(arm):
    for k in RS_KEYS:
        if _BASE[k] is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = _BASE[k]
    os.environ.update(RS_ARMS[arm])


def _make_gate(md, T, seed=11):
    from models.common.moe.tt_moe_gate_config import TTMoEGateConfig
    from models.demos.blackhole.deepseek_v41_flash.tt.moe_block import CONFIG_PATH
    from models.demos.blackhole.deepseek_v41_flash.tt.router import DSV41Gate

    text = (
        CONFIG_PATH.read_text()
        .replace("num_shared_experts: 1", "num_shared_experts: 0")
        .replace("  shared_expert_ids_to_devices: fully_replicated\n", "")
    )
    cfg = TTMoEGateConfig.from_yaml(text).model_copy(update={"batch_per_device": T})
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(DIM, 384, generator=g) * 0.02).bfloat16().float()
    b = (torch.randn(384, generator=g) * 0.05).float()
    return DSV41Gate(md, cfg, torch_gate_weight=w, torch_gate_bias=b, bias_shift=0.0)


def _sk_one(md, seed=5):
    """SkinnyShared for a one-chip mesh: the per-chip program and weight layout of mesh column 0 (SkinnyShared.__init__ needs 8 mesh
    columns; the device program does not depend on the column)."""
    from models.demos.blackhole.deepseek_v41_flash.tt import skinny as SK
    from models.demos.blackhole.deepseek_v41_flash.tt.skinny import NB
    from models.demos.blackhole.deepseek_v41_flash.tt.skinny_shared import SkinnyShared, bank_seq_weight

    g = torch.Generator().manual_seed(seed)
    bf = lambda *s: (torch.randn(*s, generator=g) * 0.03).bfloat16().float()  # noqa: E731
    w0, w1, w2 = bf(DIM, 288), bf(DIM, 288), bf(288, DIM)
    tl = lambda m, k, n: m[32 * k : 32 * k + 32, 32 * n : 32 * n + 32]  # noqa: E731
    w01 = torch.zeros(1, NB, 360, 32, 32)
    w2t = torch.zeros(1, NB, 180, 32, 32)
    for b in range(NB):
        seq = [tl(w0, k, b) for k in range(160)] + [tl(w1, k, b) for k in range(160)]
        seq += [tl(w0, k, 8) for k in range(20 * b, 20 * b + 20)] + [tl(w1, k, 8) for k in range(20 * b, 20 * b + 20)]
        w01[0, b] = torch.stack(seq)
        w2t[0, b] = torch.stack([tl(w2, k, 20 * b + j) for j in range(20) for k in range(9)])
    sk = object.__new__(SkinnyShared)
    sk.md, sk.limit = md, 10.0
    sk.wdt, sk.tb = SK.wfmt("DSV41_SHARED_WDT")
    sk.w01 = bank_seq_weight(md, w01, sk.wdt)
    sk.w2 = bank_seq_weight(md, w2t, sk.wdt)
    sk.fp32 = int(os.environ.get("DSV41_SKINNY_FP32", "1"))
    sk.ring = 360
    return sk


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [DP], indirect=True)
@torch.no_grad()
def test_kft_rs(mesh_device):
    from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS

    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    arms = [a for a in os.environ.get("KFT_RS_ARMS", ",".join(RS_ARMS)).split(",") if a]
    assert arms[0] == "seq"
    torch.manual_seed(5)
    sk = _sk_one(md)
    res, ok = {}, True
    for T in [int(t) for t in os.environ.get("KFT_T", "4,6,8,12,16").split(",") if t]:
        gate = _make_gate(md, T)
        h = ttnn.from_torch(
            (torch.randn(1, 1, T, DIM) * 1.5).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            # served: DSV41_MHC_H_L1=both puts the collapse output h in L1 interleaved (KFT_H_DRAM=1: DRAM, as dense2's zone runs)
            memory_config=ttnn.DRAM_MEMORY_CONFIG if os.environ.get("KFT_H_DRAM") == "1" else ttnn.L1_MEMORY_CONFIG,
        )

        def call():
            got = RS.run(gate, sk, h, T)
            assert got is not None
            part, (w, i) = got
            return part, w, i

        ref, bits, l1 = None, {}, {}
        for a in arms:
            _rs_set(a)
            _PROBE.clear()
            outs = _l1_probe(call)
            ttnn.synchronize_device(md)
            l1[a] = list(_PROBE)
            got = [[c[..., :T, :] for c in _chips(outs[0])], _chips(outs[1]), _chips(outs[2])]
            for t in outs:
                ttnn.deallocate(t)
            if ref is None:
                ref = got
                continue
            e = [_eq(x, y) for x, y in zip(ref, got)]
            bits[a] = e
            ok &= all(e)

        def loop():
            for t in call():
                ttnn.deallocate(t)

        walls = {a: [] for a in arms}
        for _ in range(ALT):
            for a in arms:
                _rs_set(a)
                walls[a].append(_wall(md, loop))
        _rs_set("seq")
        base = statistics.median(walls["seq"])
        r = dict(T=T, seq_us=round(base, 2), bits=bits, l1=l1, l1_view=_l1_view(md), arms={})
        for a in arms:
            m = statistics.median(walls[a])
            r["arms"][a] = dict(us=round(m, 2), saving_us=round(base - m, 2), walls=[round(v, 2) for v in walls[a]])
        res[f"T{T}"] = r
        print("KFT_RS " + json.dumps(r), flush=True)
        ttnn.deallocate(h)
    json.dump(res, open(os.path.join(OUT, "kft_rs.json"), "w"), indent=1)
    print("KFT_RS_DONE ok=" + str(ok), flush=True)
    assert ok


# ---------------------------------------------------------------------------------------------------------------- MoE tail
TAIL_ARMS = {
    "cat": {},  # catalog: TILIZE + V2 + FOLD, 40 cores
    "c80": {"DSV41_TAIL_CORES": "80"},
    "c32": {"DSV41_TAIL_CORES": "32"},
    "c20": {"DSV41_TAIL_CORES": "20"},
}
TAIL_KEYS = ("DSV41_TAIL_CORES", "DSV41_KF_TAIL_PIPE")
_TBASE = {k: os.environ.get(k) for k in TAIL_KEYS}


def _tail_set(arm):
    for k in TAIL_KEYS:
        if _TBASE[k] is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = _TBASE[k]
    os.environ.update(TAIL_ARMS[arm])


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [DP], indirect=True)
@torch.no_grad()
def test_kft_tail(mesh_device):
    from models.demos.blackhole.deepseek_v41_flash.tt.moe_tail import make_col_tensor, moe_tail

    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    arms = [a for a in os.environ.get("KFT_TAIL_ARMS", ",".join(TAIL_ARMS)).split(",") if a]
    assert arms[0] == "cat"
    col = make_col_tensor(md)
    K, E = 6, 384
    res, ok = {}, True
    for T in [int(t) for t in os.environ.get("KFT_T", "4,6,8,12,16,24").split(",") if t]:
        g = torch.Generator().manual_seed(T)
        kw = dict(device=md, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        comb = ttnn.from_torch(torch.randn(K, T, DIM, generator=g).to(torch.bfloat16), dtype=ttnn.bfloat16, **kw)
        sc = ttnn.from_torch(torch.rand(T, 1, 1, K, generator=g).to(torch.bfloat16), dtype=ttnn.bfloat16, **kw)
        idx = ttnn.from_torch(torch.randint(0, E, (T, 1, 1, K), generator=g).to(torch.int32), dtype=ttnn.uint16, **kw)
        mp = ttnn.from_torch(
            torch.randint(0, 32, (1, E), generator=g).to(torch.int32),
            device=md,
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        fold = ttnn.from_torch(
            torch.randn(1, 1, T, DIM, generator=g).to(torch.bfloat16),
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        call = lambda: moe_tail(comb, sc, idx, mp, col, fold=fold)  # noqa: E731
        ref, bits, l1 = None, {}, {}
        for a in arms:
            _tail_set(a)
            _PROBE.clear()
            o = _l1_probe(call)
            ttnn.synchronize_device(md)
            l1[a] = list(_PROBE)
            got = [c[..., :T, :] for c in _chips(o)]
            ttnn.deallocate(o)
            if ref is None:
                ref = got
                continue
            bits[a] = _eq(ref, got)
            ok &= bits[a]
        walls = {a: [] for a in arms}
        for _ in range(ALT):
            for a in arms:
                _tail_set(a)
                walls[a].append(_wall(md, lambda: ttnn.deallocate(call())))
        _tail_set("cat")
        base = statistics.median(walls["cat"])
        r = dict(T=T, cat_us=round(base, 2), bits=bits, l1=l1, arms={})
        for a in arms:
            m = statistics.median(walls[a])
            r["arms"][a] = dict(us=round(m, 2), saving_us=round(base - m, 2), walls=[round(v, 2) for v in walls[a]])
        res[f"T{T}"] = r
        print("KFT_TAIL " + json.dumps(r), flush=True)
        for t in (comb, sc, idx, mp, fold):
            ttnn.deallocate(t)
    json.dump(res, open(os.path.join(OUT, "kft_tail.json"), "w"), indent=1)
    print("KFT_TAIL_DONE ok=" + str(ok), flush=True)
    assert ok
