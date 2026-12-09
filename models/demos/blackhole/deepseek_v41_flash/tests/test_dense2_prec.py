# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dense2 (opt2), full 4x8 mesh: the weight-format cuts (NOT bit-exact, each default off) on device: PCC against the deployed format and the
traced wall per call, cut off / on alternated D2C_ALT times. Parts (D2C_PARTS):

  router : DSV41_ROUTER_WBFP8 (gate weight bfp8): router + shared expert (T <= 16) / router alone (T = 24); router weights PCC, top-6 id set
           agreement (fraction of tokens), shared partial rows < T bit-identical (that program is unchanged)
  mhc    : DSV41_MHC_WBF16 (hc_fn bf16) on the stock reader: pre / post / comb / h / rm PCC, attention front and FFN front + rm walls
  wo     : DSV41_WO_WDT=bfp4 (SkinnyWoAB built twice from the same weights): partial rows < T PCC
  shared : DSV41_SHARED_WDT=bfp4 (SkinnyShared built twice): router + shared expert, partial rows < T PCC (router outputs identical)
  af     : AF_WDT=bfp4 (blaze copies uploaded twice): q_lora / kv / q PCC, T in D2C_AF_T (8,12,16)

PCC is the minimum over the 32 chips. Random weights (scale 0.03) except the router (layer D2C_LAYER of the checkpoint). D2C lines +
FD_OUT/d2_prec.json.
"""

import json
import os
import statistics

for _k, _v in (
    ("DSV41_ROUTER", "fused2"),
    ("DSV41_ROUTER_S", "5"),
    ("DSV41_ROUTER_SHARED", "1"),
    ("DSV41_ROUTER_SHARED_SEQ", "1"),
    ("DSV41_ROUTER_T24_S", "5"),
    ("DSV41_ROUTER_T24_CHAIN", "1"),
    ("DSV41_DENSE_PLACE", "1"),
    ("DSV41_DENSE_RECT", "1"),
    ("DSV41_SKINNY_SHARED", "1"),
    ("DSV41_SKINNY_CT", "2"),
    ("DSV41_SKINNY_SBK1", "32"),
    ("DSV41_SKINNY_SBK2", "32"),
):
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_mhc as M  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_dense2_router import _chips, _wall  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_router_v2 import make_gate  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.attn_front import attn_front, blaze_weight  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.skinny import SkinnyWoAB  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.skinny_shared import SkinnyShared  # noqa: E402

OUT = os.environ.get("FD_OUT", "/tmp/d2_prec")
DIM, QL, HD, NQ = 5120, 1280, 512, 32768
ALT = int(os.environ.get("D2C_ALT", "3"))


def _ts(name, default):
    return [int(t) for t in os.environ.get(name, default).split(",") if t]


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    if torch.equal(a, b):
        return 1.0
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def _min_pcc(xs, ys):
    return round(min(_pcc(x, y) for x, y in zip(xs, ys)), 7)


def _same(xs, ys):
    return all(torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16)) for x, y in zip(xs, ys))


def _set_agree(ia, ib, T):
    """fraction of (chip, token) whose top-k id SET is the same"""
    n = tot = 0
    for a, b in zip(ia, ib):
        a, b = a.reshape(a.shape[0], -1)[:T].long(), b.reshape(b.shape[0], -1)[:T].long()
        for t in range(T):
            tot += 1
            n += int(torch.equal(torch.sort(a[t]).values, torch.sort(b[t]).values))
    return round(n / tot, 4)


def _alt(md, arms, run_arm):
    """arms: {name: setter}; -> {name: median wall us}"""
    walls = {a: [] for a in arms}
    for _ in range(ALT):
        for a, setter in arms.items():
            setter()
            walls[a].append(_wall(md, run_arm))
    return {a: round(statistics.median(v), 2) for a, v in walls.items()}, {
        a: [round(x, 2) for x in v] for a, v in walls.items()
    }


def _rep(md):
    return ttnn.ReplicateTensorToMesh(md)


def _h(md, T, mc=ttnn.DRAM_MEMORY_CONFIG, scale=1.5):
    return ttnn.from_torch(
        (torch.randn(1, 1, T, DIM) * scale).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=md,
        memory_config=mc,
        mesh_mapper=_rep(md),
    )


def _bf(*s, sc=0.03):
    return (torch.randn(*s) * sc).bfloat16().float()


def _router_shared(md, res, part_name, flag, sk_off, sk_on):
    """router (flag = env name toggled) or shared (sk_off / sk_on differ) cut through RS.run / the router alone at T = 24"""
    for T in _ts("D2C_T", "4,6,8,12,16,24"):
        if T > 16 and part_name == "shared":
            continue
        gate, _ = make_gate(md, int(os.environ.get("D2C_LAYER", "2")), T)
        h = _h(md, T)
        st = {"on": False}

        def setter(on):
            def f():
                st["on"] = on
                if flag:
                    os.environ[flag] = "1" if on else "0"

            return f

        def call():
            sk = sk_on if st["on"] else sk_off
            if T <= 16:
                part, (w, i) = RS.run(gate, sk, h, T)
                return part, w, i
            w, i = gate._forward_fused2(h)
            return None, w, i

        got = {}
        for on in (False, True):
            setter(on)()
            outs = call()
            ttnn.synchronize_device(md)
            got[on] = [None if t is None else _chips(t) for t in outs]
            for t in outs:
                if t is not None:
                    ttnn.deallocate(t)
        a, b = got[False], got[True]
        r = dict(part=part_name, T=T)
        if a[0] is not None:
            pa, pb = [x[..., :T, :] for x in a[0]], [x[..., :T, :] for x in b[0]]
            r["partial_rows_identical"] = _same(pa, pb)
            r["partial_pcc"] = _min_pcc(pa, pb)
        r["router_weights_identical"] = _same(a[1], b[1])
        r["router_weights_pcc"] = _min_pcc(a[1], b[1])
        r["router_ids_identical"] = _same(a[2], b[2])
        r["router_set_agree"] = _set_agree(a[2], b[2], T)

        def loop():
            for t in call():
                if t is not None:
                    ttnn.deallocate(t)

        med, walls = _alt(md, {"off": setter(False), "on": setter(True)}, loop)
        setter(False)()
        r.update(off_us=med["off"], on_us=med["on"], saving_us=round(med["off"] - med["on"], 2), walls=walls)
        res[f"{part_name}_T{T}"] = r
        print("D2C " + json.dumps(r), flush=True)
        ttnn.deallocate(h)


def _mhc(md, res):
    M._set(M.PROD)
    up = M._mk(md)
    m = M._model(md, 1)
    w = up(torch.rand(1, 1, 1, DIM) + 0.5)
    stock = {"DSV41_MHC_XFIRST": "0", "DSV41_MHC_WBANK": "0", "DSV41_MHC_WBF16": "0"}
    cut = {"DSV41_MHC_XFIRST": "0", "DSV41_MHC_WBANK": "0", "DSV41_MHC_WBF16": "1"}
    for T in _ts("D2C_MT", "4,6,8,12,16,24"):
        x = up(torch.randn(T, 1, 4, DIM) + 0.3 * torch.randn(T, 1, 1, DIM))
        pre_in = up(torch.rand(T, 1, 1, 4))
        defer = CD.enabled(T)
        got = {}
        for name, env in (("off", stock), ("on", cut)):
            M._set(env)
            o = M._front(m, x, pre_in, w, True, defer)
            got[name] = [M._all(t) for t in (o[0][0], o[0][1], o[0][2], o[1], o[2])]
        r = dict(part="mhc", T=T)
        for k, (a, b) in zip(("pre", "post", "comb", "h", "rm"), zip(got["off"], got["on"])):
            r[f"{k}_pcc"] = _min_pcc(a, b)
            r[f"{k}_maxabs"] = float(max((p - q).abs().max().item() for p, q in zip(a, b)))
        for side, rm in (("attn", False), ("ffn_rm", True)):
            ws = {"off": [], "on": []}
            for _ in range(ALT):
                for name, env in (("off", stock), ("on", cut)):
                    M._set(env)
                    ws[name].append(M._traced_us(md, lambda: M._front(m, x, pre_in, w, rm, defer)))
            off, on = statistics.median(ws["off"]), statistics.median(ws["on"])
            r[f"{side}_off_us"], r[f"{side}_on_us"] = round(off, 2), round(on, 2)
            r[f"{side}_saving_us"] = round(off - on, 2)
        M._set(stock)
        res[f"mhc_T{T}"] = r
        print("D2C " + json.dumps(r), flush=True)


def _wo(md, res):
    torch.manual_seed(7)
    wa, wb = _bf(4096, 8 * 1024), _bf(8 * 1024, DIM)
    os.environ["DSV41_WO_WDT"] = "bfp8"
    sk8 = SkinnyWoAB(md, wa, wb)
    os.environ["DSV41_WO_WDT"] = "bfp4"
    sk4 = SkinnyWoAB(md, wa, wb)
    os.environ.pop("DSV41_WO_WDT")
    c = ttnn.from_torch(
        torch.randn(1, 1, 32, 4608).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=md,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=_rep(md),
    )
    for T in _ts("D2C_WT", "4,6,8,12,16"):
        st = {"sk": sk8}
        got = {}
        for name, sk in (("off", sk8), ("on", sk4)):
            p = sk(c, T)
            ttnn.synchronize_device(md)
            got[name] = [x[..., :T, :] for x in _chips(p)]
            ttnn.deallocate(p)
        r = dict(part="wo", T=T, out_pcc=_min_pcc(got["off"], got["on"]))

        def loop():
            ttnn.deallocate(st["sk"](c, T))

        med, walls = _alt(md, {"off": lambda: st.update(sk=sk8), "on": lambda: st.update(sk=sk4)}, loop)
        r.update(off_us=med["off"], on_us=med["on"], saving_us=round(med["off"] - med["on"], 2), walls=walls)
        res[f"wo_T{T}"] = r
        print("D2C " + json.dumps(r), flush=True)


def _af(md, res):
    torch.manual_seed(9)
    w1h, w2h = _bf(1, 1, DIM, QL + HD), _bf(1, 1, QL, NQ, sc=0.05)
    ws = {}
    for name, fmt in (("off", "bfp8"), ("on", "bfp4")):
        os.environ["AF_WDT"] = fmt
        ws[name] = (
            blaze_weight(md, w1h, ttnn.bfloat8_b, None, groups=[2, 2, 2, 1]),
            blaze_weight(md, w2h, ttnn.bfloat8_b, 3, mesh_cols=8, groups=[2] * 8),
        )
    os.environ.pop("AF_WDT")
    dev = lambda t, mc=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=mc, mesh_mapper=_rep(md)
    )
    gam = dev((1.0 + 0.2 * torch.randn(1, 1, 1, QL + HD)).expand(1, 1, 32, -1).contiguous(), ttnn.DRAM_MEMORY_CONFIG)
    for T in _ts("D2C_AF_T", "8,12,16"):
        x = dev(torch.randn(1, 1, T, DIM).bfloat16().float())
        mk = lambda n: ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, T, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.L1_MEMORY_CONFIG
        )
        outs = (mk(QL), mk(HD), mk(NQ // 8))
        st = {"w": ws["off"]}

        def call():
            attn_front(
                x, *st["w"], gam, *outs, stage=3, eps=1e-6, ring_tiles=320, fp32=1, x_split=1, x_mcast=0, split=1
            )

        got = {}
        for name in ("off", "on"):
            st["w"] = ws[name]
            call()
            ttnn.synchronize_device(md)
            got[name] = [[c[..., :T, :] for c in _chips(t)] for t in outs]
        r = dict(part="af", T=T)
        for k, a, b in zip(("q_lora", "kv", "q"), got["off"], got["on"]):
            r[f"{k}_pcc"] = _min_pcc(a, b)
        med, walls = _alt(md, {"off": lambda: st.update(w=ws["off"]), "on": lambda: st.update(w=ws["on"])}, call)
        r.update(off_us=med["off"], on_us=med["on"], saving_us=round(med["off"] - med["on"], 2), walls=walls)
        res[f"af_T{T}"] = r
        print("D2C " + json.dumps(r), flush=True)
        for t in outs + (x,):
            ttnn.deallocate(t)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(M.DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_prec(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    res = {}
    parts = os.environ.get("D2C_PARTS", "router,mhc,wo,shared,af").split(",")
    torch.manual_seed(5)
    sk_args = (_bf(1, 1, DIM, 2304), _bf(1, 1, DIM, 2304), _bf(1, 1, 2304, DIM))
    os.environ["DSV41_SHARED_WDT"] = "bfp8"
    sk8 = SkinnyShared(md, *sk_args)
    if "router" in parts:
        _router_shared(md, res, "router", "DSV41_ROUTER_WBFP8", sk8, sk8)
    if "mhc" in parts:
        _mhc(md, res)
    if "wo" in parts:
        _wo(md, res)
    if "shared" in parts:
        os.environ["DSV41_SHARED_WDT"] = "bfp4"
        sk4 = SkinnyShared(md, *sk_args)
        os.environ["DSV41_SHARED_WDT"] = "bfp8"
        _router_shared(md, res, "shared", None, sk8, sk4)
    os.environ.pop("DSV41_SHARED_WDT", None)
    if "af" in parts:
        _af(md, res)
    json.dump(res, open(os.path.join(OUT, "d2_prec.json"), "w"), indent=1)
    print("D2C_DONE", flush=True)
