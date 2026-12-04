"""pone perf-trace (c8 candidate, coordinator 12-04): the 1024 lane's APC hit traced. A lane hit is one chunk [h, n), n - h <= 1024
(DSV41_PONE_LANE_MAX): RESUMED at h (the store bound at h, the views rebuilt, the slot history seeded, the window carry loaded from the
rings), PARTIAL, the request's FINAL, usually with the APC's tip tap (every window pin at tip = n // 512 x 512 when h < tip < n).

Its key (chunk 1024): kind zone_p (+ "@512" when h mod 1024 = 512: PONE_P_TRACE_START_CLASS) (+ "+pin": PONE_P_TRACE_PIN), ring = h mod 192,
win = the resumed carry pattern. 6 classes (h mod 1024 in {0, 512}) x (h mod 192 in {0, 64, 128}): h in LR_HS (1024, 1536, 2048, 2560, 3072,
3584), each with suffixes LR_SUFS (700: tapped at h + 512; 512: no tap, tip == n) = 12 cases.

One pass = a PRIMER (an unrelated eager request of LR_PRIMER tokens: every view / key row past a case's end holds the same bytes in every
pass) then every case in order: A = [0, h) through PInProc.prefill_store (its carries at h -> the rings), B = the hit [h, n) on the same
user (tap armed / read / disarmed). Items per case (sha256 of their bits, small): the store's latents [0, n) of the user, the key owners'
k_cache / k_head, the store's ring rows, the KV views, the key blocks, P's window rings (chip 0: the 1024 window is replicated), the tap's
halo rows (tt/halo_tap.rows at the tip) and the pins' rows at the tap's slots.
Passes: E1, E2 (eager, determinism), E3 (eager, every case moved by LR_SHIFT = 3072 = lcm(1024, 192): the same classes at other starts);
T1 (capture pass: each key captured at its first case), freeze, T2 (replays, unshifted) and T3 (replays at the shifted starts).
Gates: E1 == E2; T1 == E1; T2 == E2; T3 == E3 (bitwise, every case's items). Latency of B per case. 'PONE_LRTRACE {json}'.
Env: LR_HS, LR_SUFS, LR_SHIFT (3072), LR_PRIMER (8192), P7_P_LAYERS (20: P L0-19, no decoder layer, so a resumed final under
DECODER_SKIP=exact is P's own zone chunk; the served zone's layers 20-39 are tail's)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import spec

S = spec()
MESH = (4, 8)
HS = [int(v) for v in os.environ.get("LR_HS", "1024,1536,2048,2560,3072,3584").split(",") if v]
SUFS = [int(v) for v in os.environ.get("LR_SUFS", "700,512").split(",") if v]
SHIFT = int(os.environ.get("LR_SHIFT", "3072"))
PRIMER = int(os.environ.get("LR_PRIMER", "8192"))
REGION = int(os.environ.get("TR_REGION", str(400 * 1024 * 1024)))
OUT = os.environ.get("PT_OUT", "/tmp")


def _params():
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(S))
    p["fabric_config"] = getattr(ttnn.FabricConfig, os.environ.get("BRINGUP_FABRIC", "FABRIC_1D_RING"))
    p["trace_region_size"] = REGION
    return p


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(MESH, _params(), id="4x8-lrtrace")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(3 * 3600)
def test_pone_lane_resume_trace(mesh_device, device_params, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tests import test_p_store_device as SD
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
    from models.demos.deepseek_v41_flash_d_p.tt import ccl as PCCL
    from models.demos.deepseek_v41_flash_d_p.tt import halo_tap as HT
    from models.demos.deepseek_v41_flash_d_p.tt import store_api
    from models.demos.deepseek_v41_flash_d_p.tt.attention import RING, WINDOW
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    from pf_two_node.p7_inproc import PInProc

    md = mesh_device
    for k, v in (
        ("DS41_STORE", "paged"),
        ("PONE_IDS_CALLER", "1"),
        ("PONE_STORE_KEY_IDS", "refresh"),
        ("PONE_STORE_IDS_DATA", "1"),
        ("PONE_STORE_RESUME", "1"),
    ):
        monkeypatch.setenv(k, v)
    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    chunk = int(S.get("target.chunk"))
    assert SHIFT % math.lcm(chunk, 192) == 0, (SHIFT, chunk)
    cases = [(h, s) for h in HS for s in SUFS]
    for h, s in cases:
        assert h % 512 == 0 and 0 < s <= chunk, (h, s)
    top = max(PRIMER, max(h + s for h, s in cases) + SHIFT)
    max_seq = -(-max(top + chunk, 131072) // (4 * chunk)) * 4 * chunk
    if os.environ.get("PT_ART"):
        from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

        orig = AD.bringup_spec

        def _spec_art():
            sp_ = orig()
            sp_.data.setdefault("paths", {})["art"] = os.environ["PT_ART"]
            return sp_

        monkeypatch.setattr(AD, "bringup_spec", _spec_art)
    monkeypatch.setitem(S.data["target"], "seq", max_seq)
    t0 = time.time()
    P = PInProc(md, nslot=1, max_seq=max_seq)
    monkeypatch.setenv(
        "DS41_HISTORY_SRC", "view"
    )  # (Phase B, as the served path; switched on after P's build: store's recipe)
    monkeypatch.setenv("DS41_INDEX_K_SOURCE", "store")
    settings.refresh()
    rt = P.runtime
    d = SD._D(md, maxseq=max_seq, layers=list(range(P.n_layers)), head_pos=32768, pages=-(-(top + 256) // 128))
    store = PS.PagedPStore(d, chunk_sizes=(P.chunk,))
    store.warm()
    kvc = PV.KVCache(store)
    kvc.set_broadcast(lambda t: PCCL.all_gather(t, 2, SP_AXIS))
    kvc.warm()
    kvc.warm_rebuild()
    store.attach_kv_cache(kvc)
    kb = PV.BlockKeyCache(store, P.chunk, max_seq)
    kb.set_gathers(lambda t: PCCL.all_gather(t, 2, TP_AXIS), lambda t: PCCL.all_gather(t, 2, SP_AXIS))
    kb.warm()
    kb.warm_rebuild()
    store.attach_key_block(kb)
    ld = PV.RingCarryLoader(store, lambda t, out: PCCL.all_gather(t, 2, SP_AXIS, out=out))
    st0 = rt.state(P.kv, 0)
    ld.warm(st0.window[rt.layer_ids[0]].ring.t)
    store.attach_ring_loader(ld)
    user, mrow = SD.USER, SD.USER // SD.U
    nwin = P.n_layers
    hdr = dict(
        chunk=chunk, cases=cases, shift=SHIFT, primer=PRIMER, layers=P.n_layers, build_s=round(time.time() - t0, 1)
    )
    print(f"PONE_LRTRACE build {json.dumps(hdr)}", flush=True)
    g = torch.Generator().manual_seed(37)
    ids = torch.randint(100, 120000, (top + 2,), generator=g, dtype=torch.int64).numpy()
    gp = torch.Generator().manual_seed(53)
    pids = torch.randint(100, 120000, (PRIMER + 1,), generator=gp, dtype=torch.int64).numpy()

    keys_b = []
    cur_h = [0]
    _key_of = rt._ptrace_key

    def _rec_key(st, start, *a, **k):  # (the key of each B chunk)
        key = _key_of(st, start, *a, **k)
        if int(start) == cur_h[0]:
            keys_b.append(None if key is None else f"{key.kind}/r{key.ring}")
        return key

    monkeypatch.setattr(rt, "_ptrace_key", _rec_key)

    def bits(x):
        x = x.contiguous()
        return (
            x.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()])
            if x.is_floating_point()
            else x
        )

    def hx(x) -> str:
        return hashlib.sha256(bits(x).numpy().tobytes()).hexdigest()[:24]

    def hit(rid, h, n):
        """the lane hit B: [h, n) resumed, one partial final chunk, the tip tap armed when h < tip < n (ApcBackend.tap_at's rule)"""
        wins = dict(rt.state(P.kv, 0).window)
        tip = n // 512 * 512
        tap = tip if (h < tip < n and tip - WINDOW >= h) else None
        prev = store_api.install(store)
        out, ms = {}, None
        try:
            store.bind(user, None, h, n, False)
            P.seed_history(0, torch.as_tensor(ids[:n]), h)
            P.carry_restored(store, 0, None, h, list(range(nwin)))
            if tap is not None:
                assert HT.arm(list(wins.values()), tap), "a window cache keeps no pin"
            req_ids = ids if P.ids_ctx is not None else None
            store.chunk(h, n, chunk)
            inp = C.payload_tensor(md, R.server_payload(ids[h : h + chunk], h, n, chunk=chunk, sp=P.sp))
            ttnn.synchronize_device(md)
            tb = time.time()
            rt.prefill_chunk(
                inp,
                P.kv,
                slot_id=0,
                actual_start=h,
                actual_end=n,
                request_id=rid,
                last=True,
                global_write_start=h,
                req_ids=req_ids,
            )
            ttnn.synchronize_device(md)
            ms = round((time.time() - tb) * 1e3, 2)
            ttnn.deallocate(inp)
            if tap is not None:
                got = HT.rows(wins, tap, sorted(wins))
                slots = sorted({p % RING for p in range(tap - WINDOW, tap)})
                for L, t in got.items():
                    out[f"tap{L}"] = hx(ttnn.to_torch(ttnn.get_device_tensors(t)[0]))
                HT.free(wins, got)
                for L, w in wins.items():
                    pin = ttnn.to_torch(ttnn.get_device_tensors(w.pin.t)[0])
                    out[f"pin{L}"] = hx(pin[..., slots, :])
            store.finish()
        finally:
            if tap is not None:
                HT.disarm(list(wins.values()))
            store_api.install(prev)
        return out, ms, tap

    def snap(n):
        out = {}
        for L in sorted(PS.SRC_RATIO):
            if L >= P.n_layers:
                continue
            e = torch.arange(n // PS.SRC_RATIO[L])
            cols = d.gather(d.pool.phys_rows(user, L, e), mrow)
            out[f"lat{L}"] = hx(torch.stack([cols[c] for c in range(len(cols))]))
        for L, o in d.index_owner.items():
            for nm in ("k_cache", "k_head"):
                out[f"{nm}{L}"] = hx(
                    torch.cat([ttnn.to_torch(t).float().reshape(-1) for t in ttnn.get_device_tensors(getattr(o, nm))])
                )
        pool, u = d.pool, user % d.U
        rr = torch.cat(
            [pool.ring_base(k) + u * pool.ring_rows + torch.arange(pool.ring_rows) for k in range(pool.n_ring_layers)]
        )
        cols = d.gather(rr, mrow)
        out["store_rings"] = hx(torch.stack([cols[c] for c in range(len(cols))]))
        for L in sorted(kvc.buf):
            for r_ in sorted({0, mrow}):
                out[f"kview{L}_r{r_}"] = hx(SD._fp8_dev_bytes(md, kvc.buf[L], r_))
        for L in sorted(kb.buf):
            out[f"kblock{L}"] = hx(
                torch.cat([ttnn.to_torch(t).float().reshape(-1) for t in ttnn.get_device_tensors(kb.buf[L])])
            )
        st = rt.state(P.kv, 0)
        for i, c in st.window.items():
            r = getattr(c, "ring", None)
            if r is not None and getattr(r, "t", None) is not None:
                out[f"ring{i}"] = hx(ttnn.to_torch(ttnn.get_device_tensors(r.t)[0]))
        return out

    def primer(rid):
        """an unrelated EAGER request over every position any case reaches (+ the shift): the rows past a case's end hold its bytes
        in every pass (the views / key slabs are compared whole)"""
        pt_saved, rt.ptraces = getattr(rt, "ptraces", None), None
        try:
            P.prefill_store(rid, pids, PRIMER, store, user=user)
        finally:
            rt.ptraces = pt_saved
        store.pool.release(int(user))
        store.pool.sync_page_table()

    def run(name, rid, sh=0):
        primer(rid)
        res, walls, keys, taps = {}, {}, {}, {}
        for j, (h0, s) in enumerate(cases):
            h, n = h0 + sh, h0 + sh + s
            keys_b.clear()
            cur_h[0] = h
            P.prefill_store(
                rid + 10 + 4 * j, ids[: h + 1], h, store, user=user
            )  # (A: [0, h), its carries at h -> the rings)
            items, ms, tap = hit(rid + 12 + 4 * j, h, n)
            items.update(snap(n))
            store.pool.release(int(user))
            store.pool.sync_page_table()
            tag = f"h{h0}/s{s}"
            res[tag], walls[tag], keys[tag], taps[tag] = items, ms, list(keys_b), tap
        print(f"PONE_LRTRACE pass {name} B ms {walls}; B keys {keys}; taps {taps}", flush=True)
        return res, walls, keys

    def diff(a, b):
        bad = {c: sorted(k for k in a[c] if a[c].get(k) != b.get(c, {}).get(k)) for c in a}
        bad = {c: v for c, v in bad.items() if v}
        return dict(equal=not bad, differ={c: v[:12] for c, v in bad.items()}, n=sum(len(v) for v in a.values()))

    rec = dict(hdr)
    try:
        e1, w1, _ = run("E1", 7000)
        e2, w2, _ = run("E2", 7200)
        e3, w3, _ = run("E3", 7400, SHIFT)
        rec.update(eager_det=diff(e1, e2), eager_b_ms=w2, eager_shift_b_ms=w3)
        rt.enable_ptraces()
        rt.ptrace_capture = True
        t1, wt1, k1 = run("T1", 7600)
        rt.ptrace_capture = False
        rt.ptraces.freeze()
        t2, wt2, k2 = run("T2", 7800)
        t3, wt3, k3 = run("T3", 8000, SHIFT)
        rec.update(
            t1_vs_e1=diff(t1, e1),
            t2_vs_e2=diff(t2, e2),
            t3_vs_e3=diff(t3, e3),
            t2_b_ms=wt2,
            t3_b_ms=wt3,
            b_keys_t2=k2,
            b_keys_t3=k3,
            keys=[str(x) for x in rt.ptraces.traces],
            stats=dict(rt.ptraces.stats),
            why_eager=dict(rt.ptrace_why),
        )
    except Exception as e:  # noqa: BLE001 - a blocker is a finding
        import traceback

        rec["error"] = f"{type(e).__name__}: {str(e)[:800]}"
        print("PONE_LRTRACE traceback\n" + "".join(traceback.format_exc().splitlines(keepends=True)[-60:]), flush=True)
    print(f"PONE_LRTRACE {json.dumps(rec)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "pone_lrtrace.json"), "w") as f:
        json.dump(rec, f, indent=1)
    if getattr(rt, "ptraces", None) is not None:
        rt.ptraces.release_all()
    assert "error" not in rec, rec["error"]
    for g_ in ("eager_det", "t1_vs_e1", "t2_vs_e2", "t3_vs_e3"):
        assert rec[g_]["equal"], (g_, rec[g_])
