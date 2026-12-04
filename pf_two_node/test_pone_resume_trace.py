"""pone perf-trace §11 (wire's Phase B: P's chunk traces with the store's D1 views and a resume at h): the traced chunk path with
DS41_HISTORY_SRC=view + DS41_INDEX_K_SOURCE=store (the store's KVCache / BlockKeyCache, rebuilt at a bind at h), PONE_STORE_IDS_DATA=1,
and a request RESUMED at h (ST-3: P's window carry loaded from the store's rings; the slot id history seeded).

One pass = request A [0, h) through PInProc.prefill_store (its carries at h into the rings), then request B on the same user bound at
h (rebuild_views), seed_history + carry_restored, chunks [h, n). Items after B: every source's pool latents [0, n) (the user's mesh row),
every owner's whole k_cache / k_head, the store's ring rows of the user, the views (KVCache chip (0, 0) and the user's mesh row,
BlockKeyCache every chip), P's window rings (chip 0). All compared bitwise with E2.
  E1, E2  eager (E1 == E2: the determinism check);
  per arm, a fresh trace set: T1 (capture pass: each key captured at its first chunk, A's and B's) + T2 (frozen: replays only):
    win     the key with the window carry pattern (runners/adapter._win_sig): B's chunks replay only a trace of their own pattern;
    nowin   PONE_P_TRACE_WIN_KEY=0 (TEST ONLY, the key before): B's chunks replay A's traces whatever their carry pattern.
Also reported: each pass's key of every chunk of B (the pattern at h vs a normal continued chunk). 'PONE_RTRACE {json}'.
Env: RS_H (chunks before h, 2), RS_AFTER (chunks after h, 3), RS_ARMS (win,nowin), P7_P_LAYERS (21 under DECODER_SKIP=decode).

perf-trace §14 (resume alignment, PONE_RESUME_ALIGN): RS_HOFF (tokens past RS_H chunks: an off-grid h, e.g. 1536 -> h 11776) and RS_MODES
(default "plain": B's chunks every chunk from h, as before). Modes: ``unaligned`` / ``aligned``: B's chunks are pone_driver.plan_chunks(h, n)
with PONE_RESUME_ALIGN 0 / 1 (aligned: [h, ceil(h / chunk) * chunk), then on the grid). Each mode has its own E1 / E2 and its own fresh trace
set per arm; the gates are per mode (traced == eager of the same mode, bitwise); 'b_replays_want' = B's chunks on the grid, full, not last.

perf-trace §15.6 (start classes at the full chunk, PONE_P_TRACE_START_CLASS): RS_SHIFT (tokens, default 0 = off; a multiple of
lcm(chunk, 192), 15360 at 5120): one more eager pass E3 and, per arm after T2, a frozen pass T3, both with A on [0, h + RS_SHIFT) and B
resumed at h + RS_SHIFT up to n + RS_SHIFT: every chunk of B starts in the bucket (start mod chunk, start mod 192) of the chunk RS_SHIFT
before it, so T3 replays T1's traces (the resume chunk at h included) at other positions of their classes; gate T3 == E3 bitwise.
RS_HIST (view | slab, default view): slab keeps P's own slab history and the served index keys (no DS41_HISTORY_SRC=view /
DS41_INDEX_K_SOURCE=store switch), the reads of tail's CLASS_AB setup.

Fresh vs used slot (coordinator 12-04, tail's cl_ab7: an eager prefix on a slot that served a request wrote L2's compressed history
unlike a fresh slot [M .45, slab + served]): RS_FRESH=1 adds, after the eager passes and before any capture, X (an unrelated
request, its own ids, RS_FRESH_XLEN long (default n + chunk + 1536: rows past n; = n: none, so the whole-buffer items
compare too), EU (A + B eager on the slot after X) and EF (A + B eager on a FRESH
state: the slot's DS41DeviceState freed and built again), every item bitwise plus P's own compressed KV / index-key slabs of the
KV sources RS_FRESH_SRC (default 2; 'pslab*'); 'PONE_RTRACE fresh {json}': EU vs EF, E2 vs EF, E2 vs EU."""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import spec

S = spec()
MESH = (4, 8)
NH = int(os.environ.get("RS_H", "2"))
NA = int(os.environ.get("RS_AFTER", "3"))
HOFF = int(os.environ.get("RS_HOFF", "0"))
MODES = [m for m in os.environ.get("RS_MODES", "plain").split(",") if m]
SHIFT = int(os.environ.get("RS_SHIFT", "0"))
FRESH = os.environ.get("RS_FRESH", "0") == "1"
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
    [pytest.param(MESH, _params(), id="4x8-rtrace")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(3 * 3600)
def test_pone_resume_trace(mesh_device, device_params, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tests import test_p_store_device as SD
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import ccl as PCCL
    from models.demos.deepseek_v41_flash_d_p.tt import chunk_scalars, store_api
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.p_trace_set import PTraceSet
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
    h, n = NH * chunk + HOFF, (NH + NA) * chunk
    assert SHIFT % math.lcm(chunk, 192) == 0, (
        SHIFT,
        chunk,
    )  # (RS_SHIFT: same (start mod chunk, start mod 192) for every chunk)
    max_seq = -(-max(n + SHIFT + chunk, n + 2 * chunk + 1536 if FRESH else 0, 131072) // (4 * chunk)) * 4 * chunk
    if os.environ.get("PT_ART"):
        from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

        orig = AD.bringup_spec

        def _spec_art():
            s = orig()
            s.data.setdefault("paths", {})["art"] = os.environ["PT_ART"]
            return s

        monkeypatch.setattr(AD, "bringup_spec", _spec_art)
    monkeypatch.setitem(S.data["target"], "seq", max_seq)
    t0 = time.time()
    P = PInProc(md, nslot=1, max_seq=max_seq)
    # (the view reads switched on AFTER P's build: its compile warm-up runs under store_api.paused() with no store installed, and
    # INDEX_K_SOURCE=store's key read needs one [M g0m_rs]; store's own device test switches them after the build the same way.
    # Every view-path program is then built by E1, before any capture)
    if os.environ.get("RS_HIST", "view") == "view":
        monkeypatch.setenv("DS41_HISTORY_SRC", "view")
        monkeypatch.setenv("DS41_INDEX_K_SOURCE", "store")
    else:  # (RS_HIST=slab, TEST ONLY: P's own slab history + served index keys, the pre-Phase-B reads (tail's CLASS_AB setup))
        assert os.environ["RS_HIST"] == "slab", os.environ["RS_HIST"]
    settings.refresh()
    rt = P.runtime
    # (RS_SHIFT: the key owners' head slab covers n + RS_SHIFT, so the shifted chunks keep T1's store write plan (a chunk past the head
    # writes no head rows: another plan, another key, eager))
    head_pos = max(32768, -(-(n + SHIFT) // 4096) * 4096) if SHIFT else 32768
    d = SD._D(
        md,
        maxseq=max_seq,
        layers=list(range(P.n_layers)),
        head_pos=head_pos,
        pages=-(-(max(n + SHIFT, n + chunk + 1536 if FRESH else 0) + 256) // 128),
    )
    store = PS.PagedPStore(d, chunk_sizes=(P.chunk,))
    store.warm()
    # (the store's read views + the ring loader, as wire's build_backend under PONE_WIRE_RESUME=1, before any capture)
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
    nwin = min(P.n_layers, 20) if os.environ.get("DS41_DECODER_SKIP") == "decode" else P.n_layers
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

    def b_plan(mode, sh=0):
        """B's chunks [(lo, hi)]: every chunk from h (plain), or pone_driver.plan_chunks with PONE_RESUME_ALIGN 0 / 1 (``sh``: RS_SHIFT)"""
        h_, n_ = h + sh, n + sh
        if mode == "plain":
            return [(lo, min(lo + chunk, n_)) for lo in range(h_, n_, chunk)]
        assert mode in ("unaligned", "aligned"), mode
        monkeypatch.setenv("PONE_RESUME_ALIGN", "1" if mode == "aligned" else "0")
        try:
            return [(c.lo, c.hi) for c in PD.plan_chunks(h_, n_, (chunk,), total=n_)]
        finally:
            monkeypatch.delenv("PONE_RESUME_ALIGN")

    plans = {m: b_plan(m) for m in MODES}
    plans_sh = {m: b_plan(m, SHIFT) for m in MODES} if SHIFT else {}
    hdr = dict(
        chunk=chunk,
        h=h,
        n=n,
        build_s=round(time.time() - t0, 1),
        user=user,
        layers=P.n_layers,
        carried=nwin,
        plans=plans,
    )
    if SHIFT:
        hdr.update(shift=SHIFT, plans_shifted=plans_sh, head_pos=head_pos)
    hdr["hist"] = os.environ.get("RS_HIST", "view")
    print(f"PONE_RTRACE build {json.dumps(hdr)}", flush=True)
    g = torch.Generator().manual_seed(31)
    ids = torch.randint(100, 120000, (n + SHIFT + 1,), generator=g, dtype=torch.int64).numpy()
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R

    keys_b = []
    cur_h = [h]  # (B's h of the running pass: h, or h + RS_SHIFT)
    _key_of = rt._ptrace_key

    def _rec_key(st, start, *a, **k):  # (the key each chunk of B gets: its window carry pattern at its start)
        key = _key_of(st, start, *a, **k)
        if int(start) >= cur_h[0]:
            keys_b.append((int(start), None if key is None else str(key.win)))
        return key

    monkeypatch.setattr(rt, "_ptrace_key", _rec_key)

    def resume_b(rid, plan, sh=0):
        """request B: bound at h (views rebuilt), the slot history seeded, the window carry loaded from the rings, chunks ``plan`` of [h, n)
        (``sh``: both moved by RS_SHIFT)"""
        h_, n_ = h + sh, n + sh
        prev = store_api.install(store)
        try:
            store.bind(user, None, h_, n_, False)
            P.seed_history(0, torch.as_tensor(ids[:n_]), h_)
            P.carry_restored(store, 0, None, h_, list(range(nwin)))
            req_ids = ids if P.ids_ctx is not None else None
            for lo, hi in plan:
                store.chunk(lo, hi, chunk)
                inp = C.payload_tensor(md, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=P.sp))
                rt.prefill_chunk(
                    inp,
                    P.kv,
                    slot_id=0,
                    actual_start=lo,
                    actual_end=hi,
                    request_id=rid,
                    last=hi == n_,
                    global_write_start=lo,
                    req_ids=req_ids,
                )
                ttnn.deallocate(inp)
            ttnn.synchronize_device(md)
            return store.finish()
        finally:
            store_api.install(prev)

    def bits(x):
        x = x.contiguous()
        return (
            x.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()])
            if x.is_floating_point()
            else x
        )

    def snap(n_=n):
        out = {}
        for L in sorted(PS.SRC_RATIO):
            if L >= P.n_layers:
                continue
            e = torch.arange(n_ // PS.SRC_RATIO[L])
            cols = d.gather(d.pool.phys_rows(user, L, e), mrow)
            out[f"lat{L}"] = torch.stack([cols[c] for c in range(len(cols))])
        for L, o in d.index_owner.items():
            for nm in ("k_cache", "k_head"):
                out[f"{nm}{L}"] = torch.cat(
                    [ttnn.to_torch(t).float().reshape(-1) for t in ttnn.get_device_tensors(getattr(o, nm))]
                )
        pool, u = d.pool, user % d.U
        rr = torch.cat(
            [pool.ring_base(k) + u * pool.ring_rows + torch.arange(pool.ring_rows) for k in range(pool.n_ring_layers)]
        )
        cols = d.gather(rr, mrow)
        out["store_rings"] = torch.stack([cols[c] for c in range(len(cols))])
        for L in sorted(kvc.buf):  # (the KV views: replicated; chip (0, 0) and the user's mesh row's first chip)
            for r_ in sorted({0, mrow}):
                out[f"kview{L}_r{r_}"] = SD._fp8_dev_bytes(md, kvc.buf[L], r_).clone()
        for L in sorted(kb.buf):
            out[f"kblock{L}"] = torch.cat(
                [ttnn.to_torch(t).float().reshape(-1) for t in ttnn.get_device_tensors(kb.buf[L])]
            )
        st = rt.state(P.kv, 0)
        for i, c in st.window.items():
            r = getattr(c, "ring", None)
            if r is not None and getattr(r, "t", None) is not None:
                out[f"ring{i}"] = ttnn.to_torch(ttnn.get_device_tensors(r.t)[0]).clone()
        if FRESH:  # (P's own compressed KV / index-key slabs of the KV sources RS_FRESH_SRC (default 2), every chip)
            want = {int(v) for v in os.environ.get("RS_FRESH_SRC", "2").split(",") if v}
            for src, cc in sorted(getattr(st, "compress", {}).items()):
                if int(src) not in want:
                    continue
                for nm in ("ckv", "index_k"):
                    o = getattr(cc, nm, None)
                    t = getattr(getattr(o, "slab", None), "tensor", None)
                    if t is None:
                        t = getattr(getattr(o, "served", None), "tensor", None)
                    if t is not None:
                        out[f"pslab_{nm}{src}"] = torch.cat(
                            [bits(ttnn.to_torch(x)).reshape(-1) for x in ttnn.get_device_tensors(t)]
                        )
        return out

    def run(name, rid, mode=MODES[0], sh=0):
        keys_b.clear()
        cur_h[0] = h + sh
        plan = plans_sh[mode] if sh else plans[mode]
        tw = time.time()
        tm_a = P.prefill_store(
            rid, ids[: h + sh + 1], h + sh, store, user=user
        )  # (A: [0, h), its carries at h -> the rings)
        tb = time.time()
        tm_b = resume_b(rid + 1, plan, sh)
        wall_req = (time.time() - tb) * 1e3
        wall_b = round(wall_req / len(plan), 2)
        sn = snap(n + sh)
        store.pool.release(int(user))
        store.pool.sync_page_table()
        print(
            f"PONE_RTRACE pass {name} [{mode}] B {wall_b} ms a chunk, {round(wall_req, 1)} ms the request, {len(plan)} chunks "
            f"(A+B {round((time.time() - tw) * 1e3, 1)} ms; B store {tm_b}; B keys {keys_b})",
            flush=True,
        )
        return sn, wall_b, list(keys_b), round(wall_req, 1)

    def diff(a, b):
        bad = sorted(k for k in a if k not in b or a[k].shape != b[k].shape or not torch.equal(bits(a[k]), bits(b[k])))
        out = dict(equal=not bad, differ=bad[:24], n=len(a))
        if bad:
            out["n_bits_differ"] = {
                k: int((bits(a[k]) != bits(b[k])).sum()) for k in bad[:24] if k in b and a[k].shape == b[k].shape
            }
        return out

    rec = dict(hdr, arms={}, modes={})
    e3s = {}
    arms = [a for a in os.environ.get("RS_ARMS", "win,nowin").split(",") if a]
    try:
        e2s = {}
        for j, mode in enumerate(MODES):  # (every eager pass before the traces are enabled)
            if (
                SHIFT
            ):  # (§15.6: the shifted geometry's eager reference FIRST: its rows [n, n + RS_SHIFT) of the views and key slabs
                # (whole buffers in snap) then sit under E1 / E2 / T1 / T2 alike; run after E2 they were in T1 / T2's snapshots only, tbc4)
                assert len(MODES) == 1, "RS_SHIFT: one mode a run (another mode's E3 would rewrite those rows)"
                e3s[mode], e3_ms, _, e3_req = run(f"E3-{mode}", 8504 + 20 * j, mode, SHIFT)
            e1, _, _, _ = run(f"E1-{mode}", 8500 + 20 * j, mode)
            e2s[mode], eb, _, er = run(f"E2-{mode}", 8502 + 20 * j, mode)
            plan = plans[mode]
            rec["modes"][mode] = dict(
                plan=plan,
                b_replays_want=sum(  # (on the grid, full, not last, a whole chunk before it: §14.2, a ring-carry chunk is eager)
                    lo % chunk == 0
                    and hi - lo == chunk
                    and hi < n
                    and (
                        os.environ.get("PONE_P_TRACE_RING_CARRY", "0") == "1"  # (§15.4: ring-carry chunks replay too)
                        or (i > 0 and plan[i - 1][1] - plan[i - 1][0] == chunk)
                    )
                    for i, (lo, hi) in enumerate(plan)
                ),
                eager_b_ms=eb,
                eager_b_req_ms=er,
                eager_deterministic=diff(e1, e2s[mode]),
            )
            del e1
            if SHIFT:
                rec["modes"][mode].update(eager_shift_b_ms=e3_ms, eager_shift_b_req_ms=e3_req)
        if MODES == ["plain"]:
            rec["eager_b_ms"], rec["eager_deterministic"] = (
                rec["modes"]["plain"]["eager_b_ms"],
                rec["modes"]["plain"]["eager_deterministic"],
            )
        if FRESH:  # (coordinator 12-04: fresh vs used slot, eager, before any capture)
            mode = MODES[0]
            nx = int(
                os.environ.get("RS_FRESH_XLEN", str(n + chunk + 1536))
            )  # (= n: X leaves no row past n, whole buffers compare)
            assert nx + 1 <= max_seq, (nx, max_seq)
            gx = torch.Generator().manual_seed(77)
            idx = torch.randint(100, 120000, (nx + 1,), generator=gx, dtype=torch.int64).numpy()
            P.prefill_store(8600, idx, nx, store, user=user)  # (X: another request on the slot, longer, its own ids)
            store.pool.release(int(user))
            store.pool.sync_page_table()
            eu, _, _, _ = run(f"EU-{mode}", 8602, mode)
            key = (id(P.kv), 0)
            old = rt._states.pop(
                key
            )  # (a FRESH state: the slot's DS41DeviceState freed, built again by the next rt.state)
            old.free()
            del old
            ef, ef_ms, _, _ = run(f"EF-{mode}", 8604, mode)
            fr = dict(
                used_vs_fresh=diff(eu, ef),
                e2_vs_fresh=diff(e2s[mode], ef),
                e2_vs_used=diff(e2s[mode], eu),
                fresh_b_ms=ef_ms,
            )
            rec["fresh"] = fr
            print(f"PONE_RTRACE fresh {json.dumps(fr)}", flush=True)
            del eu, ef
        rt.enable_ptraces()
        k = 0
        for j, mode in enumerate(MODES):
            e2 = e2s[mode]
            for arm in arms:
                assert arm in ("win", "nowin", "keys"), arm
                monkeypatch.setenv("PONE_P_TRACE_WIN_KEY", "0" if arm == "nowin" else "1")
                if k:
                    rt.ptraces.release_all()
                    cs_ = chunk_scalars.instance(md)
                    cs_.frozen = False
                    rt.ptraces = PTraceSet(md, cs=cs_)
                    rt._ptrace_books, rt.ptrace_why = {}, {}
                a = {}
                if (
                    arm == "keys"
                ):  # (the keys and eager reasons of B's chunks, no capture: an empty frozen set; mock-safe)
                    rt.ptrace_capture = False
                    rt.ptraces.freeze()
                    _, a["b_ms"], a["b_keys"], _ = run(f"K-{mode}", 8510 + 20 * j + 4 * k, mode)
                    a["why_eager"] = dict(rt.ptrace_why)
                    rec["arms"][f"keys-{mode}"] = a
                    print(f"PONE_RTRACE arm keys [{mode}] {json.dumps(a)}", flush=True)
                    k += 1
                    continue
                rt.ptrace_capture = True
                t1, a["t1_b_ms"], a["t1_b_keys"], a["t1_b_req_ms"] = run(
                    f"T1-{arm}-{mode}", 8510 + 20 * j + 4 * k, mode
                )
                rt.ptrace_capture = False
                rt.ptraces.freeze()
                a["t1_vs_eager"] = diff(t1, e2)
                del t1
                t2, a["t2_b_ms"], a["t2_b_keys"], a["t2_b_req_ms"] = run(
                    f"T2-{arm}-{mode}", 8512 + 20 * j + 4 * k, mode
                )
                a["t2_vs_eager"] = diff(t2, e2)
                del t2
                a["t2_b_keyed"] = sum(kk is not None for _, kk in a["t2_b_keys"])
                if (
                    SHIFT
                ):  # (§15.6: frozen, A and B moved by RS_SHIFT: B's chunks replay T1's traces at other starts of their classes)
                    s0 = dict(rt.ptraces.stats)
                    t3, a["t3_b_ms"], a["t3_b_keys"], a["t3_b_req_ms"] = run(
                        f"T3-{arm}-{mode}", 9510 + 20 * j + 4 * k, mode, SHIFT  # (ids apart from every other pass's)
                    )
                    a["t3_vs_eager"] = diff(t3, e3s[mode])
                    del t3
                    a["t3_b_keyed"] = sum(kk is not None for _, kk in a["t3_b_keys"])
                    a["t3_stats"] = {kk: int(v) - int(s0.get(kk, 0)) for kk, v in dict(rt.ptraces.stats).items()}
                a["keys"] = [str(x) for x in rt.ptraces.traces]
                a["stats"] = dict(rt.ptraces.stats)
                a["why_eager"] = dict(rt.ptrace_why)
                rec["arms"][arm if MODES == ["plain"] else f"{arm}-{mode}"] = a
                print(f"PONE_RTRACE arm {arm} [{mode}] {json.dumps(a)}", flush=True)
                k += 1
    except Exception as e:  # noqa: BLE001 - a blocker is a finding
        import traceback

        rec["error"] = f"{type(e).__name__}: {str(e)[:800]}"
        print("PONE_RTRACE traceback\n" + "".join(traceback.format_exc().splitlines(keepends=True)[-60:]), flush=True)
        # (the Python frames alone: a TT_FATAL's message carries a C++ backtrace that pushes them out of the tail above)
        print(
            "PONE_RTRACE pyframes\n" + "".join(traceback.format_list(traceback.extract_tb(e.__traceback__)[-25:])),
            flush=True,
        )
    print(f"PONE_RTRACE {json.dumps(rec)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "pone_rtrace.json"), "w") as f:
        json.dump(rec, f, indent=1)
    if getattr(rt, "ptraces", None) is not None:
        rt.ptraces.release_all()
    assert "error" not in rec, rec["error"]
