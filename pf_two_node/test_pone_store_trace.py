"""pone perf-trace G1 of the traced chunk path WITH THE STORE (DS41_STORE=paged: P's chunk rows also go to rel7's pool and key
slabs, rel7's tt/p_store.PagedPStore, standalone as in store's test_p_store_time): PInProc.prefill_store over one request
of ST_CHUNKS whole chunks, user USER.
  E1, E2: eager (E2 the reference; E1 == E2 the determinism check);
  T1:     enable_ptraces + ptrace_capture (each kind captured at its first chunk, then replayed);
  T2:     frozen, every chunk a replay.
After each pass: the user's pool latents of every KV source (rel7's paged_gather_rows over the page table, every column of the
user's mesh row), the key owners' k_cache / k_head (whole tensors) and P's window rings. T1 / T2 == E2 bit-equal?
The store's key ids: PONE_STORE_KEY_IDS (default here: refresh, exact ids as device data: store's trace-ready mode).
ST_ARMS (audit_trace.md §11, the head slab's end: ST_CHUNKS >= 8 at 5120 crosses it at 32,832 tokens): a comma list of trace
arms run after E1 / E2 (PONE_STORE_IDS_DATA=0) and E3 (eager under IDS_DATA=1: must equal E2), each with a fresh trace set
(T1 capture + T2 frozen):
  noplan  PONE_P_TRACE_STORE_KEY=0 (the key before the fix) + IDS_DATA=0: expected to differ in k_head (wire g3e);
  exact   the store plan in the key + IDS_DATA=0 (the chunks past the head slab: their own class);
  fixed   the plan in the key + IDS_DATA=1 (store 23aa6ff85be: an all-SKIP head write past the head: one cont class).
Items also include the store's ring rows of the user (put_carry). ST_TAP=1 (post-rel8 item 2, PONE_P_TRACE_PIN): every
window pin armed at the request's tip (n // 512 x 512, tt/halo_tap) before it; items 'tap<L>' (the tip's halo rows) and 'pin<L>' (every chip's pin). 'PONE_STRACE {json}'. Env: ST_CHUNKS (4), ST_ARMS,
PONE_STORE_KEY_IDS, P7_P_LAYERS (21 under DECODER_SKIP=decode)."""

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
NCH = int(os.environ.get("ST_CHUNKS", "4"))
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
    [pytest.param(MESH, _params(), id="4x8-strace")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(3 * 3600)
def test_pone_store_trace(mesh_device, device_params, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tests import test_p_store_device as SD
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    from pf_two_node.p7_inproc import PInProc

    md = mesh_device
    from models.demos.deepseek_v41_flash_d_p.tt import trace_overlap as TOV

    TOV.install()  # (§12: PONE_TRACE_OVERLAP=log | strict: every capture's scratch vs the allocator's blocks at each replay)
    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_IDS_CALLER", "1")
    if os.environ.get("PONE_STORE_KEY_IDS") is None:
        monkeypatch.setenv("PONE_STORE_KEY_IDS", "refresh")
    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    chunk = int(S.get("target.chunk"))
    # (pone M1: ST_SIZE = the request's chunk size, a lane of a multi-size P (PONE_P_SIZES) when it is not the main one)
    size = int(os.environ.get("ST_SIZE", str(chunk)))
    cap = NCH * size
    # (trace B, audit_trace.md §15.3: ST_TAILS="t1,t2,..": each pass runs one request per tail, cap = NCH x size + t, its last chunk
    #  a partial zone / final chunk; their items are compared per request. Empty: the one request of NCH whole chunks, as before)
    tails = [int(x) for x in os.environ.get("ST_TAILS", "").split(",") if x.strip()]
    caps = [cap + t for t in tails] if tails else [cap]
    cap = max(caps)
    # (ST_SEQ_SIZES: the sizes whose lcm sets max_seq, so a single-size reference run and a multi-size run share every shape)
    seq_sizes = os.environ.get("ST_SEQ_SIZES", "") + "," + os.environ.get("PONE_P_SIZES", "")
    lcm = math.lcm(chunk, size, *[int(x) for x in seq_sizes.split(",") if x.strip()])
    # (a whole number of chunks, a multiple of 4 of them: PONE_P_TRACE_HIST=full gathers every source's whole capacity, rows a
    #  chip = chunks x stripe / ratio, which must be a multiple of 32 for ckv_bfp4_rows: 3072 with 43 chunks gave 2064)
    max_seq = -(-max(cap + chunk, 131072) // (4 * lcm)) * 4 * lcm
    if os.environ.get("PT_ART"):  # (the runtime loads its own spec: the art override there too)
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
    settings.refresh()
    rt = P.runtime
    d = SD._D(md, maxseq=max_seq, layers=list(range(P.n_layers)), head_pos=32768, pages=-(-(cap + 256) // 128))
    store = PS.PagedPStore(d, chunk_sizes=tuple(sorted({P.chunk, size})))
    store.warm()
    user, mrow = SD.USER, SD.USER // SD.U
    hdr = dict(
        chunk=chunk,
        chunks=NCH,
        caps=caps,
        trace_b={
            k: os.environ.get(k)
            for k in ("PONE_P_TRACE_B", "PONE_P_TRACE_ZONE_IX", "PONE_P_TRACE_END_MASK", "DS41_DECODER_SKIP")
        },
        build_s=round(time.time() - t0, 1),
        key_ids=os.environ.get("PONE_STORE_KEY_IDS"),
        user=user,
        layers=P.n_layers,
    )
    print(f"PONE_STRACE build {json.dumps(hdr)}", flush=True)
    g = torch.Generator().manual_seed(29)
    ids = torch.randint(100, 120000, (cap + 1,), generator=g, dtype=torch.int64).numpy()

    def snap(n=None):
        n = cap if n is None else int(n)
        out = {}
        for L in sorted(PS.SRC_RATIO):
            if L >= P.n_layers:
                continue
            e = torch.arange(n // PS.SRC_RATIO[L])
            cols = d.gather(d.pool.phys_rows(user, L, e), mrow)
            out[f"lat{L}"] = torch.stack([cols[c] for c in range(len(cols))])
        for L, o in d.index_owner.items():
            for nm in ("k_cache", "k_head"):
                out[f"{nm}{L}"] = torch.cat(
                    [ttnn.to_torch(t).float().reshape(-1) for t in ttnn.get_device_tensors(getattr(o, nm))]
                )
        pool, u = d.pool, user % d.U
        # (only the slots put_carry writes (the carried layers'; ring slot = layer here): the others are never written, their bytes
        # are whatever the allocation held, different per process [M st_lcmp1024f])
        n_carried = min(P.n_layers, 20) if os.environ.get("DS41_DECODER_SKIP") == "decode" else P.n_layers
        rr = torch.cat(
            [pool.ring_base(k) + u * pool.ring_rows + torch.arange(pool.ring_rows) for k in range(n_carried)]
        )
        cols = d.gather(rr, mrow)
        out["store_rings"] = torch.stack([cols[c] for c in range(len(cols))])
        with P.as_size(size):  # (the request's size: that lane's slot state)
            st = rt.state(P.kv, 0)
        for i, c in st.window.items():
            r = getattr(c, "ring", None)
            if r is not None and getattr(r, "t", None) is not None:
                if (
                    os.environ.get("ST_RING_ALL", "0") == "1"
                ):  # (trace B debug: every chip's local ring, [chips, .., 192, 512])
                    out[f"ring{i}"] = torch.stack([ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(r.t)])
                else:
                    out[f"ring{i}"] = ttnn.to_torch(ttnn.get_device_tensors(r.t)[0]).clone()
            if (
                os.environ.get("ST_HOST_STATE", "0") == "1"
            ):  # (trace B debug: the window cache's host bookkeeping, as ints)

                def _iv(v):
                    return -1 if v is None else int(v)

                vals = []
                if r is not None:
                    vals += [_iv(x) for x in getattr(r, "pos", [])] + [_iv(x) for x in getattr(r, "vend", [])]
                    vals += [_iv(x) for x in getattr(r, "own", [])] + [_iv(getattr(r, "end", None))]
                    vals += [int(bool(getattr(r, "history", False)))]
                for nm in ("snap_cap", "rtail_end", "cut"):
                    vals.append(_iv(getattr(c, nm, None)))
                for nm in ("snap_missing", "missing", "_tail_blocks", "_tail"):
                    v = getattr(c, nm, None)
                    vals += [-1, -1] if v is None else [_iv(v[0]), _iv(v[1]) if not hasattr(v[1], "shape") else -2]
                out[f"host{i}"] = torch.tensor(vals, dtype=torch.int64)
        return out

    chunk_keys = []  # (the trace key each chunk got: start -> its window carry pattern / class)
    _key_of = rt._ptrace_key

    def _rec_key(st_, start, *a, **k):
        key = _key_of(st_, start, *a, **k)
        chunk_keys.append((int(start), None if key is None else f"{key.kind}/{key.ring}/{key.bsel}/{key.win}"))
        return key

    rt._ptrace_key = _rec_key

    def run(name, rid):
        chunk_keys.clear()
        sn, walls, tms = {}, [], []
        for j, c in enumerate(caps):  # (one request per cap; ST_TAILS: per-request items "r<j>/<item>")
            tap = os.environ.get("ST_TAP", "0") == "1"
            if (
                tap
            ):  # (post-rel8 item 2: the APC tip tap, tt/halo_tap: every pin at the prompt's tip before the request)
                from models.demos.deepseek_v41_flash_d_p.tt import halo_tap as HT

                with P.as_size(size):
                    wins = dict(rt.state(P.kv, 0).window)
                tip = c // 512 * 512
                assert HT.arm(list(wins.values()), tip), "ST_TAP: a window cache keeps no pin"
            tw = time.time()
            tm = P.prefill_store(rid + 100 * j, ids[: c + 1], c, store, user=user, size=size)
            ttnn.synchronize_device(md)
            walls.append(round((time.time() - tw) * 1e3, 1))
            tms.append(tm)
            one = snap(c)
            if tap:  # (the tip's halo rows (carry(tip): the pin or the ring) and every chip's pin, then disarm)
                got = HT.rows(wins, tip, sorted(wins))
                for L, t in got.items():
                    one[f"tap{L}"] = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).clone()
                HT.free(wins, got)
                for L, w in wins.items():
                    one[f"pin{L}"] = torch.stack([ttnn.to_torch(x).clone() for x in ttnn.get_device_tensors(w.pin.t)])
                HT.disarm(list(wins.values()))
            sn.update(one if len(caps) == 1 else {f"r{j}/{k}": v for k, v in one.items()})
            store.pool.release(int(user))
            store.pool.sync_page_table()
        nch = sum(-(-c // size) for c in caps)
        wall = round(sum(walls) / nch, 2)
        print(
            f"PONE_STRACE pass {name} {wall} ms a chunk, {walls} ms per request (caps {caps}; prefill_store {tms}); keys {chunk_keys}",
            flush=True,
        )
        return sn, wall

    def bits(x):  # (bit patterns: NaN rows, e.g. never-written fp8 pool rows, compare equal to themselves)
        x = x.contiguous()
        return (
            x.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]) if x.is_floating_point() else x
        )

    def diff(a, b):
        bad = sorted(k for k in a if k not in b or a[k].shape != b[k].shape or not torch.equal(bits(a[k]), bits(b[k])))
        bad += sorted(
            f"missing:{k}" for k in b if k not in a
        )  # (an item one pass lacks: [M .46 c9] T lacked the +out+pin last_out)
        out = dict(equal=not bad, differ=bad[:20], n=len(a))
        nan = {
            k: int(torch.isnan(v).sum()) for k, v in a.items() if v.is_floating_point() and bool(torch.isnan(v).any())
        }
        if nan:
            out["nan_elems"] = nan  # (bitwise compare: NaNs count as equal when their bits are)
        if bad:
            out["n_bits_differ"] = {
                k: int((bits(a[k]) != bits(b[k])).sum()) for k in bad[:20] if k in b and a[k].shape == b[k].shape
            }
            # (trace B debug: which rows of a P window ring differ (a ring row = a ring slot p % 192), and how many)
            rows = {}
            for k in bad[:6]:
                if k in b and a[k].shape == b[k].shape and a[k].dim() >= 2 and "ring" in k:
                    r_ = (bits(a[k]) != bits(b[k])).reshape(-1, a[k].shape[-1]).any(-1).nonzero().reshape(-1).tolist()
                    rows[k] = dict(n=len(r_), of=int(a[k].numel() // a[k].shape[-1]), first=r_[:16], last=r_[-4:])
                    if (
                        a[k].dim() >= 3 and os.environ.get("ST_RING_ALL", "0") == "1"
                    ):  # (per chip: which chips' rings differ)
                        pc = (
                            (bits(a[k]) != bits(b[k])).reshape(a[k].shape[0], -1).any(-1).nonzero().reshape(-1).tolist()
                        )
                        rows[k]["chips"] = pc
            if rows:
                out["ring_rows_differ"] = rows
        if (
            "store_rings" in bad and a["store_rings"].shape == b["store_rings"].shape
        ):  # (which column / ring slot / row)
            R_ = int(d.pool.ring_rows)
            rows = (bits(a["store_rings"]) != bits(b["store_rings"])).any(-1).nonzero().tolist()
            out["store_rings_rows"] = dict(
                n=len(rows),
                slots=sorted({r // R_ for _, r in rows}),
                cols=sorted({c for c, _ in rows}),
                first=[(c, r // R_, r % R_) for c, r in rows[:12]],
            )
        return out

    rec = dict(hdr)
    arms = [a for a in os.environ.get("ST_ARMS", "").split(",") if a]
    if arms:
        from models.demos.deepseek_v41_flash_d_p.tt import chunk_scalars
        from models.demos.deepseek_v41_flash_d_p.tt.p_trace_set import PTraceSet

        rec["arms"] = {}
        try:
            monkeypatch.setenv("PONE_STORE_IDS_DATA", "0")
            e1, _ = run("E1", 7500)
            e2, rec["eager_ms"] = run("E2", 7501)
            rec["eager_deterministic"] = diff(e1, e2)
            monkeypatch.setenv("PONE_STORE_IDS_DATA", "1")
            e3, rec["eager_fixed_ms"] = run("E3", 7502)
            rec["eager_fixed_vs_exact"] = diff(e3, e2)
            rt.enable_ptraces()
            for k, arm in enumerate(arms):
                assert arm in ("noplan", "exact", "fixed"), arm
                monkeypatch.setenv("PONE_STORE_IDS_DATA", "1" if arm == "fixed" else "0")
                monkeypatch.setenv("PONE_P_TRACE_STORE_KEY", "0" if arm == "noplan" else "1")
                if k:  # (a fresh trace set: no trace of the previous arm is replayed)
                    rt.ptraces.release_all()
                    cs_ = chunk_scalars.instance(md)
                    cs_.frozen = False  # (as at boot: the capture pass runs before the freeze)
                    rt.ptraces = PTraceSet(md, cs=cs_)
                    rt._ptrace_books, rt.ptrace_why = {}, {}
                a = {}
                rt.ptrace_capture = True
                t1, a["t1_ms"] = run(f"T1-{arm}", 7510 + 2 * k)
                rt.ptrace_capture = False
                rt.ptraces.freeze()
                a["t1_vs_eager"] = diff(t1, e2)
                t2, a["traced_ms"] = run(f"T2-{arm}", 7511 + 2 * k)
                a["t2_vs_eager"] = diff(t2, e2)
                a["keys"] = [str(x) for x in rt.ptraces.traces]
                a["stats"] = dict(rt.ptraces.stats)
                a["why_eager"] = dict(rt.ptrace_why)
                rec["arms"][arm] = a
                print(f"PONE_STRACE arm {arm} {json.dumps(a)}", flush=True)
        except Exception as e:  # noqa: BLE001 - a blocker is a finding
            import traceback

            rec["error"] = f"{type(e).__name__}: {str(e)[:800]}"
            print(
                "PONE_STRACE traceback\n" + "".join(traceback.format_exc().splitlines(keepends=True)[-60:]), flush=True
            )
        rec["trace_overlap"] = TOV.summary()
        print(f"PONE_STRACE {json.dumps(rec)}", flush=True)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "pone_strace.json"), "w") as f:
            json.dump(rec, f, indent=1)
        if getattr(rt, "ptraces", None) is not None:
            rt.ptraces.release_all()
        assert "error" not in rec, rec["error"]
        return
    try:
        e1, _ = run("E1", 7500)
        e2, rec["eager_ms"] = run("E2", 7501)
        rec["eager_deterministic"] = diff(e1, e2)
        ref_mode = os.environ.get("ST_REF_MODE", "")
        if ref_mode:  # (pone M1: a lane vs a single-size build of the same size, across two processes: item hashes)
            import hashlib

            hp = os.path.join(os.environ["ST_REF_DIR"], f"st_ref_{size}_{NCH}.json")
            hs = {k: hashlib.sha256(bits(v).numpy().tobytes()).hexdigest() for k, v in e2.items()}
            if ref_mode == "save":
                os.makedirs(os.path.dirname(hp), exist_ok=True)
                with open(hp, "w") as f:
                    json.dump(hs, f)
                rec["ref_saved"] = hp
            else:
                ref = json.load(open(hp))
                bad = sorted(k for k in ref if hs.get(k) != ref[k])
                rec["vs_single_size"] = dict(equal=not bad and set(ref) == set(hs), differ=bad[:24], n=len(ref))
        if (
            os.environ.get("ST_NO_TRACE", "0") != "1"
        ):  # (ST_NO_TRACE=1: the eager passes only; a MOCK cannot capture traces: the
            # simulated device segfaults in begin_trace_capture [M g0m_lane .46 12-03])
            rt.enable_ptraces()
            rt.ptrace_capture = True
            t1, rec["t1_ms"] = run("T1", 7502)
            rt.ptrace_capture = False
            rt.ptraces.freeze()
            rec["t1_vs_eager"] = diff(t1, e2)
            planted = []
            if os.environ.get("ST_OVERLAP_PLANT", "0") == "1" and TOV.mode() != "off":
                # (§12 gate (b): buffers allocated after the captures and alive at the T2 replays, sized like the largest DRAM
                # scratch ranges: they should land in freed scratch and be reported; junk the replays may overwrite)
                print(f"PONE_STRACE overlap before plant {TOV.summary()}", flush=True)
                sc = sorted(
                    (x for v in TOV._STATE["scratch"].values() for x in v if x["type"] == "DRAM"),
                    key=lambda x: x["lo"] - x["hi"],
                )
                for x in sc[:8]:
                    rows = max(1, (x["hi"] - x["lo"]) * 8 // 1024)  # (per-bank bytes x 8 DRAM banks, 1 KiB rows)
                    planted.append(
                        ttnn.allocate_tensor_on_device(
                            ttnn.Shape([1, 1, rows, 512]),
                            ttnn.bfloat16,
                            ttnn.ROW_MAJOR_LAYOUT,
                            md,
                            ttnn.DRAM_MEMORY_CONFIG,
                        )
                    )
                rec["planted"] = len(planted)
            t2, rec["traced_ms"] = run("T2", 7503)
            for x in planted:
                ttnn.deallocate(x)
            rec["t2_vs_eager"] = diff(t2, e2)
            rec["keys"] = [str(k) for k in rt.ptraces.traces]
            rec["stats"] = dict(rt.ptraces.stats)
            rec["why_eager"] = dict(rt.ptrace_why)
    except Exception as e:  # noqa: BLE001 - a blocker is a finding
        import traceback

        rec["error"] = f"{type(e).__name__}: {str(e)[:800]}"
        tb = traceback.format_exc().splitlines(keepends=True)
        print("PONE_STRACE traceback (head)\n" + "".join(tb[:40]), flush=True)
        print("PONE_STRACE traceback\n" + "".join(tb[-60:]), flush=True)
    rec["trace_overlap"] = TOV.summary()
    print(f"PONE_STRACE {json.dumps(rec)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "pone_strace.json"), "w") as f:
        json.dump(rec, f, indent=1)
    if getattr(rt, "ptraces", None) is not None:
        rt.ptraces.release_all()
    assert "error" not in rec, rec["error"]
