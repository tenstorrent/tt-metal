"""CPU tests of P's two slot classes (pfrate 12-01, P_SLOTS_SMALL): per-slot capacity, routing by length, the 'move' of a conversation that outgrows a small slot (copy [0, q) +
ring checkpoint into a large slot, the small one freed at commit), the class-aware eviction, and a replay of the B=32 c55 AgentX export through the real ResidentStore (hit >= 94%)."""
import glob
import json
import os

import numpy as np
import pytest

from pf_two_node import p_prefix as PP

M, SMALL = 1044480, 256000  # (the device-checked small size: an even number of 5120 chunks, slots2_setup R1/R2)


def ids_of(seed, n):
    return np.random.default_rng(seed).integers(0, 129280, size=n, dtype=np.uint32)


def store(nb, ns, **kw):
    kw = dict(dict(enabled=True, small="both", multi=True, zc=True, evict_w=0.0), **kw)
    return PP.ResidentStore(nb + ns, M, slot_caps=[M] * nb + [SMALL] * ns, **kw)


def serve(st, ids, n, ck=True):
    """the serve loop on the store: begin, (device work), commit with the ring checkpoint at the last chunk's start (P_CKPT_MULTI)"""
    d = st.begin(ids, n, 0)
    if d is not None:
        st.commit(d, ids, ckpt=("ring", d.last_start) if ck else None, ckpt_pos=d.last_start if ck else None)
    return d


def test_fits_and_defaults():
    st = store(1, 2)
    assert st.fits(0, 1_000_000) and not st.fits(1, 300_000) and st.fits(1, 200_000)
    assert not st.fits(1, SMALL - 1000)  # (the padded last chunk must fit too)
    one = PP.ResidentStore(3, M)
    assert one.caps == [M] * 3 and one.fits(2, 1_000_000)
    with pytest.raises(AssertionError):
        PP.ResidentStore(2, M, slot_caps=[SMALL, SMALL])  # (max_seq is the largest class)


def test_small_request_takes_small_slot_big_takes_big():
    st = store(2, 3)
    d = serve(st, ids_of(1, 50_000), 50_000)
    assert st.caps[d.slot] == SMALL
    d2 = serve(st, ids_of(2, 400_000), 400_000)
    assert st.caps[d2.slot] == M


def test_growth_moves_to_big_slot_and_frees_small():
    st = store(2, 3)
    a = ids_of(3, 300_000)
    d1 = serve(st, a, 200_000)
    small_slot = d1.slot
    assert st.caps[small_slot] == SMALL
    d2 = st.begin(a, 300_000, 0)
    assert d2.kind == "move" and d2.move and d2.donor_slot == small_slot and st.caps[d2.slot] == M
    assert 0 < d2.base <= 200_000 and d2.load_ckpt == ("ring", d2.base)  # (restart at the stored checkpoint of the previous turn)
    assert small_slot in st.busy and st.slots[small_slot] is not None  # (the donor stays readable while the copy runs)
    st.commit(d2, a, ckpt=("ring", d2.last_start), ckpt_pos=d2.last_start)
    assert st.slots[small_slot] is None and small_slot not in st.busy and st.slots[d2.slot].cap == 300_000
    d3 = st.begin(a, 300_000, 0)  # (same prompt again: resumes in the big slot)
    assert d3.slot == d2.slot and d3.kind == "same"


def test_move_abort_keeps_the_donor():
    st = store(1, 1)
    a = ids_of(4, 300_000)
    d1 = serve(st, a, 200_000)
    d2 = st.begin(a, 300_000, 0)
    assert d2.kind == "move"
    st.abort(d2)
    assert st.slots[d1.slot] is not None and d1.slot not in st.busy and st.slots[d2.slot] is None
    assert st.lookup(a, 200_000)[3] in ("same", "resume", "cont", "ckpt")


def test_outgrown_without_checkpoint_is_cold_in_big():
    st = store(1, 1)
    a = ids_of(5, 300_000)
    serve(st, a, 200_000, ck=False)
    d = st.begin(a, 300_000, 0)
    assert d.kind == "cold" and st.caps[d.slot] == M and d.reason == "outgrown"


def test_eviction_order_free_small_free_big_then_lru_small():
    st = store(1, 2)
    t = [0.0]
    st.clock = lambda: t[0]
    ds = []
    for k in range(3):  # 2 small + then the free big slot
        t[0] += 1
        ds.append(serve(st, ids_of(10 + k, 40_000), 40_000))
    assert [st.caps[d.slot] for d in ds] == [SMALL, SMALL, M]
    t[0] += 1
    d = serve(st, ids_of(20, 40_000), 40_000)  # (all full: evict the LRU SMALL one, not the big)
    assert d.slot == ds[0].slot and d.evicted
    t[0] += 1
    d = serve(st, ids_of(21, 500_000), 500_000)  # (needs big: evicts the big slot's occupant even though smaller entries are older)
    assert st.caps[d.slot] == M and d.slot == ds[2].slot


def test_big_request_never_lands_in_small():
    st = store(1, 3)
    serve(st, ids_of(30, 600_000), 600_000)
    st.busy.add(0)
    assert st.begin(ids_of(31, 400_000), 400_000, 0) is None  # (the only big slot is in flight: no slot)


def _export():
    c = sorted(glob.glob("/mnt/tt-data/ssinghal/dsv4-logs/pfrate/b32_c55_profile_export.jsonl"))  # (a frozen copy of the two_B32D_r2 c55 window's export: the live arm dir is reused by new windows)
    return c[0] if c else None


@pytest.mark.skipif(_export() is None, reason="no B=32 export on this machine")
def test_replay_b32_export_hit():
    """replay of the measured B=32 c55 AgentX export (warm-up replayed, profiling counted) through the REAL store: conversations as prefix-extending id streams,
    requests in start order, a slot pinned until its request ends. 24 x 1M + 128 x 256000 (evict_w 3000 s per 1M) must reach >= 94%; the old 64 x 1M (evict_w 300) ~79%."""
    reqs = []
    for l in open(_export()):
        try:
            d = json.loads(l)
        except Exception:
            continue
        m = d["metadata"]
        if m.get("benchmark_phase") not in ("profiling", "warmup") or m.get("was_cancelled"):
            continue
        n = int(d["metrics"].get("input_sequence_length", {}).get("value") or 0)
        reqs.append((m["request_start_ns"] / 1e9, m["request_end_ns"] / 1e9, m.get("conversation_id"), n, m.get("benchmark_phase") == "profiling"))

    def run(st):
        streams, ev = {}, []
        for i, r in enumerate(reqs):
            ev += [(r[0], 1, i), (r[1], 0, i)]
        ev.sort()
        tclock = [0.0]
        st.clock = lambda: tclock[0]
        pend, hit, tot = {}, 0, 0
        for t, kind, i in ev:
            tclock[0] = t
            s, e, c, n, prof = reqs[i]
            if c not in streams:
                streams[c] = ids_of(abs(hash(c)) % (2**31), 760_000)
            ids = streams[c]
            if kind == 1:
                if n < 1 or not st.servable(n)[0]:
                    continue
                d = st.begin(ids, n, 0)
                if d is None:
                    tot += n * prof
                    continue
                tot += n * prof
                hit += (d.base if d.kind != "cold" else 0) * prof
                pend[i] = d
            elif i in pend:
                d = pend.pop(i)
                st.commit(d, ids, ckpt=("ring", d.last_start), ckpt_pos=d.last_start)
        return hit / max(1, tot) * 100

    two = run(store(24, 128, evict_w=3000.0))  # (the device-checked config, .45 run 5: 24 x 1M + 128 x 256000 fits DRAM)
    one = run(PP.ResidentStore(64, M, enabled=True, small="both", multi=True, zc=True, evict_w=300.0))
    print(f"\nB=32 c55 replay through ResidentStore: 24 x 1M + 128 x 256000 (evict_w 3000) hit {two:.1f}% | 64 x 1M (evict_w 300, the run's config) hit {one:.1f}%")
    assert two >= 94.0 and two > one + 10


def test_copy_prefix_kv_across_classes(monkeypatch):
    """slab_copy.copy_prefix_kv: rows [0, ceil(p/chunk) x stripe / ratio) of every (config, layer) slab of the source slot copied into the destination slot of ANOTHER allocation whose slabs are
    longer (small -> large class); snapshots skipped; a copy that does not fit the destination slab is refused."""
    import sys
    import types

    calls = []
    mod = types.ModuleType("page_copy")
    mod.page_copy = lambda st, dt, so, do, n: calls.append((st, dt, so, do, n))
    for name in ("models", "models.demos", "models.demos.deepseek_v41_flash_d_p", "models.demos.deepseek_v41_flash_d_p.tt"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "models.demos.deepseek_v41_flash_d_p.tt.page_copy", mod)
    from pf_two_node.slab_copy import copy_prefix_kv

    class Slab:
        def __init__(self, tensor, batch, rows, width):
            self.tensor, self.batch, self.rows, self.width = tensor, batch, rows, width

    def kv(name, seq, nslot):
        cfgs = [dict(name="lat", stripe=8, ratio=2, alloc=[2, 8]), dict(name="keys", stripe=8, ratio=1, alloc=[20]), dict(name="snap", snapshot=True, alloc=[0])]
        rows = lambda c: 128 if c.get("snapshot") else seq // 5120 * c["stripe"] // c.get("ratio", 1)  # noqa: E731

        class Con:
            configs = cfgs

            def slabs(self, slot):
                return {L: {c["name"]: Slab(f"{name}:{c['name']}", slot * len(c["alloc"]) + i, rows(c), 512) for c in cfgs for i, L2 in enumerate(c["alloc"]) if L2 == L} for c0 in cfgs for L in c0["alloc"]}

        return types.SimpleNamespace(contract=Con())

    small, big = kv("small", 262144, 4), kv("big", 1044480, 2)
    n = copy_prefix_kv(small, 3, big, 1, 200_000)
    assert len(calls) == 3 and all(c[0].startswith("small:") and c[1].startswith("big:") for c in calls)
    lat = [c for c in calls if c[0] == "small:lat"]
    assert lat[0][4] == -(-200_000 // 5120) * 8 // 2 and lat[0][2] == 3 * 2 * (262144 // 5120 * 8 // 2) and lat[0][3] == 1 * 2 * (1044480 // 5120 * 8 // 2)
    assert n == sum(c[4] for c in calls)
    with pytest.raises(AssertionError):
        copy_prefix_kv(big, 1, small, 3, 600_000)  # (does not fit the small slab)


def test_cold_lcp_probe_reports_shared_prefix():
    """a cold request records the longest prefix it shares with a resident entry and the best checkpoint below it (the xconv headroom measurement)"""
    st = store(2, 2)
    a = ids_of(40, 60_000)
    st.commit(st.begin(a, 30_000, 0), a, ckpt=("ring", 10240), ckpt_pos=10240, extra={5120: ("g", 5120)})
    b = a.copy()
    b[20_000:] = ids_of(41, 40_000)  # shares [0, 20000) only
    d = st.begin(b, 50_000, 0)
    assert d.kind in ("cold", "ckpt", "xconv")
    if d.kind == "cold":
        assert d.lcp[0] == 20_000 and d.lcp[1] in (5120, 10240)
