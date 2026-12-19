"""Batched-row prefill (NEMOCHONK_PREFILL_BATCH=1, model.prefill_rows) vs the rows one by one, same generator:
- outputs: last-position logits per row (bit-identical expected where every token-wise program matches; else KL and
  top-1), GDP state per slot (conv window, recurrent S) and the MQA caches (KV and indexer keys, every layer), with
  every block no row owns still zero (pad rows never reach a cache);
- a continuation row (start > 0: a prefix prefilled first, the GDP state restored between the two runs);
- speed: the same call per-row vs batched (steady state), and a 16 x 128-token burst;
- model.RT_SLICE (range copies instead of ttnn.slice / ttnn.concat): the batched call with RT_SLICE on vs off,
  bit-identical expected (same data moved); the batched runs above use the slice path, the burst runs both.
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_prefill_batch"""
import sys
import time

import torch

import ttnn

from ..tt import generator as G
from ..tt import model as M
from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.generator import NemoGenerator


def host(t):
    return torch.cat([ttnn.to_torch(x).float().flatten() for x in ttnn.get_device_tensors(t)])


def main():
    mesh = open_mesh()
    ok = True
    try:
        with heartbeat("prefill_batch"):
            g = NemoGenerator(mesh, max_batch=16, max_seq_len=65536)
            nb = 96
            g.allocate_caches(nb)
        bs = g.block_size
        gen = torch.Generator().manual_seed(0)
        lens = [21, 127, 300, 1000, 64, 700]  # row 5: continuation, start 300
        starts = [0, 0, 0, 0, 0, 300]
        B = len(lens)
        tok = torch.zeros(B, max(lens), dtype=torch.int64)
        for r, n in enumerate(lens):
            tok[r, :n] = torch.randint(1000, 100000, (n,), generator=gen)
        per = [(n + bs - 1) // bs for n in lens]
        base = [sum(per[:r]) for r in range(B)]
        pt = torch.zeros(B, g.W, dtype=torch.int32)
        for r in range(B):
            pt[r, : per[r]] = torch.arange(base[r], base[r] + per[r], dtype=torch.int32)
        used = set(int(b) for r in range(B) for b in pt[r, : per[r]])
        slots = list(range(B))
        want = [True] * B
        # the continuation row's prefix (both runs start from it)
        G.PREFILL_BATCH = False
        g.prefill(tok[5:6], [0], [starts[5]], [5], pt[5:6], [False])
        ttnn.synchronize_device(mesh)
        gst = g.model.caches["gdp"]
        snaps = {k: st.snapshot(5) for k, st in gst.items()}
        # the caches are allocated uninitialised: blocks no row owns must keep their contents (pad rows never land)
        free = [b for b in range(nb) if b not in used]

        def free_kv():
            # raw bits (uninitialised memory may hold NaN patterns)
            return [ttnn.to_torch(ttnn.get_device_tensors(c.kv)[0]).to(torch.bfloat16).reshape(nb, -1)[free]
                    .view(torch.int16).clone() for c in g.model.caches["mqa"].values()]

        kv_before = free_kv()

        def run(batched):
            G.PREFILL_BATCH = batched
            for k, st in gst.items():
                st.restore(snaps[k], 5)
            t0 = time.perf_counter()
            g.prefill(tok, starts, lens, slots, pt, want)
            ttnn.synchronize_device(mesh)
            return time.perf_counter() - t0

        M.RT_SLICE = False
        res = {}
        for batched in (False, True):
            run(batched)  # compile
            dt = run(batched)
            lg = g.read_logits_rows(slots)
            gd = {k: (host(st.conv).reshape(-1), host(st.rec).reshape(-1)) for k, st in gst.items()}
            mq = [(host(c.kv), host(c.idx)) for c in g.model.caches["mqa"].values()]
            res[batched] = (dt, lg, gd, mq)
            print(f"RES {'batched' if batched else 'per-row'}: {dt * 1e3:.1f} ms for rows {lens} (starts {starts})",
                  flush=True)
        (_, la, ga, ma), (_, lb, gb, mb) = res[False], res[True]
        for r in range(B):
            pa, pb = torch.log_softmax(la[r], -1), torch.log_softmax(lb[r], -1)
            kl = float((pa.exp() * (pa - pb)).sum())
            same = torch.equal(la[r], lb[r])
            print(f"RES row {r} len {lens[r]} start {starts[r]}: logits {'bit-identical' if same else 'differ'} "
                  f"max|d| {float((la[r] - lb[r]).abs().max()):.3g} KL {kl:.3g} top1 {int(la[r].argmax())}/"
                  f"{int(lb[r].argmax())}", flush=True)
            ok &= kl < 1e-3 and int(la[r].argmax()) == int(lb[r].argmax())
        gdiff = max(float((ga[k][j] - gb[k][j]).abs().max()) for k in ga for j in (0, 1))
        print(f"RES GDP state (all slots, {len(ga)} blocks): max|d| {gdiff:.3g}", flush=True)
        # MQA caches on the positions the rows own only (the rest is uninitialised memory: NaN patterns there made the
        # whole-cache max|d| print nan in pbatch_rowinv5); a non-finite value on an owned position is a defect
        nd = len(ttnn.get_device_tensors(g.model.caches["mqa"][next(iter(g.model.caches["mqa"]))].kv))
        kv_own = torch.zeros(nd, nb * 32, dtype=torch.bool)
        idx_own = torch.zeros(nd, nb, 32, dtype=torch.bool)
        for r in range(B):
            p = torch.arange(lens[r])
            blk = pt[r, p // bs].long()
            ch = (p % bs) // 32
            kv_own[ch, blk * 32 + p % 32] = True
            idx_own[ch, blk, p % 32] = True
        mdiff, bad = 0.0, [0, 0]
        for (xa, xb), (ya, yb) in zip(ma, mb):
            for x, y, own in ((xa, ya, kv_own), (xb, yb, idx_own)):
                x, y = x.reshape(nd, *own.shape[1:], -1)[own], y.reshape(nd, *own.shape[1:], -1)[own]
                bad[0] += int((~torch.isfinite(x)).sum())
                bad[1] += int((~torch.isfinite(y)).sum())
                mdiff = max(mdiff, float((x - y).abs().max()))
        print(f"RES MQA caches ({len(ma)} layers, owned positions): max|d| {mdiff:.3g}; non-finite per-row "
              f"{bad[0]}, batched {bad[1]}", flush=True)
        ok &= bad == [0, 0]
        # blocks no row owns keep their contents (chip 0, every MQA layer, after both runs)
        kv_after = free_kv()
        nz = sum(int((a != b).sum()) for a, b in zip(kv_before, kv_after))
        print(f"RES unowned KV blocks ({len(free)} of {nb}, chip 0, {len(kv_after)} layers): changed elements {nz}",
              flush=True)
        ok &= nz == 0
        # RT_SLICE: the batched call again with the range copies, vs the slice path's batched result
        M.RT_SLICE = True
        run(True)  # compile
        dt = run(True)
        lr = g.read_logits_rows(slots)
        gr = {k: (host(st.conv).reshape(-1), host(st.rec).reshape(-1)) for k, st in gst.items()}
        mr = [(host(c.kv), host(c.idx)) for c in g.model.caches["mqa"].values()]
        def bits(a, b):  # raw bits: uninitialised cache memory may hold NaN patterns
            a, b = a.float().contiguous(), b.float().contiguous()
            return a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))

        same_l = all(bits(lb[r], lr[r]) for r in range(B))
        same_g = all(bits(gb[k][j], gr[k][j]) for k in gb for j in (0, 1))
        same_m = all(bits(x, y) for (xa, xb), (ya, yb) in zip(mb, mr) for x, y in ((xa, ya), (xb, yb)))
        print(f"RES rt_slice vs slice (batched, {dt * 1e3:.1f} ms): logits bit-identical {same_l}, GDP state {same_g}, "
              f"MQA caches {same_m}", flush=True)
        ok &= same_l and same_g and same_m
        # burst: 16 rows x 128 tokens
        tok16 = torch.randint(1000, 100000, (16, 128), generator=gen)
        pt16 = torch.zeros(16, g.W, dtype=torch.int32)
        for r in range(16):
            pt16[r, 0] = r
        for batched, rts in ((False, False), (True, False), (True, True)):
            G.PREFILL_BATCH, M.RT_SLICE = batched, rts
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                g.prefill(tok16, [0] * 16, [128] * 16, list(range(16)), pt16, [True] * 16)
                ttnn.synchronize_device(mesh)
                ts.append(time.perf_counter() - t0)
            name = ("batched rt_slice" if rts else "batched") if batched else "per-row"
            print(f"RES burst 16 x 128 {name}: {[round(t * 1e3, 1) for t in ts]} ms", flush=True)
        print(f"RES prefill batch {'PASS' if ok else 'FAIL'}", flush=True)
    finally:
        close_mesh(mesh)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
