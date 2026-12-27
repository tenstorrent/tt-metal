# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Which experts the verify pass and the one-user program choose behind 8192 tokens of the 1M text, and the scores they choose by. For position 8197 (SPECULATIVE.md).

  python tests/test_spec_route.py OUT.npz [layer,layer ..]     (tools/djob.sh, HY41_SPEC=3; HY41_SPEC_YLO=0x43000000: the pass with the moved window)

At each of the first 16 positions a run that ends behind the named layer (14 and 15), then the whole step from the same state. Read back: the 16 experts and their weights, and
all 512 scores (sigmoid + bias) as the choice saw them. The pass: from the lanes' L1, which keep what their chip's owners sent; the experts' sum lies over the
users' own copy later in the item. The one-user program: from the topk core. Checked: the 16 experts are the 16 best of these scores; the logits are the same bits with
the short runs in between as without them; no wait gave up.
OUT: ids [2, layers, 16, 16], scores [2, layers, 16, 512], logits [2, 64, V], rows (window layers' own rows) [2, layers, 64, 640]; first index: pass, one-user program."""
import os, sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tests.test_long import Reader
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M, MOE
from models.autoports.tencent_hy4_1_flash.tt.spec.program import M as SM

LONG, P, N, NL, V = "/home/ttuser/bringup-hy41-opus56/work/own/long1m.npz", 8192, 64, 16, 120832


def main(out, layers):
    os.environ.setdefault("HY41_SPEC", "3")
    os.environ.setdefault("HY41_SIXTEEN", "0")
    os.environ["HY41_POOL_TOKENS"] = str(1 << 18)
    ids, bad = np.r_[[PAD_ID, PAD_ID], np.load(LONG)["body"][: P + N + 8]].astype(np.int32), []
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 18, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        v, u, t0, table = b.verify, b.u, time.time(), np.arange(1, 1 + P // 256)
        b.write_pages(2, 0, np.r_[table, 0])
        for at in range(0, P, 2048):
            b.prefill(2, ids[at : at + 2050], at, at + 2048, "none", None)
        b.snapshot_save(2, P, 1)
        b.write_pages(3, 0, np.r_[table, 100, 101, 0])
        print(f"RES {P} tokens read, {time.time() - t0:.0f} s; HY41_SPEC_YLO {os.environ.get('HY41_SPEC_YLO', 'as served')}", flush=True)
        end = [[1 + max(k for k, x in enumerate(d.items) if tuple(x) == (MOE, l)) for l in layers] for d in (v.d, u.d)]
        ID, SC = np.zeros((2, len(layers), NL, 16), np.int64), np.zeros((2, len(layers), NL, 512), np.float32)

        def force(who, i):
            t = [int(q) for q in ids[P + i : P + i + 3]]
            v.block(t, P + i, 3, GREEDY) if who == 0 else u.force(t, P + i, 3, GREEDY)

        def step(who):
            v.step() if who == 0 else u.step()
            if who == 0 and v.trace is None:
                ttnn.synchronize_device(m)
                v.capture()
            ttnn.synchronize_device(m)
            return (v.read_logits()[0] if who == 0 else u.d.read_logits()).reshape(-1)[:V].copy()

        def look(who, k, i):
            """after a run that ended behind layer layers[k]"""
            d = (v.d, u.d)[who]
            mem = np.stack([ttnn.to_torch(x).numpy().reshape(110, -1).view(np.uint32) for x in ttnn.get_device_tensors(d.l1)])
            if g := d.stuck(mem):
                bad.append(f"waits gave up: {g[:3]}")
            if who == 0:
                f = lambda c, core, off, n: mem[c, d.ix[core], off // 4 :][:n].copy().view(np.float32)
                for c in range(4):
                    for o in range(4):  # owner 12 + o: experts 32 o.. of the chip's 128, a half tile of two faces [16 rows, 16]
                        a = f(c, d.r.lanes[o % 2], SM.LS1 + (6 + o // 2) * SM.H32, 512).reshape(2, 16, 16)[:, 0]  # the position is row 0
                        SC[0, k, i, 128 * c + 32 * o :][:32] = a.reshape(-1)
                core, off = d.r.user[0], SM.TIDS
            else:
                SC[1, k, i] = mem[0, d.ix[d.r.topk], M.SCORES // 4 :][:512].copy().view(np.float32)
                core, off = d.r.topk, M.TIDS
            x = mem[:, d.ix[core], off // 4 :][:, :8].copy().view(np.uint16)
            if who == 0 and (x != x[:1]).any():
                bad.append(f"{who} {i}: other experts on another chip")
            ID[who, k, i] = np.sort(x[0].astype(np.int64))
            best = np.sort(np.argsort(-SC[who, k, i], kind="stable")[:16])
            if (best != ID[who, k, i]).any():
                bad.append(f"{('pass', 'one user')[who]} {P + i} layer {layers[k]}: experts {ID[who, k, i].tolist()} are not the best of the scores {best.tolist()}")

        logits, ring, rows = [], Reader(b), []
        for who in (0, 1):
            b.snapshot_load(1, 3, P)
            plain = []
            for i in range(N):
                force(who, i)
                plain.append(step(who))
            b.snapshot_load(1, 3, P)
            for i in range(N):
                for k in range(len(layers) if i < NL else 0):
                    b.arena.now = None  # the image again: a short run leaves counts of its own
                    force(who, i)
                    (v.d, u.d)[who].run(end[who][k])
                    ttnn.synchronize_device(m)
                    look(who, k, i)
                if i < NL:
                    b.arena.now = None
                force(who, i)
                if (step(who) != plain[i]).any():
                    bad.append(f"{('pass', 'one user')[who]} {P + i}: other logits after the short runs")
                if i % 8 == 0:
                    print(f"{('pass', 'one user')[who]}: position {P + i}, {time.time() - t0:.0f} s, {len(bad)} faults", flush=True)
            logits.append(np.stack(plain))
            rows.append(ring.ring(3, P + N, N))
        np.savez(out, ids=ID, scores=SC, logits=np.stack(logits), rows=np.stack(rows), layers=np.array(layers), window=np.array(u.d.swa))
        for k, l in enumerate(layers):
            other = [P + i for i in range(NL) if (ID[0, k, i] != ID[1, k, i]).any()]
            print(f"RES layer {l}: pass and one-user program choose other experts at {len(other)} of {NL} positions: {other}; scores differ by, median {np.median(abs(SC[0, k] - SC[1, k])):.1e}, largest {abs(SC[0, k] - SC[1, k]).max():.1e}", flush=True)
        for x in bad[:12]:
            print("RES WRONG", x, flush=True)
        print(f"RES {'FAIL' if bad else 'done'}, {time.time() - t0:.0f} s", flush=True)
        b.close()
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [14, 15])
