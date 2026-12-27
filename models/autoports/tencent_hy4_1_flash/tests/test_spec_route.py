# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Which experts the verify pass and the one-user program choose behind 8192 tokens of the 1M text, and the scores they choose by. For position 8197 (SPECULATIVE.md).

  python tests/test_spec_route.py OUT.npz [layer,layer .. | groups | choices]     (tools/djob.sh, HY41_SPEC=3; HY41_SPEC_YLO=0x43000000: the pass with the moved window)

At 8197 a run that ends behind every layer, at the other first 16 positions behind the named ones (14 and 15), then the whole step from the
same state (where nothing was looked at, ids and scores are zero). In the sparse layers also the 511 groups of 8197, as sets of group numbers. Read back: the 16 experts and their weights, and
all 512 scores (sigmoid + bias) as the choice saw them. The pass: from the lanes' L1, which keep what their chip's owners sent; the experts' sum lies over the
users' own copy later in the item. The one-user program: from the topk core. Checked: the 16 experts are the 16 best of these scores; the logits are the same bits with
the short runs in between as without them; no wait gave up.
Also the input of the experts' items at 8197 (bf16), from a run that ends before them: the scores can be computed again from what the router had.
groups: only what the choice of groups at 8197 goes by, in the sparse layers up to 13, from a run that ends right behind their attention: index query, head weights, the scores
of all groups before the own one, the chosen ones, and the pooled keys as the pool holds them. Checked: the 511 are the best of these scores. OUT: q [2, sparse, 16, 128], w [2, sparse, 16],
scores [2, sparse, G], keys [2, sparse, G, 128], chosen [2, sparse, 512], sparse.
choices: the experts and groups of all layers at 8192 to 8197, every one of these rows from the run that starts with it, and no inputs. OUT as below, and rowgroups [2, sparse, 16, 520].
OUT: ids [2, layers, 16, 16], inputs [2, layers, 3072], scores [2, layers, 16, 512], logits [2, 64, V], rows (window layers' own rows) [2, layers, 64, 640]; first index: pass, one-user program."""
import os, sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tests.test_long import Reader
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID
from models.autoports.tencent_hy4_1_flash.tt.decode.program import DENSE, DSA, M, MOE, S
from models.autoports.tencent_hy4_1_flash.tt.spec.program import M as SM
from models.autoports.tencent_hy4_1_flash.tt.spec.program import SB

LONG, P, N, NL, AT, V = "/home/ttuser/bringup-hy41-opus56/work/own/long1m.npz", 8192, 64, 16, 5, 120832


def main(out, layers, which=None):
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
        near, layers = set(layers), sorted({int(x[1]) for x in u.d.items if x[0] in (MOE, DENSE)})
        seen, sparse = np.array([[i <= AT if which == "choices" else i == AT or l in near for i in range(NL)] for l in layers]), [int(x[1]) for x in u.d.items if x[0] == DSA]
        GR, inv = np.full((2, len(sparse), NL, 520), -1, np.int64), {int(t): k for k, t in enumerate(u.d.table[3, : P // 256 + 1])}
        dense = {int(x[1]) for x in u.d.items if x[0] == DENSE}
        end = [[1 + max(k for k, x in enumerate(d.items) if x[0] in (MOE, DENSE) and x[1] == l) for l in layers] for d in (v.d, u.d)]
        ID, SC = np.zeros((2, len(layers), NL, 16), np.int64), np.zeros((2, len(layers), NL, 512), np.float32)
        IN = np.zeros((2, len(layers), 3072), np.float32)  # the experts' items' input at AT, bf16: what the program's router had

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
            if layers[k] not in dense:
                if who == 0:
                    f = lambda c, core, off, n: mem[c, d.ix[core], off // 4 :][:n].copy().view(np.float32)
                    for c in range(4):
                        for o in range(4):  # owner 12 + o: experts 32 o.. of the chip's 128, a half tile of two faces [8 rows, 16]
                            a = f(c, d.r.lanes[o % 2], SM.LS1 + (6 + o // 2) * SM.H32, SM.H32 // 4).reshape(2, SM.U, 16)[:, 0]  # the position is row 0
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
            if (i == AT or which == "choices" and i < AT) and layers[k] in sparse:  # the lists of the D cores, as tests/test_spec.py by_layer reads them
                got = []
                for c in range(4):
                    y = mem[c, d.ix[d.r.d[0]]]
                    head, lst = (SM.DBLK + SB.fb(0) + SB.FHDR, SM.DBLK + SB.fb(0) + SB.FHDR + 16) if who == 0 else (S.DBLK + S.HDR2, S.DBLK + S.LST)
                    got += [(inv.get(int(q) >> 4, -9999) * 16 + (int(q) & 15)) * 4 + c for q in y[lst // 4 :][: int(y[head // 4])]]
                if len(got) != 512 or len(set(got)) != 512 or min(got) < 0:
                    bad.append(f"{('pass', 'one user')[who]} layer {layers[k]}: {len(got)} groups, {len(set(got))} different ones, least {min(got, default=None)}")
                GR[who, sparse.index(layers[k]), i, : min(520, len(got))] = np.sort(got)[:520]

        def inputs(who, k):
            """after a run that ended before the experts' item of layer layers[k]"""
            d = (v.d, u.d)[who]
            x = [ttnn.to_torch(y).numpy().reshape(110, -1).view(np.uint32)[d.ix[d.r.W[0]], (SM.X if who == 0 else M.X) // 4 :].copy().view(np.uint16) for y in ttnn.get_device_tensors(d.l1)]
            x = np.stack([y[: 96 * 2 * SM.U * 16].reshape(96, 2, SM.U, 16)[:, :, 0].reshape(-1) if who == 0 else y[:3072] for y in x])
            if (x != x[:1]).any():
                bad.append(f"{('pass', 'one user')[who]} layer {layers[k]}: another input on another chip")
            IN[who, k] = (x[0].astype(np.uint32) << 16).view(np.float32)

        def index(who, l):
            """after a run that ended behind the attention of the sparse layer l -> query, head weights, scores, keys, chosen groups"""
            d, G, name = (v.d, u.d)[who], (P + AT) // 4, f"{('pass', 'one user')[who]} layer {l}"
            mem = np.stack([ttnn.to_torch(x).numpy().reshape(110, -1).view(np.uint32) for x in ttnn.get_device_tensors(d.l1)])
            if g := d.stuck(mem):
                bad.append(f"waits gave up: {g[:3]}")
            fb = SB.fb(0)
            Q, W, SCO, HD, L = [SM.DBLK + x for x in (fb + SB.FQI, fb + SB.FWT, SB.SCO, fb + SB.FHDR, fb + SB.FHDR + 16)] if who == 0 else [S.DBLK + x for x in (S.QIDX, S.WTILE, S.SCORES, S.HDR2, S.LST)]
            y = mem[:, [d.ix[c] for c in d.r.d]]  # [chip, K core, words]
            q, w = y[..., Q // 4 :][..., :1024].copy(), y[..., W // 4 :][..., :256].copy()
            if (q != q[:1, :1]).any() or (w != w[:1, :1]).any():
                bad.append(f"{name}: query or head weights differ between cores")
            q = (q[0, 0].view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(4, 2, 16, 16).transpose(2, 0, 1, 3).reshape(16, 128)
            w = w[0, 0].view(np.float32).reshape(16, 16)[:, 0] * 2  # the device adds x and |x|
            sc, i = np.full(G, np.nan, np.float32), np.arange(64)
            for c in range(4):
                for k in range(len(d.r.d)):
                    for n in range(4):  # batches of 4 blocks: d_b.hpp local()
                        g = ((k + (n * 4 + (i & 1) * 2 + (i >> 5)) * len(d.r.d)) * 16 + (i & 14) + (i >> 4 & 1)) * 4 + c
                        sc[g[g < G]] = y[c, k, SCO // 4 + n * 64 :][:64][g < G].copy().view(np.float32) - 96
            t, keys = u.d.table[3, : G // 64 + 1], np.zeros((G // 64 * 64 + 64, 128), np.float32)
            for c in range(4):
                k = ttnn.to_torch(ttnn.get_device_tensors(u.d.pool[1])[c]).numpy().reshape(len(sparse), u.d.key_pages, -1)[sparse.index(l), t]
                k = np.ascontiguousarray(k).view(np.uint8).reshape(len(t), 4, 544)
                m = k[..., 32:].reshape(len(t), 4, 2, 16, 16)
                x = np.exp2(k[..., :32].reshape(len(t), 4, 2, 16, 1).astype(np.float32) - 127) * ((m & 127) / np.float32(64)) * np.where(m >> 7, np.float32(-1), np.float32(1))
                keys[c::4] = x.transpose(0, 3, 1, 2, 4).reshape(-1, 128)
            got = np.sort([(inv.get(int(x) >> 4, -9999) * 16 + (int(x) & 15)) * 4 + c for c in range(4) for x in y[c, 0, L // 4 :][: int(y[c, 0, HD // 4])]])
            best = np.sort(np.r_[np.argsort(-sc, kind="stable")[:511], G])
            if np.isnan(sc).any():
                bad.append(f"{name}: {np.isnan(sc).sum()} groups without a score")
            if len(got) != 512 or (got != best).any():
                cut = np.sort(sc)[-511]
                bad.append(f"{name}: {len(got)} groups are not the best of the device's scores: {[(int(g), float(sc[g] - cut)) for g in np.setxor1d(got, best) if 0 <= g < G][:8]}")
            return q, w, sc, keys[:G], got

        if which == "groups":
            few, res = [l for l in sparse if l <= 13 and l not in dense], [[], []]
            for who in (0, 1):
                b.snapshot_load(1, 3, P)
                for i in range(AT):
                    force(who, i)
                    step(who)
                for l in few:
                    b.arena.now = None
                    force(who, AT)
                    d = (v.d, u.d)[who]
                    d.run(1 + max(k for k, x in enumerate(d.items) if x[0] == DSA and x[1] == l))
                    ttnn.synchronize_device(m)
                    res[who].append(index(who, l))
            for x in bad[:20]:
                print("RES WRONG", x, flush=True)
            a = [np.stack([np.stack([y[j] for y in x]) for x in res]) for j in range(4)]
            C = np.full((2, len(few), 512), -1, np.int64)
            for w, x in enumerate(res):
                for k, y in enumerate(x):
                    C[w, k, : min(512, len(y[4]))] = y[4][:512]
            np.savez(out, q=a[0], w=a[1], scores=a[2], keys=a[3], chosen=C, sparse=np.array(few))
            print(f"RES groups of {few} at {P + AT}: {'FAIL' if bad else 'done'}, {time.time() - t0:.0f} s", flush=True)
            b.close()
            sys.exit(bool(bad))

        logits, ring, rows = [], Reader(b), []
        for who in (0, 1):
            b.snapshot_load(1, 3, P)
            plain = []
            for i in range(N):
                force(who, i)
                plain.append(step(who))
            b.snapshot_load(1, 3, P)
            for i in range(N):
                for k in np.flatnonzero(seen[:, i]) if i < NL else ():
                    b.arena.now = None  # the image again: a short run leaves counts of its own
                    force(who, i)
                    (v.d, u.d)[who].run(end[who][k])
                    ttnn.synchronize_device(m)
                    look(who, k, i)
                    if i == AT and layers[k] not in dense and which != "choices":
                        b.arena.now = None
                        force(who, i)
                        (v.d, u.d)[who].run(end[who][k] - 1)
                        ttnn.synchronize_device(m)
                        inputs(who, k)
                if i < NL:
                    b.arena.now = None
                force(who, i)
                if (step(who) != plain[i]).any():
                    bad.append(f"{('pass', 'one user')[who]} {P + i}: other logits after the short runs")
                if i % 8 == 0:
                    print(f"{('pass', 'one user')[who]}: position {P + i}, {time.time() - t0:.0f} s, {len(bad)} faults", flush=True)
            logits.append(np.stack(plain))
            rows.append(ring.ring(3, P + N, N))
        np.savez(out, ids=ID, scores=SC, inputs=IN, logits=np.stack(logits), rows=np.stack(rows), layers=np.array(layers), seen=seen, groups=GR[:, :, AT], rowgroups=GR, sparse=np.array(sparse), window=np.array(u.d.swa))
        for k, l in enumerate(layers):
            if l in dense:
                continue
            other, d = [P + i for i in range(NL) if (ID[0, k, i] != ID[1, k, i]).any()], abs(SC[0, k] - SC[1, k])[seen[k]]
            print(f"RES layer {l}: pass and one-user program choose other experts at {len(other)} of {seen[k].sum()} positions: {other}; scores differ by, median {np.median(d):.1e}, largest {d.max():.1e}", flush=True)
            if P + AT in other:
                a, c = (set(ID[w, k, AT].tolist()) for w in (0, 1))
                show = lambda x: [(e, round(float(SC[0, k, AT, e]), 5), round(float(SC[1, k, AT, e]), 5)) for e in sorted(x)]
                print(f"RES layer {l}, {P + AT}: only the pass {show(a - c)}, only one user {show(c - a)} (expert, score in the pass, in the one-user program)", flush=True)
        for k, l in enumerate(sparse):
            a, c = (set(GR[w, k, AT].tolist()) - {-1} for w in (0, 1))
            print(f"RES layer {l}, {P + AT}: groups only the pass {sorted(a - c)}, only one user {sorted(c - a)}", flush=True)
        for w, who in enumerate(("pass", "one-user program")):
            x = logits[w][AT].astype(np.float64)
            x, t = x - np.logaddexp.reduce(x), int(ids[P + AT + 3])
            print(f"RES {P + AT}, {who}: the text's next token {t} has p {np.exp(x[t]):.4f}, log odds {x[t] - np.log(-np.expm1(x[t])):.2f}", flush=True)
        for x in bad[:20]:
            print("RES WRONG", x, flush=True)
        print(f"RES {'FAIL' if bad else 'done'}, {time.time() - t0:.0f} s", flush=True)
        b.close()
    sys.exit(bool(bad))


if __name__ == "__main__":
    if sys.argv[2:] in (["groups"], ["choices"]):
        main(sys.argv[1], [], sys.argv[2])
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [14, 15])
