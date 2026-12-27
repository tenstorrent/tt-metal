# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""One user: builds of the decode program against each other in one process: every logit and token, and the time of a step.

  python tests/test_one_ab.py OUT.npz VARIANTS [contexts] [real | probe | mix]     (tools/djob.sh)

Behind the prefill and behind every variant's compile step, 24 steps on the text by the backend's own step say whether the state is sound: finite logits, different tokens, finite window rows. The first variant's 256 tokens on the
text and its 256 free ones have to hold at least FEW different ones each, else the run fails and stops there: equal outputs of a broken state prove nothing (1227_134238). probe: ends behind the first variant at every context.
mix: at the end one step of qx and, without a new image, one of the first variant, in a slot of their own: which waits give up, and what that leaves in the slot (why 1227_134238 was broken).

VARIANTS, by commas, the first is the one the others are compared to: base; names of SWITCHES in tt/decode/program.py joined by +; xK: K steps per launch; rS: the readers' ring for resident weights S bursts, for experts 64 - S (48 + 16 as built); holdT: late DRAM writes held back T us more; idsT: the ids of the 16 experts sent T us later; log: with DEC_LOG. E.g. base,base+r48,late,late+hold200,log:
base+r48 is base again, and if that differs the comparison is wrong. A list with one / in it: in front of it the variants for the bits, behind it those for the times. real: all 1,046,528 tokens of the text are read, the longest context is that and every block is its own.
131,072 tokens of the 1M text are read by prefill; 1,048,576 repeats their blocks 8 times. The last 256 positions before a context have a block of their own and are all written by the steps: no variant reads
what another left (part of a group, blocks that stand for several contexts). At every context: 256 steps on the text's own tokens (variants with xK: free), every token given out and all
logits against the first variant's (every bit); then 256 free steps with the sampler at T = 1, all tokens, and directly behind the last step a snapshot and a prefill of 2,048 tokens, whose next 8 steps are compared too, as are 8 steps on the snapshot. In front of the
second and later variants L1 is filled with garbage, and only then their image loaded; then 3 rounds of 240 free steps (behind 16; T = 1, since greedy text ran into
loops of a few tokens; greedy as part of a variant: T = 0) for each variant in turn, with the
chips' clock as the driver reports it. A step's time depends on the position: it goes with the DRAM bank of the token's group, position / 16 % 8. With log: the starts of the 240 steps, and in a run of its own
the items of 16 steps, one in every 16 positions. OUT: CTX_VARIANT [3] ms; start_CTX_VARIANT [3, 240] ticks; log_ [16, 96, 2] as in tests/test_gap.py, idle_ [16, 32, 9], chip 0; items [n, 2]."""
import os
import re
import sys
import threading
import time

import numpy as np
import torch
import ttnn
from models.autoports.tencent_hy4_1_flash.tests.p_fresh import garbage
from models.autoports.tencent_hy4_1_flash.tests.test_long import Reader
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, Sampling
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M, SWITCHES

# only here. engfake: the engram projections early and with rows of any step, for times only; englate: every other step's rows by the late way; qx: the query's parts exchanged between the chips
EXTRA = dict(engfake=[("ENG_EARLY", "1"), ("ENG_FAKE", "1")], englate=[("ENG_EARLY", "1"), ("ENG_LATE", "1")], qx=[("Q_XCHG", "1")])
PAGE = 0x29340  # k_a.cpp: KBLK + OFF_M
LONG, P, SLOT, STEPS = "/home/ttuser/bringup-hy41-opus56/work/own/long1m.npz", 131072, 2, 256
FEW, AWAY = 20, SLOT + 2


def mhz():
    return [int(open(f"/sys/class/tenstorrent/tenstorrent!{i}/tt_aiclk").read()) for i in range(4)]


def fill(m, arena, rng):
    """garbage into the whole L1 block, other garbage on every chip; -> what was written"""
    x = garbage(rng, (4 * 110, arena.size // 4))
    h = ttnn.from_torch(torch.from_numpy(x.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=arena.l1.memory_config(), mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
    assert tuple(h.shape) == tuple(arena.l1.shape), (tuple(h.shape), tuple(arena.l1.shape))
    ttnn.copy_host_to_device_tensor(h, arena.l1)
    return x


def shapes():
    """without weights: the garbage arrives in L1 as written"""
    with mesh("FABRIC_1D_RING") as m:
        a = Arena(m, M.PM_TOP + 4 * M.PM_GEN)
        x = fill(m, a, np.random.default_rng(3)).reshape(4, 110, -1)
        ttnn.synchronize_device(m)
        ok = [bool((ttnn.to_torch(t).numpy().astype(np.int64).astype(np.uint32).reshape(110, -1) == x[c]).all()) for c, t in enumerate(ttnn.get_device_tensors(a.l1))]
        print("RES", "PASS" if all(ok) else "FAIL", "garbage in L1 as written, by chip:", ok, tuple(a.l1.shape), flush=True)
    sys.exit(not all(ok))


def main(out, bits, times, todo, how):
    P = 1046528 if how == "real" else globals()["P"]
    todo = [min(c, P) if how == "real" else c for c in todo]
    os.environ.setdefault("HY41_SIXTEEN", "0")
    os.environ.setdefault("HY41_PREFILL", "2048")
    os.environ["HY41_POOL_TOKENS"], os.environ["HY41_SPEC"] = str(P + 12288), "0"
    os.environ["HY41_STEP1"] = ""  # base: none of the switches, also those that are on by default
    ids, bad, res = np.r_[[PAD_ID, PAD_ID], np.load(LONG)["body"][: P + 2056]].astype(np.int32), 0, {}
    with mesh("FABRIC_1D_RING", trace=600_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 20, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        u, d = b.u, b.u.d
        own, n, plain = np.arange(1, 1 + P // 256), len(d.items), list(d.defs)
        b.write_pages(SLOT, 0, np.r_[own, P // 256 + 1])
        for at in range(0, P, 2048):
            b.prefill(SLOT, ids[at : at + 2050], at, at + 2048, "none", None)
        ttnn.synchronize_device(m)
        rng = np.random.default_rng(3)
        run, sampler = {}, {}

        def sound(what):
            """24 steps at two places: at 32,512 the window holds ring places 257 to 767, at 130,048 places 513 to 1,023; a compile step wrote place 300 of this slot in 1227_134238. Own block, the window put back"""
            nonlocal bad
            ttnn.synchronize_device(m)
            b.snapshot_save(SLOT, 0, 2)
            x = Reader(b).ring(SLOT, 1024, 1024)
            off = np.argwhere(~np.isfinite(x).all(2))
            print(f"RES {what}: window rows on chip 0 that are not finite: {len(off)}, first (layer, place) {off[:6].tolist()}, largest {np.abs(np.where(np.isfinite(x), x, 0)).max():.3g}", flush=True)
            bad += len(off) > 0
            for at in (32512, 130048):
                table = np.resize(own, 4096)
                table[at // 256] = P // 256 + 2 + len(todo) + 12
                d.write_table(SLOT, 0, table)
                b.snapshot_load(2, SLOT, at)
                toks, x = [], []
                for i in range(24):
                    u.force(ids[at + i : at + i + 3], at + i, SLOT, Sampling(1.0, 1000))
                    feed = u.step()
                    ttnn.synchronize_device(m)
                    toks.append(u.token(feed))
                    x.append(d.read_logits())
                x, g = np.stack(x), d.stuck(d.read())
                fin = np.isfinite(x)
                ok = bool(fin.all()) and len(set(toks)) > 5 and not g
                bad += not ok
                print(f"RES {what}, {at}: {'ok   ' if ok else 'WRONG'} {len(set(toks))} different tokens of 24, {toks[:8]}; steps with all logits finite {int(fin.all(1).sum())}, not finite in the first step {int((~fin[0]).sum())}; "
                      f"first step's logits {np.where(fin[0], x[0], 0).min():.3g} to {np.where(fin[0], x[0], 0).max():.3g}, {len(np.unique(x[0].view(np.uint32)))} different ones; waits given up {g[:2]}", flush=True)
            b.snapshot_load(2, SLOT, 0)
            d.write_table(SLOT, 0, np.resize(own, 4096))
            ttnn.synchronize_device(m)

        sound("behind the prefill")
        def fresh():
            """the L1 image again before a step of another build: the kernels keep their running counts in L1, and builds may count differently (qx: 4 signals per attention item where the others have 32)"""
            ttnn.synchronize_device(m)
            b.arena.settle()
            b.arena.now = None

        def build(v):
            """compiled by a step at position 0 of a slot and a block that nothing else reads"""
            fresh()
            parts = v.split("+")
            k = int(next((p[1:] for p in parts if p[0] == "x"), 1))
            s = int(next((p[1:] for p in parts if p[0] == "r" and p != "ring"), 56 if "ring" in parts else 48))
            hold = next((p for p in parts if p.startswith("hold")), None)
            slow = next((p for p in parts if re.fullmatch(r"ids\d+", p)), None)
            d.slots = s, 64 - s
            d.defs = plain + [x for p in parts for x in (SWITCHES | EXTRA).get(p, [])] + [("DEC_LOG", "1")] * ("log" in parts) + ([("KV_HOLD", str(1350 * int(hold[4:])))] if hold else []) + ([("IDS_HOLD", str(1350 * int(slow[3:])))] if slow else [])
            assert STEPS % k == 0 and all(p in SWITCHES | EXTRA or p in ("base", "log", "greedy", f"x{k}", f"r{s}", hold, slow) for p in parts), v
            sampler[v] = GREEDY if "greedy" in parts else Sampling(1.0, 1000)
            u.force([PAD_ID] * 3, 0, AWAY)
            d.run(k * n)
            u.feed += k
            ttnn.synchronize_device(m)
            t = ttnn.begin_trace_capture(m, cq_id=0)
            d.run(k * n)
            ttnn.end_trace_capture(m, t, cq_id=0)
            run[v] = t, k

        b.write_pages(AWAY, 0, np.array([P // 256 + 2 + len(todo) + 13]))
        for v in dict.fromkeys(bits + times):
            build(v)
            fresh()
            sound(f"behind the compile step of {v}")
        if how == "mix":
            build(bits[0] + "+qx")
            fresh()
            sound("behind the compile step of qx")
        d.defs, d.slots = plain, (48, 16)

        def one():
            return ttnn.to_torch(ttnn.get_device_tensors(d.l1)[0]).numpy().reshape(110, -1).view(np.uint32)

        def go(v):
            t, k = run[v]
            ttnn.execute_trace(m, t, cq_id=0, blocking=False)
            u.feed += k

        def text(pos):
            """the ids of pos - 2 .. pos of the text (blocks that stand for several contexts: of the first one)"""
            return ids[pos % P : pos % P + 3]

        def text_all(ctx):
            return [text(p)[2] for p in range(ctx - 256, ctx - 256 + STEPS)]

        def behind(ctx, table, v):
            """free steps with the sampler at T = 1, whose noise goes by the position, nobody waits for a step; right behind the last one a snapshot and a prefill; 8 steps behind the prefill, 8 on the snapshot"""
            begin(ctx)
            first = u.feed
            for _ in range(STEPS // run[v][1]):
                go(v)
            res = []
            if ctx + 2048 + 8 > 1 << 20:
                ttnn.synchronize_device(m)
                res = [d.read_logits().view(np.uint32).copy()[None]]
                return [u.token(first + i + 1) for i in range(STEPS)], res
            b.snapshot_save(SLOT, ctx, 0)
            b.prefill(SLOT, ids[:2050], ctx, ctx + 2048, "none", None)
            d.write_table(SLOT + 1, 0, np.r_[table[: ctx // 256], table[ctx // 256 + 8 :]][:4096])
            b.snapshot_load(0, SLOT + 1, ctx)
            toks = [u.token(first + i + 1) for i in range(STEPS)]
            for slot, pos in ((SLOT, ctx + 2048), (SLOT + 1, ctx)):
                u.force([21, 22, 23], pos, slot)
                got = []
                for _ in range(8 // run[v][1]):
                    go(v)
                    ttnn.synchronize_device(m)
                    got.append(d.read_logits().view(np.uint32).copy())
                res.append(np.stack(got))
            return toks, res

        def begin(ctx, how=Sampling(1.0, 1000)):
            b.snapshot_load(1, SLOT, ctx - 256)  # the windows of the last 1,024 positions as they were before the first variant
            b.arena.now = None  # the image again: every variant starts from the same L1
            u.force(text(ctx - 256), ctx - 256, SLOT, how)

        for ctx in todo:
            table = np.resize(own, 4096)
            table[ctx // 256 - 1] = P // 256 + 2 + todo.index(ctx)
            table[ctx // 256 : ctx // 256 + 9] = P // 256 + 2 + len(todo) + np.arange(len(table[ctx // 256 : ctx // 256 + 9]))  # what the prefill behind it writes
            d.write_table(SLOT, 0, table)
            ttnn.synchronize_device(m)
            b.snapshot_save(SLOT, ctx - 256, 1)
            want = None
            for v in bits:
                if want is not None:
                    ttnn.synchronize_device(m)
                    b.arena.settle()  # the host writes engram rows into L1
                    fill(m, b.arena, rng)
                begin(ctx)
                k, toks, logits = run[v][1], [], {}
                for s in range(0, STEPS, k):
                    if k == 1 and s:
                        u.force(text(ctx - 256 + s), ctx - 256 + s, SLOT, Sampling(1.0, 1000))  # the text's own next token
                    first = u.feed
                    go(v)
                    ttnn.synchronize_device(m)
                    toks += [u.token(first + i + 1) for i in range(k)]
                    logits[s + k] = d.read_logits().view(np.uint32).copy()
                if g := d.stuck(d.read()):
                    bad += 1
                    print("RES WRONG waits gave up", v, g[:3], flush=True)
                x = [ttnn.to_torch(t).numpy().reshape(110, -1)[[d.ix[c] for c in d.r.k], PAGE // 4 : PAGE // 4 + 10240] for t in ttnn.get_device_tensors(d.l1)]
                used = [int((a != 0).sum()) for a in x]  # the image has zeros there: whatever is not 0 has been written by a step
                bad += ("page" in v.split("+")) != all(used) or ("page" not in v.split("+")) != (not any(used))
                print(f"RES context {ctx}, {v}: words that are not 0 in the 16 K cores' 40 KB for `page`, by chip: {used}", flush=True)
                free, more = behind(ctx, table, v)
                if any(p.startswith("eng") for p in v.split("+")):  # both ways have to be taken in englate, the early one in eng
                    sent = ttnn.synchronize_device(m) or [ttnn.to_torch(t).numpy().reshape(110, -1).view(np.uint32)[d.ix[d.r.root], (M.HIST + 8192) // 4 :][:2].tolist() for t in ttnn.get_device_tensors(d.l1)]
                    bad += any(b == 0 or ("englate" in v and a == 0) for a, b in sent)
                    print(f"RES context {ctx}, {v}: engram rows sent [in their item, in the item before] by chip: {sent}", flush=True)
                if want is None:
                    want = toks, logits, more, free
                    print(f"RES context {ctx}: {len(set(int(t) for t in text_all(ctx)))} different tokens go into the {STEPS} steps on the text, {len(set(toks))} come out; {len(set(free))} different ones in {STEPS} free steps", flush=True)
                    fin = [bool(np.isfinite(x.view(np.float32)).all()) for x in logits.values()]
                    print(f"RES context {ctx}: first tokens on the text {toks[:12]}, free {free[:12]}; all logits finite in {sum(fin)} of {len(fin)} steps", flush=True)
                    if min(len(set(toks)), len(set(free))) < FEW or not all(fin):
                        bad += 1
                        print(f"RES WRONG context {ctx}: the first variant's own output is degenerate (fewer than {FEW} different tokens, or logits not finite): nothing behind it would prove anything", flush=True)
                    if bad or how == "probe":
                        break
                    continue
                same = toks == want[0], sum(bool((x == want[1][s]).all()) for s, x in logits.items())
                after = [int((x == y).all(1).sum()) for x, y in zip(more, want[2])]
                same = *same, sum(a == b for a, b in zip(free, want[3]))
                ok = same[0] and same[2] == STEPS and same[1] == len(logits) and after == [len(x) for x in more]
                bad += not ok
                print(f"RES {'ok   ' if ok else 'WRONG'} context {ctx}, {v}: tokens equal {same[0]}, all 120,832 logits equal in {same[1]} of {len(logits)} steps on the text; {same[2]} of {STEPS} free tokens equal; behind a prefill and on a snapshot taken right behind them {after} of {[len(x) for x in more]} steps", flush=True)
            if how == "probe":
                continue
            if bad:
                break  # no times of a state or build that is wrong
            ms, clock, starts = {v: [] for v in times}, {v: [] for v in times}, {}
            for _ in range(3):
                for v in times:
                    begin(ctx, sampler[v])
                    k = run[v][1]
                    for _ in range(16 // k):
                        go(v)
                    ttnn.synchronize_device(m)
                    seen, on = clock[v], threading.Event()
                    look = threading.Thread(target=lambda: [seen.append(mhz()) for _ in iter(lambda: on.wait(0.1), True)])
                    look.start()
                    t = time.perf_counter()
                    for _ in range(240 // k):
                        go(v)
                    ttnn.synchronize_device(m)
                    ms[v].append((time.perf_counter() - t) / 240 * 1e3)
                    on.set(), look.join()
                    if "log" in v.split("+"):
                        r = one()[d.ix[d.r.root]]
                        end = int(r[(M.STATE + 28) // 4]) // n
                        starts.setdefault(v, []).append(r[[M.HIST // 4 + 1280 + (i & 255) for i in range(end - 240, end)]])
            for v in times:
                x = np.median(ms[v])
                print(f"RES context {ctx}, {v:14s} {' '.join(f'{x:.3f}' for x in ms[v])} ms per step, {x - np.median(ms[times[0]]):+.3f}; clock of the chips, MHz: {np.mean(clock[v], 0).round().tolist()}", flush=True)
                res[f"{ctx}_{v}"] = np.array(ms[v])
            for v in starts:
                begin(ctx, sampler[v])
                logs, idle, done = [], [], 0
                for j in range(16):  # the last step at 3 to 6 behind a multiple of 16
                    for _ in range(16 * j + 4 + j % 4 - done):
                        go(v)
                    done = 16 * j + 4 + j % 4
                    ttnn.synchronize_device(m)
                    w = one()
                    r, end = w[d.ix[d.r.root]], int(w[d.ix[d.r.root], (M.STATE + 28) // 4])
                    logs.append(np.stack([r[M.HIST // 4 + 1024 + i % 96 * 2 :][:2] for i in range(end - 96, end)]))
                    idle.append(w[[d.ix[c] for c in d.r.W], M.STAMPS // 4 + 4 :][:, :9])
                it, start = np.stack(logs), np.stack(starts[v])
                res |= {f"{a}_{ctx}_{v}": x for a, x in (("log", it), ("start", start), ("idle", np.stack(idle)))}
                a, s = it.astype(np.int64), start.astype(np.int64)
                each = s[:, 1:] - s[:, :-1] & 0xFFFFFFFF
                bank = np.arange(16, 255) >> 4 & 7
                step, items = each.mean(), np.mean(a[:, -1, 1] - a[:, -n - 1, 1] & 0xFFFFFFFF)
                print(f"RES context {ctx}, {v}: a step is {step:.0f} ticks, the items of 16 steps {items:.0f} ({100 * (items / step - 1):+.2f} %); by the host's clock {step / np.median(ms[v]) / 1e3:.1f} MHz; "
                      f"by the bank of the token's group, us: {[round(each[:, bank == k].mean() / 1350) for k in range(8)]}", flush=True)
            np.savez(out, items=np.array([(int(k), int(l)) for k, l in d.items]), **res)
        if how == "mix":
            def step0(v):
                u.force([PAD_ID] * 3, 0, AWAY)
                t = time.time()
                go(v)
                ttnn.synchronize_device(m)
                return Reader(b).ring(AWAY, 1, 1)[:, 0], d.read_logits(), time.time() - t, d.stuck(d.read())

            fresh()
            good = step0(bits[0])
            fresh()
            first = step0(bits[0] + "+qx")
            behind_qx = step0(bits[0])
            fresh()
            again_ = step0(bits[0])
            for what, x in (("qx on a new image", first), ("the first variant behind it, same L1", behind_qx), ("the first variant on a new image", again_)):
                off = [i for i in range(len(x[0])) if not np.array_equal(x[0][i], good[0][i])]
                print(f"RES mix: {what}: {1000 * x[2]:.0f} ms, {len(x[3])} waits given up, first {x[3][:4]}; window rows that differ from a right step's: {len(off)} of {len(x[0])} layers, finite {bool(np.isfinite(x[0]).all())}; "
                      f"logits equal {bool((x[1].view(np.uint32) == good[1].view(np.uint32)).all())}, finite {bool(np.isfinite(x[1]).all())}", flush=True)
        for t, _ in run.values():
            ttnn.release_trace(m, t)
        b.close()
    print("RES", "FAIL" if bad else "PASS", flush=True)
    sys.exit(bool(bad))


if __name__ == "__main__":
    if sys.argv[1:] == ["shapes"]:
        shapes()
    main(sys.argv[1], *[[v for v in x.split(",") if v] for x in (sys.argv[2].split("/") if "/" in sys.argv[2] else [sys.argv[2]] * 2)], [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "4096,32768,131072,1048576").split(",")], sys.argv[4] if len(sys.argv) > 4 else "")
