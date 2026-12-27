# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Step time of the 16-user program on real contexts: the 16-user figures of REPORT.md. (test_step16 speed makes its contexts above 4K by hand; DECODE16.md, "The synthetic
state of the speed runs".) Prompts are read by prefill at their true positions.

  HY41_BAIL=300000000 python tests/test_real16.py 4K,32K            (tools/djob.sh; tables in RAM)     4K,32K,128K,1M: all four
  python tests/test_real16.py dry 4K,32K,128K,1M                     no boards: texts, page tables, blocks and prefill calls, checked

4K, 32K   16 different texts of their own.
128K, 1M  16 users share one prefix of real text (long1m), read once, through their page tables, as a server with a prefix cache would; behind it each reads a tail of its own of
          2,048 tokens and more, so that window rows, positions and group keys are what a server would have. The shared blocks are never written again.
Users stand at places of a page of 32 as they fall. From the prompts' ends on: 256 free greedy steps, 256 with the sampler at temperature 1, 256 forced ones with the texts' own
next tokens, each timed from step 16 on. Then the forced steps once more, not timed; at every 32nd of them the same step REPS times by the host's clock, and behind it the hub's
clocks and experts per layer of the last: so the parts, their sum, the step and the floor belong to the same step. The clocks are always written, in the served build too.
  python tests/test_real16.py parts FILE.npz   the parts again from what a run has saved (W/long/real16_*.npz)     python tests/test_real16.py log LOG   from a log of test_step16 speed
Behind every round, before its time is printed: has a wait given up? Then the round has no result and the test ends there: the kernels stand for good after such a wait
(1226_112107_g8, 1227_094838_cold0), at the latest in a later round. Beside each time: the host's feeds that took 0.2 ms and more, page faults from the disk or swap, pages swapped by the machine.
FAIL: parts that do not add up to the step (REST), a wait that gave up, logits that are no numbers, fewer than 20 different tokens of a user with the sampler. Greedy counts are printed: real text may loop too."""
import os, sys, time
import numpy as np

N, FEW, BLOCK, COLS = 256, 20, 256, 4096  # N: also the feeds that the host keeps. COLS: of a page table
ENDS = {"4K": 4096, "32K": 32768, "128K": 131072, "1M": 1048576}
REPS, REST = 32, (0.3, 1.0)  # REST, ms: what the step takes beyond the items between start and head. It was 0.60 to 0.68 in 1226_204136_step16
KINDS = ("window", "sparse", "experts", "dense", "start", "engram", "head")  # by the programs' numbers
OUT = "/home/ttuser/bringup-hy41-opus56/work/long"
PLACE = [(7 * u + 3) % 32 for u in range(16)]  # of a page


def plan(which):
    """{set: dict(rows=[(ids with two pads in front, tokens read by prefill)], shared=tokens that all have in common)}"""
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import PAD_ID

    get = lambda t: np.asarray(Golden(t).tokens).astype(np.int32)
    out, two = {}, [get("own_131k"), get("own_131k_b")]

    def windows(n, size):
        """n pieces of at least `size` tokens, in turns from both texts, so that the users' subjects differ"""
        at = [np.linspace(3000, len(t) - size - 8, (n + 1) // 2).astype(int) for t in two]
        return [two[i % 2][at[i % 2][i // 2] :] for i in range(n)]

    for s in which:
        end = ENDS[s]
        ends = [end - N - 8 - 32 * (u % 4) - (32 - PLACE[u]) for u in range(16)]  # the steps stay inside the context
        ends = [e // 32 * 32 + PLACE[u] for u, e in enumerate(ends)]
        if s in ("4K", "32K"):
            own = {t[:200].tobytes(): t for t in map(get, ("own_chem", "own_quantum", "mixed4k", "own_swe32k", "long32k")) if len(t) >= end}
            own = list(own.values())
            own += windows(16 - len(own), end)
            shared = 0
            ids = [t[: e + N + 4] for t, e in zip(own, ends)]
        else:
            text = np.load("/home/ttuser/bringup-hy41-opus56/work/own/long1m.npz")["body"].astype(np.int32)
            shared = (end - 4096) // 2048 * 2048
            tails = windows(16, 4096)
            ids = [np.r_[text[:shared], t[: e + N + 4 - shared]] for t, e in zip(tails, ends)]
        rows = [(np.r_[[PAD_ID, PAD_ID], t].astype(np.int32), e) for t, e in zip(ids, ends)]
        out[s] = dict(rows=rows, shared=shared)
    return out


def tables(sets):
    """{set: [16 page tables]}, blocks in use at most. Sets run one after the other in the same blocks; block 0 stays free"""
    out, most = {}, 0
    for s, v in sets.items():
        free, common = 1, v["shared"] // BLOCK
        head = np.arange(free, free + common)
        free, out[s] = free + common, []
        for h, p in v["rows"]:
            k = -(-(p + N + 1) // BLOCK) - common
            out[s].append(np.r_[head, np.arange(free, free + k), 0])
            free += k
        most = max(most, free)
    return out, most


def proof(sets, table, most):
    """the preparation, on the host"""
    for s, v in sets.items():
        rows, sh, t = v["rows"], v["shared"], table[s]
        assert sh % 2048 == 0 and all(p - sh >= 2048 for _, p in rows) and all(len(h) == p + N + 6 for h, p in rows), s
        assert all(p + N <= ENDS[s] for _, p in rows) and sorted({p % 32 for _, p in rows}) == sorted(set(PLACE)) and len(set(PLACE)) == 16
        behind = [set(x[sh // BLOCK : -1].tolist()) for x in t]
        assert all((x[: sh // BLOCK] == t[0][: sh // BLOCK]).all() for x in t), "one prefix"
        assert not set.union(*behind) & set(t[0][: sh // BLOCK].tolist()) and sum(map(len, behind)) == len(set.union(*behind)), "every tail has blocks of its own"
        assert all(0 not in x[:-1] and len(set(x[:-1].tolist())) == len(x) - 1 and (len(x) - 1) * BLOCK > p + N for x, (_, p) in zip(t, rows)), "a block for every position, none twice"
        assert all((h[: sh + 2] == rows[0][0][: sh + 2]).all() for h, _ in rows)
        assert all(len(x) - 1 <= COLS for x in t), "columns of the page table"
        assert len({h[p - 254 : p + 2].tobytes() for h, p in rows}) == 16, "16 different texts in front of the steps"
        kinds = [len(set(h[p + 2 : p + 2 + N].tolist())) for h, p in rows]
        assert min(kinds) >= FEW, kinds
        print(f"RES {s}: prompts of {min(p for _, p in rows)} to {max(p for _, p in rows)} tokens, {sh} shared, tails {min(p for _, p in rows) - sh} to {max(p for _, p in rows) - sh}; read by prefill "
              f"{sh + sum(p - sh for _, p in rows)}; blocks {max(max(x) for x in t) + 1}; the texts' own next {N} tokens: {min(kinds)} to {max(kinds)} different ones", flush=True)
    print(f"RES pool: {most} blocks, {most * BLOCK} tokens", flush=True)
    assert most * BLOCK <= 1572864, "the served pool"


def parts(s, items, clocks, experts, host, ends):
    """items [(kind, layer)]; clocks [steps, items]: the hub's 32-bit clock when an item's output was sent (the head sends none); experts [steps, items], 0 but for the experts'
    items; host [steps] ms; ends [steps]: the clock when the head had published the tokens, or -1. Prints the parts, -> do they add up to the step"""
    from models.autoports.tencent_hy4_1_flash.tools import roofline

    names, clocks, experts = [KINDS[k] for k, _ in items], np.asarray(clocks).astype(np.int64), np.asarray(experts)
    assert names[0] == "start" and names[-1] == "head" and clocks.shape == experts.shape == (len(host), len(items)) and len(ends) == len(host)
    us = (np.diff(clocks[:, :-1], axis=1) % 2**32) / 1350  # item i + 1, from its input to the next one's
    floor, took, count = {}, {}, {}
    for i, (name, (_, l)) in enumerate(zip(names, items)):
        if name in ("start", "head"):
            continue
        n = experts[:, i].mean()
        b = roofline.layer(l, 16, ENDS[s], n)
        ffn = [v for k, v in b.items() if k in ("moe_static", "experts", "mlp")]
        mine = b["engram"] if name == "engram" else sum(ffn) if name in ("experts", "dense") else sum(b.values()) - sum(ffn) - b.get("engram", 0)
        floor[name], took[name], count[name] = floor.get(name, 0) + mine / roofline.BW * 1e3, took.get(name, 0) + us[:, i - 1].mean() / 1e3, count.get(name, 0) + 1
    for name in took:
        print(f"RES   us per item, {name}: mean {took[name] / count[name] * 1e3:.1f} x {count[name]} = {took[name]:.2f} ms: {[(l, round(float(v), 1)) for k, (_, l), v in zip(names[1:-1], items[1:-1], us.mean(0)) if k == name]}")
    i = [j for j, k in enumerate(names) if k == "experts"]
    a, c = np.polyfit(experts[:, i].ravel(), us[:, [j - 1 for j in i]].ravel(), 1)
    step, total, rest = float(np.mean(host)), sum(took.values()), np.asarray(host) - us.sum(1) / 1e3
    print(f"RES   experts' items: {a:.3f} us per distinct expert + {c:.1f} us")
    head = (np.asarray(ends).astype(np.int64) - clocks[:, -2]) % 2**32 / 1.35e6 if min(ends) >= 0 else None
    lm = roofline.step(16, ENDS[s], 1)[0]["lm_head"] / roofline.BW * 1e3
    if head is not None:
        took["head"], floor["head"] = float(head.mean()), lm
        took["start and between steps"], floor["start and between steps"] = float((rest - head).mean()), 0.0
    else:
        took["start, head, between steps"], floor["start, head, between steps"] = float(rest.mean()), lm
    whole = sum(roofline.step(16, ENDS[s], experts[:, i].mean())[0].values()) / roofline.BW * 1e3
    assert abs(whole - sum(floor.values())) < 1e-6 * whole, "every byte of the floor in one part"
    print(f"RES {s}, parts of the step, ms: | part | measured | floor | gap |")
    for name in took:
        print(f"RES {s}   | {name}{f', {count[name]}' if name in count else ''} | {took[name]:.2f} | {floor[name]:.2f} | {took[name] - floor[name]:.2f} |")
    good = bool((rest > REST[0]).all() and (rest < REST[1]).all()) and (head is None or bool((head > 0).all() and (head < rest).all()))
    print(f"RES {s}   | the step | {step:.2f} | {whole:.2f} | {step - whole:.2f} |  DRAM utilization {whole / step:.3f}, {experts[:, i].mean():.1f} experts per layer")
    print(f"RES {s}: the items' sum {total:.3f} ms, the step by the host's clock {step:.3f}: {rest.mean():.3f} left for start, head and between steps (by step {rest.round(3).tolist()}, {REST[0]} to {REST[1]} allowed): "
          f"{'ok' if good else 'WRONG'}", flush=True)
    return good


class NoResult(Exception):
    pass


def pages():
    """page faults of this process that went to the disk or swap; pages the machine has swapped in and out"""
    import resource

    v = dict(l.split() for l in open("/proc/vmstat"))
    return np.array([resource.getrusage(resource.RUSAGE_SELF).ru_majflt, int(v["pswpin"]) + int(v["pswpout"])])


def from_log(path):
    """parts() on a log of test_step16 speed: its printed times put into clocks again, which run over 2**32 on the way"""
    import ast, re

    text, got, bad = open(path).read().splitlines(), {}, 0
    for line in text:
        if m := re.match(r"RES   us per item, (\w+): .*? ms: (\[.*\])$", line):
            got[m[1]] = dict(ast.literal_eval(m[2]))
        elif m := re.match(r"RES   distinct experts of this step, .*: (\[.*\])$", line):
            n = ast.literal_eval(m[1])
        elif m := re.match(r"RES context (\d+)(?:, further: (\w+))?, the same step \d+ times: ([\d.]+) ms", line):
            items = [(4, -1)] + [(KINDS.index(k), l) for l in range(42) for k in ("engram", "window", "sparse", "dense", "experts") if l in got[k]] + [(6, 42)]
            us = np.array([0] + [got[KINDS[k]][l] for k, l in items[1:-1]] + [0])
            clocks = (2**32 - 10_000_000 + np.cumsum(us * 1350).astype(np.int64)) % 2**32
            it = iter(n)
            print(f"RES == {path.split('/')[-1]}, context {m[1]}, further {m[2] or 0}")
            bad += not parts({v: k for k, v in ENDS.items()}[int(m[1])], items, [clocks], [[next(it) if KINDS[k] == "experts" else 0 for k, _ in items]], [float(m[3])], [-1])
            got = {}
    return not bad


def main(which):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, Sampling
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import MOE
    from models.autoports.tencent_hy4_1_flash.tt.decode16.program import M

    torch.set_num_threads(4)
    sets, ok = plan(which), []
    table, most = tables(sets)
    proof(sets, table, most)
    os.environ["HY41_POOL_TOKENS"] = str(BLOCK * 8 * -(-most // 8))
    os.environ["HY41_SIXTEEN"], os.environ["HY41_SPEC"], os.environ["HY41_SNAPSHOTS"] = "1", "0", "17"

    def check(name, good, note=""):
        ok.append(bool(good))
        print(f"RES {name}: {'ok' if good else 'WRONG'} {note}", flush=True)

    with mesh("FABRIC_1D_RING", trace=400_000_000) as m:
        cfg, t0 = DeviceBackend.plan(None, 4, 1 << 20, 16), time.time()
        b = DeviceBackend(m, SNAP, None, cfg)
        b.allocate(cfg.pool_tokens // cfg.kv_block)
        b.warmup(False), b.warmup(True)
        print(f"RES loaded, {time.time() - t0:.0f} s", flush=True)
        six = b.sixteen
        print(f"RES L1 base {six.d.l1.buffer_address()}", flush=True)  # work/hang/watch.sh waits for this line, and from here on dumps the L1 of a program that stands
        try:
            for s, v in sets.items():
                rows, sh = v["rows"], v["shared"]
                pos, slot, greedy = [p for _, p in rows], list(range(16)), [GREEDY] * 16

                def read(u, a, e):
                    for at in range(a, e, 2048):
                        b.prefill(u, rows[u][0][at : min(e, at + 2048) + 2], at, min(e, at + 2048), "none", None)
                        if at % 131072 == 0 and at:
                            print(f"RES {s}: position {at} read, {time.time() - t0:.0f} s", flush=True)

                for u in range(16):
                    b.write_pages(u, 0, table[s][u][:COLS])
                if sh:
                    read(0, 0, sh)
                    b.snapshot_save(0, sh, 16)
                for u in range(16):
                    if sh:
                        b.snapshot_load(16, u, sh)  # the window's rows at the end of the prefix
                    read(u, sh, pos[u])
                    b.snapshot_save(u, pos[u], u)
                    print(f"RES {s}: user {u} read, {time.time() - t0:.0f} s", flush=True)
                ttnn.synchronize_device(m)
                print(f"RES {s}: prompts read, {time.time() - t0:.0f} s", flush=True)

                def force(k, sampling):
                    six.force([h[p + k : p + k + 3] for h, p in rows], [p + k for p in pos], slot, sampling)

                def clean(what, before):
                    """behind a round and before its figures; `before`: pages() at its start"""
                    slow, (own_, all_) = int(six.one.loop.host_times()[1][4000:].sum()), pages() - before
                    bad = six.d.stuck(six.d.read())
                    check(f"{s}, {what}: no wait gave up", not bad, str(bad[:4]) if bad else f"; host: {slow} feeds of 0.2 ms and more, {own_} faults from disk or swap, {all_} pages swapped by the machine")
                    if bad:
                        raise NoResult(f"{s}, {what}")

                def round_(what, sampling, forced):
                    """-> ms per step, the last feed"""
                    six.one.loop.host_times()  # counts from here
                    before = pages()
                    for u in range(16):
                        b.snapshot_load(u, u, pos[u])
                    force(0, sampling)
                    for k in range(N):
                        if k == 16:
                            ttnn.synchronize_device(m)
                            t1 = time.perf_counter()
                        if forced and k:
                            force(k, sampling)
                        f = six.step()
                    ttnn.synchronize_device(m)
                    ms = (time.perf_counter() - t1) / (N - 16) * 1e3
                    clean(what, before)
                    check(f"{s}: logits are numbers", np.isfinite(x := six.read_logits()).all() and (x.std(1) > 0.1).all())
                    return ms, f

                kinds = lambda f: [len(set(x)) for x in np.stack([six.tokens(f - i) for i in range(N)]).T.tolist()]
                free, f = round_("greedy", greedy, False)
                print(f"RES {s}: free, greedy: {free:.3f} ms per step, {16e3 / free:.0f} tokens/s; different tokens per user in {N} steps {kinds(f)}", flush=True)
                drawn, f = round_("temperature 1", [Sampling(1.0, 1000 + u) for u in range(16)], False)
                k1 = kinds(f)
                print(f"RES {s}: free, temperature 1: {drawn:.3f} ms per step, {16e3 / drawn:.0f} tokens/s", flush=True)
                check(f"{s}: at least {FEW} different tokens per user in {N} steps at temperature 1", min(k1) >= FEW, str(k1))
                own, f = round_("forced", greedy, True)
                said = np.stack([six.tokens(f - 2 * i) for i in range(100)])  # a forced step takes two feed numbers
                true = np.stack([[h[p + N - i + 2] for h, p in rows] for i in range(100)])
                print(f"RES {s}: the texts' own tokens, forced: {own:.3f} ms per step; the best token is the text's next one in {100 * (said == true).mean():.0f} % of the last 100 steps", flush=True)
                for u in range(16):
                    b.snapshot_load(u, u, pos[u])
                six.one.loop.host_times()
                before = pages()
                items, log = [(int(k), int(l)) for k, l in six.d.items], dict(clocks=[], experts=[], host=[], ends=[], stamps=[])
                for k in range(N):
                    force(k, greedy)
                    six.step()
                    if k % 32 == 31:
                        ttnn.synchronize_device(m)
                        t1 = time.perf_counter()
                        for _ in range(REPS):
                            force(k, greedy)
                            six.step()
                        ttnn.synchronize_device(m)
                        log["host"].append((time.perf_counter() - t1) / REPS * 1e3)
                        mem = six.d.read()[0, six.d.ix[six.d.r.hub]]
                        word = lambda at, n: [int(mem[at // 4 + i]) for i in range(n)]
                        log["clocks"].append(word(M.ULOG + 512, len(items)))
                        log["experts"].append([v if x[0] == MOE else 0 for v, x in zip(word(M.ULOG, len(items)), items)])
                        log["stamps"].append([word(M.STAMPS + 64 * q, 1)[0] for q in range(4)])  # DM0's first clock of the last four items; the head's is the only one behind the last output
                        late = [v for v in log["stamps"][-1] if 0 < (v - log["clocks"][-1][-2]) % 2**32 < 1350 * 1000]
                        log["ends"].append(late[0] if len(late) == 1 else -1)
                np.savez(f"{OUT}/real16_{s}.npz", items=np.array(items), **{k: np.array(v) for k, v in log.items()})  # first of all: `parts` can then be run again without the boards
                clean("parts", before)
                n = np.array(log["experts"])[:, [i for i, x in enumerate(items) if x[0] == MOE]]
                print(f"RES {s}: different experts per layer in 8 of the forced steps: mean {np.mean(n):.1f}, steps {np.mean(n, 1).round(1).tolist()}, layers {np.min(n)} to {np.max(n)}; these steps {np.mean(log['host']):.3f} ms, "
                      f"all forced ones {own:.3f}", flush=True)
                try:
                    check(f"{s}: the parts add up to the step", parts(s, items, log["clocks"], log["experts"], log["host"], log["ends"]))
                except Exception as x:  # the longer contexts still have to run
                    check(f"{s}: the parts add up to the step", False, repr(x))
        except NoResult as x:
            print(f"RES ended at {x}: that round has no time, and nothing behind it was run", flush=True)
        b.close()
    print("RES", "PASS" if ok and all(ok) else "FAIL", flush=True)
    sys.exit(not all(ok))


if __name__ == "__main__":
    if sys.argv[1] == "dry":
        sets = plan(sys.argv[2].split(","))
        proof(sets, *tables(sets))
    elif sys.argv[1] == "log":
        good = from_log(sys.argv[2])
        print("RES", "PASS" if good else "FAIL")
        sys.exit(not good)
    elif sys.argv[1] == "parts":
        z = np.load(sys.argv[2])
        sys.exit(not parts(os.path.basename(sys.argv[2])[7:-4], z["items"].tolist(), z["clocks"], z["experts"], z["host"], z["ends"].tolist()))
    else:
        main(sys.argv[1].split(","))
