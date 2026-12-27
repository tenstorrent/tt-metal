# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The window's current page read whole (HY41_STEP16=page): are all logits those of the build without it? Rules: DECODE16.md, "Page".

  HY41_BAIL=300000000 python tests/test_page16.py            (tools/djob.sh; tables in RAM)

160 steps of up to 16 users, the same for every build and from the same state; every user reads the next tokens of an own text, forced. A checksum of each user's logits
in each step has to be that of the plain build. Row u begins at step 5u % 32, so that the users stand at 16 different places of a page. The changes, each into the slot of
a user who has left, whose rows are still in the ring:
  short   a prompt of 37 tokens by prefill: most of its window lies before its first token, and the ring behind it holds the user before
  middle  600 tokens by prefill: older pages for a part of the window
  long    2,085 tokens by prefill, from the middle of a page on
  moved   the user of row 5, behind a snapshot taken at the last place of a page, in another slot; row 5 leaves
Counted: users' steps at each of the 32 places and from one page to the next, for every group (on the host); window items with 0, 1-15, 16 and 17-31 rows of the current page
(on the K cores). A zero fails. The plain build has to be worth comparing with: its logits are numbers, every user's best tokens are at least 20 different ones
(rule for 256 steps, here in 108 to 160; the four who leave after 10 to 27 steps: one in 3 steps), and in at least 3 of 10 steps they are the text's next token. Control: the wrong build (HY41_KV_STALE=1), which also takes the page's other rows, has to differ in every group."""
import os, sys, time, zlib
import numpy as np

N, END = 160, 3584  # steps; tokens read by prefill, up to 3 blocks of 256 fewer from row to row
LEAVE, MOVE = 40, 56  # rows 3, 6, 9 and 12 leave; row 5 moves to slot 12
JOIN = {44: (3, "short", 37), 48: (6, "middle", 600), 52: (9, "long", 2085)}  # step: slot, group, tokens by prefill
BUILDS = [("plain", {}), ("page", dict(HY41_STEP16="page")), ("wrong", dict(HY41_STEP16="page", HY41_KV_STALE="1"))]
NAMES = ("HY41_STEP16", "HY41_KV_STALE", "HY41_KV_HOLD", "HY41_GUESS", "HY41_SLOTS")
FEW = 20
GROUPS = ("start", "short", "middle", "long", "moved")
ok = []


def check(name, good, note=""):
    ok.append(bool(good))
    print(f"RES {name}: {'ok' if good else 'WRONG'} {note}", flush=True)


def plan(prompts):
    """-> [step][slot]: (text, position, group) or None. prompts: tokens by prefill of texts 0-15; texts 16-18 are those of JOIN"""
    out = []
    for k in range(N):
        now = [(u, prompts[u] + k - 5 * u % 32, 0) if k >= 5 * u % 32 else None for u in range(16)]
        for u in (3, 6, 9, 12):
            now[u] = now[u] if k < LEAVE else None
        for i, (at, (u, group, p)) in enumerate(JOIN.items()):
            if k >= at:
                now[u] = (16 + i, p + k - at, GROUPS.index(group))
        if k >= MOVE:
            now[12], now[5] = (*now[5][:2], GROUPS.index("moved")), None
        out.append(now)
    return out


def main():
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID
    from models.autoports.tencent_hy4_1_flash.tt.decode16.program import M
    from models.autoports.tencent_hy4_1_flash.tt.decode16.users import SixteenUsers

    assert not any(k in os.environ for k in NAMES), "the test sets them itself"
    torch.set_num_threads(4)
    long = np.asarray(Golden("own_131k").tokens).astype(np.int32)
    prompts = [END - 256 * (u % 4) for u in range(16)] + [p for _, _, p in JOIN.values()]
    texts = [np.r_[[PAD_ID, PAD_ID], long[int(o) :][: p + N + 4]].astype(np.int32) for o, p in zip(np.linspace(0, len(long) - END - N - 8, 19), prompts)]
    todo = plan(prompts)
    assert todo[MOVE - 1][5][1] % 32 == 30, "row 5 is to move from the last place of a page"  # its next position, the snapshot's, is 31
    places = np.zeros((len(GROUPS), 32), int)
    for now in todo:
        for x in filter(None, now):
            places[x[2], x[1] % 32] += 1
    several = [len({x[1] % 32 for x in now if x}) for now in todo]
    print(f"RES users' steps by place in the page: " + "; ".join(f"{g} {p.min()} to {p.max()}" for g, p in zip(GROUPS, places)) + f"; different places in one step: up to {max(several)}", flush=True)
    check("every group at every place of a page, so also from page to page", (places > 0).all())
    check("16 users at 16 places in one step", max(several) == 16)

    blocks = [-(-(p + N + 1) // 256) for p in prompts]
    os.environ["HY41_POOL_TOKENS"] = str(256 * 8 * -(-(1 + sum(blocks)) // 8))
    os.environ["HY41_SIXTEEN"], os.environ["HY41_SPEC"], os.environ["HY41_SNAPSHOTS"] = "1", "0", "17"
    with mesh("FABRIC_1D_RING", trace=400_000_000) as m:
        cfg = DeviceBackend.plan(None, 4, 1 << 18, 16)
        b, t0 = DeviceBackend(m, SNAP, None, cfg), time.time()
        b.allocate(cfg.pool_tokens // cfg.kv_block)
        b.warmup(False), b.warmup(True)
        print(f"RES loaded, {time.time() - t0:.0f} s", flush=True)
        ends = np.cumsum([1, *blocks])
        table = [np.r_[np.arange(a, e), 0] for a, e in zip(ends, ends[1:])]

        def read(slot, i):
            b.write_pages(slot, 0, table[i])
            for at in range(0, prompts[i], 2048):
                e = min(prompts[i], at + 2048)
                b.prefill(slot, texts[i][at : e + 2], at, e, "none", None)

        for u in range(16):
            read(u, u)
            b.snapshot_save(u, prompts[u], u)
        ttnn.synchronize_device(m)
        print(f"RES 16 prompts read, {time.time() - t0:.0f} s", flush=True)

        def items(six):
            """window items since the program was loaded, over all K cores: with 0, 1-15, 16, 17-31 rows of the current page"""
            mem = six.d.read()
            return sum(mem[c, six.d.ix[k]][(M.STATE + 32 * M.DM1) // 4 + 2 :][:4].astype(np.int64) for c in range(4) for k in six.d.r.k)

        def run(six, counting):
            out, seen = np.zeros((N, 16), np.uint32), np.zeros(4, np.int64)
            best.fill(-1)
            for u in range(16):
                b.snapshot_load(u, u, prompts[u])
                b.write_pages(u, 0, table[u])
            for k, now in enumerate(todo):
                if counting and (k in JOIN or k == MOVE):  # the next program's image sets the counters back
                    seen += items(six)
                if k in JOIN:
                    read(JOIN[k][0], 16 + list(JOIN).index(k))
                if k == MOVE:
                    b.snapshot_save(5, now[12][1], 16)
                    b.write_pages(12, 0, table[5])
                    b.snapshot_load(16, 12, now[12][1])
                six.force([texts[x[0]][x[1] : x[1] + 3] if x else [PAD_ID] * 3 for x in now], [x[1] if x else -1 for x in now], list(range(16)), [GREEDY] * 16)
                six.step()
                logits = six.read_logits()
                best[k] = [int(logits[u].argmax()) if now[u] and np.isfinite(logits[u]).all() else -1 for u in range(16)]
                out[k] = [zlib.crc32(np.ascontiguousarray(logits[u])) if now[u] else 0 for u in range(16)]
            return out, seen + items(six) if counting else seen

        best = np.zeros((N, 16), int)  # of the last run: every user's best token, -1 without one or with logits that are not numbers
        who = np.array([[x[0] if x else -1 for x in now] for now in todo])
        nxt = np.array([[texts[x[0]][x[1] + 3] if x else -2 for x in now] for now in todo])
        group = np.array([[x[2] if x else -1 for x in now] for now in todo])
        for name, env in BUILDS:
            for k in NAMES:
                os.environ.pop(k, None)
            os.environ.update(env)
            b.sixteen.close()
            b.sixteen = None  # its buffers go before the next program's come
            b.sixteen = six = SixteenUsers(b.u, bail=b.bail)
            six.force([[PAD_ID] * 3] * 16, [-1] * 16, [0] * 16, [GREEDY] * 16)
            six.step()
            six.capture()
            print(f"RES == {name}: {env}, built at {time.time() - t0:.0f} s", flush=True)
            x, seen = run(six, name == "page")
            bad = six.d.stuck(six.d.read())
            check(f"{name}: no wait gave up", not bad, str(bad[:4]) if bad else "")
            if name == "plain":
                want = x
                kinds = [len(set(best[who == i].tolist())) for i in range(19)]
                check("plain: logits are numbers for every user in every step", (best[who >= 0] >= 0).all(), f"{int((best[who >= 0] >= 0).sum())} of {int((who >= 0).sum())}")
                steps = [int((who == i).sum()) for i in range(19)]
                check(f"plain: every user has at least {FEW} different best tokens, the four who leave at step {LEAVE} one in 3 steps", all(k >= (FEW if n >= 96 else n / 3) for k, n in zip(kinds, steps)), f"by text {kinds}, of steps {steps}")
                hits = [float((best == nxt)[who == i].mean()) for i in range(19)]
                check("plain: at least 3 of 10 best tokens are the text's next one", np.mean((best == nxt)[who >= 0]) >= 0.3, f"{100 * np.mean((best == nxt)[who >= 0]):.1f} %; by text {np.round(hits, 2).tolist()}")
                again, _ = run(six, False)
                check("plain: the same logits when it is run again", (again == want).all())
                continue
            differ = (x != want) & (group >= 0)
            each = [(int(differ[group == g].sum()), int((group == g).sum())) for g in range(len(GROUPS))]
            note = ", ".join(f"{g} {a} of {n}" for g, (a, n) in zip(GROUPS, each))
            if name == "page":
                check("page: every user's logits as without it, bit for bit", not differ.any(), f"different: {note}; first [step, slot] {np.argwhere(differ)[:4].tolist()}")
                check("page: items with 0, 1-15, 16, 17-31 rows of the current page", (seen > 0).all(), str(seen.tolist()))
            else:
                check("the wrong build differs in every group", all(a for a, _ in each), f"different: {note}")
        b.close()
    print("RES", "PASS" if ok and all(ok) else "FAIL", flush=True)
    sys.exit(not all(ok))


if __name__ == "__main__":
    main()
