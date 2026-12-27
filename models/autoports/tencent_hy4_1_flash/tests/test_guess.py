# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Experts read before their ids are known (HY41_GUESS, tt/kernels/u_guess.hpp), and the new token's rows written to DRAM behind the marks that others
wait for (HY41_STEP16=late): do they change anything but the time? Rules: DECODE16.md, "Guessing" and "Late writes".

  HY41_BAIL=300000000 python tests/test_guess.py 8            (tools/djob.sh; tables in RAM)   16: with rings of 22,32 slots; late; 8late: both; 8,late: one after the other

16 different texts near 4K and 16 near 32K, read by prefill, then their own next tokens, forced: real routes. In one process, on the same state: without guesses,
with them, and two forced settings, near 4K only. For each: the steps timed, then once more with a checksum of every row's logits, which has to be that of the
program without guesses. Two rows of a set are in use for a part of the steps only. Counted on the boards, and each has to happen: guess needed, guess not needed (forced
with HY41_GUESS_WRONG=1), nothing to guess, a guess that finds the ring full (forced: 16 guesses in the ring for 8).
With late writes also a setting in which every such write is held back 0.4 ms (the step has to become slower by that, or nothing was held). In every setting, without a pause
right behind a step: a snapshot of every row, loaded into it again; at another place 4 tokens by the one-user program; at a third 128 by a prefill chunk."""
import os, sys, time, zlib
import numpy as np

N, SHORT = 400, 128  # steps; those of the forced settings
SETS = {"4K": 3584, "32K": 32512}  # tokens read by prefill, up to 3 blocks of 256 fewer from row to row; whole blocks, so that steps can start there again
OF = {"8": dict(HY41_GUESS="8"), "16": dict(HY41_GUESS="16", HY41_SLOTS="22,32"), "late": dict(HY41_STEP16="late"), "8late": dict(HY41_GUESS="8", HY41_STEP16="late"),
      "16late": dict(HY41_GUESS="16", HY41_SLOTS="22,32", HY41_STEP16="late")}
FORCED = {"8 wrong": dict(HY41_GUESS="8", HY41_GUESS_WRONG="1"), "16 in the ring for 8": dict(HY41_GUESS="16")}
HELD = {"late, held back": dict(HY41_STEP16="late", HY41_KV_HOLD="540000")}
NAMES = ("HY41_GUESS", "HY41_GUESS_WRONG", "HY41_SLOTS", "HY41_STEP16", "HY41_KV_HOLD")
SNAP_AT, INSTEAD = 42, {64: 4, 256: 128}  # in the runs with checksums: before this step, snapshots; from these steps on so many tokens by b.prefill
ok = []


def check(name, good, note=""):
    ok.append(bool(good))
    print(f"RES {name}: {'ok' if good else 'WRONG'} {note}", flush=True)


def texts():
    """{set: [(ids with two pads in front, tokens read by prefill)] x 16}: the start of every text that is long enough, then windows of own_131k"""
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import PAD_ID

    get = lambda t: np.asarray(Golden(t).tokens).astype(np.int32)
    long, out = get("own_131k"), {}
    for s, n in SETS.items():
        own = [t for t in map(get, ("own_chem", "own_quantum", "mixed4k", "own_swe32k", "long32k")) if len(t) >= n - 256 + N + 4]
        own = list({t[:200].tobytes(): t for t in own}.values())  # mixed4k is the start of long32k
        own += [long[int(o) :] for o in np.linspace(3000, len(long) - n - N - 8, 16 - len(own))]
        rows = [(np.r_[[PAD_ID, PAD_ID], t[: n + N + 4]].astype(np.int32), min(n - 256 * (u % 4), (len(t) - N - 4) // 256 * 256)) for u, t in enumerate(own)]
        assert len({t[2:202].tobytes() for t, _ in rows}) == 16 and all(len(t) >= p + N + 2 for t, p in rows), s
        out[s] = rows
    return out


def main(which):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID
    from models.autoports.tencent_hy4_1_flash.tt.decode16.program import M
    from models.autoports.tencent_hy4_1_flash.tt.decode16.users import SixteenUsers

    assert not any(k in os.environ for k in NAMES), "the test sets them itself"
    torch.set_num_threads(4)
    sets = texts()
    blocks = {s: [-(-(p + N + 1) // 256) for _, p in rows] for s, rows in sets.items()}
    os.environ["HY41_POOL_TOKENS"] = str(256 * 8 * -(-(1 + sum(map(sum, blocks.values()))) // 8))
    os.environ["HY41_SIXTEEN"], os.environ["HY41_SPEC"], os.environ["HY41_SNAPSHOTS"] = "1", "0", "33"
    with mesh("FABRIC_1D_RING", trace=400_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 18, 16)
        b, t0 = DeviceBackend(m, SNAP, None, plan), time.time()
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        print(f"RES loaded, {time.time() - t0:.0f} s", flush=True)
        free, table = 1, {}
        for i, (s, rows) in enumerate(sets.items()):
            for u, (h, p) in enumerate(rows):
                k = blocks[s][u]
                table[s, u], free = np.r_[np.arange(free, free + k), 0], free + k
                b.write_pages(u, 0, table[s, u])
                for at in range(0, p, 2048):
                    e = min(p, at + 2048)
                    b.prefill(u, h[at : e + 2], at, e, "none", None)
                b.snapshot_save(u, p, 16 * i + u)
        ttnn.synchronize_device(m)
        print(f"RES 32 prompts read, {time.time() - t0:.0f} s", flush=True)
        free_row = [PAD_ID] * 3

        def steps(six, s, n, bits):
            """the set's rows from their prompts' ends on; -> ms per step, checksums, rows in use. Row 5 ends half way, row 9 begins after a quarter of the steps"""
            rows, out, used = sets[s], np.zeros((n, 16), np.uint32), np.zeros((n, 16), bool)
            for u in range(16):  # rings as after the prompt: 400 steps leave the 511 positions before it in place, so this is for a change of sets
                b.snapshot_load(16 * list(sets).index(s) + u, u, rows[u][1])
                b.write_pages(u, 0, table[s, u])
            t1, c = None, 0
            for k in range(n):
                pos = [p + k for _, p in rows]
                pos[5], pos[9] = pos[5] if k < n // 2 else -1, pos[9] - n // 4 if k >= n // 4 else -1
                if bits and k == SNAP_AT:
                    for u in range(16):
                        if pos[u] >= 0:
                            b.snapshot_save(u, pos[u], 32), b.snapshot_load(32, u, pos[u])
                if bits and (t := INSTEAD.get(k)):
                    for u, (h, _) in enumerate(rows):
                        if pos[u] >= 0:
                            b.prefill(u, h[pos[u] : pos[u] + t + 2], pos[u], pos[u] + t, "none", None)
                if bits and any(a <= k < a + t for a, t in INSTEAD.items()):
                    continue
                used[k] = np.array(pos) >= 0
                six.force([h[p : p + 3] if p >= 0 else free_row for (h, _), p in zip(rows, pos)], pos, list(range(16)), [GREEDY] * 16)
                if k == 16:
                    ttnn.synchronize_device(m)
                    c = counts(six) if six.guess else 0  # from here on: a change of programs before the first step sets the sums back
                    t1 = time.perf_counter()
                six.step()
                if bits:
                    x = six.read_logits()
                    out[k] = [zlib.crc32(np.ascontiguousarray(x[u])) if pos[u] >= 0 else 0 for u in range(16)]
            ttnn.synchronize_device(m)
            ms, total = (time.perf_counter() - t1) / (n - 16) * 1e3, counts(six) if six.guess else 0
            return ms, out, used, total - c, total

        def counts(six):
            """since the program was loaded: the hub's sums (chip 0; all chips see the same set), the readers' over all chips"""
            mem = six.d.read()
            hub = mem[0, six.d.ix[six.d.r.hub]][M.GSUM // 4 :][:4].astype(np.int64)
            r = sum(mem[c, six.d.ix[w]][M.STATE // 4 + 1 :][:4].astype(np.int64) for c in range(4) for w in six.d.r.W)
            return np.r_[hub, r]

        ref, plain, seen = {}, {}, np.zeros(8, np.int64)
        guess, late = any("HY41_GUESS" in OF[g] for g in which), any("HY41_STEP16" in OF[g] for g in which)
        forcing = {**(FORCED if guess else {}), **(HELD if late else {})}
        for name, env in [("none", {}), *[(g, OF[g]) for g in which], *forcing.items()]:
            for k in NAMES:
                os.environ.pop(k, None)
            os.environ.update(env)
            b.sixteen.close()
            b.sixteen = None  # its buffers go before the next program's come
            b.sixteen = six = SixteenUsers(b.u, bail=b.bail)
            six.force([free_row] * 16, [-1] * 16, [0] * 16, [GREEDY] * 16)
            six.step()
            six.capture()
            six.guess = "HY41_GUESS" in env
            forced = name in forcing
            print(f"RES == {name}: {env}, rings {six.d.slots}, built at {time.time() - t0:.0f} s", flush=True)
            for s in list(sets)[: 1 if forced else 2]:
                n = SHORT if name in FORCED else N
                ms, _, _, c, total = steps(six, s, n, False)
                seen += total
                _, x, used, *_ = steps(six, s, n, True)
                bad = b.sixteen.d.stuck(six.d.read())
                check(f"{name}, {s}: no wait gave up", not bad, str(bad[:4]) if bad else "")
                if not env:
                    ref[s], plain[s] = x, ms
                    print(f"RES none, {s}: {ms:.3f} ms per step", flush=True)
                    continue
                want = ref[s][:n]
                if name in FORCED:  # row 9 begins at another step than in the longer run
                    used[:, 9] = False
                differ = (want != x) & used
                check(f"{name}, {s}: every row's logits as without guesses, bit for bit", used.sum() > 0 and not differ.any(), f"{int(used.sum() - differ.sum())} of {int(used.sum())} rows; first differences [step, row] {np.argwhere(differ)[:4].tolist()}")
                if "HY41_KV_HOLD" in env:
                    more = (ms - plain[s]) / 42 * 1.35e6
                    check(f"{name}, {s}: every layer slower by most of the time held", more > 0.7 * int(env["HY41_KV_HOLD"]), f"{ms:.3f} ms per step, {more:.0f} cycles a layer")
                    continue
                if "HY41_GUESS" not in env:
                    print(f"RES {name}, {s}: {ms:.3f} ms per step, {ms - plain[s]:+.3f} against none", flush=True)
                    continue
                g = int(env["HY41_GUESS"])
                print(f"RES {name}, {s}: {ms:.3f} ms per step" + ("" if forced else f", {ms - plain[s]:+.3f} against none") + f"; needed {g * c[0] / max(1, c[0] + c[1]):.2f} of {g} guesses ({c[0]} needed, {c[1]} not; {c[2]} of {c[3]} items "
                      f"without a guess); readers: ring full for a guess {c[4]}, for another expert {c[5]}; a reader's guesses all asked for before the set was known {c[6]}, after it {c[7]}", flush=True)
        for name, v in () if not guess else (("guess needed", seen[0]), ("guess not needed", seen[1]), ("nothing to guess", seen[2]), ("ring full for a guess", seen[4])):
            check(f"path taken: {name}", v > 0, f"{v} times")
        b.close()
    print("RES", "PASS" if ok and all(ok) else "FAIL", flush=True)
    sys.exit(not all(ok))


if __name__ == "__main__":
    main(sys.argv[1].split(","))
