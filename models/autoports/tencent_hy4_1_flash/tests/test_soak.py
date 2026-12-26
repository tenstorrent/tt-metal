# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The served device model (tt/backend.py) without a server, for as long as asked: all programs in one process as under vLLM. 16 slots hold
prompts of 130 to 38,000 tokens. Stretches of 2 to 400 greedy steps with changing sets of 1 to 16 of them, one step always submitted ahead;
between them a slot is put back to its snapshot and the end of its prompt is read again, and the next stretch starts from the host's rows.
Everything is repeated from the same state. The sets come from a fixed list and are compared with themselves: from position 2048 on a row's
sums can be rounded differently beside other rows, but the same set must give the same tokens every time. The end also lists the slots
whose tokens differ between sets.

A stop is reported by name with HY41_BAIL (waits give up after so many cycles), else by the backend with HY41_TRIAGE.

  HY41_BAIL=300000000 tools/djob.sh -n soak -t 2400 -- python -u tests/test_soak.py MINUTES [seed] [most rows of a stretch]"""
import json, os, sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, DecodeStep, Reload

IDS = "/home/ttuser/bringup-hy41-opus56/work/own/own_131k_prompt.json"
LENGTHS = [38076, 27058, 300, 1500, 2049, 5000, 9100, 17000, 33000, 12000, 700, 130, 2460, 24000, 3500, 641]
MOST = 400  # steps of a stretch; with the window's 511 positions inside the ring of 1024


def prompt_ids():
    d = json.load(open(IDS))
    d = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list) and len(v) > 100000)
    return [int(v) for v in d]


def main(minutes, seed, most):
    rng, ids, bail = np.random.default_rng(seed), prompt_ids(), int(os.environ.get("HY41_BAIL", 0))
    os.environ.setdefault("HY41_PREFILL", "128,512,2048")
    os.environ.setdefault("HY41_POOL_TOKENS", str(1 << 20))
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 20, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)

        def look(what):
            n, bad = 0, [(name, d) for name, d in (("one", b.u.d), ("sixteen", b.sixteen.d)) if b.arena.now == name]
            for name, d in bad:
                seen = {}
                for *_, who, wait, want, had in (k if name == "sixteen" else k[:1] + k[2:] for k in d.stuck(d.read())):
                    seen.setdefault((_[1].rstrip("0123456789"), who, wait, want, had), []).append(f"{_[0]}:{_[1]}")
                n += len(seen)
                print(f"RES {what}: {len(seen)} kinds of waits gave up in the program '{name}'", flush=True)
                for k, cs in sorted(seen.items(), key=str)[:80]:
                    print(f"RES   {k}: {len(cs)} cores {cs[:6]}")
            print("RES last operations:", *list(b.last_ops)[-12:], sep="\nRES   ", flush=True)
            return n

        edge, first, page, hist = {}, {}, 1, {}
        t0 = time.time()
        for s, n in enumerate(LENGTHS):
            k = -(-(n + MOST + 2) // 256)
            b.write_pages(s, 0, np.arange(page, page + k)), b.write_pages(s, k, np.zeros(1, np.int64))
            page += k
            at = 2500 * s
            hist[s] = [PAD_ID, PAD_ID] + ids[at : at + n]
            edge[s] = max(0, (n - 1) // 256 * 256 - 256 * int(rng.integers(0, 9)))
            if edge[s]:
                b.prefill(s, np.asarray(hist[s][: edge[s] + 2]), 0, edge[s], "none", None)
            b.snapshot_save(s, edge[s], s)
            first[s] = b.prefill(s, np.asarray(hist[s][edge[s] :]), edge[s], n, "token", GREEDY)
        print(f"RES {sum(LENGTHS)} prompt tokens read in {time.time() - t0:.1f} s, {page} pages", flush=True)
        sizes = [min(most, k) for k in (1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 5, 8, 12, 16)]
        sets = [[int(v) for v in rng.permutation(16)[:k]] for k in sizes]
        sets[2], sets[3] = [0, 1], [8, 1]  # both far behind 2048, as when the server stopped
        other, differ = {}, {}  # slot -> tokens of its first stretch, slot -> {(set, first token that differs from those)}
        ref, wrong, steps, stretches, prompts, slow, say, end = {}, 0, {1: 0, 16: 0}, 0, 0, 0.0, time.time() + 60, time.time() + 60 * minutes

        def again(s):
            nonlocal prompts, wrong
            b.snapshot_load(s, s, edge[s])
            got = b.prefill(s, np.asarray(hist[s][edge[s] :]), edge[s], LENGTHS[s], "token", GREEDY)
            prompts += 1
            if got != first[s]:
                wrong += 1
                print(f"RES WRONG first token of slot {s}: {got}, was {first[s]}, after {steps} steps", flush=True)

        while time.time() < end:
            g = int(rng.integers(len(sets)))
            rows = sets[g]
            k = len(rows)
            n = int(rng.choice([2, 5, 20, 60, 150, MOST]))
            B = 1 if k == 1 else 16
            pos, last3, slot = np.full(B, -1, np.int32), np.full((B, 3), PAD_ID, np.int32), np.full(B, -1, np.int32)
            for i, s in enumerate(rows):  # the first new token, already known, is consumed first
                slot[i], pos[i], last3[i] = s, LENGTHS[s], hist[s][-2:] + [first[s]]
            out, ahead = [], [b.decode(DecodeStep(B, "token", Reload(slot, pos, last3, [GREEDY] * B)))]
            for i in range(n):
                if i + 1 < n:
                    ahead.append(b.decode(DecodeStep(B, "token", None)))
                t = time.time()
                out.append(b.read_end(b.read_begin(ahead.pop(0))[0]).copy())
                t = time.time() - t
                slow = max(slow, t)
                if bail and t > 0.15:
                    print(f"RES a step took {1000 * t:.0f} ms: step {i} of {n}, rows {rows}, after {steps} steps, {prompts} prompts", flush=True)
                    ttnn.synchronize_device(m)
                    if look("slow step"):
                        sys.exit("RES FAIL stopped")
            steps[B] += n
            stretches += 1
            for i, s in enumerate(rows):
                x, r = np.array([o[i] for o in out]), ref.get((g, s), np.zeros(0, np.int32))
                c = min(len(x), len(r))
                if (x[:c] != r[:c]).any():
                    wrong += 1
                    print(f"RES WRONG slot {s} (position {LENGTHS[s]}) in the {B}-user program: token {int((x[:c] != r[:c]).argmax())} of the stretch differs, rows {rows}, after {steps} steps", flush=True)
                elif len(x) > len(r):
                    ref[g, s] = x
                if B == 16:
                    y = other.setdefault(s, x)
                    d = min(len(x), len(y))
                    if (x[:d] != y[:d]).any():
                        differ.setdefault(s, set()).add((g, int((x[:d] != y[:d]).argmax())))
            if rng.random() < 0.6:
                for s in rng.permutation(16)[: int(rng.integers(1, 3))]:
                    again(int(s))
            if time.time() > say:
                say += 60
                print(f"RES {steps[16]} steps of 16 users, {steps[1]} of one, {stretches} stretches, {prompts} prompts, {wrong} wrong, longest wait {1000 * slow:.0f} ms", flush=True)
        look("at the end")
        for x, v in sorted(differ.items()):
            print(f"RES slot {x} (position {LENGTHS[x]}): other tokens than in its first stretch, (set, token): {sorted(v)}")
        print(f"RES {'PASS' if not wrong else 'FAIL'} {steps[16]} steps of 16 users, {steps[1]} of one, {stretches} stretches, {prompts} prompts, {wrong} wrong, longest wait {1000 * slow:.0f} ms", flush=True)
        b.close()
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0, int(sys.argv[3]) if len(sys.argv) > 3 else 16)
